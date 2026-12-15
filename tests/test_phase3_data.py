"""Unit & integration tests for Phase 3 data pipeline, firewall, harvesters, and eval harness."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from transformers import Qwen3_5Model

from benchmarks.synthetic_screen import generate_macos_ui_screenshot
from mantis.data.adapters import (
    parse_os_atlas_screenshot_entry,
    parse_screenspot_pro_row,
    parse_screenspot_v2_entry,
    parse_wave_ui_row,
)
from mantis.data.firewall import LeakageFirewall
from mantis.data.hygiene import (
    HygieneConfig,
    compute_aligned_dimensions,
    filter_records_with_hygiene,
    finalize_record_with_image,
    macos_logical_pt_to_norm,
    scrub_pii_text,
    xywh_px_to_norm,
    xyxy_1000_to_norm,
    xyxy_px_to_norm,
)
from mantis.data.macos_harvester import (
    AXElementNode,
    ax_nodes_to_grounding_records,
    is_sensitive_app,
)
from mantis.data.paraphrase import clean_raw_label, deterministic_paraphrase
from mantis.data.playwright_synth import (
    EVAL_SEED_RANGE,
    TRAIN_SEED_RANGE,
    discover_chromium_executable,
    generate_playwright_records,
)
from mantis.data.schema import (
    GroundingRecord,
    compute_image_dhash,
    dhash_hamming_distance,
    read_jsonl_manifest,
    read_parquet_shard,
    write_jsonl_manifest,
    write_parquet_shard,
)
from mantis.data.torch_dataset import MantisDataCollator, ParquetGroundingDataset
from mantis.eval.evaluator import evaluate_grounding_benchmark, format_eval_report_markdown
from mantis.model.losses import SpatialPointerLoss
from mantis.model.mantis_model import MantisPointerModel, build_tiny_qwen3_5_config


def test_coordinate_converters_and_retina_invariance() -> None:
    assert xywh_px_to_norm(100, 50, 200, 100, 1000, 500) == (0.1, 0.1, 0.3, 0.3)
    assert xyxy_px_to_norm(100, 50, 300, 150, 1000, 500) == (0.1, 0.1, 0.3, 0.3)
    assert xyxy_1000_to_norm(100, 200, 300, 400) == (0.1, 0.2, 0.3, 0.4)

    # Secondary monitor starting at x=1440pt, y=100pt, window size 1200x800pt (Retina 2x -> 2400x1600px)
    norm = macos_logical_pt_to_norm(
        ax_x=1560.0,
        ax_y=260.0,
        ax_w=120.0,
        ax_h=80.0,
        capture_origin_pt=(1440.0, 100.0),
        capture_size_pt=(1200.0, 800.0),
    )
    assert math.isclose(norm[0], 0.10, abs_tol=1e-6)
    assert math.isclose(norm[1], 0.20, abs_tol=1e-6)
    assert math.isclose(norm[2], 0.20, abs_tol=1e-6)
    assert math.isclose(norm[3], 0.30, abs_tol=1e-6)

    # Stride-aligned dimensions for Qwen3.5 (32 px/token: 640=20*32, 384=12*32)
    assert compute_aligned_dimensions(1440, 900, max_width=640, max_height=400) == (640, 384)
    assert compute_aligned_dimensions(1920, 1080, max_width=640, max_height=400) == (640, 352)


def test_hygiene_filtering_and_pii_scrubbing() -> None:
    assert "<EMAIL>" in scrub_pii_text("Email john.doe@acme.io for details")
    assert "<PHONE>" in scrub_pii_text("Call +1 415-555-0199 now")

    good = GroundingRecord(
        sample_id="ok",
        source="test",
        split="train",
        width=640,
        height=400,
        instruction="Click Export CSV",
        raw_label="Export CSV",
        bbox_norm=(0.8, 0.4, 0.9, 0.46),
        point_norm=(0.85, 0.43),
        element_type="button",
    )
    bad_tiny = GroundingRecord(
        sample_id="tiny",
        source="test",
        split="train",
        width=640,
        height=400,
        instruction="Click speck",
        raw_label="speck",
        bbox_norm=(0.5, 0.5, 0.502, 0.502),
        point_norm=(0.501, 0.501),
    )
    bad_huge = GroundingRecord(
        sample_id="huge",
        source="test",
        split="train",
        width=640,
        height=400,
        instruction="Click whole screen",
        raw_label="screen",
        bbox_norm=(0.0, 0.0, 0.98, 0.98),
        point_norm=(0.49, 0.49),
    )
    bad_offscreen = GroundingRecord(
        sample_id="off",
        source="test",
        split="train",
        width=640,
        height=400,
        instruction="Click hidden button",
        raw_label="hidden",
        bbox_norm=(1.2, 0.2, 1.3, 0.3),
        point_norm=(1.25, 0.25),
    )

    kept, stats = filter_records_with_hygiene([good, bad_tiny, bad_huge, bad_offscreen])
    assert len(kept) == 1
    assert kept[0].sample_id == "ok"
    assert stats.rejected_by_reason["subpixel_or_tiny_bbox"] == 1
    assert stats.rejected_by_reason["oversized_container_bbox"] == 1
    assert stats.rejected_by_reason["offscreen_bbox"] == 1


def test_leakage_firewall_catches_exact_and_resized_perceptual_leaks() -> None:
    eval_img = generate_macos_ui_screenshot(960, 600)
    # Resized copy of the exact same eval screenshot -> different SHA-256, identical/near dHash!
    resized_copy = eval_img.resize((640, 400), Image.Resampling.BICUBIC)
    assert dhash_hamming_distance(compute_image_dhash(eval_img), compute_image_dhash(resized_copy)) <= 4

    # Distinct synthetic image with different visual layout
    distinct_img = Image.new("RGB", (640, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(distinct_img)
    draw.rectangle([20, 20, 620, 120], fill=(15, 23, 42))
    draw.ellipse([240, 160, 400, 320], fill=(220, 38, 38))

    eval_rec = finalize_record_with_image(
        GroundingRecord("e1", "eval", "eval", 960, 600, "Click Save", "Save", (0.1, 0.1, 0.2, 0.2), (0.15, 0.15)),
        eval_img,
    )
    exact_leak = finalize_record_with_image(
        GroundingRecord("t_exact", "train", "train", 960, 600, "Click Save", "Save", (0.1, 0.1, 0.2, 0.2), (0.15, 0.15)),
        eval_img,
    )
    perceptual_leak = finalize_record_with_image(
        GroundingRecord("t_resized", "train", "train", 640, 400, "Click Save", "Save", (0.1, 0.1, 0.2, 0.2), (0.15, 0.15)),
        resized_copy,
    )
    clean_rec = finalize_record_with_image(
        GroundingRecord("t_clean", "train", "train", 640, 400, "Click Red Circle", "Circle", (0.37, 0.4, 0.62, 0.8), (0.5, 0.6)),
        distinct_img,
    )
    dup_clean_rec = finalize_record_with_image(
        GroundingRecord("t_clean_dup", "train", "train", 640, 400, "click red circle", "Circle", (0.37, 0.4, 0.62, 0.8), (0.5, 0.6)),
        distinct_img,
    )

    fw = LeakageFirewall(dhash_threshold=4)
    fw.register_eval_records([eval_rec])
    passed, audit = fw.filter_training_records([exact_leak, perceptual_leak, clean_rec, dup_clean_rec])

    assert [r.sample_id for r in passed] == ["t_clean"]
    assert audit.dropped_eval_exact_sha256 == 1
    assert audit.dropped_eval_perceptual_dhash == 1
    assert audit.dropped_train_duplicate_pair == 1


def test_public_dataset_adapters_match_real_hf_schemas() -> None:
    img = generate_macos_ui_screenshot(1280, 720)

    # 1. WaveUI-25k: generic role in `instruction`, rich intent in `purpose`/`name`, pixel xyxy
    wave_row = {
        "image": img,
        "instruction": "StaticText, link",
        "bbox": [1024.0, 72.0, 1152.0, 108.0],
        "resolution": [1280, 720],
        "source": "webui",
        "platform": "web",
        "name": "about us button",
        "purpose": "navigate to the About Us section",
        "type": "link",
        "OCR": "About Us",
    }
    w_rec = parse_wave_ui_row(wave_row, sample_index=1)
    assert w_rec is not None
    assert "about us" in w_rec.instruction.lower()
    assert math.isclose(w_rec.bbox_norm[0], 0.8, abs_tol=1e-4)

    # 2. OS-Atlas macOS: already normalized [0, 1] xyxy + AX role filtering
    os_atlas_entry = {
        "img_filename": "20240905_screenshot.png",
        "elements": [
            {"instruction": "Long static paragraph", "bbox": [0.1, 0.1, 0.3, 0.2], "data_type": "AXStaticText"},
            {"instruction": "Export CSV", "bbox": [0.7, 0.4, 0.85, 0.48], "data_type": "AXButton"},
        ],
    }
    oa_recs = parse_os_atlas_screenshot_entry(os_atlas_entry, img, domain="macos", interactive_only=True)
    assert len(oa_recs) == 1
    assert "export csv" in oa_recs[0].instruction.lower()
    assert oa_recs[0].element_type == "button"

    # 3. ScreenSpot-v2: pixel [x, y, w, h]
    ss2_entry = {
        "img_filename": "mac_01.png",
        "bbox": [640, 180, 128, 72],
        "instruction": "close this window",
        "data_type": "icon",
        "data_source": "macos",
    }
    ss2_rec = parse_screenspot_v2_entry(ss2_entry, img, domain="desktop", sample_index=0)
    assert ss2_rec is not None
    assert math.isclose(ss2_rec.bbox_norm[0], 0.5, abs_tol=1e-4)
    assert math.isclose(ss2_rec.bbox_norm[2], 0.6, abs_tol=1e-4)
    assert "icon_only" in ss2_rec.tags

    # 4. ScreenSpot-Pro: stringified pixel [x1, y1, x2, y2] + stringified img_size
    ssp_row = {
        "id": "xcode_macos_0",
        "instruction": "run build",
        "bbox": "[640, 360, 768, 432]",
        "img_size": "[1280, 720]",
        "ui_type": "icon",
        "platform": "macos",
        "application": "xcode",
        "group": "Dev",
        "img_filename": "xcode/s0.png",
        "image": img,
    }
    ssp_rec = parse_screenspot_pro_row(ssp_row, sample_index=0)
    assert ssp_rec is not None
    assert math.isclose(ssp_rec.bbox_norm[0], 0.5, abs_tol=1e-4)
    assert math.isclose(ssp_rec.bbox_norm[3], 0.6, abs_tol=1e-4)


def test_macos_ax_harvester_logic_and_blocklist() -> None:
    assert is_sensitive_app("1Password 8")
    assert is_sensitive_app("Keychain Access")
    assert not is_sensitive_app("System Settings")

    shot = generate_macos_ui_screenshot(1280, 800)  # 2x Retina capture of a 640x400 logical window
    nodes = [
        AXElementNode("AXButton", "Turn Off Bluetooth", "", "", (400.0, 200.0, 100.0, 40.0), enabled=True),
        AXElementNode("AXButton", "Disabled Btn", "", "", (100.0, 100.0, 80.0, 30.0), enabled=False),
        AXElementNode("AXGroup", "Container", "", "", (0.0, 0.0, 640.0, 400.0), enabled=True),
    ]
    recs = ax_nodes_to_grounding_records(
        nodes,
        shot,
        app_name="System Settings",
        capture_origin_pt=(100.0, 50.0),
        capture_size_pt=(640.0, 400.0),
    )
    assert len(recs) == 1
    assert "bluetooth" in recs[0].instruction.lower()
    # (400 - 100) / 640 = 0.46875
    assert math.isclose(recs[0].bbox_norm[0], 300.0 / 640.0, abs_tol=1e-4)

    with pytest.raises(ValueError):
        ax_nodes_to_grounding_records(
            nodes, shot, app_name="1Password", capture_origin_pt=(0.0, 0.0), capture_size_pt=(640.0, 400.0)
        )


def test_paraphraser_cleans_technical_labels() -> None:
    assert clean_raw_label("btn_exportCSV") == "export CSV"
    p = deterministic_paraphrase("btn_exportCSV", element_type="button", seed_key="k1")
    assert "export csv" in p.lower()
    assert deterministic_paraphrase("Close this popup", element_type="button") == "Close this popup"


def test_playwright_live_chromium_capture_and_disjoint_seed_guard(tmp_path: Path) -> None:
    pytest.importorskip("playwright.sync_api")
    if discover_chromium_executable() is None:
        pytest.skip("No local Playwright Chromium binary cached")

    # Seed firewall guard: eval split cannot use train seeds and vice versa
    with pytest.raises(ValueError):
        generate_playwright_records(num_records=2, split="eval_everyday_macos_100", seed_start=0)
    with pytest.raises(ValueError):
        generate_playwright_records(num_records=2, split="train", seed_start=EVAL_SEED_RANGE[0])

    recs = generate_playwright_records(
        num_records=6,
        split="train",
        seed_start=TRAIN_SEED_RANGE[0] + 100,
        max_targets_per_screen=3,
    )
    assert len(recs) == 6
    assert all(r.image_bytes and len(r.image_bytes) > 1000 for r in recs)
    assert all(r.width == 640 and r.height == 384 for r in recs)

    # Parquet + JSONL roundtrip + PyTorch DataLoader -> MantisPointerModel forward/backward!
    shard = write_parquet_shard(recs, tmp_path / "train.parquet")
    manifest = write_jsonl_manifest(recs, tmp_path / "train.jsonl")
    assert len(read_parquet_shard(shard)) == 6
    assert len(read_jsonl_manifest(manifest)) == 6

    config = build_tiny_qwen3_5_config()
    model = MantisPointerModel(backbone=Qwen3_5Model(config), proj_dim=64)
    ds = ParquetGroundingDataset([shard])
    collator = MantisDataCollator(
        image_token_id=config.image_token_id,
        vision_start_token_id=config.vision_start_token_id,
        vision_end_token_id=config.vision_end_token_id,
        spatial_merge_size=config.vision_config.spatial_merge_size,
        vocab_size=config.text_config.vocab_size,
    )
    batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=collator)))
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        pixel_values=batch["pixel_values"],
        image_grid_thw=batch["image_grid_thw"],
    )
    loss_out = SpatialPointerLoss()(out, grid_hws=batch["grid_hws"], target_bboxes=batch["target_bboxes"])
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()


def test_eval_harness_oracle_and_slice_breakdown() -> None:
    img = generate_macos_ui_screenshot(640, 400)
    r1 = finalize_record_with_image(
        GroundingRecord("e1", "eval", "eval", 640, 400, "Click A", "A", (0.1, 0.1, 0.2, 0.2), (0.15, 0.15), "button", "slack", ("icon_only",)),
        img,
    )
    r2 = finalize_record_with_image(
        GroundingRecord("e2", "eval", "eval", 640, 400, "Click B", "B", (0.7, 0.7, 0.8, 0.8), (0.75, 0.75), "input", "chrome_form", ("form_field",)),
        img,
    )
    # Predictor that always clicks (0.15, 0.15) -> hits r1, misses r2
    report, outcomes = evaluate_grounding_benchmark("unit_eval", [r1, r2], lambda _i, _t: (0.15, 0.15))
    assert len(outcomes) == 2
    assert report.overall_accuracy == 0.5
    assert report.by_element_type["button"].accuracy == 1.0
    assert report.by_element_type["input"].accuracy == 0.0
    md = format_eval_report_markdown(report)
    assert "unit_eval" in md
    assert "type:`button`" in md
