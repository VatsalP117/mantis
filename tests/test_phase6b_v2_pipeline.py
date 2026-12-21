"""Unit & integration tests for Phase 6B scaled data pipeline, zoom-crop augmentation, and 2-stage eval.

Runs 100% locally at 0 Colab credits with zero network downloads.
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import Qwen3_5Model

from mantis.data.adapters import (
    parse_seeclick_screen_row,
    parse_showui_desktop_row,
    parse_wave_ui_row,
)
from mantis.data.firewall import LeakageFirewall
from mantis.data.hygiene import finalize_record_with_image
from mantis.data.schema import GroundingRecord, write_parquet_shard
from mantis.data.torch_dataset import MantisDataCollator, ParquetGroundingDataset
from mantis.data.zoom_crop import (
    ZoomCropConfig,
    compute_zoom_crop_box,
    generate_zoom_crop_sample,
    map_crop_norm_to_full_norm,
)
from mantis.model.losses import SpatialPointerLoss
from mantis.model.mantis_model import MantisPointerModel, build_tiny_qwen3_5_config
from mantis.train.config import build_preset_config
from mantis.train.eval_bridge import evaluate_model_2stage_on_records
from mantis.train.trainer import MantisTrainer


def test_zoom_crop_jitter_and_coord_remapping() -> None:
    native = Image.new("RGB", (1920, 1080), color=(30, 40, 50))
    rec = GroundingRecord(
        sample_id="src_001",
        source="seeclick_web",
        split="train",
        width=1920,
        height=1080,
        instruction="Click Export CSV",
        raw_label="Export CSV",
        bbox_norm=(0.40, 0.30, 0.46, 0.34),
        point_norm=(0.43, 0.32),
        element_type="button",
        app_or_domain="web",
        tags=("web",),
    )

    centers: list[tuple[float, float]] = []
    rng = random.Random(123)
    for idx in range(25):
        out = generate_zoom_crop_sample(native, rec, rng=rng, sample_id_suffix=f"_z{idx}")
        assert out is not None
        img, zrec = out
        assert img.width <= 384 and img.height <= 384
        assert img.width % 32 == 0 and img.height % 32 == 0
        assert "zoom_crop" in zrec.tags
        x1, y1, x2, y2 = zrec.bbox_norm
        px, py = zrec.point_norm
        assert 0.0 <= x1 < x2 <= 1.0
        assert 0.0 <= y1 < y2 <= 1.0
        assert x1 <= px <= x2 and y1 <= py <= y2
        centers.append((px, py))

    # Ensure randomized jitter spreads target centers across the crop (not collapsed to 0.5)
    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]
    assert (max(xs) - min(xs)) > 0.25
    assert (max(ys) - min(ys)) > 0.25


def test_zoom_crop_box_and_inverse_mapping() -> None:
    box = compute_zoom_crop_box(2560, 1600, (0.5, 0.5), crop_size_px=384)
    assert box[2] > box[0] and box[3] > box[1]
    mapped = map_crop_norm_to_full_norm((0.5, 0.5), box, (2560, 1600))
    assert abs(mapped[0] - 0.5) < 0.01
    assert abs(mapped[1] - 0.5) < 0.01


def test_disk_backed_image_store_and_dataset_loading(tmp_path: Path) -> None:
    img_store = tmp_path / "images"
    img = Image.new("RGB", (640, 384), color=(15, 25, 35))
    recs: list[GroundingRecord] = []
    for i in range(4):
        rec = GroundingRecord(
            sample_id=f"disk_{i}",
            source="unit",
            split="train",
            width=640,
            height=384,
            instruction=f"Click item {i}",
            raw_label=f"item {i}",
            bbox_norm=(0.1 + i * 0.15, 0.2, 0.2 + i * 0.15, 0.35),
            point_norm=(0.15 + i * 0.15, 0.275),
        )
        recs.append(
            finalize_record_with_image(
                rec,
                img,
                max_width=640,
                max_height=400,
                image_store_dir=img_store,
                image_path_base=tmp_path,
            )
        )

    # All 4 records share the same deduplicated PNG on disk and store zero embedded bytes
    assert all(r.image_bytes is None for r in recs)
    assert len({r.image_path for r in recs}) == 1
    assert (tmp_path / recs[0].image_path).is_file()

    shard = write_parquet_shard(recs, tmp_path / "train" / "train_000.parquet")
    ds = ParquetGroundingDataset([shard])
    assert len(ds) == 4
    item = ds[0]
    assert item["image"].size == (640, 384)
    assert item["instruction"] == "Click item 0"


def test_wave_ui_excludes_screenspot_and_varies_instructions() -> None:
    img = Image.new("RGB", (1280, 720), color=(240, 240, 240))
    leaked_row = {
        "image": img,
        "bbox": [100.0, 100.0, 220.0, 150.0],
        "resolution": [1280, 720],
        "source": "screenspot",
        "platform": "desktop",
        "type": "button",
        "name": "Settings",
        "purpose": "Open settings",
    }
    assert parse_wave_ui_row(leaked_row, sample_index=0) is None

    clean_instructions = set()
    for idx in range(20):
        row = {
            "image": img,
            "bbox": [100.0, 100.0, 220.0, 150.0],
            "resolution": [1280, 720],
            "source": "webui",
            "platform": "web",
            "type": "button",
            "name": "Share button",
            "purpose": "Share the current page",
            "description": "Blue square icon with upward arrow",
            "OCR": "Share",
        }
        rec = parse_wave_ui_row(row, sample_index=idx)
        assert rec is not None
        clean_instructions.add(rec.instruction)
    assert len(clean_instructions) >= 3


def test_showui_desktop_and_seeclick_adapters_with_parent_firewall(tmp_path: Path) -> None:
    # 1. ShowUI-desktop native Retina 3360x2100
    retina = Image.new("RGB", (1600, 1000), color=(44, 55, 66))
    row_showui = {
        "image": retina,
        "image_url": "screenshots/slack/screen_1.png",
        "instruction": "Read confirmation message from Ash.",
        "bbox": [0.1, 0.2, 0.25, 0.28],
        "point": [0.175, 0.24],
        "type": "situational",
    }
    parsed = parse_showui_desktop_row(row_showui, sample_index=7)
    assert parsed is not None
    rec, native_img = parsed
    assert rec.source == "showui_desktop"
    assert rec.instruction == "Read confirmation message from Ash."
    assert native_img.size == (1600, 1000)

    # 2. SeeClick prioritizes hover/icon elements & emits zoom crops
    web_img = Image.new("RGB", (1920, 1080), color=(200, 210, 220))
    sc_row = {
        "image": web_img,
        "elements": [
            {"instruction": "Close modal", "bbox": [0.90, 0.05, 0.94, 0.10], "data_type": "hover"},
            {"instruction": "Pricing", "bbox": [0.30, 0.05, 0.38, 0.09], "data_type": "text"},
            {"instruction": "Docs", "bbox": [0.40, 0.05, 0.46, 0.09], "data_type": "text"},
        ],
    }
    recs = parse_seeclick_screen_row(
        sc_row,
        screen_index=0,
        max_elements_per_screen=2,
        zoom_crop_ratio=1.0,
        rng=random.Random(0),
    )
    assert any(r.element_type == "icon" for r in recs)
    assert any("zoom_crop" in r.tags for r in recs)

    # 3. Parent-screen LeakageFirewall blocks BOTH full-screen AND zoom-crop records
    fw = LeakageFirewall(dhash_threshold=4)
    eval_stub = finalize_record_with_image(
        GroundingRecord(
            sample_id="eval_0",
            source="screenspot_v2",
            split="eval_screenspot_v2",
            width=1920,
            height=1080,
            instruction="Pricing",
            raw_label="Pricing",
            bbox_norm=(0.30, 0.05, 0.38, 0.09),
            point_norm=(0.34, 0.07),
        ),
        web_img,
        max_width=640,
        max_height=400,
    )
    fw.register_eval_records([eval_stub])
    blocked = parse_seeclick_screen_row(
        sc_row,
        screen_index=1,
        max_elements_per_screen=3,
        zoom_crop_ratio=1.0,
        firewall=fw,
    )
    assert blocked == []


def test_mixed_resolution_batch_and_2stage_eval_on_tiny_model(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = build_tiny_qwen3_5_config()
    model = MantisPointerModel(backbone=Qwen3_5Model(cfg), proj_dim=64)
    collator = MantisDataCollator(
        image_token_id=int(cfg.image_token_id),
        vision_start_token_id=int(cfg.vision_start_token_id),
        vision_end_token_id=int(cfg.vision_end_token_id),
        spatial_merge_size=int(cfg.vision_config.spatial_merge_size),
        vocab_size=int(cfg.text_config.vocab_size),
    )

    # Mix 192x128 (6x4 patches) and 128x128 (4x4 patches, zoom crop) in the SAME batch!
    full_img = Image.new("RGB", (192, 128), color=(20, 30, 40))
    crop_img = Image.new("RGB", (128, 128), color=(40, 50, 60))
    recs = [
        finalize_record_with_image(
            GroundingRecord(
                sample_id="full_0",
                source="unit",
                split="train",
                width=192,
                height=128,
                instruction="Click Save",
                raw_label="Save",
                bbox_norm=(0.7, 0.7, 0.9, 0.9),
                point_norm=(0.8, 0.8),
            ),
            full_img,
        ),
        finalize_record_with_image(
            GroundingRecord(
                sample_id="crop_0",
                source="unit",
                split="train",
                width=128,
                height=128,
                instruction="Click Save",
                raw_label="Save",
                bbox_norm=(0.3, 0.4, 0.5, 0.6),
                point_norm=(0.4, 0.5),
                tags=("zoom_crop",),
            ),
            crop_img,
        ),
    ]
    train_shard = write_parquet_shard(recs, tmp_path / "train" / "train_000.parquet")
    ds = ParquetGroundingDataset([train_shard])
    loader = DataLoader(ds, batch_size=2, collate_fn=collator)
    batch = next(iter(loader))
    assert batch["grid_hws"] == [(4, 6), (4, 4)]

    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        pixel_values=batch["pixel_values"],
        image_grid_thw=batch["image_grid_thw"],
    )
    loss_fn = SpatialPointerLoss(sigma_patches=0.5, target_mode="gaussian")
    loss_out = loss_fn(
        out,
        grid_hws=batch["grid_hws"],
        target_bboxes=batch["target_bboxes"],
        target_points=batch["target_points"],
    )
    loss_out.total.backward()
    assert torch.isfinite(loss_out.total)

    # Verify 2-stage coarse-to-fine eval on native high-res records
    native_eval_rec = finalize_record_with_image(
        GroundingRecord(
            sample_id="pro_0",
            source="screenspot_pro",
            split="eval_screenspot_pro",
            width=640,
            height=400,
            instruction="Click icon",
            raw_label="icon",
            bbox_norm=(0.2, 0.2, 0.3, 0.3),
            point_norm=(0.25, 0.25),
            element_type="icon",
        ),
        Image.new("RGB", (640, 400), color=(10, 20, 30)),
    )
    rep_2s, outcomes_2s = evaluate_model_2stage_on_records(
        "screenspot_pro_macos_native_2stage",
        [native_eval_rec],
        model=model,
        collator=collator,
        device=torch.device("cpu"),
        batch_size=1,
        stage1_max_width=192,
        stage1_max_height=128,
        crop_size_px=128,
    )
    assert rep_2s.total_samples == 1
    assert len(outcomes_2s) == 1

    # Verify colab_v2_scaled preset + composite primary score + trainer fit with native eval shard
    v2_cfg = build_preset_config("colab_v2_scaled")
    assert v2_cfg.primary_eval_name == "composite"
    assert v2_cfg.stage_b_steps == 3600

    eval_ev = write_parquet_shard(recs[:1], tmp_path / "eval" / "everyday_macos_100.parquet")
    eval_ss = write_parquet_shard(recs[:1], tmp_path / "eval" / "screenspot_v2.parquet")
    eval_pro_nat = write_parquet_shard([native_eval_rec], tmp_path / "eval" / "screenspot_pro_macos_native.parquet")

    smoke_cfg = build_preset_config(
        "tiny_smoke",
        run_name="v2_smoke",
        output_dir=str(tmp_path / "out"),
        train_shards=[str(train_shard)],
        eval_shards={
            "everyday_macos_100": str(eval_ev),
            "screenspot_v2": str(eval_ss),
            "screenspot_pro_macos_native": str(eval_pro_nat),
        },
        primary_eval_name="composite",
        stage_a_steps=1,
        stage_b_steps=2,
        rlvr_steps=0,
        eval_every_steps=2,
        eval_2stage_crop_size=128,
    )
    trainer = MantisTrainer(smoke_cfg)
    summary = trainer.fit()
    assert "everyday_macos_100" in summary.final_evals
    assert "screenspot_v2" in summary.final_evals
    assert "screenspot_pro_macos_native_2stage" in summary.final_evals
    assert (tmp_path / "out" / "best" / "pointer_head.safetensors").is_file()


def test_skydive_vision_cache_and_human_takeover_killswitch() -> None:
    from mantis.mlx.runtime import PointerClickResult, _VisionFeatureCache
    from mantis.runner.executor import MantisEverydayRunner
    from mantis.runner.macos_os import DryRunMacOSBackend
    from mantis.runner.planner import ActionPlan, ActionStep

    # 1. LRU VisionFeatureCache evicts oldest entry beyond maxsize
    cache = _VisionFeatureCache(maxsize=2)
    cache.put("frame_a", "feat_a")
    cache.put("frame_b", "feat_b")
    assert cache.get("frame_a") == "feat_a"  # refreshes frame_a as MRU
    cache.put("frame_c", "feat_c")
    assert cache.get("frame_b") is None  # evicted LRU
    assert cache.get("frame_a") == "feat_a"
    assert cache.get("frame_c") == "feat_c"

    # 2. Human-takeover killswitch aborts multi-step plan when cursor moves >45pt after a click
    class _DummyPointer:
        def predict(self, image: Image.Image, instruction: str, **_kwargs):
            return PointerClickResult(
                x_norm=0.5,
                y_norm=0.5,
                x_px=500.0,
                y_px=300.0,
                image_size=(image.width, image.height),
                coord_mode="local",
                peak_prob=0.9,
                window_prob=0.95,
                entropy=0.2,
                num_visual_tokens=240,
                visual_grid=(12, 20),
            )

    clicks_seen: list[tuple[float, float, str]] = []
    # Step 1 clicks at (500, 300); before Step 2 cursor jumps to (750, 300) -> 250pt human move!
    cursor_calls = [(750.0, 300.0)]
    runner = MantisEverydayRunner(
        pointer=_DummyPointer(),
        os_backend=DryRunMacOSBackend(static_image=Image.new("RGB", (1000, 600), (20, 20, 20))),
        use_ax_grounding=False,
        cursor_pos_fn=lambda: cursor_calls[0],
        takeover_threshold_pt=45.0,
        on_click_callback=lambda x, y, src: clicks_seen.append((x, y, src)),
    )
    plan = ActionPlan(
        intent="click two buttons",
        steps=(
            ActionStep(kind="click", target="First button"),
            ActionStep(kind="click", target="Second button"),
        ),
        planner_backend="test",
        planning_ms=0.1,
    )
    rep = runner.execute_plan(plan, dry_run=True)
    assert rep.succeeded is False
    assert len(rep.steps) == 2
    assert rep.steps[0].status == "dry_run"
    assert rep.steps[1].status == "aborted"
    assert "Human takeover" in rep.steps[1].detail
    assert len(clicks_seen) == 1


def test_default_bundle_prefers_v2_and_colab_pull_only_flag(tmp_path: Path, monkeypatch) -> None:
    import mantis.runner.cli as cli_mod
    from scripts.colab_poll_and_train import parse_args

    v3_6 = tmp_path / "v3_6bit_absent"
    v3_4 = tmp_path / "v3_4bit_absent"
    v2_6 = tmp_path / "v2_6bit"
    v2_4 = tmp_path / "v2_4bit"
    v1_6 = tmp_path / "v1_6bit"
    v1_4 = tmp_path / "v1_4bit"
    monkeypatch.setattr(cli_mod, "DEFAULT_V3_BUNDLE_DIR", v3_6)
    monkeypatch.setattr(cli_mod, "FALLBACK_V3_BUNDLE_DIR", v3_4)
    monkeypatch.setattr(cli_mod, "DEFAULT_V2_BUNDLE_DIR", v2_6)
    monkeypatch.setattr(cli_mod, "FALLBACK_V2_BUNDLE_DIR", v2_4)
    monkeypatch.setattr(cli_mod, "DEFAULT_BUNDLE_DIR", v1_6)
    monkeypatch.setattr(cli_mod, "FALLBACK_BUNDLE_DIR", v1_4)

    v1_6.mkdir()
    assert cli_mod._resolve_default_bundle() == v1_6
    v2_4.mkdir()
    assert cli_mod._resolve_default_bundle() == v2_4
    v2_6.mkdir()
    assert cli_mod._resolve_default_bundle() == v2_6

    ns = parse_args(["--reuse-session", "-s", "mantis-v2-final", "--pull-only", "--download-evals"])
    assert ns.reuse_session is True
    assert ns.pull_only is True
    assert ns.download_evals is True


