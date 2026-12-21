"""Unit & integration tests for Phase 8 (Mantis v3 targeted continuation pipeline).

Covers all 4 Phase 8 pillars locally with 0 Colab CUs:
1. Aria-UI desktop streaming JSON parser & icon-prioritizing adapter + LeakageFirewall
2. SeeClick icon-heavy mode & OS-Atlas icon prioritization
3. Multi-scale (288-512px) + realistic edge-jittered Stage-2 zoom crops
4. Offline hard-example mining classification, resampling, and CLI execution
5. Clean continuation mode (`--init-from-checkpoint`, `stage_a_steps=0`, `v3_composite`)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

from mantis.data.adapters import (
    iter_json_array_items,
    parse_aria_ui_desktop_entry,
    parse_os_atlas_screenshot_entry,
    parse_seeclick_screen_row,
)
from mantis.data.firewall import LeakageFirewall
from mantis.data.hard_mining import (
    HardMiningConfig,
    classify_mined_sample,
    compute_box_edge_distance_px,
    resample_records_from_scores,
)
from mantis.data.hygiene import finalize_record_with_image
from mantis.data.schema import GroundingRecord, read_parquet_shard, write_parquet_shard
from mantis.data.zoom_crop import ZoomCropConfig, generate_zoom_crop_sample
from mantis.eval.evaluator import BenchmarkEvalReport, SliceMetrics
from mantis.train.config import build_preset_config
from mantis.train.trainer import MantisTrainer


def _make_desktop_image(w: int = 1920, h: int = 1080, seed: int = 1) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (w, h), color=(240, 242, 245))
    draw = ImageDraw.Draw(img)
    for i in range(16):
        x1 = rng.randint(0, w - 120)
        y1 = rng.randint(0, h - 80)
        c = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
        draw.rectangle([x1, y1, x1 + 100, y1 + 40], fill=c)
    return img


def test_iter_json_array_items_streams_across_tiny_chunks(tmp_path: Path) -> None:
    items = [
        {"img_file": f"screen_{i}.png", "elements": [{"id": str(i), "text": f"btn {i} [brackets]"}]}
        for i in range(25)
    ]
    p = tmp_path / "aria.json"
    p.write_text(json.dumps(items, indent=2), encoding="utf-8")

    # Force chunk boundaries right in the middle of objects & strings
    streamed = list(iter_json_array_items(p, chunk_size=64))
    assert streamed == items


def test_parse_aria_ui_desktop_prioritizes_icons_and_enforces_firewall(tmp_path: Path) -> None:
    img = _make_desktop_image(1920, 1080, seed=7)
    entry = {
        "img_file": "285_screen.png",
        "elements": [
            {
                "id": "0",
                "tag": "label",
                "name": "Long Documentation Header",
                "text": "Long Documentation Header",
                "position (top-left x&y)": [100, 120],
                "size (w&h)": [320, 48],
                "element_caption": "A header label.",
                "instructions": ["click the Long Documentation Header"],
            },
            {
                "id": "1",
                "tag": "push-button",
                "name": "Minimize",
                "text": '""',
                "position (top-left x&y)": [1800, 35],
                "size (w&h)": [34, 30],
                "element_caption": "The 'Minimize' button featuring a horizontal line icon.",
                "instructions": ["minimize the current window."],
            },
            {
                "id": "2",
                "tag": "push-button",
                "name": "Settings",
                "text": "",
                "position (top-left x&y)": [1750, 35],
                "size (w&h)": [28, 28],
                "element_caption": "Gear icon to open preferences.",
                "instructions": ["open settings via the gear icon"],
            },
        ],
    }

    zcfg = ZoomCropConfig.v3_multiscale()
    recs = parse_aria_ui_desktop_entry(
        entry,
        img,
        split_tag="fix_batch2",
        max_elements_per_screen=2,
        prioritize_icons=True,
        zoom_crop_ratio=1.0,
        zoom_config=zcfg,
        image_store_dir=tmp_path / "images",
        image_path_base=tmp_path,
        rng=random.Random(123),
    )
    full_recs = [r for r in recs if "zoom_crop" not in r.tags]
    zoom_recs = [r for r in recs if "zoom_crop" in r.tags]
    assert len(full_recs) == 2
    assert all(r.element_type == "icon" for r in full_recs)
    assert len(zoom_recs) >= 1
    assert all(r.source == "aria_ui_desktop" for r in recs)

    # Register exact same screenshot in eval firewall -> must drop BOTH full & zoom crops
    fw = LeakageFirewall(dhash_threshold=4)
    eval_stub = finalize_record_with_image(
        GroundingRecord(
            sample_id="eval_0",
            source="screenspot_v2",
            split="eval_screenspot_v2",
            width=1920,
            height=1080,
            instruction="minimize",
            raw_label="minimize",
            bbox_norm=(0.9, 0.02, 0.95, 0.06),
            point_norm=(0.925, 0.04),
        ),
        img,
        max_width=640,
        max_height=400,
    )
    fw.register_eval_records([eval_stub])
    blocked = parse_aria_ui_desktop_entry(
        entry,
        img,
        max_elements_per_screen=3,
        zoom_crop_ratio=1.0,
        zoom_config=zcfg,
        firewall=fw,
        rng=random.Random(123),
    )
    assert blocked == []


def test_seeclick_icon_heavy_and_os_atlas_icon_priority() -> None:
    img = _make_desktop_image(1920, 1080, seed=11)
    row = {
        "image": img,
        "elements": [
            {"instruction": "Big Article Link 1", "bbox": [0.1, 0.2, 0.4, 0.28], "data_type": "text"},
            {"instruction": "Big Article Link 2", "bbox": [0.1, 0.3, 0.4, 0.38], "data_type": "text"},
            {"instruction": "Search icon", "bbox": [0.85, 0.05, 0.87, 0.08], "data_type": "hover"},
            {"instruction": "User profile", "bbox": [0.90, 0.05, 0.92, 0.08], "data_type": "hover"},
            {"instruction": "Close", "bbox": [0.95, 0.05, 0.965, 0.075], "data_type": "button"},
        ],
    }
    sc_recs = parse_seeclick_screen_row(
        row,
        screen_index=0,
        max_elements_per_screen=3,
        icon_heavy=True,
        rng=random.Random(5),
    )
    assert len(sc_recs) == 3
    # Both hover icons + small button should be chosen ahead of the two big text links
    assert sum(1 for r in sc_recs if r.element_type == "icon") == 2

    atlas_entry = {
        "img_filename": "linux_01.png",
        "elements": [
            {"instruction": "Large Document Banner", "bbox": [0.1, 0.1, 0.6, 0.2], "data_type": "push-button"},
            {"instruction": "More options menu", "bbox": [0.91, 0.08, 0.926, 0.11], "data_type": "push-button"},
            {"instruction": "Toggle Wi-Fi", "bbox": [0.88, 0.08, 0.895, 0.105], "data_type": "check-box"},
        ],
    }
    atlas_recs = parse_os_atlas_screenshot_entry(
        atlas_entry,
        img,
        domain="linux",
        max_elements_per_screen=2,
        prioritize_icons=True,
        rng=random.Random(5),
    )
    assert len(atlas_recs) == 2
    labels = {r.raw_label for r in atlas_recs}
    assert labels == {"More options menu", "Toggle Wi-Fi"}


def test_multiscale_edge_jitter_zoom_crops() -> None:
    img = _make_desktop_image(1920, 1080, seed=19)
    rec = GroundingRecord(
        sample_id="ms_001",
        source="aria_ui_desktop",
        split="train",
        width=640,
        height=360,
        instruction="click gear icon",
        raw_label="gear",
        bbox_norm=(0.50, 0.50, 0.515, 0.525),
        point_norm=(0.5075, 0.5125),
        element_type="icon",
        app_or_domain="desktop_aria",
        tags=("desktop", "icon"),
    )
    zcfg = ZoomCropConfig.v3_multiscale()
    rng = random.Random(42)
    edge_hits = 0
    off_center_hits = 0
    for i in range(40):
        res = generate_zoom_crop_sample(img, rec, rng=rng, config=zcfg, sample_id_suffix=f"_z{i}")
        assert res is not None
        crop_img, crop_rec = res
        assert crop_img.width <= 384 and crop_img.height <= 384
        assert crop_img.width % 32 == 0 and crop_img.height % 32 == 0
        px, py = crop_rec.point_norm
        assert 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0
        if "edge_zoom_crop" in crop_rec.tags:
            edge_hits += 1
            if abs(px - 0.5) >= 0.20 or abs(py - 0.5) >= 0.20:
                off_center_hits += 1
    assert edge_hits >= 5
    assert off_center_hits >= 3


def test_hard_mining_classification_and_resampling() -> None:
    def _rec(sid: str, src: str, el_type: str, bbox: tuple[float, float, float, float], tags: tuple[str, ...] = ()) -> GroundingRecord:
        return GroundingRecord(
            sample_id=sid,
            source=src,
            split="train",
            width=640,
            height=400,
            instruction=f"click {sid}",
            raw_label=sid,
            bbox_norm=bbox,
            point_norm=((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5),
            element_type=el_type,
            app_or_domain="test",
            tags=tags,
        )

    r_easy_anchor = _rec("easy_anchor", "showui_desktop", "button", (0.4, 0.4, 0.5, 0.5))
    r_easy_web = _rec("easy_web", "seeclick_web", "text", (0.4, 0.4, 0.5, 0.5))
    r_near_icon = _rec("near_icon", "aria_ui_desktop", "icon", (0.50, 0.50, 0.53, 0.55), ("micro_target",))
    r_hard_icon = _rec("hard_icon", "seeclick_web", "icon", (0.10, 0.10, 0.12, 0.13), ("micro_target",))
    r_noisy = _rec("noisy_huge", "wave_ui", "other", (0.0, 0.0, 0.70, 0.70))

    cfg = HardMiningConfig(
        near_miss_px=36.0,
        noisy_l2_px=200.0,
        noisy_box_area_frac=0.40,
        hard_icon_mult=3,
        hard_other_mult=2,
        near_icon_mult=3,
        near_other_mult=2,
        easy_keep_prob=0.0,  # deterministically drop non-anchor easy hits to test anchor retention
        seed=7,
    )

    records = [r_easy_anchor, r_easy_web, r_near_icon, r_hard_icon, r_noisy]
    preds = [
        (0.45, 0.45),  # hit
        (0.45, 0.45),  # hit
        (0.55, 0.52),  # ~12.8 px outside right edge -> near_miss
        (0.80, 0.80),  # far miss -> hard_miss
        (0.95, 0.95),  # far miss on 49% area box -> noisy_drop
    ]
    assert compute_box_edge_distance_px((0.45, 0.45), r_easy_anchor.bbox_norm, 640, 400) == 0.0
    scores = [classify_mined_sample(r, p, index=i, config=cfg) for i, (r, p) in enumerate(zip(records, preds))]
    assert [s.bucket for s in scores] == ["easy_hit", "easy_hit", "near_miss", "hard_miss", "noisy_drop"]

    mined, report = resample_records_from_scores(records, scores, config=cfg)
    counts = {sid: sum(1 for r in mined if r.sample_id == sid) for sid in [r.sample_id for r in records]}
    assert counts == {
        "easy_anchor": 1,  # anchor retained even with easy_keep_prob=0.0
        "easy_web": 0,     # non-anchor easy hit subsampled out
        "near_icon": 3,    # near_icon_mult
        "hard_icon": 3,    # hard_icon_mult
        "noisy_huge": 0,   # noisy_drop
    }
    assert report.total_scored == 5
    assert report.total_output == 7
    assert report.bucket_counts["noisy_drop"] == 1


def test_phase8_mine_cli_and_clean_continuation_end_to_end(tmp_path: Path) -> None:
    """0-CU end-to-end smoke check: mine shards with tiny model -> save ckpt -> warm-start continue."""
    from scripts.phase8_mine_hard_examples import main as mine_main

    # 1. Build tiny synthetic train + eval shards
    raw_dir = tmp_path / "raw_data"
    train_recs = []
    for i in range(6):
        img = _make_desktop_image(128, 96, seed=100 + i)
        x1 = 0.1 + 0.1 * (i % 4)
        y1 = 0.2 + 0.1 * (i % 3)
        r = GroundingRecord(
            sample_id=f"tr_{i}",
            source="aria_ui_desktop" if i % 2 == 0 else "showui_desktop",
            split="train",
            width=128,
            height=96,
            instruction=f"click icon {i}",
            raw_label=f"icon {i}",
            bbox_norm=(x1, y1, x1 + 0.2, y1 + 0.2),
            point_norm=(x1 + 0.1, y1 + 0.1),
            element_type="icon" if i % 2 == 0 else "button",
            app_or_domain="desktop_test",
            tags=("desktop", "icon") if i % 2 == 0 else ("desktop",),
        )
        train_recs.append(finalize_record_with_image(r, img, max_width=128, max_height=96))

    write_parquet_shard(train_recs, raw_dir / "train" / "train_000.parquet")
    write_parquet_shard(train_recs[:4], raw_dir / "eval" / "everyday_macos_100.parquet")

    # 2. Run Phase 8 mining CLI with tiny backbone
    mined_dir = tmp_path / "mined_data"
    rc = mine_main(
        [
            "--tiny-backbone",
            "--data-dir",
            str(raw_dir),
            "--output-dir",
            str(mined_dir),
            "--batch-size",
            "3",
            "--num-workers",
            "0",
            "--easy-keep-prob",
            "1.0",
        ]
    )
    assert rc == 0
    assert (mined_dir / "mining_report.json").exists()
    assert (mined_dir / "eval" / "everyday_macos_100.parquet").exists()
    mined_loaded = read_parquet_shard(mined_dir / "train" / "train_000.parquet", load_image_bytes=True)
    assert len(mined_loaded) >= len(train_recs)

    # 3. Train base tiny checkpoint, save backbone + pointer head
    base_cfg = build_preset_config(
        "tiny_smoke",
        run_name="v2_base_tiny",
        stage_a_steps=1,
        stage_b_steps=1,
        rlvr_steps=0,
        eval_every_steps=0,
        save_every_steps=0,
        train_shards=[str(mined_dir / "train" / "train_000.parquet")],
        eval_shards={"everyday_macos_100": str(mined_dir / "eval" / "everyday_macos_100.parquet")},
        output_dir=str(tmp_path / "base_run"),
    )
    base_trainer = MantisTrainer(base_cfg)
    base_trainer.fit()
    base_ckpt = tmp_path / "base_run" / "final"
    base_trainer.save_checkpoint(base_ckpt, save_full_backbone=True)
    assert (base_ckpt / "pointer_head.safetensors").exists()
    assert (base_ckpt / "backbone").exists()

    # 4. Warm-start continuation (`stage_a_steps=0`, `init_from=base_ckpt`, `v3_composite`)
    cont_cfg = build_preset_config(
        "tiny_smoke",
        run_name="v3_cont_tiny",
        init_from=str(base_ckpt),
        stage_a_steps=0,
        stage_b_steps=2,
        rlvr_steps=0,
        primary_eval_name="v3_composite",
        eval_every_steps=2,
        save_every_steps=0,
        train_shards=[str(mined_dir / "train" / "train_000.parquet")],
        eval_shards={"everyday_macos_100": str(mined_dir / "eval" / "everyday_macos_100.parquet")},
        output_dir=str(tmp_path / "cont_run"),
    )
    cont_trainer = MantisTrainer(cont_cfg)
    # Confirm pointer head weights match the saved base checkpoint exactly before training starts
    for p1, p2 in zip(base_trainer.model.pointer_head.parameters(), cont_trainer.model.pointer_head.parameters()):
        assert torch.allclose(p1.detach().cpu(), p2.detach().cpu())

    summary = cont_trainer.fit()
    assert summary.stage_a_steps == 0
    assert summary.stage_b_steps == 2
    assert (tmp_path / "cont_run" / "best" / "pointer_head.safetensors").exists()

    # Verify missing checkpoint raises FileNotFoundError instead of silently falling back
    bad_cfg = build_preset_config(
        "tiny_smoke",
        init_from=str(tmp_path / "does_not_exist"),
        output_dir=str(tmp_path / "bad_run"),
    )
    with pytest.raises(FileNotFoundError):
        MantisTrainer(bad_cfg)


def test_v3_presets_and_composite_score() -> None:
    pilot = build_preset_config("colab_v3_pilot")
    cont = build_preset_config("colab_v3_continue")
    assert pilot.stage_a_steps == 0 and pilot.stage_b_steps == 400
    assert cont.stage_a_steps == 0 and cont.stage_b_steps == 3600
    assert cont.primary_eval_name == "v3_composite"
    assert cont.eval_native_2stage_periodic is True
    assert cont.llm_lr == 2e-5 and cont.head_lr == 5e-5 and cont.vision_lr == 1e-5

    def _rep(name: str, acc: float) -> BenchmarkEvalReport:
        return BenchmarkEvalReport(
            benchmark_name=name,
            total_samples=100,
            overall_accuracy=acc,
            mean_l2_px=10.0,
            latency_p50_ms=20.0,
            latency_p95_ms=30.0,
            by_element_type={"icon": SliceMetrics(50, int(50 * acc), acc, 10.0)},
            by_app_or_domain={},
            by_tag={},
        )

    dummy_cfg = build_preset_config("tiny_smoke", primary_eval_name="v3_composite")
    tr = MantisTrainer(dummy_cfg)
    score = tr._select_primary_score(
        {
            "everyday_macos_100": _rep("everyday_macos_100", 0.90),
            "screenspot_v2": _rep("screenspot_v2", 0.70),
            "screenspot_v2_native_2stage": _rep("screenspot_v2_native_2stage", 0.85),
        }
    )
    assert score == pytest.approx(0.30 * 0.90 + 0.30 * 0.70 + 0.40 * 0.85)


def test_default_bundle_prefers_v3_and_colab_v3_flags(tmp_path: Path, monkeypatch) -> None:
    import mantis.runner.cli as cli_mod
    from scripts.colab_poll_and_train import parse_args

    v3_6 = tmp_path / "v3_6bit"
    v3_4 = tmp_path / "v3_4bit"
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

    v2_6.mkdir()
    assert cli_mod._resolve_default_bundle() == v2_6
    v3_4.mkdir()
    assert cli_mod._resolve_default_bundle() == v3_4
    v3_6.mkdir()
    assert cli_mod._resolve_default_bundle() == v3_6

    ns = parse_args(
        [
            "--upload-checkpoint",
            "artifacts/phase6b/mantis_v2_final/best",
            "--remote-data-dir",
            "/content/mantis/data/phase8_v3",
            "--run-mining",
            "--mine-args",
            "--batch-size 32",
        ]
    )
    assert ns.upload_checkpoint == Path("artifacts/phase6b/mantis_v2_final/best")
    assert ns.remote_data_dir == "/content/mantis/data/phase8_v3"
    assert ns.run_mining is True
    assert ns.mine_args == "--batch-size 32"

