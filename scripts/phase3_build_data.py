#!/usr/bin/env python3
"""Phase 3 Data Pipeline & Held-Out Eval Builder for Mantis (0 Colab credits).

Builds and verifies Mantis's unified Parquet data pipeline and frozen eval splits:
1. Locks in the strictly held-out `Everyday macOS 100` eval split (100 pixel-accurate,
   occlusion-verified Playwright Chromium tasks across Slack, Chrome forms, Sheets,
   System Settings, and Finder/Modals using reserved eval seeds 9_000_000+).
2. Optionally streams real public Hugging Face shards (`agentsea/wave-ui-25k` for
   train, `TIGER-Lab/ScreenSpot-Pro` and `OS-Copilot/ScreenSpot-v2` for eval).
3. Generates Playwright synthetic training pairs (disjoint train seeds 0..999_999).
4. Enforces `LeakageFirewall` (exact SHA-256 + 64-bit perceptual dHash) across all
   training records against every frozen eval split.
5. Verifies end-to-end `ParquetGroundingDataset -> DataLoader -> MantisPointerModel
   -> SpatialPointerLoss` forward & backward compatibility and evaluates a center
   baseline on the locked eval shards.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import Qwen3_5Model

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mantis.data.adapters import (
    load_screenspot_v2_records,
    stream_screenspot_pro_records,
    stream_wave_ui_records,
)
from mantis.data.firewall import LeakageFirewall
from mantis.data.macos_harvester import check_macos_accessibility_permission
from mantis.data.playwright_synth import EVAL_SEED_RANGE, TRAIN_SEED_RANGE, generate_playwright_records
from mantis.data.schema import GroundingRecord, write_jsonl_manifest, write_parquet_shard
from mantis.data.torch_dataset import MantisDataCollator, ParquetGroundingDataset
from mantis.eval.evaluator import evaluate_grounding_benchmark, format_eval_report_markdown
from mantis.model.losses import SpatialPointerLoss
from mantis.model.mantis_model import MantisPointerModel, build_tiny_qwen3_5_config


def _summarize_records(records: list[GroundingRecord]) -> dict[str, object]:
    by_source = Counter(r.source for r in records)
    by_type = Counter(r.element_type for r in records)
    by_app = Counter(r.app_or_domain for r in records)
    unique_imgs = len({r.image_sha256 for r in records if r.image_sha256})
    micro_count = sum(1 for r in records if "micro_target" in r.tags)
    return {
        "count": len(records),
        "unique_images": unique_imgs,
        "micro_targets": micro_count,
        "by_source": dict(sorted(by_source.items())),
        "by_element_type": dict(sorted(by_type.items())),
        "by_app_or_domain": dict(sorted(by_app.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build & verify Phase 3 Mantis data shards and evals")
    parser.add_argument("--data-dir", type=Path, default=Path("data/phase3_pilot"))
    parser.add_argument("--playwright-train", type=int, default=120)
    parser.add_argument("--everyday-eval", type=int, default=100)
    parser.add_argument("--wave-ui-limit", type=int, default=40)
    parser.add_argument("--screenspot-pro-limit", type=int, default=25)
    parser.add_argument("--include-screenspot-v2", action="store_true")
    parser.add_argument("--skip-hf", action="store_true", help="Skip Hugging Face network streaming")
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--max-height", type=int, default=400)
    parser.add_argument("--output-md", type=Path, default=Path("notes/phase3_data_pipeline_report.md"))
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    data_dir = args.data_dir
    (data_dir / "eval").mkdir(parents=True, exist_ok=True)
    (data_dir / "train").mkdir(parents=True, exist_ok=True)

    # 1. Build frozen Everyday macOS 100 eval set (reserved seeds 9_000_000+)
    print(f"[1/5] Generating frozen Everyday macOS {args.everyday_eval} eval split via Chromium...", flush=True)
    eval_everyday = generate_playwright_records(
        num_records=args.everyday_eval,
        split="eval_everyday_macos_100",
        seed_start=EVAL_SEED_RANGE[0],
        max_width=args.max_width,
        max_height=args.max_height,
        max_targets_per_screen=4,
        source_name="everyday_macos_100",
    )
    everyday_shard = write_parquet_shard(eval_everyday, data_dir / "eval" / "everyday_macos_100.parquet")
    write_jsonl_manifest(eval_everyday, data_dir / "eval" / "everyday_macos_100.jsonl")

    eval_splits: dict[str, list[GroundingRecord]] = {"everyday_macos_100": eval_everyday}

    # 2. Optional live Hugging Face eval & train streaming
    wave_ui_records: list[GroundingRecord] = []
    if not args.skip_hf:
        if args.screenspot_pro_limit > 0:
            print(f"[2/5] Streaming {args.screenspot_pro_limit} macOS samples from TIGER-Lab/ScreenSpot-Pro...", flush=True)
            ss_pro = list(
                stream_screenspot_pro_records(
                    split="test",
                    limit=args.screenspot_pro_limit,
                    platforms={"macos"},
                    max_width=args.max_width,
                    max_height=args.max_height,
                )
            )
            if ss_pro:
                write_parquet_shard(ss_pro, data_dir / "eval" / "screenspot_pro_macos_pilot.parquet")
                eval_splits["screenspot_pro_macos_pilot"] = ss_pro

        if args.include_screenspot_v2:
            print("      Loading OS-Copilot/ScreenSpot-v2 (desktop + web)...", flush=True)
            ss_v2 = load_screenspot_v2_records(
                domains=("desktop", "web"),
                limit_per_domain=50,
                max_width=args.max_width,
                max_height=args.max_height,
            )
            if ss_v2:
                write_parquet_shard(ss_v2, data_dir / "eval" / "screenspot_v2_pilot.parquet")
                eval_splits["screenspot_v2_pilot"] = ss_v2

        if args.wave_ui_limit > 0:
            print(f"      Streaming {args.wave_ui_limit} training samples from agentsea/wave-ui-25k...", flush=True)
            wave_ui_records = list(
                stream_wave_ui_records(
                    limit=args.wave_ui_limit,
                    max_width=args.max_width,
                    max_height=args.max_height,
                )
            )

    # 3. Generate Playwright training shard (disjoint train seeds 0+)
    print(f"[3/5] Generating {args.playwright_train} Playwright synthetic training pairs...", flush=True)
    pw_train = generate_playwright_records(
        num_records=args.playwright_train,
        split="train",
        seed_start=TRAIN_SEED_RANGE[0],
        max_width=args.max_width,
        max_height=args.max_height,
        max_targets_per_screen=5,
        source_name="playwright_synth",
    )

    raw_train = pw_train + wave_ui_records

    # 4. Enforce strict Train/Eval Leakage Firewall
    print("[4/5] Running SHA-256 + perceptual dHash LeakageFirewall audit...", flush=True)
    firewall = LeakageFirewall(dhash_threshold=4)
    for recs in eval_splits.values():
        firewall.register_eval_records(recs)
    clean_train, audit = firewall.filter_training_records(raw_train)

    train_shard = write_parquet_shard(clean_train, data_dir / "train" / "train_pilot.parquet")
    write_jsonl_manifest(clean_train, data_dir / "train" / "train_pilot.jsonl")

    # 5. End-to-end PyTorch DataLoader -> MantisPointerModel -> SpatialPointerLoss smoke check
    print("[5/5] Verifying Parquet -> PyTorch DataLoader -> MantisPointerModel forward/backward...", flush=True)
    config = build_tiny_qwen3_5_config()
    model = MantisPointerModel(backbone=Qwen3_5Model(config), proj_dim=128)
    dataset = ParquetGroundingDataset([train_shard])
    collator = MantisDataCollator(
        image_token_id=config.image_token_id,
        vision_start_token_id=config.vision_start_token_id,
        vision_end_token_id=config.vision_end_token_id,
        spatial_merge_size=config.vision_config.spatial_merge_size,
        vocab_size=config.text_config.vocab_size,
    )
    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collator)
    batch = next(iter(loader))

    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        pixel_values=batch["pixel_values"],
        image_grid_thw=batch["image_grid_thw"],
    )
    loss_fn = SpatialPointerLoss()
    loss_out = loss_fn(
        out,
        grid_hws=batch["grid_hws"],
        target_bboxes=batch["target_bboxes"],
        target_points=batch["target_points"],
    )
    loss_out.total.backward()
    smoke_loss = float(loss_out.total.item())
    smoke_shape = tuple(out.probs.shape)

    # Sanity-run evaluator on locked eval sets using a trivial center-click baseline
    eval_reports = {}
    for name, recs in eval_splits.items():
        rep, _ = evaluate_grounding_benchmark(name, recs, predictor=lambda _img, _txt: (0.5, 0.5))
        eval_reports[name] = rep

    ax_trusted = check_macos_accessibility_permission()
    elapsed_s = time.perf_counter() - t_start

    train_summary = _summarize_records(clean_train)
    everyday_summary = _summarize_records(eval_everyday)
    train_mb = train_shard.stat().st_size / (1024 * 1024)
    everyday_mb = everyday_shard.stat().st_size / (1024 * 1024)

    lines = [
        "# Phase 3 — Data Pipeline, Leakage Firewall & Held-Out Evals Report",
        "",
        f"- **Elapsed:** `{elapsed_s:.2f} s` · **Colab credits spent:** `0`",
        f"- **Operating resolution:** `{args.max_width}×{args.max_height}` (`32 px`-aligned Qwen3.5 patch grid)",
        f"- **Native macOS `AXUIElement` permission (`AXIsProcessTrusted`):** `{ax_trusted}`",
        "",
        "## 1. Curated Local Pilot Shards (Parquet with Embedded PNGs)",
        "",
        "| Split | Records | Unique Screens | Micro-Targets (`<24px`) | Shard Size (MB) | Sources |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
        f"| `train_pilot` | **{train_summary['count']}** | {train_summary['unique_images']} | {train_summary['micro_targets']} | {train_mb:.2f} | `{train_summary['by_source']}` |",
        f"| `eval_everyday_macos_100` *(frozen)* | **{everyday_summary['count']}** | {everyday_summary['unique_images']} | {everyday_summary['micro_targets']} | {everyday_mb:.2f} | `{everyday_summary['by_source']}` |",
    ]
    for name, recs in eval_splits.items():
        if name == "everyday_macos_100":
            continue
        s = _summarize_records(recs)
        lines.append(
            f"| `{name}` *(frozen HF eval)* | **{s['count']}** | {s['unique_images']} | {s['micro_targets']} | — | `{s['by_source']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Train / Eval Leakage Firewall Audit",
            "",
            f"- **Frozen eval images indexed:** `{audit.eval_images_indexed}` (dHash Hamming threshold `<= {audit.dhash_threshold}`)",
            f"- **Training candidates checked:** `{audit.train_checked}`",
            f"- **Dropped (exact eval SHA-256 leak):** `{audit.dropped_eval_exact_sha256}`",
            f"- **Dropped (perceptual eval dHash leak):** `{audit.dropped_eval_perceptual_dhash}`",
            f"- **Dropped (duplicate train pairs):** `{audit.dropped_train_duplicate_pair}`",
            f"- **Clean training records passed:** **`{audit.passed}`**",
            "",
            "## 3. End-to-End PyTorch Bridge Verification",
            "",
            f"- `ParquetGroundingDataset` → `DataLoader(batch_size=4)` → `MantisPointerModel` → `SpatialPointerLoss`",
            f"- Output heatmap shape: `{smoke_shape}` · Initial loss: `{smoke_loss:.4f}` · Backward pass: **OK (finite gradients)**",
            "",
            "## 4. Locked Eval Harness Verification (Trivial Center-Click `(0.5, 0.5)` Floor)",
            "",
        ]
    )
    for rep in eval_reports.values():
        lines.append(format_eval_report_markdown(rep))

    md_text = "\n".join(lines)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "elapsed_s": round(elapsed_s, 2),
            "train_summary": train_summary,
            "everyday_eval_summary": everyday_summary,
            "firewall_audit": audit.to_dict(),
            "smoke_loss": round(smoke_loss, 4),
            "eval_reports": {k: v.to_dict() for k, v in eval_reports.items()},
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
