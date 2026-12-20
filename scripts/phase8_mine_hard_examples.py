#!/usr/bin/env python3
"""Offline hard-example mining CLI using a converged Mantis checkpoint (Phase 8 Pillar 2).

Scores all candidate training shards under `--data-dir/train/*.parquet` with `mantis_v2_final/best`
(or any checkpoint), drops suspected noisy boxes, upsamples hard misses & borderline near-misses
(especially icons & `<24px` micro-targets), keeps replay anchors intact, and writes shuffled
mined Parquet shards under `--output-dir/train/` with zero image duplication.

Examples:
    # 0-credit local smoke check with tiny backbone
    .venv/bin/python scripts/phase8_mine_hard_examples.py --tiny-backbone \
        --data-dir data/phase3_pilot --output-dir /tmp/mined_smoke --batch-size 4

    # Colab L4 mining with Mantis v2 (~1-2 CUs for ~150k samples)
    python3 scripts/phase8_mine_hard_examples.py \
        --checkpoint /content/mantis/init_checkpoint \
        --data-dir /content/mantis/data/phase8_raw \
        --output-dir /content/mantis/data/phase8_mined \
        --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from transformers import Qwen3_5Model

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mantis.data.hard_mining import (
    HardMiningConfig,
    resample_records_from_scores,
    score_dataset_with_model,
)
from mantis.data.schema import GroundingRecord, write_parquet_shard
from mantis.data.torch_dataset import MantisDataCollator, ParquetGroundingDataset
from mantis.model.mantis_model import MantisPointerModel, build_tiny_qwen3_5_config
from mantis.train.processor_utils import load_qwen35_processor


def _link_or_keep_subdir(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.exists() or src_dir.resolve() == dst_dir.resolve():
        return
    if dst_dir.exists() or dst_dir.is_symlink():
        return
    try:
        os.symlink(src_dir.resolve(), dst_dir)
    except OSError:
        # Fallback if symlinks are unsupported
        import shutil

        shutil.copytree(src_dir, dst_dir)


def _restore_embedded_bytes(
    records: list[GroundingRecord], dataset: ParquetGroundingDataset
) -> list[GroundingRecord]:
    """Restore embedded `image_bytes` for self-contained shards (no-op for externalized PNGs)."""
    if not dataset._image_store:
        return records
    restored: list[GroundingRecord] = []
    for rec in records:
        if rec.image_bytes is None and rec.image_sha256 in dataset._image_store:
            restored.append(replace(rec, image_bytes=dataset._image_store[rec.image_sha256]))
        else:
            restored.append(rec)
    return restored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline hard-example mining for Mantis v3")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to converged Mantis checkpoint dir (containing backbone/ + pointer_head.safetensors).",
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--tiny-backbone", action="store_true", help="Use tiny Qwen3.5 for local smoke tests.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Input data dir with train/*.parquet.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output data dir for mined train/*.parquet (symlinks images/ and eval/ cleanly).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--near-miss-px", type=float, default=36.0)
    parser.add_argument("--noisy-l2-px", type=float, default=200.0)
    parser.add_argument("--noisy-box-area-frac", type=float, default=0.40)
    parser.add_argument("--hard-icon-mult", type=int, default=3)
    parser.add_argument("--hard-other-mult", type=int, default=2)
    parser.add_argument("--near-icon-mult", type=int, default=3)
    parser.add_argument("--near-other-mult", type=int, default=2)
    parser.add_argument("--easy-keep-prob", type=float, default=0.50)
    parser.add_argument(
        "--replay-anchor-sources",
        default="showui_desktop,os_atlas,playwright_synth",
        help="Comma-separated sources whose easy hits are always kept at 1x to prevent forgetting.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    train_dir = args.data_dir / "train"
    train_shards = sorted(train_dir.glob("*.parquet"))
    if not train_shards:
        raise FileNotFoundError(f"No training Parquet shards found under {train_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else None)
    )

    if args.tiny_backbone:
        tiny_cfg = build_tiny_qwen3_5_config()
        model = MantisPointerModel(backbone=Qwen3_5Model(tiny_cfg), proj_dim=128, dropout=0.0)
        if args.checkpoint is not None and (args.checkpoint / "pointer_head.safetensors").exists():
            model.load_pointer_head(args.checkpoint)
        model.to(device)
        cfg = model.config
        collator = MantisDataCollator(
            image_token_id=int(cfg.image_token_id),
            vision_start_token_id=int(cfg.vision_start_token_id),
            vision_end_token_id=int(cfg.vision_end_token_id),
            spatial_merge_size=int(cfg.vision_config.spatial_merge_size),
            vocab_size=int(cfg.text_config.vocab_size),
        )
    else:
        if args.checkpoint is None or not (args.checkpoint / "pointer_head.safetensors").exists():
            raise FileNotFoundError(
                f"--checkpoint must point to a valid checkpoint directory with pointer_head.safetensors "
                f"(got {args.checkpoint!r})"
            )
        backbone_src = (
            str(args.checkpoint / "backbone")
            if (args.checkpoint / "backbone").exists()
            else args.model_id
        )
        load_dtype = torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float32
        print(f"[mine] Loading model from {args.checkpoint} (backbone={backbone_src}, dtype={load_dtype})...", flush=True)
        model = MantisPointerModel.from_pretrained_backbone(
            backbone_src, proj_dim=256, dropout=0.0, dtype=load_dtype
        )
        model.load_pointer_head(args.checkpoint)
        model.to(device)
        processor = load_qwen35_processor(args.model_id)
        collator = MantisDataCollator(
            processor=processor,
            image_token_id=int(model.image_token_id),
            spatial_merge_size=int(model.spatial_merge_size),
        )

    dataset = ParquetGroundingDataset(train_shards, zoom_crop_prob=0.0, seed=args.seed)
    anchors = tuple(s.strip() for s in args.replay_anchor_sources.split(",") if s.strip())
    mine_cfg = HardMiningConfig(
        near_miss_px=args.near_miss_px,
        noisy_l2_px=args.noisy_l2_px,
        noisy_box_area_frac=args.noisy_box_area_frac,
        hard_icon_mult=args.hard_icon_mult,
        hard_other_mult=args.hard_other_mult,
        near_icon_mult=args.near_icon_mult,
        near_other_mult=args.near_other_mult,
        easy_keep_prob=args.easy_keep_prob,
        replay_anchor_sources=anchors,
        seed=args.seed,
    )

    print(
        f"[mine] Scoring {len(dataset)} candidate records on {device} "
        f"(bs={args.batch_size}, amp={amp_dtype})...",
        flush=True,
    )
    scores = score_dataset_with_model(
        dataset,
        model=model,
        collator=collator,
        device=device,
        batch_size=args.batch_size,
        num_workers=0 if args.tiny_backbone else args.num_workers,
        amp_dtype=amp_dtype,
        config=mine_cfg,
    )

    mined_records, report = resample_records_from_scores(dataset.records, scores, config=mine_cfg)
    if not mined_records:
        raise RuntimeError("Hard mining produced 0 records! Check thresholds or input data.")

    out_train_dir = args.output_dir / "train"
    out_train_dir.mkdir(parents=True, exist_ok=True)
    _link_or_keep_subdir(args.data_dir / "images", args.output_dir / "images")
    _link_or_keep_subdir(args.data_dir / "eval", args.output_dir / "eval")

    for old in out_train_dir.glob("train_*.parquet"):
        old.unlink()

    shard_paths: list[str] = []
    for idx, start in enumerate(range(0, len(mined_records), args.shard_size)):
        chunk = _restore_embedded_bytes(mined_records[start : start + args.shard_size], dataset)
        sp = write_parquet_shard(chunk, out_train_dir / f"train_{idx:03d}.parquet")
        shard_paths.append(str(sp))

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint": str(args.checkpoint) if args.checkpoint else "tiny_backbone",
        "source_data_dir": str(args.data_dir),
        "output_data_dir": str(args.output_dir),
        "train_shards": shard_paths,
        "report": report.to_dict(),
    }
    (args.output_dir / "mining_report.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[mine] Done in {payload['elapsed_s']:.1f}s: {report.total_scored} scored -> "
        f"{report.total_output} mined records across {len(shard_paths)} shard(s).",
        flush=True,
    )
    print(json.dumps(report.to_dict(), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
