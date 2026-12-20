#!/usr/bin/env python3
"""CLI entry point for Mantis Phase 4 training, ablations, and Spatial RLVR refinement.

Examples:
    # 0-credit local end-to-end smoke check (tiny Qwen3.5 backbone on Phase 3 pilot shards)
    .venv/bin/python scripts/phase4_train.py --preset tiny_smoke

    # Full Colab pilot run (auto-tunes for A100 / L4 / G4 / T4)
    python3 scripts/phase4_train.py --preset colab_pilot --data-dir data/phase4_colab

    # Loss ablation (1-hot CE baseline vs Gaussian spatial KL)
    python3 scripts/phase4_train.py --preset colab_ablation_onehot --data-dir data/phase4_colab --no-save-backbone
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mantis.train.config import build_preset_config
from mantis.train.trainer import MantisTrainer


def _discover_shards(data_dir: Path) -> tuple[list[str], dict[str, str]]:
    train_dir = data_dir / "train"
    eval_dir = data_dir / "eval"
    train_shards = sorted(str(p) for p in train_dir.glob("*.parquet")) if train_dir.exists() else []
    eval_shards = (
        {p.stem: str(p) for p in sorted(eval_dir.glob("*.parquet"))} if eval_dir.exists() else {}
    )
    return train_shards, eval_shards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Mantis Phase 4 SFT / ablation / RLVR training")
    parser.add_argument(
        "--preset",
        default="tiny_smoke",
        help=(
            "Named preset: tiny_smoke, colab_pilot, colab_sft_640, colab_sft_640_rlvr, "
            "colab_ablation_onehot, colab_ablation_box_gaussian, colab_ablation_768, "
            "colab_v2_scaled, colab_v3_pilot, colab_v3_continue."
        ),
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--train-shards", nargs="*", default=None)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument(
        "--init-from",
        "--init-from-checkpoint",
        dest="init_from",
        default=None,
        help="Optional checkpoint dir to initialize backbone + pointer head (clean continuation mode).",
    )
    parser.add_argument("--finetune-mode", choices=["auto", "full", "lora", "head_only"], default=None)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--target-mode", choices=["gaussian", "box_gaussian", "onehot"], default=None)
    parser.add_argument("--sigma-patches", type=float, default=None)
    parser.add_argument("--kl-weight", type=float, default=None)
    parser.add_argument("--coord-weight", type=float, default=None)
    parser.add_argument("--stage-a-steps", type=int, default=None)
    parser.add_argument("--stage-b-steps", type=int, default=None)
    parser.add_argument("--rlvr-steps", type=int, default=None)
    parser.add_argument("--effective-batch-size", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--eval-every-steps", type=int, default=None)
    parser.add_argument("--eval-native-2stage-periodic", action="store_true")
    parser.add_argument("--primary-eval", dest="primary_eval_name", default=None)
    parser.add_argument("--zoom-crop-prob", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--llm-lr", type=float, default=None)
    parser.add_argument("--vision-lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-save-backbone", action="store_true")
    args = parser.parse_args(argv)

    cfg = build_preset_config(args.preset)

    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)
    else:
        cfg.output_dir = str(Path("artifacts/phase4") / cfg.run_name)

    default_data_dir = Path("data/phase3_pilot") if cfg.tiny_backbone else Path("data/phase4_colab")
    data_dir = args.data_dir or default_data_dir
    disc_train, disc_eval = _discover_shards(data_dir)

    if args.train_shards:
        cfg.train_shards = list(args.train_shards)
    else:
        cfg.train_shards = disc_train

    if args.eval_dir is not None and args.eval_dir.exists():
        cfg.eval_shards = {p.stem: str(p) for p in sorted(args.eval_dir.glob("*.parquet"))}
    else:
        cfg.eval_shards = disc_eval

    if not cfg.train_shards:
        raise FileNotFoundError(
            f"No training Parquet shards found under {data_dir / 'train'}. "
            "Run `scripts/phase3_build_data.py` or `scripts/phase4_prepare_colab_data.py` first."
        )

    for attr in (
        "model_id",
        "init_from",
        "finetune_mode",
        "precision",
        "target_mode",
        "sigma_patches",
        "kl_weight",
        "coord_weight",
        "stage_a_steps",
        "stage_b_steps",
        "rlvr_steps",
        "effective_batch_size",
        "micro_batch_size",
        "eval_every_steps",
        "primary_eval_name",
        "zoom_crop_prob",
        "warmup_ratio",
        "head_lr",
        "llm_lr",
        "vision_lr",
        "num_workers",
        "seed",
    ):
        val = getattr(args, attr)
        if val is not None:
            setattr(cfg, attr, val)

    if args.no_grad_ckpt:
        cfg.gradient_checkpointing = False
    if args.no_save_backbone:
        cfg.save_backbone = False
    if args.eval_native_2stage_periodic:
        cfg.eval_native_2stage_periodic = True

    trainer = MantisTrainer(cfg)
    summary = trainer.fit()
    print("\n=== Phase 4 Training Summary ===", flush=True)
    print(json.dumps(summary.to_dict(), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
