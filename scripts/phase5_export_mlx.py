#!/usr/bin/env python3
"""Phase 5 CLI: Export trained Phase 4 Mantis checkpoint to Apple Silicon MLX.

Examples:
    # Default 4-bit MLX export (<1.1 GB RAM, ~235 ms/click on M4 Air)
    .venv/bin/python scripts/phase5_export_mlx.py

    # Also export unquantized bf16 MLX reference for exact quantization retention check
    .venv/bin/python scripts/phase5_export_mlx.py --no-quantize \\
        --output-dir artifacts/phase5/mantis-qwen3.5-0.8b-bf16
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from mantis.mlx.export import MantisMLXExportConfig, export_mantis_to_mlx


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Phase 4 Mantis checkpoint to MLX")
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("artifacts/phase4/sft_640_main/best"),
        help="Path to Phase 4 checkpoint directory containing backbone/ and pointer_head.safetensors",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/phase5/mantis-qwen3.5-0.8b-4bit"),
        help="Destination directory for self-contained MLX bundle",
    )
    p.add_argument(
        "--processor-source",
        type=str,
        default="Qwen/Qwen3.5-0.8B",
        help="Local path or HF repo ID supplying tokenizer & image processor files",
    )
    p.add_argument("--no-quantize", action="store_true", help="Export unquantized bf16/fp16 MLX weights")
    p.add_argument("--q-bits", type=int, default=4, choices=[4, 6, 8], help="Quantization bit-width")
    p.add_argument("--q-group-size", type=int, default=64, help="Quantization group size")
    p.add_argument("--q-mode", type=str, default="affine", help="MLX quantization mode")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--pointer-head-dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--local-files-only", action="store_true", help="Do not hit Hugging Face Hub")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = MantisMLXExportConfig(
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        processor_source=args.processor_source,
        quantize=not args.no_quantize,
        q_bits=args.q_bits,
        q_group_size=args.q_group_size,
        q_mode=args.q_mode,
        dtype=args.dtype,
        pointer_head_dtype=args.pointer_head_dtype,
        local_files_only=args.local_files_only,
    )
    print(
        f"Exporting {cfg.checkpoint_dir} -> {cfg.output_dir} "
        f"(quantize={cfg.quantize}, bits={cfg.q_bits if cfg.quantize else 'none'}, dtype={cfg.dtype})...",
        flush=True,
    )
    summary = export_mantis_to_mlx(cfg)
    print(json.dumps(asdict(summary), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
