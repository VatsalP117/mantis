#!/usr/bin/env python3
"""Phase 5 Verification: M4 Air Latency, Memory & Accuracy Retention Benchmark.

Runs each exported MLX bundle in an isolated Python subprocess so Metal active/peak
memory and OS RSS are 100% uncontaminated across quantization configs.

Measures on real M4 Air Metal GPU:
1. Accuracy retention on strictly held-out `Everyday macOS 100` vs Phase 4 A100 bf16
   (`84.0%`, `5.90 px` L2), including per-app & per-element-type slice breakdowns.
2. Stage-by-stage single-pass latency (`resize`, `preprocess`, `vision`, `llm_prefill`,
   `pointer_head`, `e2e p50/p95`) and RAM (`weights_active_gb`, `peak_mlx_gb`, `rss_gb`).
3. Optional 2-stage coarse-to-fine zoom crop (`384x384` crop) latency on 1440x900 screens.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from mantis.data.schema import GroundingRecord, decode_pil_image, read_parquet_shard
from mantis.eval.evaluator import _percentile, evaluate_grounding_benchmark
from mantis.mlx.runtime import CoarseToFineConfig, CoarseToFineMode, MantisMLXPointer

SENTINEL = "__MANTIS_PHASE5_EVAL_JSON__"


def _benchmark_latency_profile(
    engine: MantisMLXPointer,
    image: Image.Image,
    instruction: str,
    *,
    warmup: int = 2,
    runs: int = 10,
    coarse_to_fine: CoarseToFineConfig | CoarseToFineMode = "off",
    clear_vision_cache_each_run: bool = True,
) -> dict[str, Any]:
    engine.reset_peak_memory(clear_vision_cache=True)
    stage_samples: dict[str, list[float]] = {
        "resize_ms": [],
        "preprocess_ms": [],
        "vision_ms": [],
        "llm_prefill_ms": [],
        "pointer_head_ms": [],
        "stage1_total_ms": [],
        "stage2_total_ms": [],
        "total_ms": [],
    }
    last_res = None
    for i in range(warmup + runs):
        if clear_vision_cache_each_run:
            engine._vision_cache.clear()
        res = engine.predict(image, instruction, coarse_to_fine=coarse_to_fine)
        last_res = res
        if i >= warmup:
            for k in stage_samples:
                stage_samples[k].append(res.timings_ms.get(k, 0.0))

    mem = engine.memory_stats()
    assert last_res is not None
    return {
        "image_size": f"{image.width}x{image.height}",
        "visual_grid": f"{last_res.visual_grid[1]}x{last_res.visual_grid[0]}",
        "num_visual_tokens": last_res.num_visual_tokens,
        "used_coarse_to_fine": last_res.used_coarse_to_fine,
        "vision_cache_hit": last_res.vision_cache_hit,
        "runs": runs,
        "p50_ms": {k: round(statistics.median(v), 2) for k, v in stage_samples.items()},
        "p95_total_ms": round(_percentile(stage_samples["total_ms"], 95), 2),
        "memory": mem,
    }


def _evaluate_bundle_in_process(
    label: str,
    bundle_dir: Path,
    eval_shard: Path,
    *,
    warmup: int = 2,
    latency_runs: int = 10,
    coarse_to_fine_mode: CoarseToFineMode = "off",
    crop_size_px: int = 384,
) -> dict[str, Any]:
    eval_records: list[GroundingRecord] = read_parquet_shard(eval_shard, load_image_bytes=True)
    engine = MantisMLXPointer(bundle_dir)
    engine.warmup()

    sample0_img = decode_pil_image(eval_records[0].image_bytes)  # type: ignore[arg-type]
    sample0_instr = eval_records[0].instruction

    lat_1stage = _benchmark_latency_profile(
        engine,
        sample0_img,
        sample0_instr,
        warmup=warmup,
        runs=latency_runs,
        coarse_to_fine="off",
        clear_vision_cache_each_run=True,
    )

    lat_1stage_cached = _benchmark_latency_profile(
        engine,
        sample0_img,
        sample0_instr,
        warmup=warmup,
        runs=latency_runs,
        coarse_to_fine="off",
        clear_vision_cache_each_run=False,
    )

    hi_res_img = sample0_img.resize((1440, 900), Image.Resampling.BICUBIC)
    lat_2stage = _benchmark_latency_profile(
        engine,
        hi_res_img,
        sample0_instr,
        warmup=1,
        runs=max(3, latency_runs // 2),
        coarse_to_fine=CoarseToFineConfig(mode="always", crop_size_px=crop_size_px),
        clear_vision_cache_each_run=True,
    )

    engine.reset_peak_memory(clear_vision_cache=True)
    ctf_cfg = CoarseToFineConfig(mode=coarse_to_fine_mode, crop_size_px=crop_size_px)
    t_eval0 = time.perf_counter()
    report, _ = evaluate_grounding_benchmark(
        benchmark_name=f"{eval_shard.stem}_{label}",
        records=eval_records,
        predictor=engine.as_predictor_fn(coord_mode="local", coarse_to_fine=ctf_cfg),
    )
    eval_wall_s = round(time.perf_counter() - t_eval0, 2)
    eval_mem = engine.memory_stats()

    return {
        "label": label,
        "bundle_dir": str(bundle_dir),
        "manifest": engine.manifest,
        "load_time_s": engine.load_time_s,
        "weights_active_gb": engine.weights_active_gb,
        "rss_after_load_gb": engine.rss_after_load_gb,
        "eval_wall_s": eval_wall_s,
        "eval_memory": eval_mem,
        "latency_1stage_640": lat_1stage,
        "latency_1stage_cached_640": lat_1stage_cached,
        "latency_2stage_1440": lat_2stage,
        "eval_report": report.to_dict(),
    }


def _run_isolated_worker(
    label: str,
    bundle_dir: Path,
    eval_shard: Path,
    *,
    warmup: int,
    runs: int,
    coarse_to_fine_mode: CoarseToFineMode,
    crop_size: int,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        __file__,
        "--worker-label",
        label,
        "--worker-bundle",
        str(bundle_dir),
        "--eval-shard",
        str(eval_shard),
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
        "--worker-ctf",
        coarse_to_fine_mode,
        "--crop-size",
        str(crop_size),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or SENTINEL not in proc.stdout:
        raise RuntimeError(
            f"Worker failed for {label} ({bundle_dir}):\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}"
        )
    payload = proc.stdout.split(SENTINEL, 1)[1].strip()
    return json.loads(payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify exported MLX Mantis latency, RAM, and accuracy")
    p.add_argument(
        "--bundles",
        nargs="+",
        default=[
            "mlx_4bit_g64=artifacts/phase5/mantis-qwen3.5-0.8b-4bit",
            "mlx_6bit_g64=artifacts/phase5/mantis-qwen3.5-0.8b-6bit",
            "mlx_bf16=artifacts/phase5/mantis-qwen3.5-0.8b-bf16",
        ],
        help="List of label=path specs to benchmark in isolated subprocesses",
    )
    p.add_argument(
        "--eval-shard",
        type=Path,
        default=Path("data/phase3_pilot/eval/everyday_macos_100.parquet"),
    )
    p.add_argument("--crop-size", type=int, default=384)
    p.add_argument("--coarse-to-fine", choices=["off", "auto", "always"], default="off")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument(
        "--output-json",
        type=Path,
        default=Path("benchmarks/results/phase5_mlx_verification.json"),
    )
    p.add_argument("--worker-label", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-bundle", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-ctf", type=str, default="off", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker_label and args.worker_bundle:
        res = _evaluate_bundle_in_process(
            args.worker_label,
            args.worker_bundle,
            args.eval_shard,
            warmup=args.warmup,
            latency_runs=args.runs,
            coarse_to_fine_mode=args.worker_ctf,  # type: ignore[arg-type]
            crop_size_px=args.crop_size,
        )
        print(SENTINEL)
        print(json.dumps(res))
        return 0

    results: list[dict[str, Any]] = []
    for spec in args.bundles:
        if "=" not in spec:
            raise ValueError(f"Expected label=path spec, got {spec!r}")
        label, path_str = spec.split("=", 1)
        bpath = Path(path_str)
        if not bpath.is_dir():
            print(f"[SKIP] {label}: {bpath} not found", flush=True)
            continue
        print(f"Benchmarking [{label}] ({bpath}) in isolated subprocess...", flush=True)
        res = _run_isolated_worker(
            label,
            bpath,
            args.eval_shard,
            warmup=args.warmup,
            runs=args.runs,
            coarse_to_fine_mode=args.coarse_to_fine,
            crop_size=args.crop_size,
        )
        results.append(res)
        rep = res["eval_report"]
        l1 = res["latency_1stage_640"]
        l1c = res["latency_1stage_cached_640"]
        l2 = res["latency_2stage_1440"]
        mem = res["eval_memory"]
        disk_mb = res["manifest"].get("disk_mb", {}).get("total", 0.0)
        print(
            f"  [{label:14s}] disk={disk_mb:6.1f} MB | weights={res['weights_active_gb']:.2f} GB | "
            f"peak_mlx={mem['peak_mlx_gb']:.2f} GB | rss={mem['rss_gb']:.2f} GB | "
            f"Acc={rep['overall_accuracy']*100:5.1f}% | L2={rep['mean_l2_px']:.2f} px | "
            f"1-stage p50={l1['p50_ms']['total_ms']:.1f} ms (cached={l1c['p50_ms']['total_ms']:.1f} ms) | "
            f"2-stage 1440+384 p50={l2['p50_ms']['total_ms']:.1f} ms",
            flush=True,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved isolated Phase 5 verification results to {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
