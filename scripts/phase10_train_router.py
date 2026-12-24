#!/usr/bin/env python3
"""Phase 10 CLI: Build Semantic AX Router dataset, train on Colab L4 / locally, evaluate & export MLX.

Examples:
    # 1. Build leak-free Screen2AX-Tree + UiPad + oasst1 corpus locally or on Colab
    .venv/bin/python scripts/phase10_train_router.py --build-data --data-dir data/phase10_router

    # 2. Train on Colab L4 (pilot gate: 200 steps; full run: 1200 steps)
    python3 scripts/phase10_train_router.py --train \
        --data-dir data/phase10_router \
        --output-dir artifacts/phase10/mantis_router_v1 \
        --max-steps 1200 --eval-every 200

    # 3. Export trained checkpoint to text-only 4-bit MLX (~0.45 GB) on Apple Silicon
    .venv/bin/python scripts/phase10_train_router.py --export-mlx \
        --checkpoint artifacts/phase10/mantis_router_v1/best \
        --mlx-out artifacts/phase10/mantis-router-qwen3.5-0.8b-4bit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10 Semantic AX Router pipeline")
    parser.add_argument("--build-data", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--export-mlx", action="store_true")
    parser.add_argument("--eval-mlx", action="store_true")

    parser.add_argument("--data-dir", type=Path, default=Path("data/phase10_router"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase10/mantis_router_v1"))
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--no-save-merged", action="store_true")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-screen2ax", type=int, default=1200)
    parser.add_argument("--max-oasst1", type=int, default=1000)

    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/phase10/mantis_router_v1/best"))
    parser.add_argument("--lora-dir", type=Path, default=None)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument(
        "--mlx-out",
        type=Path,
        default=Path("artifacts/phase12/mantis-router-v2-qwen3.5-2b-4bit"),
    )
    parser.add_argument("--q-bits", type=int, default=4)
    parser.add_argument("--q-group-size", type=int, default=64)
    parser.add_argument(
        "--eval-out",
        type=Path,
        default=Path("benchmarks/results/phase12_router_v2_2b_mlx.json"),
    )
    args = parser.parse_args()

    if args.build_data:
        from mantis.data.router_dataset import build_router_v2_corpus

        manifest = build_router_v2_corpus(
            args.data_dir,
            seed=args.seed,
            max_screen2ax=args.max_screen2ax,
            max_oasst1=args.max_oasst1,
        )
        print("Built Router v2 corpus:", json.dumps(manifest, indent=2), flush=True)

    if args.train:
        from mantis.train.router_trainer import RouterTrainConfig, train_router

        cfg = RouterTrainConfig(
            model_id=args.model_id,
            train_jsonl=args.data_dir / "train.jsonl",
            eval_jsonl=args.data_dir / "eval_uipad_test.jsonl",
            output_dir=args.output_dir,
            max_seq_len=args.max_seq_len,
            max_steps=args.max_steps,
            eval_every=args.eval_every,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            use_lora=not args.no_lora,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            seed=args.seed,
            pilot_gate_step=args.eval_every,
            save_merged_checkpoint=not args.no_save_merged,
            save_every=args.save_every,
            resume_from=args.resume_from,
        )
        summary = train_router(cfg)
        print(
            "Finished router training:",
            json.dumps(
                {
                    "best_step": summary["best_step"],
                    "best_composite_score": summary["best_composite_score"],
                    "elapsed_s": summary["elapsed_s"],
                    "best_dir": summary["best_dir"],
                    "best_lora_dir": summary.get("best_lora_dir"),
                },
                indent=2,
            ),
            flush=True,
        )

    if args.export_mlx:
        from mantis.mlx.router_export import (
            MantisRouterMLXExportConfig,
            export_lora_router_to_mlx,
            export_router_to_mlx,
        )

        if args.lora_dir is not None:
            summary = export_lora_router_to_mlx(
                args.lora_dir,
                args.mlx_out,
                base_model_source=args.base_model,
                q_bits=args.q_bits,
                q_group_size=args.q_group_size,
            )
        else:
            summary = export_router_to_mlx(
                MantisRouterMLXExportConfig(
                    checkpoint_dir=args.checkpoint,
                    output_dir=args.mlx_out,
                    q_bits=args.q_bits,
                    q_group_size=args.q_group_size,
                )
            )
        print("Exported Phase 10 MLX router:", json.dumps(summary.__dict__, indent=2), flush=True)

    if args.eval_mlx:
        _eval_mlx_router(args.mlx_out, args.data_dir / "eval_uipad_test.jsonl", args.eval_out)


def _eval_mlx_router(bundle_dir: Path, eval_jsonl: Path, eval_out: Path) -> None:
    import statistics
    from collections import defaultdict

    from mantis.mlx.router_runtime import MantisMLXRouter
    from mantis.runner.ax_serializer import CODE_TO_ROUTE, NONE_ELEMENT_ID, SerializedScreen
    from mantis.train.router_trainer import load_jsonl_rows

    rows = load_jsonl_rows(eval_jsonl)
    router = MantisMLXRouter(bundle_dir)
    router.warmup()

    router_hits, router_total = 0, 0
    route_by_class: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    decide_hits, decide_total = 0, 0
    decide_none_hits, decide_none_total = 0, 0
    verify_hits, verify_total = 0, 0
    answer_hits, answer_total = 0, 0

    fresh_prefix_ms: list[float] = []
    cached_suffix_ms: list[float] = []

    # Group by screen prefix so we also measure realistic shared-prefix KV caching!
    for r in rows:
        task = r["task"]
        gt = str(r["target"])
        ser = SerializedScreen(
            app_name=r.get("app_name", "macOS App"),
            elements=(),
            prefix_text=r["prefix"],
            screen_hash=str(abs(hash(r["prefix"]))),
        )
        if task == "router":
            with router._mlx_lock:
                probs, hit, tm = router._score_suffix_unlocked(ser, r["suffix"], router._route_tok_ids)
            pred = max(probs.keys(), key=lambda k: probs[k])
            ok = int(pred == gt)
            router_hits += ok
            router_total += 1
            rname = CODE_TO_ROUTE.get(gt, gt)
            route_by_class[rname][0] += ok
            route_by_class[rname][1] += 1
            (cached_suffix_ms if hit else fresh_prefix_ms).append(tm["total_ms"])
        elif task == "decide":
            active = list(r.get("active_ids") or ())
            if NONE_ELEMENT_ID not in active:
                active.append(NONE_ELEMENT_ID)
            cand = {k: router._elem_tok_ids[k] for k in active if k in router._elem_tok_ids}
            with router._mlx_lock:
                probs, hit, tm = router._score_suffix_unlocked(ser, r["suffix"], cand)
            pred = max(probs.keys(), key=lambda k: probs[k])
            ok = int(pred == gt)
            decide_hits += ok
            decide_total += 1
            if gt == NONE_ELEMENT_ID:
                decide_none_hits += ok
                decide_none_total += 1
            (cached_suffix_ms if hit else fresh_prefix_ms).append(tm["total_ms"])
        elif task == "verify":
            with router._mlx_lock:
                probs, hit, tm = router._score_suffix_unlocked(ser, r["suffix"], router._verify_tok_ids)
            pred = max(probs.keys(), key=lambda k: probs[k])
            verify_hits += int(pred == gt)
            verify_total += 1
            (cached_suffix_ms if hit else fresh_prefix_ms).append(tm["total_ms"])
        elif task == "answer":
            with router._mlx_lock:
                ans_txt, _ = router._greedy_generate_unlocked(ser, r["suffix"], max_tokens=24)
            ok = int(ans_txt.strip().lower() == gt.strip().lower())
            answer_hits += ok
            answer_total += 1

    def _p(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(round((len(s) - 1) * q)))], 2)

    out = {
        "bundle": str(bundle_dir),
        "eval_jsonl": str(eval_jsonl),
        "memory": router.memory_stats(),
        "load_time_s": router.load_time_s,
        "router_acc": round(100.0 * router_hits / max(1, router_total), 2),
        "router_n": router_total,
        "router_by_class": {
            k: {"acc": round(100.0 * h / max(1, t), 1), "hits": h, "n": t}
            for k, (h, t) in sorted(route_by_class.items())
        },
        "decide_acc": round(100.0 * decide_hits / max(1, decide_total), 2),
        "decide_n": decide_total,
        "decide_none_acc": round(100.0 * decide_none_hits / max(1, decide_none_total), 2),
        "decide_none_n": decide_none_total,
        "verify_acc": round(100.0 * verify_hits / max(1, verify_total), 2),
        "verify_n": verify_total,
        "answer_exact_acc": round(100.0 * answer_hits / max(1, answer_total), 2) if answer_total else 0.0,
        "answer_n": answer_total,
        "latency_fresh_screen_p50_ms": round(statistics.median(fresh_prefix_ms), 2) if fresh_prefix_ms else 0.0,
        "latency_fresh_screen_p95_ms": _p(fresh_prefix_ms, 0.95),
        "latency_cached_suffix_p50_ms": round(statistics.median(cached_suffix_ms), 2) if cached_suffix_ms else 0.0,
        "latency_cached_suffix_p95_ms": _p(cached_suffix_ms, 0.95),
    }
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
