#!/usr/bin/env python3
"""Isolated M4 Air benchmark suite for Phase 7 Skydive Harness upgrades.

Measures in clean isolated subprocesses (zero Colab credits, 100% local M4 Air MLX):
1. Full 100-sample `Everyday macOS 100` accuracy & coordinate parity:
   - Phase 6B baseline (`enable_prefix_cache=False`: exact/vision cache only)
   - Phase 7 (`enable_prefix_cache=True`: fuzzy frame cache + Qwen3.5 LLM prefix KV-cache)
2. Fresh vs Fuzzy-Cached Repeat Click Latency (menu-bar clock tick + blinking caret):
   - p50 / p95 / mean ms + stage breakdown + Peak MLX / RSS memory
3. Live macOS E2E Runner Overhead:
   - Zero-disk in-memory Quartz screen capture (`capture_ms`)
   - Masked fuzzy diff (`fuzzy_diff_ms`)
   - Lightweight focused AX state check (`ax_state_ms`)
   - Full runner E2E trace (`capture_ms + ground_ms + click_inject_ms`) on live Quartz frames
"""

from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

DEFAULT_BUNDLE = Path("artifacts/phase6b/mantis-v2-qwen3.5-0.8b-6bit")
DEFAULT_EVAL = Path("data/phase6b_evals/eval/everyday_macos_100.parquet")
DEFAULT_OUT = Path("benchmarks/results/phase7_skydive_harness_mlx.json")


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(vals)),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def _perturb_clock_and_caret(img: Image.Image, seed_idx: int) -> Image.Image:
    """Simulate realistic static-screen jitter: menu-bar clock tick + blinking text caret (<0.1%)."""
    out = img.copy()
    w, h = out.size
    d = ImageDraw.Draw(out)
    # Top menu-bar clock region (within top 4.5% masked strip)
    clock_color = ((seed_idx * 37) % 200 + 20, (seed_idx * 73) % 200 + 20, (seed_idx * 19) % 200 + 20)
    d.rectangle((max(0, w - 90), 0, w - 1, max(2, int(h * 0.035))), fill=clock_color)
    # Tiny 3x16 blinking caret in the middle of the screen (~0.02% pixels)
    cx = min(w - 6, 120 + (seed_idx * 17) % max(1, w - 240))
    cy = min(h - 24, max(int(h * 0.10), 100 + (seed_idx * 29) % max(1, h - 180)))
    d.rectangle((cx, cy, cx + 2, cy + 16), fill=(15, 15, 15))
    return out


def _run_worker_eval(bundle: Path, eval_path: Path, enable_prefix_cache: bool) -> dict[str, Any]:
    from mantis.mlx.runtime import MantisMLXPointer

    tbl = pq.read_table(eval_path)
    rows = tbl.to_pylist()
    img_col = "image_bytes"

    engine = MantisMLXPointer(bundle, enable_prefix_cache=enable_prefix_cache)
    engine.warmup()
    engine.reset_peak_memory(clear_vision_cache=True)

    # Group by image_sha256 so screens with multiple instructions naturally exercise static-screen reuse
    by_screen: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_screen[str(row["image_sha256"])].append(row)

    preds: dict[str, tuple[float, float]] = {}
    hits = 0
    l2_px_list: list[float] = []
    fresh_ms: list[float] = []
    cached_ms: list[float] = []
    fuzzy_cached_ms: list[float] = []
    fuzzy_diff_ms_list: list[float] = []
    cached_breakdown: dict[str, list[float]] = defaultdict(list)
    fresh_breakdown: dict[str, list[float]] = defaultdict(list)

    fuzzy_hits = 0
    fuzzy_trials = 0

    for screen_idx, (_sha, group) in enumerate(by_screen.items()):
        base_img = Image.open(io.BytesIO(group[0][img_col])).convert("RGB")
        # Force fresh cold frame on first sample of each screen
        engine.reset_peak_memory(clear_vision_cache=True)

        for local_idx, row in enumerate(group):
            use_img = base_img
            is_fuzzy_trial = False
            if local_idx > 0:
                use_img = _perturb_clock_and_caret(base_img, screen_idx * 10 + local_idx)
                is_fuzzy_trial = True

            res = engine.predict(use_img, row["instruction"], coarse_to_fine="off")
            preds[str(row["sample_id"])] = (res.x_norm, res.y_norm)

            x1, y1, x2, y2 = (
                float(row["bbox_x1"]),
                float(row["bbox_y1"]),
                float(row["bbox_x2"]),
                float(row["bbox_y2"]),
            )
            px, py = float(row["point_x"]), float(row["point_y"])
            if x1 <= res.x_norm <= x2 and y1 <= res.y_norm <= y2:
                hits += 1
            dx = (res.x_norm - px) * float(row["width"])
            dy = (res.y_norm - py) * float(row["height"])
            l2_px_list.append(math.hypot(dx, dy))

            total = float(res.timings_ms["total_ms"])
            if "fuzzy_diff_ms" in res.timings_ms:
                fuzzy_diff_ms_list.append(float(res.timings_ms["fuzzy_diff_ms"]))

            if local_idx == 0:
                fresh_ms.append(total)
                for k in ("resize_ms", "fuzzy_diff_ms", "preprocess_ms", "vision_ms", "llm_prefill_ms", "pointer_head_ms"):
                    if k in res.timings_ms:
                        fresh_breakdown[k].append(float(res.timings_ms[k]))
            else:
                cached_ms.append(total)
                if is_fuzzy_trial:
                    fuzzy_trials += 1
                    if res.prefix_cache_hit or res.vision_cache_hit:
                        fuzzy_hits += 1
                        fuzzy_cached_ms.append(total)
                        for k in ("resize_ms", "fuzzy_diff_ms", "preprocess_ms", "vision_ms", "llm_prefill_ms", "pointer_head_ms"):
                            if k in res.timings_ms:
                                cached_breakdown[k].append(float(res.timings_ms[k]))

    # Also run a dedicated 20-click multi-step form simulation on 1 real Retina-scaled screen (1 fresh + 19 fuzzy repeats)
    form_img = Image.open(io.BytesIO(rows[0][img_col])).convert("RGB")
    form_instructions = [
        "Click the Full Name field",
        "Click the Email Address field",
        "Click the Phone Number field",
        "Click the GitHub URL field",
        "Click the LinkedIn Profile field",
        "Click the Location input",
        "Toggle dark mode",
        "Select Submit Application",
        "Click Save Draft button",
        "Click Cancel button",
    ]
    engine.reset_peak_memory(clear_vision_cache=True)
    form_fresh_ms: list[float] = []
    form_fuzzy_repeat_ms: list[float] = []
    for rep in range(2):
        for j, instr in enumerate(form_instructions):
            idx = rep * len(form_instructions) + j
            cur_img = form_img if idx == 0 else _perturb_clock_and_caret(form_img, idx)
            r = engine.predict(cur_img, instr, coarse_to_fine="off")
            if idx == 0:
                form_fresh_ms.append(float(r.timings_ms["total_ms"]))
            else:
                form_fuzzy_repeat_ms.append(float(r.timings_ms["total_ms"]))

    mem = engine.memory_stats()
    return {
        "enable_prefix_cache": enable_prefix_cache,
        "bundle": str(bundle),
        "total_samples": len(rows),
        "unique_screens": len(by_screen),
        "accuracy_pct": round(100.0 * hits / max(1, len(rows)), 2),
        "mean_l2_px": round(float(np.mean(l2_px_list)), 3),
        "fresh_latency": _stats(fresh_ms),
        "repeat_latency": _stats(cached_ms),
        "fuzzy_hit_rate": f"{fuzzy_hits}/{fuzzy_trials}",
        "fuzzy_cached_latency": _stats(fuzzy_cached_ms),
        "fuzzy_diff_overhead": _stats(fuzzy_diff_ms_list),
        "fresh_breakdown_p50_ms": {k: round(float(np.median(v)), 2) for k, v in fresh_breakdown.items()},
        "cached_breakdown_p50_ms": {k: round(float(np.median(v)), 2) for k, v in cached_breakdown.items()},
        "form_sim_fresh_ms": round(form_fresh_ms[0], 2) if form_fresh_ms else 0.0,
        "form_sim_19x_fuzzy_repeat": _stats(form_fuzzy_repeat_ms),
        "memory": mem,
        "preds": preds,
    }


def _run_worker_e2e(bundle: Path) -> dict[str, Any]:
    from mantis.mlx.runtime import MantisMLXPointer, compute_frame_signature, frame_diff_ratio
    from mantis.runner.ax_grounding import get_focused_ax_signature
    from mantis.runner.executor import MantisEverydayRunner
    from mantis.runner.macos_os import DryRunMacOSBackend, LiveMacOSBackend

    live = LiveMacOSBackend(allow_cli_fallback=False)
    # 1. Warm in-memory Quartz capture benchmark
    capture_ms: list[float] = []
    capture_backend = "unavailable"
    capture_size: tuple[int, int] | None = None
    last_img: Image.Image | None = None
    try:
        # 2 warmup captures
        for _ in range(2):
            last_img, _ = live.capture(window_only=False)
        for _ in range(15):
            t0 = time.perf_counter()
            last_img, _ = live.capture(window_only=False)
            capture_ms.append((time.perf_counter() - t0) * 1000.0)
        capture_backend = live.last_capture_backend
        capture_size = last_img.size if last_img is not None else None
    except Exception as exc:
        capture_backend = f"error:{type(exc).__name__}:{exc}"

    # 2. Pure Quartz CGEvent construction benchmark (harmless, does not post synthetic clicks)
    event_build_ms: list[float] = []
    try:
        import Quartz

        for _ in range(50):
            t0 = time.perf_counter()
            ev_m = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (500.0, 500.0), Quartz.kCGMouseButtonLeft)
            ev_d = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (500.0, 500.0), Quartz.kCGMouseButtonLeft)
            ev_u = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (500.0, 500.0), Quartz.kCGMouseButtonLeft)
            _ = (ev_m, ev_d, ev_u)
            event_build_ms.append((time.perf_counter() - t0) * 1000.0)
    except Exception:
        pass

    # 3. Lightweight focused AX signature benchmark
    ax_sig_ms: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = get_focused_ax_signature()
        ax_sig_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. Full runner E2E pipeline on live in-memory Quartz capture (dry-run click injection)
    pointer = MantisMLXPointer(bundle, enable_prefix_cache=True)
    pointer.warmup()
    pointer.reset_peak_memory(clear_vision_cache=True)

    # Use live Quartz for capture, dry-run for click injection so we don't click real apps
    dry_with_live_capture = DryRunMacOSBackend(capture_delegate=live if capture_size else None)
    runner = MantisEverydayRunner(
        pointer=pointer,
        os_backend=dry_with_live_capture,
        use_ax_grounding=False,
        verify_clicks=False,
    )

    e2e_fresh: dict[str, float] = {}
    e2e_cached: list[dict[str, float]] = []
    targets = [
        "Click File menu",
        "Click Edit menu",
        "Click View menu",
        "Click Window menu",
        "Click Help menu",
        "Click Search button",
    ]
    for i, tgt in enumerate(targets):
        rep = runner.click_anything(tgt, dry_run=True, coarse_to_fine="off")
        st = rep.steps[0]
        if i == 0:
            e2e_fresh = dict(st.timings_ms)
        else:
            e2e_cached.append(dict(st.timings_ms))

    # 5. Fuzzy signature micro-benchmark on 640x384 resized image
    sample_640 = (last_img or Image.new("RGB", (640, 384), (220, 220, 220))).resize((640, 384))
    sig0 = compute_frame_signature(sample_640)
    sig_ms: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        s = compute_frame_signature(sample_640)
        _ = frame_diff_ratio(sig0, s)
        sig_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "quartz_capture_backend": capture_backend,
        "quartz_capture_size_px": list(capture_size) if capture_size else None,
        "quartz_capture_latency": _stats(capture_ms),
        "cgevent_click_build_latency": _stats(event_build_ms),
        "focused_ax_signature_latency": _stats(ax_sig_ms),
        "fuzzy_sig_and_diff_640x384": _stats(sig_ms),
        "e2e_runner_fresh_step_ms": e2e_fresh,
        "e2e_runner_repeat_steps_ms": e2e_cached,
        "e2e_runner_repeat_total": _stats([d["total_ms"] for d in e2e_cached if "total_ms" in d]),
        "e2e_runner_repeat_capture": _stats([d["capture_ms"] for d in e2e_cached if "capture_ms" in d]),
        "e2e_runner_repeat_ground": _stats([d["ground_ms"] for d in e2e_cached if "ground_ms" in d]),
    }


def _invoke_worker(mode: str, bundle: Path, eval_path: Path) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        mode,
        "--bundle",
        str(bundle),
        "--eval-path",
        str(eval_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    # Worker prints a single JSON payload on the last line
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 7 isolated M4 Air benchmark suite")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--worker", type=str, default=None, choices=["baseline", "phase7", "e2e"])
    args = ap.parse_args()

    if args.worker == "baseline":
        print(json.dumps(_run_worker_eval(args.bundle, args.eval_path, enable_prefix_cache=False)))
        return 0
    if args.worker == "phase7":
        print(json.dumps(_run_worker_eval(args.bundle, args.eval_path, enable_prefix_cache=True)))
        return 0
    if args.worker == "e2e":
        print(json.dumps(_run_worker_e2e(args.bundle)))
        return 0

    print("1/3 Running isolated baseline (Phase 6B vision-cache only) on Everyday macOS 100...", flush=True)
    base = _invoke_worker("baseline", args.bundle, args.eval_path)
    print("2/3 Running isolated Phase 7 (fuzzy frame + LLM prefix KV-cache) on Everyday macOS 100...", flush=True)
    p7 = _invoke_worker("phase7", args.bundle, args.eval_path)
    print("3/3 Running isolated E2E Quartz capture + Mantis runner timings...", flush=True)
    e2e = _invoke_worker("e2e", args.bundle, args.eval_path)

    # Compute exact coordinate parity across all 100 samples
    base_preds = base.pop("preds")
    p7_preds = p7.pop("preds")
    tbl = pq.read_table(args.eval_path)
    dims = {str(r["sample_id"]): (float(r["width"]), float(r["height"])) for r in tbl.to_pylist()}
    drifts_px: list[float] = []
    for sid, (bx, by) in base_preds.items():
        px, py = p7_preds[sid]
        w, h = dims[sid]
        drifts_px.append(math.hypot((px - bx) * w, (py - by) * h))

    parity = {
        "n_compared": len(drifts_px),
        "mean_drift_px": round(float(np.mean(drifts_px)), 4),
        "p95_drift_px": round(float(np.percentile(drifts_px, 95)), 4),
        "max_drift_px": round(float(np.max(drifts_px)), 4),
        "accuracy_delta_pp": round(p7["accuracy_pct"] - base["accuracy_pct"], 2),
    }

    report = {
        "bundle": str(args.bundle),
        "eval_dataset": str(args.eval_path),
        "baseline_vision_cache_only": base,
        "phase7_fuzzy_prefix_kv_cache": p7,
        "coordinate_parity": parity,
        "live_e2e_macos_pipeline": e2e,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Phase 7 benchmark report to {args.out}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
