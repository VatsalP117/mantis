#!/usr/bin/env python3
"""Phase 9 M4 Air Verification & Latency Benchmark (Skyfall-inspired harness).

Measures real end-to-end latencies on Apple Silicon (M4 Air):
1. Speculative `prewarm_frame()` during voice hold vs. cold post-release visual click
   (both pointer-only and full Voice Whisper STT + Quartz capture + Mantis v3 6-bit MLX)
2. Coordinate parity between uncached fresh inference and speculatively prewarmed suffix inference
3. `AXObserver`-backed `LiveAXCache` cold vs. cached live macOS AX tree walk + closed-menu walk
4. Native macOS `Vision.framework` OCR cold / warm / fuzzy-cached latency & click accuracy
5. Memory footprint (`weights_active_gb`, `active_mlx_gb`, `peak_mlx_gb`).

Usage:
    .venv/bin/python scripts/phase9_benchmark_skyfall_harness.py \
        --bundle artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit \
        --out benchmarks/results/phase9_skyfall_harness_mlx.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mantis.mlx.runtime import MantisMLXPointer
from mantis.runner.ax_grounding import LiveAXCache, capture_live_ax_elements, capture_live_ax_menu_items
from mantis.runner.macos_os import LiveMacOSBackend
from mantis.runner.ocr_grounding import OCRFrameCache, extract_ocr_text_boxes, resolve_ocr_target
from mantis.runner.voice import DEFAULT_STT_MODEL, LocalMLXTranscriber


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 2)


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "n": len(vals),
        "p50_ms": round(statistics.median(vals), 2),
        "p95_ms": _pct(vals, 0.95),
        "min_ms": round(min(vals), 2),
        "max_ms": round(max(vals), 2),
    }


def _make_rendered_ui(width: int = 1280, height: int = 800) -> Image.Image:
    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    draw.rectangle((0, 0, width, 34), fill=(30, 41, 59))
    draw.text((width - 120, 6), "18:55", fill=(241, 245, 249), font=font)
    buttons = [
        ("Export CSV", (90, 120, 270, 168), (37, 99, 235), (255, 255, 255)),
        ("Track parcel", (560, 380, 760, 430), (15, 118, 110), (255, 255, 255)),
        ("Cancel", (90, 680, 220, 728), (226, 232, 240), (15, 23, 42)),
        ("Download Report", (940, 120, 1180, 168), (241, 245, 249), (15, 23, 42)),
    ]
    for label, (x1, y1, x2, y2), bg, fg in buttons:
        draw.rectangle((x1, y1, x2, y2), fill=bg, outline=(148, 163, 184))
        draw.text((x1 + 18, y1 + 12), label, fill=fg, font=font)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 M4 Air Skyfall-harness benchmark")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/results/phase9_skyfall_harness_mlx.json"),
    )
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    results: dict[str, Any] = {
        "bundle": str(args.bundle),
        "runs": args.runs,
    }

    # 1. Mantis v3 MLX: Cold vs Speculatively Prewarmed (`prewarm_frame`) + Parity
    print("Loading Mantis v3 MLX pointer...", flush=True)
    eng = MantisMLXPointer(args.bundle, enable_prefix_cache=True)
    eng.warmup()
    eng.reset_peak_memory(clear_vision_cache=True, clear_prefix_cache=True)

    ui_img = _make_rendered_ui(1280, 800)
    prompts = [
        "Click Export CSV button",
        "Click Track parcel button",
        "Click Cancel button",
        "Click Download Report button",
    ]

    fresh_ms: list[float] = []
    prewarm_cost_ms: list[float] = []
    prewarm_noop_ms: list[float] = []
    post_prewarm_predict_ms: list[float] = []
    drifts_px: list[float] = []

    for i in range(args.runs):
        instr = prompts[i % len(prompts)]
        # Fresh (uncached) baseline
        eng.reset_peak_memory(clear_vision_cache=True, clear_prefix_cache=True)
        res_fresh = eng.predict(ui_img, instr)
        fresh_ms.append(res_fresh.timings_ms["total_ms"])

        # Speculative prewarm while user speaks
        eng.reset_peak_memory(clear_vision_cache=True, clear_prefix_cache=True)
        pw = eng.prewarm_frame(ui_img)
        prewarm_cost_ms.append(pw.timings_ms["total_ms"])

        # Repeat prewarm no-op check
        pw_noop = eng.prewarm_frame(ui_img)
        prewarm_noop_ms.append(pw_noop.timings_ms["total_ms"])

        # Post-release click with menu-bar clock tick jitter
        jitter = ui_img.copy()
        ImageDraw.Draw(jitter).rectangle((1140, 0, 1279, 30), fill=(15, 23, 42))
        res_warm = eng.predict(jitter, instr)
        assert res_warm.prefix_cache_hit is True
        post_prewarm_predict_ms.append(res_warm.timings_ms["total_ms"])
        drift = math.hypot(
            (res_warm.x_norm - res_fresh.x_norm) * 1280.0,
            (res_warm.y_norm - res_fresh.y_norm) * 800.0,
        )
        drifts_px.append(round(drift, 3))

    pointer_mem = eng.memory_stats()

    # 2. Live Quartz capture + speculative prewarm E2E (plus Whisper STT local latency)
    print("Benchmarking Quartz + Whisper + Speculative E2E...", flush=True)
    os_backend = LiveMacOSBackend()
    stt_ms: list[float] = []
    try:
        stt = LocalMLXTranscriber(DEFAULT_STT_MODEL)
        stt.warmup()
        # 1.0 s synthetic quiet-tone waveform to time real Whisper MLX inference pass
        t_axis = np.linspace(0.0, 1.0, 16_000, dtype=np.float32)
        sample_audio = (0.02 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)
        for _ in range(5):
            tr = stt.transcribe(sample_audio)
            stt_ms.append(tr.latency_ms)
    except Exception as exc:
        results["stt_error"] = f"{type(exc).__name__}: {exc}"

    live_quartz_ms: list[float] = []
    live_post_prewarm_e2e_ms: list[float] = []
    live_cold_e2e_ms: list[float] = []
    for i in range(5):
        img_live, _reg = os_backend.capture(window_only=False)
        eng.reset_peak_memory(clear_vision_cache=True, clear_prefix_cache=True)
        # Cold live Quartz + Mantis (plus old 50 ms hide-pill sleep for reference)
        tc0 = time.perf_counter()
        img_c, _ = os_backend.capture(window_only=False)
        res_c = eng.predict(img_c, prompts[i % len(prompts)])
        live_cold_e2e_ms.append(round((time.perf_counter() - tc0) * 1000.0, 2))

        # Speculatively prewarmed while speaking -> post-release Quartz + suffix Mantis!
        eng.reset_peak_memory(clear_vision_cache=True, clear_prefix_cache=True)
        eng.prewarm_frame(img_live)
        tw0 = time.perf_counter()
        img_w, _ = os_backend.capture(window_only=False)
        t_cap = (time.perf_counter() - tw0) * 1000.0
        live_quartz_ms.append(round(t_cap, 2))
        res_w = eng.predict(img_w, prompts[i % len(prompts)])
        if res_w.prefix_cache_hit:
            live_post_prewarm_e2e_ms.append(round((time.perf_counter() - tw0) * 1000.0, 2))

    # 3. AXObserver-backed LiveAXCache benchmark (cold vs cached + closed menus)
    print("Benchmarking LiveAXCache & Closed-Menu AX...", flush=True)
    ax_cache = LiveAXCache(max_age_s=5.0, menu_max_age_s=10.0)
    ax_cold_ms: list[float] = []
    ax_cached_ms: list[float] = []
    ax_el_count = 0
    front_app = None
    for _ in range(5):
        ax_cache.invalidate(include_menus=False)
        els, app_n, dt_c, hit_c = ax_cache.get_elements(force_refresh=True)
        ax_cold_ms.append(dt_c)
        ax_el_count = len(els)
        front_app = app_n
        for _ in range(6):
            _, _, dt_h, hit_h = ax_cache.get_elements()
            if hit_h:
                ax_cached_ms.append(dt_h)

    menu_cold_ms: list[float] = []
    menu_cached_ms: list[float] = []
    menu_count = 0
    for _ in range(3):
        ax_cache.invalidate(include_menus=True)
        ms_items, _, dt_mc, _ = ax_cache.get_menu_items(force_refresh=True)
        menu_cold_ms.append(dt_mc)
        menu_count = len(ms_items)
        for _ in range(6):
            _, _, dt_mh, hit_mh = ax_cache.get_menu_items()
            if hit_mh:
                menu_cached_ms.append(dt_mh)

    # 4. Native Apple Vision OCR benchmark (fast mode cold / warm / fuzzy-cached)
    print("Benchmarking Apple Vision OCR...", flush=True)
    ocr_cache = OCRFrameCache(maxsize=2)
    ocr_uncached_ms: list[float] = []
    ocr_cached_ms: list[float] = []
    ocr_hits = 0
    ocr_targets = [
        ("Export CSV", (90, 120, 270, 168)),
        ("Track parcel", (560, 380, 760, 430)),
        ("Cancel", (90, 680, 220, 728)),
        ("Download Report", (940, 120, 1180, 168)),
    ]
    # Warmup Vision Metal/ANE pipeline once
    extract_ocr_text_boxes(ui_img, cache=None)
    for _ in range(args.runs):
        _, dt_o = extract_ocr_text_boxes(ui_img, cache=None)
        ocr_uncached_ms.append(dt_o)
    extract_ocr_text_boxes(ui_img, cache=ocr_cache)
    for label, (x1, y1, x2, y2) in ocr_targets:
        t0 = time.perf_counter()
        m = resolve_ocr_target(ui_img, f"Click {label} button", cache=ocr_cache)
        ocr_cached_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
        if m is not None and not m.ambiguous:
            px, py = m.x_norm * 1280.0, m.y_norm * 800.0
            if x1 <= px <= x2 and y1 <= py <= y2:
                ocr_hits += 1

    # Also time Vision OCR on a real full Retina capture (downscaled to 1440px inside extract_ocr_text_boxes)
    live_ocr_img, _ = os_backend.capture(window_only=False)
    live_ocr_ms: list[float] = []
    live_ocr_boxes = 0
    for _ in range(5):
        b_live, dt_lo = extract_ocr_text_boxes(live_ocr_img, cache=None)
        live_ocr_ms.append(dt_lo)
        live_ocr_boxes = len(b_live)

    stt_p50 = _stats(stt_ms)["p50_ms"]
    prewarm_live_p50 = _stats(live_post_prewarm_e2e_ms)["p50_ms"]
    cold_live_p50 = _stats(live_cold_e2e_ms)["p50_ms"]

    results.update(
        {
            "speculative_prewarm": {
                "fresh_pointer_ms": _stats(fresh_ms),
                "prewarm_frame_cost_ms": _stats(prewarm_cost_ms),
                "prewarm_noop_ms": _stats(prewarm_noop_ms),
                "post_prewarm_pointer_ms": _stats(post_prewarm_predict_ms),
                "coord_drift_mean_px": round(statistics.mean(drifts_px), 3),
                "coord_drift_max_px": round(max(drifts_px), 3),
                "memory": pointer_mem,
            },
            "live_voice_e2e_projection": {
                "whisper_stt_ms": _stats(stt_ms),
                "quartz_capture_ms": _stats(live_quartz_ms),
                "live_cold_quartz_plus_mantis_ms": _stats(live_cold_e2e_ms),
                "live_prewarmed_quartz_plus_mantis_ms": _stats(live_post_prewarm_e2e_ms),
                "baseline_post_release_e2e_p50_ms": round(stt_p50 + 50.0 + cold_live_p50, 2),
                "phase9_post_release_e2e_p50_ms": round(stt_p50 + prewarm_live_p50, 2),
                "speedup_x": round(
                    (stt_p50 + 50.0 + cold_live_p50) / max(1.0, stt_p50 + prewarm_live_p50), 2
                ),
            },
            "ax_observer_cache": {
                "frontmost_app": front_app,
                "elements_count": ax_el_count,
                "elements_cold_ms": _stats(ax_cold_ms),
                "elements_cached_ms": _stats(ax_cached_ms),
                "menus_count": menu_count,
                "menus_cold_ms": _stats(menu_cold_ms),
                "menus_cached_ms": _stats(menu_cached_ms),
            },
            "apple_vision_ocr": {
                "synthetic_1280x800_warm_ms": _stats(ocr_uncached_ms),
                "synthetic_cached_resolve_ms": _stats(ocr_cached_ms),
                "synthetic_accuracy": f"{ocr_hits}/{len(ocr_targets)}",
                "live_retina_image_size": list(live_ocr_img.size),
                "live_retina_boxes_count": live_ocr_boxes,
                "live_retina_warm_ms": _stats(live_ocr_ms),
            },
        }
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
