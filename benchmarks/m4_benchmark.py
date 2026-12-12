#!/usr/bin/env python3
"""Phase 1 M4 Air Latency & Memory Benchmark Harness for Mantis.

Benchmarks candidate ~0.5B-2B MLX vision-language backbones across 16:10 macOS
resolutions in isolated subprocesses (so Metal/RSS memory stays uncontaminated).

Measures Mantis's true single-pass click pipeline (zero autoregressive decode):
    preprocess -> vision encoder/projector -> LLM prefill (no lm_head) -> pointer head

Also runs an optional 12-token autoregressive coordinate decode comparison at
1280x800 to quantify the speedup of Mantis's single-pass pointer architecture.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from benchmarks.synthetic_screen import generate_macos_ui_screenshot

DEFAULT_MODELS = [
    "mlx-community/LFM2-VL-450M-4bit",
    "mlx-community/Qwen3.5-0.8B-4bit",
    "mlx-community/LFM2.5-VL-1.6B-4bit",
    "mlx-community/Qwen3-VL-2B-Instruct-4bit",
]

DEFAULT_RESOLUTIONS = [
    (640, 400),
    (768, 480),
    (960, 600),
    (1280, 800),
    (1440, 900),
]

DEFAULT_PROMPT = "Click the Export CSV button on row 4."
DECODE_COMPARE_RESOLUTION = (1280, 800)


@dataclass
class ResolutionResult:
    resolution: str
    width: int
    height: int
    num_visual_tokens: int
    total_seq_len: int
    visual_grid: str
    effective_px_per_token: float
    preprocess_ms_p50: float
    vision_ms_p50: float
    llm_prefill_ms_p50: float
    pointer_head_ms_p50: float
    model_forward_ms_p50: float
    e2e_single_pass_ms_p50: float
    e2e_single_pass_ms_p95: float
    peak_mlx_gb: float
    rss_gb: float
    runs_e2e_ms: list[float] = field(default_factory=list)


@dataclass
class DecodeComparisonResult:
    resolution: str
    max_tokens: int
    generated_tokens: int
    total_ms_p50: float
    prompt_tps: float
    generation_tps: float
    single_pass_e2e_ms_p50: float
    speedup_vs_autoregressive: float


@dataclass
class ModelBenchmarkResult:
    model_id: str
    model_type: str
    hidden_size: int
    num_layers: int
    load_time_s: float
    weights_active_gb: float
    rss_after_load_gb: float
    processor_notes: str
    resolutions: list[ResolutionResult] = field(default_factory=list)
    decode_comparison: DecodeComparisonResult | None = None
    error: str | None = None


def parse_resolution(spec: str) -> tuple[int, int]:
    parts = spec.lower().strip().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{spec}'. Expected WxH (e.g. 1280x800).")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Resolution must be positive: {spec}")
    return w, h


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    arr = sorted(values)
    k = (len(arr) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(arr[lo])
    return float(arr[lo] + (arr[hi] - arr[lo]) * (k - lo))


def get_hardware_info() -> dict[str, Any]:
    cpu = "unknown"
    mem_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    try:
        cpu = (
            subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
            .strip()
        )
    except Exception:
        cpu = platform.processor() or "unknown"
    return {
        "cpu": cpu,
        "ram_gb": mem_gb,
        "os": platform.platform(),
        "python": platform.python_version(),
    }


def _configure_image_processor_for_resolution(
    processor: Any,
    width: int,
    height: int,
    disable_image_splitting: bool = False,
) -> str:
    """Ensure dynamic-resolution processors do not silently shrink below W*H."""
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is None:
        return "no image_processor attribute"

    notes: list[str] = []
    target_pixels = width * height

    # Qwen2-VL / Qwen3-VL / Qwen3.5 processors expose min_pixels / max_pixels or size dict
    if hasattr(img_proc, "max_pixels") and getattr(img_proc, "max_pixels") is not None:
        if img_proc.max_pixels < target_pixels:
            img_proc.max_pixels = target_pixels
        notes.append(f"max_pixels>={target_pixels}")

    size_cfg = getattr(img_proc, "size", None)
    if isinstance(size_cfg, dict) and "longest_edge" in size_cfg:
        if size_cfg["longest_edge"] < target_pixels:
            size_cfg["longest_edge"] = target_pixels
        notes.append(f"longest_edge={size_cfg['longest_edge']}")

    if hasattr(img_proc, "do_image_splitting"):
        if disable_image_splitting:
            img_proc.do_image_splitting = False
        notes.append(f"do_image_splitting={img_proc.do_image_splitting}")
    if hasattr(img_proc, "max_image_tokens"):
        notes.append(f"max_image_tokens={img_proc.max_image_tokens}")

    return ", ".join(notes) if notes else type(img_proc).__name__


def _extract_image_token_id(config: Any) -> int | None:
    for attr in ("image_token_id", "image_token_index", "vision_token_id"):
        val = getattr(config, attr, None)
        if isinstance(val, int):
            return val
    return None


def _extract_hidden_and_layers(config: Any) -> tuple[int, int]:
    tc = getattr(config, "text_config", config)
    hidden = getattr(tc, "hidden_size", None) or getattr(config, "hidden_size", 1024)
    layers = getattr(tc, "num_hidden_layers", None) or getattr(config, "num_hidden_layers", 0)
    return int(hidden), int(layers)


def _infer_visual_grid(
    model_type: str,
    config: Any,
    extra_kwargs: dict[str, Any],
    n_vis: int,
) -> tuple[tuple[int, int] | None, str]:
    """Return (grid_hw, display_str) for visual tokens when a single 2D grid applies."""
    grid_thw = extra_kwargs.get("image_grid_thw")
    if grid_thw is not None:
        arr = np.array(grid_thw)
        if arr.ndim == 2 and arr.shape[0] == 1 and arr.shape[1] >= 3:
            vc = getattr(config, "vision_config", None)
            merge = getattr(vc, "spatial_merge_size", 2) if vc is not None else 2
            gh = int(arr[0, 1]) // int(merge)
            gw = int(arr[0, 2]) // int(merge)
            if gh * gw == n_vis:
                return (gh, gw), f"{gw}x{gh}"
            return None, f"raw:{arr[0, 2]}x{arr[0, 1]}"

    spatial_shapes = extra_kwargs.get("spatial_shapes")
    if spatial_shapes is not None:
        arr = np.array(spatial_shapes)
        if arr.ndim == 2 and arr.shape[0] == 1:
            downsample = getattr(config, "downsample_factor", 2)
            gh = math.ceil(int(arr[0, 0]) / int(downsample))
            gw = math.ceil(int(arr[0, 1]) / int(downsample))
            if gh * gw == n_vis:
                return (gh, gw), f"{gw}x{gh}"
            return None, f"1-tile({arr[0, 1]}x{arr[0, 0]})"
        elif arr.ndim == 2 and arr.shape[0] > 1:
            return None, f"{arr.shape[0]}-tiles"

    return None, "flat"


def _eval_nested(obj: Any) -> None:
    """Force MLX evaluation on an array or nested dict/list/tuple of arrays."""
    import mlx.core as mx

    arrays: list[mx.array] = []

    def _collect(item: Any) -> None:
        if isinstance(item, mx.array):
            arrays.append(item)
        elif isinstance(item, dict):
            for v in item.values():
                _collect(v)
        elif isinstance(item, (list, tuple)):
            for v in item:
                _collect(v)

    _collect(obj)
    if arrays:
        mx.eval(*arrays)


def _run_llm_backbone_only(
    model: Any,
    model_type: str,
    input_ids: Any,
    mask: Any,
    pixel_values: Any,
    emb_dict: dict[str, Any],
    extra_kwargs: dict[str, Any],
) -> Any:
    """Run LLM backbone prefill returning final hidden states [B, S, D] with NO lm_head."""
    import mlx.core as mx

    lm = model.language_model

    # Qwen3.5 supports native return_hidden=True, skip_logits=True
    if model_type == "qwen3_5":
        lm_kwargs = {
            **extra_kwargs,
            "pixel_values": pixel_values,
            **emb_dict,
            "return_hidden": True,
            "skip_logits": True,
        }
        out = lm(input_ids, mask=mask, cache=None, **lm_kwargs)
        return out.hidden_states[-1]

    # Qwen3-VL computes 3D mRoPE position_ids and passes deepstack visual embeds into lm.model
    if model_type == "qwen3_vl":
        position_ids = emb_dict.get("position_ids")
        if position_ids is not None and position_ids.ndim == 2:
            position_ids = mx.broadcast_to(
                position_ids[None, ...],
                (3, input_ids.shape[0], input_ids.shape[1]),
            )
        return lm.model(
            input_ids,
            cache=None,
            inputs_embeds=emb_dict["inputs_embeds"],
            position_ids=position_ids,
            visual_pos_masks=emb_dict.get("visual_pos_masks"),
            deepstack_visual_embeds=emb_dict.get("deepstack_visual_embeds"),
        )

    # LFM2-VL and standard MLX language_model.model(inputs, cache, inputs_embeds)
    sig = inspect.signature(lm.model.__call__)
    if "inputs_embeds" in sig.parameters:
        return lm.model(input_ids, cache=None, inputs_embeds=emb_dict["inputs_embeds"])
    return lm.model(input_ids, None, emb_dict["inputs_embeds"])


def benchmark_single_model(
    model_id: str,
    resolutions: list[tuple[int, int]],
    prompt_text: str,
    warmup: int,
    runs: int,
    skip_decode: bool,
    disable_image_splitting: bool = False,
) -> ModelBenchmarkResult:
    """Load one VLM in this process and benchmark all resolutions cleanly."""
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import prepare_inputs

    from benchmarks.pointer_head_mlx import CrossAttentionPointerHead

    proc = psutil.Process(os.getpid())
    mx.clear_cache()
    mx.reset_peak_memory()

    t_load0 = time.perf_counter()
    model, processor = load(model_id)
    mx.eval(model.parameters())
    load_time_s = time.perf_counter() - t_load0

    config = model.config
    model_type = str(getattr(config, "model_type", "unknown"))
    hidden_size, num_layers = _extract_hidden_and_layers(config)
    image_token_id = _extract_image_token_id(config)

    # Build Mantis single-pass cross-attention pointer head matching backbone hidden_size
    pointer_head = CrossAttentionPointerHead(hidden_size=hidden_size, proj_dim=256)
    mx.eval(pointer_head.parameters())

    weights_active_gb = mx.get_active_memory() / 1e9
    rss_after_load_gb = proc.memory_info().rss / 1e9

    formatted_prompt = apply_chat_template(processor, config, prompt_text, num_images=1)

    res_results: list[ResolutionResult] = []
    processor_notes = ""

    for width, height in resolutions:
        processor_notes = _configure_image_processor_for_resolution(
            processor, width, height, disable_image_splitting=disable_image_splitting
        )
        img = generate_macos_ui_screenshot(width, height)

        mx.clear_cache()
        mx.reset_peak_memory()

        pre_times: list[float] = []
        vis_times: list[float] = []
        llm_times: list[float] = []
        ptr_times: list[float] = []
        fwd_times: list[float] = []
        e2e_times: list[float] = []

        n_vis = 0
        seq_len = 0
        grid_str = "flat"

        total_iters = warmup + runs
        for it in range(total_iters):
            # Stage 1: Preprocess (processor + tokenize + patchify)
            t0 = time.perf_counter()
            inputs = prepare_inputs(
                processor,
                images=[img],
                prompts=formatted_prompt,
                image_token_index=image_token_id,
            )
            input_ids = inputs["input_ids"]
            pixel_values = inputs["pixel_values"]
            mask = inputs.get("attention_mask")
            extra_kwargs = {
                k: v
                for k, v in inputs.items()
                if k not in ("input_ids", "pixel_values", "attention_mask")
            }
            # Extract visual token positions on CPU once per iter (included in preprocess)
            ids_np = np.array(input_ids[0])
            seq_len = int(ids_np.shape[0])
            if image_token_id is not None:
                vis_positions = np.where(ids_np == image_token_id)[0]
            else:
                vis_positions = np.arange(min(64, seq_len))
            if len(vis_positions) == 0:
                vis_positions = np.arange(min(64, seq_len))
            n_vis = int(len(vis_positions))
            vis_idx_mx = mx.array(vis_positions.astype(np.int32))
            grid_hw, grid_str = _infer_visual_grid(model_type, config, extra_kwargs, n_vis)
            t1 = time.perf_counter()

            # Stage 2: Vision encoder + projector + embedding merge
            emb_features = model.get_input_embeddings(input_ids, pixel_values, **extra_kwargs)
            emb_dict = emb_features.to_dict()
            _eval_nested(emb_dict)
            t2 = time.perf_counter()

            # Stage 3: LLM backbone prefill (NO lm_head, NO KV cache, 0 decode steps)
            hidden_states = _run_llm_backbone_only(
                model=model,
                model_type=model_type,
                input_ids=input_ids,
                mask=mask,
                pixel_values=pixel_values,
                emb_dict=emb_dict,
                extra_kwargs=extra_kwargs,
            )
            mx.eval(hidden_states)
            t3 = time.perf_counter()

            # Stage 4: Single-pass cross-attention pointer head -> 2D click coords
            visual_hidden = mx.take(hidden_states[0], vis_idx_mx, axis=0)
            query_hidden = hidden_states[0, -1:, :]
            pred = pointer_head(visual_hidden, query_hidden, grid_hw=grid_hw)
            mx.eval(pred.probs, pred.best_index, pred.xy_norm)
            t4 = time.perf_counter()

            if it >= warmup:
                pre_ms = (t1 - t0) * 1000.0
                vis_ms = (t2 - t1) * 1000.0
                llm_ms = (t3 - t2) * 1000.0
                ptr_ms = (t4 - t3) * 1000.0
                pre_times.append(pre_ms)
                vis_times.append(vis_ms)
                llm_times.append(llm_ms)
                ptr_times.append(ptr_ms)
                fwd_times.append(vis_ms + llm_ms + ptr_ms)
                e2e_times.append(pre_ms + vis_ms + llm_ms + ptr_ms)

        peak_mlx_gb = mx.get_peak_memory() / 1e9
        rss_gb = proc.memory_info().rss / 1e9
        eff_px = math.sqrt((width * height) / max(1, n_vis))

        res_results.append(
            ResolutionResult(
                resolution=f"{width}x{height}",
                width=width,
                height=height,
                num_visual_tokens=n_vis,
                total_seq_len=seq_len,
                visual_grid=grid_str,
                effective_px_per_token=round(eff_px, 1),
                preprocess_ms_p50=round(statistics.median(pre_times), 1),
                vision_ms_p50=round(statistics.median(vis_times), 1),
                llm_prefill_ms_p50=round(statistics.median(llm_times), 1),
                pointer_head_ms_p50=round(statistics.median(ptr_times), 2),
                model_forward_ms_p50=round(statistics.median(fwd_times), 1),
                e2e_single_pass_ms_p50=round(statistics.median(e2e_times), 1),
                e2e_single_pass_ms_p95=round(percentile(e2e_times, 95), 1),
                peak_mlx_gb=round(peak_mlx_gb, 3),
                rss_gb=round(rss_gb, 3),
                runs_e2e_ms=[round(x, 1) for x in e2e_times],
            )
        )

    # Optional reference: compare against standard 12-token autoregressive coordinate decoding
    decode_comp: DecodeComparisonResult | None = None
    if not skip_decode and res_results:
        # Pick 1280x800 if present, else closest resolution
        target_res = min(
            res_results,
            key=lambda r: abs((r.width * r.height) - (DECODE_COMPARE_RESOLUTION[0] * DECODE_COMPARE_RESOLUTION[1])),
        )
        _configure_image_processor_for_resolution(
            processor,
            target_res.width,
            target_res.height,
            disable_image_splitting=disable_image_splitting,
        )
        comp_img = generate_macos_ui_screenshot(target_res.width, target_res.height)
        coord_prompt = apply_chat_template(
            processor,
            config,
            f"{prompt_text} Respond ONLY with click(x=..., y=...).",
            num_images=1,
        )
        # 1 warmup + 3 measured decode runs
        decode_times: list[float] = []
        last_gen = None
        for it in range(4):
            td0 = time.perf_counter()
            last_gen = generate(
                model,
                processor,
                coord_prompt,
                image=[comp_img],
                max_tokens=12,
                temperature=0.0,
                verbose=False,
            )
            td1 = time.perf_counter()
            if it >= 1:
                decode_times.append((td1 - td0) * 1000.0)

        dec_p50 = statistics.median(decode_times)
        decode_comp = DecodeComparisonResult(
            resolution=target_res.resolution,
            max_tokens=12,
            generated_tokens=int(getattr(last_gen, "generation_tokens", 12)),
            total_ms_p50=round(dec_p50, 1),
            prompt_tps=round(float(getattr(last_gen, "prompt_tps", 0.0)), 1),
            generation_tps=round(float(getattr(last_gen, "generation_tps", 0.0)), 1),
            single_pass_e2e_ms_p50=target_res.e2e_single_pass_ms_p50,
            speedup_vs_autoregressive=round(dec_p50 / max(1.0, target_res.e2e_single_pass_ms_p50), 2),
        )

    return ModelBenchmarkResult(
        model_id=model_id,
        model_type=model_type,
        hidden_size=hidden_size,
        num_layers=num_layers,
        load_time_s=round(load_time_s, 2),
        weights_active_gb=round(weights_active_gb, 3),
        rss_after_load_gb=round(rss_after_load_gb, 3),
        processor_notes=processor_notes,
        resolutions=res_results,
        decode_comparison=decode_comp,
    )


def format_markdown_report(
    hardware: dict[str, Any],
    results: list[ModelBenchmarkResult],
) -> str:
    """Render a clean, skimmable Markdown benchmark report."""
    lines: list[str] = [
        "# Phase 1 — M4 Air Latency & Memory Benchmark Results",
        "",
        f"- **Hardware:** `{hardware['cpu']}` · `{hardware['ram_gb']} GB` Unified Memory · `{hardware['os']}`",
        f"- **Python:** `{hardware['python']}` · **Backend:** Apple MLX (Metal GPU)",
        "- **Mantis Targets (`GOAL.md`):** `150–300 ms` single-pass click latency · `<1.5 GB` resident RAM",
        "",
        "## 1. Model Footprint Summary",
        "",
        "| Model | Arch | Layers × Hidden | Load (s) | Weights Active (GB) | RSS After Load (GB) | Meets `<1.5 GB`? |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in results:
        if m.error:
            lines.append(f"| `{m.model_id}` | ERROR | - | - | - | - | Failed: {m.error} |")
            continue
        ok_ram = "YES" if m.weights_active_gb < 1.5 and m.rss_after_load_gb < 1.8 else "TIGHT/OVER"
        lines.append(
            f"| `{m.model_id}` | `{m.model_type}` | {m.num_layers} × {m.hidden_size} | "
            f"{m.load_time_s:.2f} | **{m.weights_active_gb:.2f}** | {m.rss_after_load_gb:.2f} | {ok_ram} |"
        )

    lines.extend(
        [
            "",
            "## 2. Single-Pass Pointer Latency by Resolution (Median p50, Zero Decode)",
            "",
            "| Model | Res (16:10) | Vis Tokens (Grid) | Eff. px/tok | Preproc (ms) | Vision (ms) | LLM Prefill (ms) | Ptr Head (ms) | **Model Fwd (ms)** | **E2E p50 (ms)** | E2E p95 (ms) | Peak MLX (GB) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in results:
        if m.error:
            continue
        short_name = m.model_id.split("/")[-1]
        for r in m.resolutions:
            lines.append(
                f"| `{short_name}` | `{r.resolution}` | {r.num_visual_tokens} (`{r.visual_grid}`) | "
                f"{r.effective_px_per_token:.0f}px | {r.preprocess_ms_p50:.1f} | {r.vision_ms_p50:.1f} | "
                f"{r.llm_prefill_ms_p50:.1f} | {r.pointer_head_ms_p50:.2f} | "
                f"**{r.model_forward_ms_p50:.1f}** | **{r.e2e_single_pass_ms_p50:.1f}** | "
                f"{r.e2e_single_pass_ms_p95:.1f} | {r.peak_mlx_gb:.2f} |"
            )

    decode_rows = [m for m in results if m.decode_comparison is not None]
    if decode_rows:
        lines.extend(
            [
                "",
                "## 3. Single-Pass Pointer vs. 12-Token Autoregressive Decode",
                "",
                "| Model | Res | Single-Pass E2E (ms) | 12-Tok Autoregressive (ms) | Speedup | Gen tok/s |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in decode_rows:
            dc = m.decode_comparison
            assert dc is not None
            short_name = m.model_id.split("/")[-1]
            lines.append(
                f"| `{short_name}` | `{dc.resolution}` | **{dc.single_pass_e2e_ms_p50:.1f}** | "
                f"{dc.total_ms_p50:.1f} ({dc.generated_tokens} tok) | **{dc.speedup_vs_autoregressive:.2f}×** | "
                f"{dc.generation_tps:.1f} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_worker_subprocess(
    model_id: str,
    resolutions_arg: str,
    prompt: str,
    warmup: int,
    runs: int,
    skip_decode: bool,
    disable_image_splitting: bool = False,
) -> ModelBenchmarkResult:
    """Spawn an isolated Python subprocess to benchmark one model cleanly."""
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.m4_benchmark",
        "--worker-model",
        model_id,
        "--resolutions",
        resolutions_arg,
        "--prompt",
        prompt,
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
    ]
    if skip_decode:
        cmd.append("--skip-decode")
    if disable_image_splitting:
        cmd.append("--disable-image-splitting")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "unknown error").strip().splitlines()[-8:]
        return ModelBenchmarkResult(
            model_id=model_id,
            model_type="error",
            hidden_size=0,
            num_layers=0,
            load_time_s=0.0,
            weights_active_gb=0.0,
            rss_after_load_gb=0.0,
            processor_notes="",
            error=" | ".join(err_tail),
        )

    # Worker writes JSON payload after sentinel marker so HF/MLX logs don't corrupt parsing
    marker = "__MANTIS_BENCH_JSON__"
    if marker not in proc.stdout:
        return ModelBenchmarkResult(
            model_id=model_id,
            model_type="error",
            hidden_size=0,
            num_layers=0,
            load_time_s=0.0,
            weights_active_gb=0.0,
            rss_after_load_gb=0.0,
            processor_notes="",
            error="Missing JSON sentinel in worker output",
        )
    payload_str = proc.stdout.split(marker, 1)[1].strip()
    data = json.loads(payload_str)
    return ModelBenchmarkResult(
        model_id=data["model_id"],
        model_type=data["model_type"],
        hidden_size=data["hidden_size"],
        num_layers=data["num_layers"],
        load_time_s=data["load_time_s"],
        weights_active_gb=data["weights_active_gb"],
        rss_after_load_gb=data["rss_after_load_gb"],
        processor_notes=data["processor_notes"],
        resolutions=[ResolutionResult(**r) for r in data["resolutions"]],
        decode_comparison=(
            DecodeComparisonResult(**data["decode_comparison"])
            if data.get("decode_comparison")
            else None
        ),
        error=data.get("error"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mantis Phase 1 M4 Air VLM latency & RAM benchmark")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated Hugging Face MLX model repo IDs",
    )
    parser.add_argument(
        "--resolutions",
        type=str,
        default=",".join(f"{w}x{h}" for w, h in DEFAULT_RESOLUTIONS),
        help="Comma-separated WxH resolutions (default: 16:10 M4 Air aspect ratio)",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--skip-decode", action="store_true", help="Skip 12-token autoregressive comparison")
    parser.add_argument(
        "--disable-image-splitting",
        action="store_true",
        help="Disable multi-tile image splitting on tiled processors (e.g. LFM2-VL)",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--worker-model", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    resolutions = [parse_resolution(r) for r in args.resolutions.split(",") if r.strip()]

    if args.worker_model:
        res = benchmark_single_model(
            model_id=args.worker_model,
            resolutions=resolutions,
            prompt_text=args.prompt,
            warmup=args.warmup,
            runs=args.runs,
            skip_decode=args.skip_decode,
            disable_image_splitting=args.disable_image_splitting,
        )
        print("__MANTIS_BENCH_JSON__")
        print(json.dumps(asdict(res)))
        return 0

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    hardware = get_hardware_info()
    print(f"Hardware: {hardware['cpu']} ({hardware['ram_gb']} GB RAM)", flush=True)

    results: list[ModelBenchmarkResult] = []
    for idx, model_id in enumerate(models, 1):
        print(f"[{idx}/{len(models)}] Benchmarking {model_id} (isolated subprocess)...", flush=True)
        res = run_worker_subprocess(
            model_id=model_id,
            resolutions_arg=args.resolutions,
            prompt=args.prompt,
            warmup=args.warmup,
            runs=args.runs,
            skip_decode=args.skip_decode,
            disable_image_splitting=args.disable_image_splitting,
        )
        results.append(res)
        if res.error:
            print(f"  ERROR: {res.error}", flush=True)
        else:
            best_1280 = next((r for r in res.resolutions if r.resolution == "1280x800"), res.resolutions[-1])
            print(
                f"  OK: weights={res.weights_active_gb:.2f}GB | rss={res.rss_after_load_gb:.2f}GB | "
                f"{best_1280.resolution}: e2e={best_1280.e2e_single_pass_ms_p50:.1f}ms "
                f"(vis={best_1280.vision_ms_p50:.1f}ms, llm={best_1280.llm_prefill_ms_p50:.1f}ms, "
                f"toks={best_1280.num_visual_tokens})",
                flush=True,
            )

    md_report = format_markdown_report(hardware, results)
    print("\n" + md_report, flush=True)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps({"hardware": hardware, "results": [asdict(r) for r in results]}, indent=2)
        )
        print(f"Wrote JSON results to {args.output_json}", flush=True)

    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_report)
        print(f"Wrote Markdown report to {args.output_md}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
