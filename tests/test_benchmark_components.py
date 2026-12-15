"""Unit tests for Phase 1 M4 benchmark components."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from benchmarks.m4_benchmark import (
    DecodeComparisonResult,
    ModelBenchmarkResult,
    ResolutionResult,
    format_markdown_report,
    parse_resolution,
    percentile,
)
from benchmarks.pointer_head_mlx import CrossAttentionPointerHead
from benchmarks.synthetic_screen import generate_macos_ui_screenshot


def test_synthetic_screenshot_dimensions_and_determinism() -> None:
    img1 = generate_macos_ui_screenshot(640, 400)
    img2 = generate_macos_ui_screenshot(640, 400)
    assert img1.size == (640, 400)
    assert img1.mode == "RGB"
    assert np.array_equal(np.array(img1), np.array(img2))
    # Verify non-trivial UI contrast (not a blank image)
    arr = np.array(img1)
    assert arr.std() > 20.0


def test_synthetic_screenshot_rejects_tiny_sizes() -> None:
    with pytest.raises(ValueError):
        generate_macos_ui_screenshot(32, 32)


def test_pointer_head_output_shapes_and_probabilities() -> None:
    mx.random.seed(42)
    head = CrossAttentionPointerHead(hidden_size=128, proj_dim=64)
    grid_h, grid_w = 10, 16
    n_vis = grid_h * grid_w

    vis = mx.random.normal((n_vis, 128))
    qry = mx.random.normal((1, 128))

    pred = head(vis, qry, grid_hw=(grid_h, grid_w))
    mx.eval(pred.probs, pred.best_index, pred.xy_norm)

    assert pred.probs.shape == (n_vis,)
    assert math.isclose(float(mx.sum(pred.probs)), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert 0 <= int(pred.best_index) < n_vis
    xy = np.array(pred.xy_norm)
    assert xy.shape == (2,)
    assert 0.0 <= xy[0] <= 1.0
    assert 0.0 <= xy[1] <= 1.0


def test_parse_resolution_and_percentile() -> None:
    assert parse_resolution("1280x800") == (1280, 800)
    assert parse_resolution(" 960X600 ") == (960, 600)
    with pytest.raises(ValueError):
        parse_resolution("1280")
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert math.isclose(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95), 48.0)


def test_markdown_report_rendering() -> None:
    hw = {"cpu": "Apple M4", "ram_gb": 16.0, "os": "macOS-26", "python": "3.12"}
    res = ModelBenchmarkResult(
        model_id="mlx-community/TestModel-0.8B-4bit",
        model_type="qwen3_5",
        hidden_size=1024,
        num_layers=24,
        load_time_s=1.25,
        weights_active_gb=0.63,
        rss_after_load_gb=0.95,
        processor_notes="max_pixels>=1024000",
        resolutions=[
            ResolutionResult(
                resolution="1280x800",
                width=1280,
                height=800,
                num_visual_tokens=1000,
                total_seq_len=1030,
                visual_grid="40x25",
                effective_px_per_token=32.0,
                preprocess_ms_p50=14.0,
                vision_ms_p50=65.0,
                llm_prefill_ms_p50=110.0,
                pointer_head_ms_p50=0.8,
                model_forward_ms_p50=175.8,
                e2e_single_pass_ms_p50=189.8,
                e2e_single_pass_ms_p95=195.0,
                peak_mlx_gb=0.98,
                rss_gb=1.15,
                runs_e2e_ms=[189.8],
            )
        ],
        decode_comparison=DecodeComparisonResult(
            resolution="1280x800",
            max_tokens=12,
            generated_tokens=12,
            total_ms_p50=340.0,
            prompt_tps=1200.0,
            generation_tps=95.0,
            single_pass_e2e_ms_p50=189.8,
            speedup_vs_autoregressive=1.79,
        ),
    )
    md = format_markdown_report(hw, [res])
    assert "TestModel-0.8B-4bit" in md
    assert "40x25" in md
    assert "1.79×" in md
