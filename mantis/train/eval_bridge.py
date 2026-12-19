"""Evaluation bridge connecting MantisPointerModel to Phase 3's locked eval harness.

Provides both:
- `build_model_predictor`: single-image `PredictorFn` compatible with `evaluate_grounding_benchmark`.
- `evaluate_model_on_records`: batched GPU/CPU evaluator producing the exact same
  `BenchmarkEvalReport` and `SampleEvalOutcome` metrics (in-box accuracy, L2 px,
  slice breakdowns by element_type/app/tag, and latency p50/p95) ~10x faster on Colab.
"""

from __future__ import annotations

import math
import statistics
import time
from collections import defaultdict
from typing import Literal, Sequence

import torch
from PIL import Image

from mantis.data.hygiene import resize_image_for_mantis
from mantis.data.schema import GroundingRecord, decode_pil_image
from mantis.data.torch_dataset import MantisDataCollator
from mantis.data.zoom_crop import compute_zoom_crop_box, map_crop_norm_to_full_norm
from mantis.eval.evaluator import (
    BenchmarkEvalReport,
    PredictorFn,
    SampleEvalOutcome,
    _aggregate_slice,
    _percentile,
)
from mantis.model.mantis_model import MantisPointerModel

CoordMode = Literal["local", "soft", "argmax"]


def _select_xy(output: object, coord_mode: CoordMode) -> torch.Tensor:
    if coord_mode == "local":
        return output.xy_local  # type: ignore[attr-defined]
    if coord_mode == "soft":
        return output.xy_soft  # type: ignore[attr-defined]
    if coord_mode == "argmax":
        return output.xy_argmax  # type: ignore[attr-defined]
    raise ValueError(f"Unsupported coord_mode: {coord_mode!r}")


def _autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None):
    if device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16):
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return torch.amp.autocast(device_type="cpu", enabled=False)


def build_model_predictor(
    model: MantisPointerModel,
    collator: MantisDataCollator,
    *,
    device: torch.device,
    coord_mode: CoordMode = "local",
    amp_dtype: torch.dtype | None = None,
    local_window_radius: int = 1,
) -> PredictorFn:
    """Wrap MantisPointerModel as a single-sample `(PIL.Image, str) -> (x, y)` predictor."""

    def _predict(image: Image.Image, instruction: str) -> tuple[float, float]:
        was_training = model.training
        model.eval()
        item = {
            "sample_id": "eval_single",
            "image": image,
            "instruction": instruction,
            "bbox_norm": (0.0, 0.0, 1.0, 1.0),
            "point_norm": (0.5, 0.5),
            "image_size": (image.width, image.height),
        }
        batch = collator([item])
        with torch.no_grad(), _autocast_ctx(device, amp_dtype):
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                pixel_values=batch["pixel_values"].to(device),
                image_grid_thw=batch["image_grid_thw"].to(device),
                mm_token_type_ids=batch["mm_token_type_ids"].to(device)
                if "mm_token_type_ids" in batch
                else None,
                local_window_radius=local_window_radius,
            )
        xy = _select_xy(out, coord_mode)[0].detach().cpu()
        if was_training:
            model.train()
        return float(xy[0].item()), float(xy[1].item())

    return _predict


@torch.no_grad()
def evaluate_model_on_records(
    benchmark_name: str,
    records: Sequence[GroundingRecord],
    *,
    model: MantisPointerModel,
    collator: MantisDataCollator,
    device: torch.device,
    batch_size: int = 8,
    coord_mode: CoordMode = "local",
    amp_dtype: torch.dtype | None = None,
    local_window_radius: int = 1,
) -> tuple[BenchmarkEvalReport, list[SampleEvalOutcome]]:
    """Run batched single-pass inference over frozen eval records and build BenchmarkEvalReport."""
    if not records:
        raise ValueError(f"Benchmark {benchmark_name!r} has 0 records")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    was_training = model.training
    model.eval()

    outcomes: list[SampleEvalOutcome] = []
    by_type: dict[str, list[SampleEvalOutcome]] = defaultdict(list)
    by_app: dict[str, list[SampleEvalOutcome]] = defaultdict(list)
    by_tag: dict[str, list[SampleEvalOutcome]] = defaultdict(list)

    try:
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            items: list[dict[str, object]] = []
            for rec in chunk:
                if rec.image_bytes is None:
                    raise ValueError(f"Eval record {rec.sample_id} missing embedded image_bytes")
                img = decode_pil_image(rec.image_bytes)
                items.append(
                    {
                        "sample_id": rec.sample_id,
                        "image": img,
                        "instruction": rec.instruction,
                        "bbox_norm": rec.bbox_norm,
                        "point_norm": rec.point_norm,
                        "image_size": (img.width, img.height),
                    }
                )

            t0 = time.perf_counter()
            batch = collator(items)
            with _autocast_ctx(device, amp_dtype):
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    pixel_values=batch["pixel_values"].to(device),
                    image_grid_thw=batch["image_grid_thw"].to(device),
                    mm_token_type_ids=batch["mm_token_type_ids"].to(device)
                    if "mm_token_type_ids" in batch
                    else None,
                    local_window_radius=local_window_radius,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_ms = (time.perf_counter() - t0) * 1000.0
            per_sample_ms = batch_ms / len(chunk)

            preds = _select_xy(out, coord_mode).detach().cpu()
            for idx, rec in enumerate(chunk):
                px = float(preds[idx, 0].item())
                py = float(preds[idx, 1].item())
                x1, y1, x2, y2 = rec.bbox_norm
                hit = (x1 <= px <= x2) and (y1 <= py <= y2)
                dx_px = (px - rec.point_norm[0]) * rec.width
                dy_px = (py - rec.point_norm[1]) * rec.height
                l2_px = math.hypot(dx_px, dy_px)

                outcome = SampleEvalOutcome(
                    sample_id=rec.sample_id,
                    hit=hit,
                    pred_xy=(px, py),
                    target_bbox=rec.bbox_norm,
                    l2_px=l2_px,
                    latency_ms=per_sample_ms,
                    element_type=rec.element_type,
                    app_or_domain=rec.app_or_domain,
                    tags=rec.tags,
                )
                outcomes.append(outcome)
                by_type[rec.element_type].append(outcome)
                by_app[rec.app_or_domain].append(outcome)
                for tag in rec.tags:
                    by_tag[tag].append(outcome)
    finally:
        if was_training:
            model.train()

    overall = _aggregate_slice(outcomes)
    latencies = [o.latency_ms for o in outcomes]
    report = BenchmarkEvalReport(
        benchmark_name=benchmark_name,
        total_samples=overall.count,
        overall_accuracy=overall.accuracy,
        mean_l2_px=overall.mean_l2_px,
        latency_p50_ms=round(statistics.median(latencies), 2),
        latency_p95_ms=round(_percentile(latencies, 95), 2),
        by_element_type={k: _aggregate_slice(v) for k, v in sorted(by_type.items())},
        by_app_or_domain={k: _aggregate_slice(v) for k, v in sorted(by_app.items())},
        by_tag={k: _aggregate_slice(v) for k, v in sorted(by_tag.items())},
    )
    return report, outcomes


@torch.no_grad()
def evaluate_model_2stage_on_records(
    benchmark_name: str,
    records: Sequence[GroundingRecord],
    *,
    model: MantisPointerModel,
    collator: MantisDataCollator,
    device: torch.device,
    batch_size: int = 8,
    coord_mode: CoordMode = "local",
    amp_dtype: torch.dtype | None = None,
    local_window_radius: int = 1,
    stage1_max_width: int = 640,
    stage1_max_height: int = 400,
    crop_size_px: int = 384,
    crop_min_fraction: float = 0.30,
    crop_max_fraction: float = 0.65,
) -> tuple[BenchmarkEvalReport, list[SampleEvalOutcome]]:
    """Run batched 2-stage coarse-to-fine zoom evaluation on native/high-res eval records.

    Stage 1 resizes each full image to `<= 640x400`, predicts coarse `(x1, y1)`, crops
    a crisp native-resolution region around `(x1, y1)` using `compute_zoom_crop_box`,
    resizes the crop to `<= 384x384`, runs Stage 2, and maps coordinates back to full image.
    """
    if not records:
        raise ValueError(f"Benchmark {benchmark_name!r} has 0 records")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    was_training = model.training
    model.eval()

    outcomes: list[SampleEvalOutcome] = []
    by_type: dict[str, list[SampleEvalOutcome]] = defaultdict(list)
    by_app: dict[str, list[SampleEvalOutcome]] = defaultdict(list)
    by_tag: dict[str, list[SampleEvalOutcome]] = defaultdict(list)

    try:
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            native_imgs: list[Image.Image] = []
            s1_items: list[dict[str, object]] = []
            for rec in chunk:
                if rec.image_bytes is None:
                    raise ValueError(f"Eval record {rec.sample_id} missing embedded image_bytes")
                native = decode_pil_image(rec.image_bytes)
                native_imgs.append(native)
                s1_img = resize_image_for_mantis(
                    native, max_width=stage1_max_width, max_height=stage1_max_height, stride=32
                )
                s1_items.append(
                    {
                        "sample_id": rec.sample_id,
                        "image": s1_img,
                        "instruction": rec.instruction,
                        "bbox_norm": rec.bbox_norm,
                        "point_norm": rec.point_norm,
                        "image_size": (s1_img.width, s1_img.height),
                    }
                )

            t0 = time.perf_counter()
            b1 = collator(s1_items)
            with _autocast_ctx(device, amp_dtype):
                out1 = model(
                    input_ids=b1["input_ids"].to(device),
                    attention_mask=b1["attention_mask"].to(device),
                    pixel_values=b1["pixel_values"].to(device),
                    image_grid_thw=b1["image_grid_thw"].to(device),
                    mm_token_type_ids=b1["mm_token_type_ids"].to(device)
                    if "mm_token_type_ids" in b1
                    else None,
                    local_window_radius=local_window_radius,
                )
            preds1 = _select_xy(out1, coord_mode).detach().cpu()

            crop_boxes: list[tuple[int, int, int, int]] = []
            s2_items: list[dict[str, object]] = []
            for idx, (rec, native) in enumerate(zip(chunk, native_imgs)):
                xy1 = (float(preds1[idx, 0].item()), float(preds1[idx, 1].item()))
                cbox = compute_zoom_crop_box(
                    native.width,
                    native.height,
                    xy1,
                    crop_size_px=crop_size_px,
                    min_fraction=crop_min_fraction,
                    max_fraction=crop_max_fraction,
                )
                crop_boxes.append(cbox)
                crop_img = resize_image_for_mantis(
                    native.crop(cbox), max_width=crop_size_px, max_height=crop_size_px, stride=32
                )
                s2_items.append(
                    {
                        "sample_id": f"{rec.sample_id}_s2",
                        "image": crop_img,
                        "instruction": rec.instruction,
                        "bbox_norm": rec.bbox_norm,
                        "point_norm": rec.point_norm,
                        "image_size": (crop_img.width, crop_img.height),
                    }
                )

            b2 = collator(s2_items)
            with _autocast_ctx(device, amp_dtype):
                out2 = model(
                    input_ids=b2["input_ids"].to(device),
                    attention_mask=b2["attention_mask"].to(device),
                    pixel_values=b2["pixel_values"].to(device),
                    image_grid_thw=b2["image_grid_thw"].to(device),
                    mm_token_type_ids=b2["mm_token_type_ids"].to(device)
                    if "mm_token_type_ids" in b2
                    else None,
                    local_window_radius=local_window_radius,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_ms = (time.perf_counter() - t0) * 1000.0
            per_sample_ms = batch_ms / len(chunk)

            preds2 = _select_xy(out2, coord_mode).detach().cpu()
            for idx, (rec, native, cbox) in enumerate(zip(chunk, native_imgs, crop_boxes)):
                xy2_crop = (float(preds2[idx, 0].item()), float(preds2[idx, 1].item()))
                px, py = map_crop_norm_to_full_norm(xy2_crop, cbox, (native.width, native.height))
                x1, y1, x2, y2 = rec.bbox_norm
                hit = (x1 <= px <= x2) and (y1 <= py <= y2)
                dx_px = (px - rec.point_norm[0]) * rec.width
                dy_px = (py - rec.point_norm[1]) * rec.height
                l2_px = math.hypot(dx_px, dy_px)

                outcome = SampleEvalOutcome(
                    sample_id=rec.sample_id,
                    hit=hit,
                    pred_xy=(px, py),
                    target_bbox=rec.bbox_norm,
                    l2_px=l2_px,
                    latency_ms=per_sample_ms,
                    element_type=rec.element_type,
                    app_or_domain=rec.app_or_domain,
                    tags=rec.tags,
                )
                outcomes.append(outcome)
                by_type[rec.element_type].append(outcome)
                by_app[rec.app_or_domain].append(outcome)
                for tag in rec.tags:
                    by_tag[tag].append(outcome)
    finally:
        if was_training:
            model.train()

    overall = _aggregate_slice(outcomes)
    latencies = [o.latency_ms for o in outcomes]
    report = BenchmarkEvalReport(
        benchmark_name=benchmark_name,
        total_samples=overall.count,
        overall_accuracy=overall.accuracy,
        mean_l2_px=overall.mean_l2_px,
        latency_p50_ms=round(statistics.median(latencies), 2),
        latency_p95_ms=round(_percentile(latencies, 95), 2),
        by_element_type={k: _aggregate_slice(v) for k, v in sorted(by_type.items())},
        by_app_or_domain={k: _aggregate_slice(v) for k, v in sorted(by_app.items())},
        by_tag={k: _aggregate_slice(v) for k, v in sorted(by_tag.items())},
    )
    return report, outcomes
