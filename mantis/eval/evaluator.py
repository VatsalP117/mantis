"""Unified GUI grounding evaluation harness for Mantis.

Evaluates any predictor `(PIL.Image, instruction) -> (x_norm, y_norm)` across our
three locked benchmarks:
- ScreenSpot-v2 (desktop/web text vs icon)
- ScreenSpot-Pro (high-res macOS/desktop pro apps)
- Everyday macOS 100 (held-out Slack, Chrome forms, Sheets, Finder, System Settings)

Reports overall in-box accuracy, slice-by-slice breakdown (element_type, app/domain,
and hard tags like `micro_target`, `icon_only`, `dense_grid`, `form_field`), mean
pixel miss distance, and p50/p95 inference latency (ms).
"""

from __future__ import annotations

import math
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from PIL import Image

from mantis.data.schema import GroundingRecord, decode_pil_image

PredictorFn = Callable[[Image.Image, str], tuple[float, float]]


@dataclass(frozen=True)
class SampleEvalOutcome:
    sample_id: str
    hit: bool
    pred_xy: tuple[float, float]
    target_bbox: tuple[float, float, float, float]
    l2_px: float
    latency_ms: float
    element_type: str
    app_or_domain: str
    tags: tuple[str, ...]


@dataclass
class SliceMetrics:
    count: int
    hits: int
    accuracy: float
    mean_l2_px: float


@dataclass
class BenchmarkEvalReport:
    benchmark_name: str
    total_samples: int
    overall_accuracy: float
    mean_l2_px: float
    latency_p50_ms: float
    latency_p95_ms: float
    by_element_type: dict[str, SliceMetrics] = field(default_factory=dict)
    by_app_or_domain: dict[str, SliceMetrics] = field(default_factory=dict)
    by_tag: dict[str, SliceMetrics] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _percentile(values: list[float], pct: float) -> float:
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


def _aggregate_slice(outcomes: Sequence[SampleEvalOutcome]) -> SliceMetrics:
    n = len(outcomes)
    if n == 0:
        return SliceMetrics(count=0, hits=0, accuracy=0.0, mean_l2_px=0.0)
    hits = sum(1 for o in outcomes if o.hit)
    mean_l2 = sum(o.l2_px for o in outcomes) / n
    return SliceMetrics(
        count=n,
        hits=hits,
        accuracy=round(hits / n, 4),
        mean_l2_px=round(mean_l2, 2),
    )


def evaluate_grounding_benchmark(
    benchmark_name: str,
    records: Sequence[GroundingRecord],
    predictor: PredictorFn,
) -> tuple[BenchmarkEvalReport, list[SampleEvalOutcome]]:
    """Run a grounding predictor over a frozen eval benchmark and compute slice metrics."""
    if not records:
        raise ValueError(f"Benchmark {benchmark_name!r} has 0 records")

    outcomes: list[SampleEvalOutcome] = []
    by_type: dict[str, list[SampleEvalOutcome]] = defaultdict(list)
    by_app: dict[str, list[SampleEvalOutcome]] = defaultdict(list)
    by_tag: dict[str, list[SampleEvalOutcome]] = defaultdict(list)

    for rec in records:
        if rec.image_bytes is None:
            raise ValueError(f"Eval record {rec.sample_id} missing embedded image_bytes")
        img = decode_pil_image(rec.image_bytes)

        t0 = time.perf_counter()
        px, py = predictor(img, rec.instruction)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        x1, y1, x2, y2 = rec.bbox_norm
        hit = (x1 <= px <= x2) and (y1 <= py <= y2)
        dx_px = (px - rec.point_norm[0]) * rec.width
        dy_px = (py - rec.point_norm[1]) * rec.height
        l2_px = math.hypot(dx_px, dy_px)

        outcome = SampleEvalOutcome(
            sample_id=rec.sample_id,
            hit=hit,
            pred_xy=(float(px), float(py)),
            target_bbox=rec.bbox_norm,
            l2_px=l2_px,
            latency_ms=latency_ms,
            element_type=rec.element_type,
            app_or_domain=rec.app_or_domain,
            tags=rec.tags,
        )
        outcomes.append(outcome)
        by_type[rec.element_type].append(outcome)
        by_app[rec.app_or_domain].append(outcome)
        for tag in rec.tags:
            by_tag[tag].append(outcome)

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


def format_eval_report_markdown(report: BenchmarkEvalReport) -> str:
    """Render a clean markdown summary table for one benchmark evaluation run."""
    lines = [
        f"### Benchmark: `{report.benchmark_name}` (`n={report.total_samples}`)",
        "",
        f"- **Overall In-Box Accuracy:** `{report.overall_accuracy * 100:.1f}%` · **Mean L2 Error:** `{report.mean_l2_px:.1f} px`",
        f"- **Latency:** p50 `{report.latency_p50_ms:.2f} ms` · p95 `{report.latency_p95_ms:.2f} ms`",
        "",
        "| Slice | Count | In-Box Acc | Mean L2 (px) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for name, sl in report.by_element_type.items():
        lines.append(f"| type:`{name}` | {sl.count} | {sl.accuracy * 100:.1f}% | {sl.mean_l2_px:.1f} |")
    for name, sl in report.by_app_or_domain.items():
        lines.append(f"| app:`{name}` | {sl.count} | {sl.accuracy * 100:.1f}% | {sl.mean_l2_px:.1f} |")
    lines.append("")
    return "\n".join(lines)
