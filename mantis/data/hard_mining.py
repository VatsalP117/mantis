"""Offline hard-example mining for Mantis v3 continuation training (Phase 8 Pillar 2).

Uses a converged checkpoint (e.g. `mantis_v2_final/best`) to score candidate training
records in fast batched inference (`bf16` on L4) and re-weight them without touching
discrete-patch RLVR:

- `noisy_drop`: suspected mislabeled/corrupted boxes (miss + huge L2 error > 200px AND
  huge box area > 40% or empty/degenerate instruction) -> dropped (0x).
- `hard_miss`: outside GT bbox by > `near_miss_px` -> upsampled 3x for icons/micro-targets,
  2x for other elements.
- `near_miss`: outside GT bbox by <= `near_miss_px` (1-2 patch borderline offset, highest
  leverage for Smooth-L1 sub-patch precision) -> upsampled 3x for icons/micro, 2x otherwise.
- `easy_hit`: inside GT bbox -> replay-anchor sources (`showui_desktop`, `os_atlas`,
  `playwright_synth`) kept at 1x to guard Everyday macOS 100; high-volume sources subsampled
  at `easy_keep_prob` as anti-forgetting regularization.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader

from mantis.data.schema import GroundingRecord
from mantis.data.torch_dataset import MantisDataCollator, ParquetGroundingDataset
from mantis.model.mantis_model import MantisPointerModel


@dataclass(frozen=True)
class HardMiningConfig:
    """Bucket thresholds and sampling multipliers for v2 -> v3 offline hard-example mining."""

    near_miss_px: float = 36.0
    noisy_l2_px: float = 200.0
    noisy_box_area_frac: float = 0.40
    hard_icon_mult: int = 3
    hard_other_mult: int = 2
    near_icon_mult: int = 3
    near_other_mult: int = 2
    easy_keep_prob: float = 0.50
    replay_anchor_sources: tuple[str, ...] = (
        "showui_desktop",
        "os_atlas",
        "playwright_synth",
    )
    seed: int = 42


@dataclass(frozen=True)
class MinedSampleScore:
    """Single-sample v2 inference outcome used for bucket assignment."""

    index: int
    sample_id: str
    source: str
    element_type: str
    is_icon_or_micro: bool
    hit: bool
    l2_px: float
    box_dist_px: float
    box_area_frac: float
    bucket: str  # easy_hit | near_miss | hard_miss | noisy_drop


@dataclass
class HardMiningReport:
    """Summary audit emitted alongside mined Parquet shards."""

    total_scored: int
    total_output: int
    v2_overall_hit_rate: float
    v2_icon_hit_rate: float
    v2_micro_hit_rate: float
    bucket_counts: dict[str, int]
    output_by_source: dict[str, int]
    output_by_bucket: dict[str, int]
    output_by_element_type: dict[str, int]
    v2_hit_rate_by_source: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_box_edge_distance_px(
    pred_xy: tuple[float, float],
    bbox_norm: tuple[float, float, float, float],
    width: int,
    height: int,
) -> float:
    """Euclidean pixel distance from `pred_xy` to the nearest point inside `bbox_norm` (0 if hit)."""
    px, py = pred_xy
    x1, y1, x2, y2 = bbox_norm
    dx_norm = 0.0 if x1 <= px <= x2 else (x1 - px if px < x1 else px - x2)
    dy_norm = 0.0 if y1 <= py <= y2 else (y1 - py if py < y1 else py - y2)
    return math.hypot(dx_norm * float(width), dy_norm * float(height))


def classify_mined_sample(
    rec: GroundingRecord,
    pred_xy: tuple[float, float],
    *,
    index: int,
    config: HardMiningConfig | None = None,
) -> MinedSampleScore:
    """Assign one candidate training record to `easy_hit`, `near_miss`, `hard_miss`, or `noisy_drop`."""
    cfg = config or HardMiningConfig()
    px, py = float(pred_xy[0]), float(pred_xy[1])
    x1, y1, x2, y2 = rec.bbox_norm
    hit = (x1 <= px <= x2) and (y1 <= py <= y2)
    dx_px = (px - rec.point_norm[0]) * float(rec.width)
    dy_px = (py - rec.point_norm[1]) * float(rec.height)
    l2_px = math.hypot(dx_px, dy_px)
    box_dist_px = 0.0 if hit else compute_box_edge_distance_px((px, py), rec.bbox_norm, rec.width, rec.height)
    box_area_frac = max(0.0, (x2 - x1) * (y2 - y1))
    is_icon_or_micro = (rec.element_type == "icon") or ("micro_target" in rec.tags)
    instr_empty = len(rec.instruction.strip()) < 2

    if hit:
        bucket = "easy_hit"
    elif instr_empty or (l2_px > cfg.noisy_l2_px and box_area_frac > cfg.noisy_box_area_frac):
        bucket = "noisy_drop"
    elif box_dist_px <= cfg.near_miss_px:
        bucket = "near_miss"
    else:
        bucket = "hard_miss"

    return MinedSampleScore(
        index=index,
        sample_id=rec.sample_id,
        source=rec.source,
        element_type=rec.element_type,
        is_icon_or_micro=is_icon_or_micro,
        hit=hit,
        l2_px=round(l2_px, 2),
        box_dist_px=round(box_dist_px, 2),
        box_area_frac=round(box_area_frac, 4),
        bucket=bucket,
    )


def resample_records_from_scores(
    records: Sequence[GroundingRecord],
    scores: Sequence[MinedSampleScore],
    *,
    config: HardMiningConfig | None = None,
) -> tuple[list[GroundingRecord], HardMiningReport]:
    """Re-weight candidate records according to `scores` and emit an auditable HardMiningReport."""
    if len(records) != len(scores):
        raise ValueError(f"records ({len(records)}) and scores ({len(scores)}) length mismatch")
    cfg = config or HardMiningConfig()
    rng = random.Random(cfg.seed)
    anchor_sources = set(cfg.replay_anchor_sources)

    bucket_counts: Counter[str] = Counter()
    output_by_source: Counter[str] = Counter()
    output_by_bucket: Counter[str] = Counter()
    output_by_el: Counter[str] = Counter()
    src_hits: Counter[str] = Counter()
    src_totals: Counter[str] = Counter()

    icon_hits = 0
    icon_total = 0
    micro_hits = 0
    micro_total = 0
    overall_hits = 0

    selected: list[GroundingRecord] = []

    for rec, sc in zip(records, scores):
        bucket_counts[sc.bucket] += 1
        src_totals[rec.source] += 1
        if sc.hit:
            overall_hits += 1
            src_hits[rec.source] += 1
        if rec.element_type == "icon":
            icon_total += 1
            if sc.hit:
                icon_hits += 1
        if "micro_target" in rec.tags:
            micro_total += 1
            if sc.hit:
                micro_hits += 1

        if sc.bucket == "noisy_drop":
            mult = 0
        elif sc.bucket == "hard_miss":
            mult = cfg.hard_icon_mult if sc.is_icon_or_micro else cfg.hard_other_mult
        elif sc.bucket == "near_miss":
            mult = cfg.near_icon_mult if sc.is_icon_or_micro else cfg.near_other_mult
        else:  # easy_hit
            if rec.source in anchor_sources:
                mult = 1
            else:
                mult = 1 if rng.random() < cfg.easy_keep_prob else 0

        for _ in range(mult):
            selected.append(rec)
            output_by_source[rec.source] += 1
            output_by_bucket[sc.bucket] += 1
            output_by_el[rec.element_type] += 1

    rng.shuffle(selected)

    n = max(1, len(scores))
    hit_by_src = {
        src: round(src_hits[src] / max(1, tot), 4) for src, tot in sorted(src_totals.items())
    }
    report = HardMiningReport(
        total_scored=len(scores),
        total_output=len(selected),
        v2_overall_hit_rate=round(overall_hits / n, 4),
        v2_icon_hit_rate=round(icon_hits / max(1, icon_total), 4),
        v2_micro_hit_rate=round(micro_hits / max(1, micro_total), 4),
        bucket_counts=dict(sorted(bucket_counts.items())),
        output_by_source=dict(sorted(output_by_source.items())),
        output_by_bucket=dict(sorted(output_by_bucket.items())),
        output_by_element_type=dict(sorted(output_by_el.items())),
        v2_hit_rate_by_source=hit_by_src,
    )
    return selected, report


@torch.no_grad()
def score_dataset_with_model(
    dataset: ParquetGroundingDataset,
    *,
    model: MantisPointerModel,
    collator: MantisDataCollator,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    local_window_radius: int = 1,
    config: HardMiningConfig | None = None,
    log_every_batches: int = 100,
) -> list[MinedSampleScore]:
    """Run fast batched single-pass inference over `dataset` and classify every sample."""
    cfg = config or HardMiningConfig()
    was_training = model.training
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    autocast_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    scores: list[MinedSampleScore] = []
    seen = 0
    total = len(dataset)

    try:
        for batch_idx, batch in enumerate(loader, start=1):
            with torch.amp.autocast(
                device_type="cuda" if autocast_enabled else "cpu",
                dtype=amp_dtype if autocast_enabled else torch.float32,
                enabled=autocast_enabled,
            ):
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
            preds = out.xy_local.detach().cpu()
            bsz = preds.shape[0]
            for i in range(bsz):
                idx = seen + i
                rec = dataset.records[idx]
                px = float(preds[i, 0].item())
                py = float(preds[i, 1].item())
                scores.append(classify_mined_sample(rec, (px, py), index=idx, config=cfg))
            seen += bsz

            if log_every_batches > 0 and (batch_idx % log_every_batches == 0 or seen == total):
                hits_so_far = sum(1 for s in scores if s.hit)
                print(
                    f"[mine] scored {seen}/{total} ({100.0 * seen / max(1, total):.1f}%) | "
                    f"v2_hit_rate={100.0 * hits_so_far / max(1, seen):.1f}%",
                    flush=True,
                )
    finally:
        if was_training:
            model.train()

    return scores
