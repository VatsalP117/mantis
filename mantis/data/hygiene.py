"""Grounding data hygiene, Retina coordinate normalization, PII scrubbing, and resizing.

Prevents the classic GUI grounding dataset bugs:
- Mixing [x, y, w, h] vs [x1, y1, x2, y2] vs [0, 1000] vs pixel coordinates
- macOS Retina 2x physical-pixel vs logical-point mismatch & multi-monitor offsets
- Degenerate boxes (zero-area, inverted, sub-4px noise, >85% full-screen containers)
- Aspect-ratio distortion when resizing images to Qwen3.5's 32px-aligned patch grid
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

from PIL import Image

from mantis.data.schema import (
    GroundingRecord,
    compute_image_dhash,
    compute_image_sha256,
    encode_pil_png,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_WHITESPACE_RE = re.compile(r"\s+")


def xywh_px_to_norm(
    x: float,
    y: float,
    w: float,
    h: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert pixel [x, y, w, h] (ScreenSpot / AX style) to normalized (x1, y1, x2, y2)."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image size {image_width}x{image_height}")
    return (
        x / image_width,
        y / image_height,
        (x + w) / image_width,
        (y + h) / image_height,
    )


def xyxy_px_to_norm(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert pixel [x1, y1, x2, y2] to normalized (x1, y1, x2, y2)."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image size {image_width}x{image_height}")
    return (x1 / image_width, y1 / image_height, x2 / image_width, y2 / image_height)


def xyxy_1000_to_norm(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float, float, float]:
    """Convert [0, 1000]-scaled coordinates (OS-Atlas / Qwen-VL style) to [0, 1]."""
    return (x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0)


def macos_logical_pt_to_norm(
    ax_x: float,
    ax_y: float,
    ax_w: float,
    ax_h: float,
    *,
    capture_origin_pt: tuple[float, float],
    capture_size_pt: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Convert macOS AXUIElement logical-point rect to capture-normalized [0, 1] bbox.

    Both AXUIElement frames and CGWindowList/CGDisplay bounds are reported in macOS
    logical points (top-left origin of primary display). Normalizing in logical point
    space before any Retina 2x pixel scaling makes coordinates invariant to 1x vs 2x
    Retina backing scale factors and handles secondary displays with non-zero origins.
    """
    ox, oy = capture_origin_pt
    cw, ch = capture_size_pt
    if cw <= 0 or ch <= 0:
        raise ValueError(f"Invalid capture logical size: {capture_size_pt}")
    rel_x1 = (ax_x - ox) / cw
    rel_y1 = (ax_y - oy) / ch
    rel_x2 = (ax_x + ax_w - ox) / cw
    rel_y2 = (ax_y + ax_h - oy) / ch
    return (rel_x1, rel_y1, rel_x2, rel_y2)


def scrub_pii_text(text: str) -> str:
    """Replace emails, phone numbers, and card-like numbers with safe placeholders."""
    cleaned = _EMAIL_RE.sub("<EMAIL>", text)
    cleaned = _CARD_RE.sub("<NUMBER>", cleaned)
    cleaned = _PHONE_RE.sub("<PHONE>", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def compute_aligned_dimensions(
    width: int,
    height: int,
    *,
    max_width: int = 640,
    max_height: int = 400,
    stride: int = 32,
) -> tuple[int, int]:
    """Compute stride-aligned (W, H) preserving aspect ratio within (max_width, max_height).

    Qwen3.5-0.8B uses patch_size=16 and spatial_merge_size=2 -> 32 px/token stride.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid dimensions: {width}x{height}")
    scale = min(max_width / width, max_height / height, 1.0)
    new_w = max(stride, int(round((width * scale) / stride)) * stride)
    new_h = max(stride, int(round((height * scale) / stride)) * stride)
    new_w = min(new_w, (max_width // stride) * stride)
    new_h = min(new_h, (max_height // stride) * stride)
    return new_w, new_h


def resize_image_for_mantis(
    image: Image.Image,
    *,
    max_width: int = 640,
    max_height: int = 400,
    stride: int = 32,
) -> Image.Image:
    """Resize PIL image to stride-aligned Mantis operating dimensions."""
    new_w, new_h = compute_aligned_dimensions(
        image.width,
        image.height,
        max_width=max_width,
        max_height=max_height,
        stride=stride,
    )
    if (new_w, new_h) == image.size:
        return image.convert("RGB")
    return image.convert("RGB").resize((new_w, new_h), Image.Resampling.BICUBIC)


@dataclass
class HygieneConfig:
    """Thresholds for filtering noisy GUI grounding samples."""

    min_box_px: float = 4.0
    max_area_frac: float = 0.85
    min_instruction_chars: int = 2
    max_instruction_chars: int = 240
    micro_target_px: float = 24.0
    scrub_pii: bool = True
    clamp_margin: float = 0.02  # reject boxes completely outside [-margin, 1+margin]


@dataclass
class HygieneStats:
    """Rejection counters for transparent data-quality reporting."""

    total_seen: int = 0
    kept: int = 0
    rejected_by_reason: dict[str, int] = field(default_factory=dict)

    def record_rejection(self, reason: str) -> None:
        self.rejected_by_reason[reason] = self.rejected_by_reason.get(reason, 0) + 1


def validate_and_clean_record(
    record: GroundingRecord,
    *,
    config: HygieneConfig | None = None,
) -> tuple[GroundingRecord | None, str | None]:
    """Validate and clean a single GroundingRecord.

    Returns (cleaned_record, None) when valid, or (None, rejection_reason) when invalid.
    """
    cfg = config or HygieneConfig()

    if record.width < 32 or record.height < 32:
        return None, "tiny_image"

    instr = scrub_pii_text(record.instruction) if cfg.scrub_pii else _WHITESPACE_RE.sub(" ", record.instruction).strip()
    if len(instr) < cfg.min_instruction_chars:
        return None, "empty_instruction"
    if len(instr) > cfg.max_instruction_chars:
        instr = instr[: cfg.max_instruction_chars].rstrip()

    x1, y1, x2, y2 = record.bbox_norm
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None, "non_finite_bbox"

    # Reject boxes completely outside the viewport beyond a small tolerance
    if x2 < -cfg.clamp_margin or y2 < -cfg.clamp_margin or x1 > 1.0 + cfg.clamp_margin or y1 > 1.0 + cfg.clamp_margin:
        return None, "offscreen_bbox"

    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))

    if x2 <= x1 or y2 <= y1:
        return None, "inverted_or_zero_bbox"

    bw_px = (x2 - x1) * record.width
    bh_px = (y2 - y1) * record.height
    if bw_px < cfg.min_box_px or bh_px < cfg.min_box_px:
        return None, "subpixel_or_tiny_bbox"

    area_frac = (x2 - x1) * (y2 - y1)
    if area_frac > cfg.max_area_frac:
        return None, "oversized_container_bbox"

    px, py = record.point_norm
    if not (math.isfinite(px) and math.isfinite(py)) or not (x1 <= px <= x2 and y1 <= py <= y2):
        px = (x1 + x2) * 0.5
        py = (y1 + y2) * 0.5

    tags = list(record.tags)
    # Evaluate micro-target (<24pt) on canonical 960x600 logical desktop scale so the
    # tag stays invariant whether images are stored at 640x384, 960x600, or 1440x900.
    logical_w = (x2 - x1) * 960.0
    logical_h = (y2 - y1) * 600.0
    if (
        min(logical_w, logical_h) < cfg.micro_target_px
        or (logical_w * logical_h) < cfg.micro_target_px**2
    ) and "micro_target" not in tags:
        tags.append("micro_target")
    if record.element_type == "icon" and "icon_only" not in tags:
        tags.append("icon_only")

    raw_label = scrub_pii_text(record.raw_label) if cfg.scrub_pii else record.raw_label.strip()

    cleaned = replace(
        record,
        instruction=instr,
        raw_label=raw_label,
        bbox_norm=(x1, y1, x2, y2),
        point_norm=(px, py),
        tags=tuple(dict.fromkeys(tags)),
    )
    return cleaned, None


def filter_records_with_hygiene(
    records: Iterable[GroundingRecord],
    *,
    config: HygieneConfig | None = None,
) -> tuple[list[GroundingRecord], HygieneStats]:
    """Apply hygiene validation to an iterable of records and collect rejection stats."""
    stats = HygieneStats()
    kept: list[GroundingRecord] = []
    for rec in records:
        stats.total_seen += 1
        cleaned, reason = validate_and_clean_record(rec, config=config)
        if cleaned is None:
            stats.record_rejection(reason or "unknown")
        else:
            kept.append(cleaned)
            stats.kept += 1
    return kept, stats


def finalize_record_with_image(
    record: GroundingRecord,
    image: Image.Image,
    *,
    max_width: int | None = None,
    max_height: int | None = None,
    stride: int = 32,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
) -> GroundingRecord:
    """Optionally resize PIL image, compute SHA-256 + dHash, and attach PNG bytes or disk path.

    When `image_store_dir` is provided, writes the lossless PNG once under
    `image_store_dir/<sha[:2]>/<sha>.png` (content-addressed deduplication) and
    leaves `image_bytes=None` so 100k+ sample corpora stay tiny in Parquet & RAM.
    """
    img = image.convert("RGB")
    if max_width is not None and max_height is not None:
        img = resize_image_for_mantis(img, max_width=max_width, max_height=max_height, stride=stride)
    png_bytes = encode_pil_png(img)
    sha256 = compute_image_sha256(png_bytes)
    dhash = compute_image_dhash(img)

    if image_store_dir is not None:
        bucket = image_store_dir / sha256[:2]
        bucket.mkdir(parents=True, exist_ok=True)
        img_file = bucket / f"{sha256}.png"
        if not img_file.exists():
            img_file.write_bytes(png_bytes)
        if image_path_base is not None:
            stored_path = str(img_file.relative_to(image_path_base))
        else:
            stored_path = str(img_file)
        return replace(
            record,
            width=img.width,
            height=img.height,
            image_sha256=sha256,
            image_dhash=dhash,
            image_path=stored_path,
            image_bytes=None,
        )

    return replace(
        record,
        width=img.width,
        height=img.height,
        image_sha256=sha256,
        image_dhash=dhash,
        image_bytes=png_bytes,
    )
