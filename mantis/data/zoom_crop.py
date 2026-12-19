"""Native-resolution multi-scale zoom-crop augmentation for Mantis Stage-2 refinement.

Generates crisp native-resolution `384x384` (12x12 visual tokens) training crops
around ground-truth UI targets with randomized center jitter so Mantis learns:
1. Full-screen localization at `640x400` (Stage 1, ~245 ms on M4 Air), AND
2. Fine-grained local refinement inside a cropped Retina/2K/4K view (Stage 2,
   ~145 ms extra), even when Stage 1's coarse estimate is off by 40-120 px.

The crop geometry intentionally mirrors `mantis.mlx.runtime.compute_zoom_crop_box`
for exact training-inference parity.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from PIL import Image

from mantis.data.hygiene import (
    HygieneConfig,
    resize_image_for_mantis,
    validate_and_clean_record,
)
from mantis.data.schema import GroundingRecord


@dataclass(frozen=True)
class ZoomCropConfig:
    """Geometry and hygiene controls for Stage-2 zoom-crop training samples."""

    crop_size_px: int = 384
    min_fraction: float = 0.22
    max_fraction: float = 0.58
    center_jitter_fraction: float = 0.32  # +/- 32% of crop span around GT center
    min_source_width: int = 640
    min_source_height: int = 400
    min_visible_fraction: float = 0.75  # require >=75% of target box inside crop
    max_target_area_frac: float = 0.65  # skip if target fills >65% of cropped view
    stride: int = 32


def compute_zoom_crop_box(
    image_width: int,
    image_height: int,
    center_norm: tuple[float, float],
    *,
    crop_size_px: int = 384,
    min_fraction: float = 0.30,
    max_fraction: float = 0.65,
) -> tuple[int, int, int, int]:
    """Compute a clamped native-resolution crop box `(x1, y1, x2, y2)` around `center_norm`.

    Shared pure-Python implementation used by both PyTorch 2-stage eval (Colab)
    and Apple Silicon MLX Stage-2 inference (M4 Air) for 100% parity.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image size: {image_width}x{image_height}")

    cx = min(max(float(center_norm[0]), 0.0), 1.0) * image_width
    cy = min(max(float(center_norm[1]), 0.0), 1.0) * image_height

    raw_w = max(float(crop_size_px), image_width * min_fraction)
    raw_h = max(float(crop_size_px), image_height * min_fraction)
    crop_w = int(round(min(raw_w, image_width * max_fraction)))
    crop_h = int(round(min(raw_h, image_height * max_fraction)))
    crop_w = max(64, min(crop_w, image_width))
    crop_h = max(64, min(crop_h, image_height))

    x1 = int(round(cx - crop_w / 2.0))
    y1 = int(round(cy - crop_h / 2.0))
    x1 = max(0, min(x1, image_width - crop_w))
    y1 = max(0, min(y1, image_height - crop_h))
    x2 = x1 + crop_w
    y2 = y1 + crop_h
    return (x1, y1, x2, y2)


def map_crop_norm_to_full_norm(
    crop_xy_norm: tuple[float, float],
    crop_box_px: tuple[int, int, int, int],
    full_size: tuple[int, int],
) -> tuple[float, float]:
    """Map normalized `[0, 1]` coordinates inside `crop_box_px` back to full-image `[0, 1]`."""
    full_w, full_h = full_size
    x1, y1, x2, y2 = crop_box_px
    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)
    cx = min(max(float(crop_xy_norm[0]), 0.0), 1.0)
    cy = min(max(float(crop_xy_norm[1]), 0.0), 1.0)
    full_x = (x1 + cx * crop_w) / float(full_w)
    full_y = (y1 + cy * crop_h) / float(full_h)
    return (min(max(full_x, 0.0), 1.0), min(max(full_y, 0.0), 1.0))


def generate_zoom_crop_sample(
    native_image: Image.Image,
    record: GroundingRecord,
    *,
    rng: random.Random,
    config: ZoomCropConfig | None = None,
    hygiene_config: HygieneConfig | None = None,
    sample_id_suffix: str = "_zoom",
) -> tuple[Image.Image, GroundingRecord] | None:
    """Create one jittered native-resolution zoom-crop training pair from `(native_image, record)`.

    Returns `(cropped_resized_pil, remapped_record)` or `None` if the source image
    is too small or the target cannot be cleanly framed inside a crop.
    """
    cfg = config or ZoomCropConfig()
    img_w, img_h = native_image.size
    if img_w < cfg.min_source_width or img_h < cfg.min_source_height:
        return None

    x1, y1, x2, y2 = record.bbox_norm
    bx1 = x1 * img_w
    by1 = y1 * img_h
    bx2 = x2 * img_w
    by2 = y2 * img_h
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    orig_area = bw * bh

    # Skip elements that are already huge in native resolution (cropping adds no detail)
    if (bw / img_w) > 0.55 or (bh / img_h) > 0.55:
        return None

    # Sample a crop span mirroring Stage-2 runtime (compute_zoom_crop_box)
    frac_w = rng.uniform(cfg.min_fraction, cfg.max_fraction)
    frac_h = rng.uniform(cfg.min_fraction, cfg.max_fraction)
    raw_w = max(float(cfg.crop_size_px), img_w * frac_w, bw * 1.6)
    raw_h = max(float(cfg.crop_size_px), img_h * frac_h, bh * 1.6)

    # Keep crop reasonably near-square so 384x384 resize preserves crisp pixels
    target_aspect = rng.uniform(0.8, 1.25)
    span = max(raw_w, raw_h)
    crop_w = int(round(min(max(raw_w, span * target_aspect), img_w * 0.72)))
    crop_h = int(round(min(max(raw_h, span / target_aspect), img_h * 0.72)))
    crop_w = max(min(cfg.crop_size_px, img_w), min(crop_w, img_w))
    crop_h = max(min(cfg.crop_size_px, img_h), min(crop_h, img_h))

    if crop_w >= int(img_w * 0.85) and crop_h >= int(img_h * 0.85):
        return None

    # Jitter crop center around target center so the model never collapses to predicting (0.5, 0.5)
    cx = record.point_norm[0] * img_w
    cy = record.point_norm[1] * img_h
    jx = rng.uniform(-cfg.center_jitter_fraction, cfg.center_jitter_fraction) * crop_w
    jy = rng.uniform(-cfg.center_jitter_fraction, cfg.center_jitter_fraction) * crop_h

    crop_x1 = int(round((cx + jx) - crop_w / 2.0))
    crop_y1 = int(round((cy + jy) - crop_h / 2.0))
    crop_x1 = max(0, min(crop_x1, img_w - crop_w))
    crop_y1 = max(0, min(crop_y1, img_h - crop_h))
    crop_x2 = crop_x1 + crop_w
    crop_y2 = crop_y1 + crop_h

    # Intersect target box with crop window
    ix1 = max(bx1, float(crop_x1))
    iy1 = max(by1, float(crop_y1))
    ix2 = min(bx2, float(crop_x2))
    iy2 = min(by2, float(crop_y2))
    if ix2 <= ix1 or iy2 <= iy1:
        return None

    visible_area = (ix2 - ix1) * (iy2 - iy1)
    if (visible_area / orig_area) < cfg.min_visible_fraction:
        return None

    new_x1 = (ix1 - crop_x1) / float(crop_w)
    new_y1 = (iy1 - crop_y1) / float(crop_h)
    new_x2 = (ix2 - crop_x1) / float(crop_w)
    new_y2 = (iy2 - crop_y1) / float(crop_h)

    if ((new_x2 - new_x1) * (new_y2 - new_y1)) > cfg.max_target_area_frac:
        return None

    # Map original point if inside crop, else use visible box center
    px_crop = (cx - crop_x1) / float(crop_w)
    py_crop = (cy - crop_y1) / float(crop_h)
    if not (new_x1 <= px_crop <= new_x2 and new_y1 <= py_crop <= new_y2):
        px_crop = (new_x1 + new_x2) * 0.5
        py_crop = (new_y1 + new_y2) * 0.5

    cropped = native_image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    resized = resize_image_for_mantis(
        cropped,
        max_width=cfg.crop_size_px,
        max_height=cfg.crop_size_px,
        stride=cfg.stride,
    )

    tags = tuple(dict.fromkeys([*record.tags, "zoom_crop"]))
    candidate = replace(
        record,
        sample_id=f"{record.sample_id}{sample_id_suffix}",
        width=resized.width,
        height=resized.height,
        bbox_norm=(new_x1, new_y1, new_x2, new_y2),
        point_norm=(px_crop, py_crop),
        tags=tags,
        image_sha256="",
        image_dhash="",
        image_bytes=None,
    )

    cleaned, _ = validate_and_clean_record(candidate, config=hygiene_config)
    if cleaned is None:
        return None
    return resized, cleaned
