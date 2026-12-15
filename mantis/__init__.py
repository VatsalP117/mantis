"""Mantis: Speed-first, 100% local macOS visual pointer model."""

from mantis.model.losses import (
    SpatialLossOutput,
    SpatialPointerLoss,
    build_spatial_target,
    compute_grounding_metrics,
)
from mantis.model.mantis_model import MantisPointerModel, build_tiny_qwen3_5_config
from mantis.model.pointer_head import (
    CrossAttentionPointerHead,
    PointerHeadOutput,
    build_patch_centers,
    local_window_soft_argmax,
)

__all__ = [
    "CrossAttentionPointerHead",
    "MantisPointerModel",
    "PointerHeadOutput",
    "SpatialLossOutput",
    "SpatialPointerLoss",
    "build_patch_centers",
    "build_spatial_target",
    "build_tiny_qwen3_5_config",
    "compute_grounding_metrics",
    "local_window_soft_argmax",
]
