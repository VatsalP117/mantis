"""Apple Silicon MLX export, pointer head, and low-latency inference runtime for Mantis."""

from __future__ import annotations

try:
    from mantis.mlx.export import ExportSummary, MantisMLXExportConfig, export_mantis_to_mlx
    from mantis.mlx.pointer_head import (
        CrossAttentionPointerHeadMLX,
        PointerHeadMLXOutput,
        load_pointer_head_mlx,
        local_window_soft_argmax_mlx,
    )
except ImportError:
    # Allow Linux/Colab training environments without Apple MLX to import pure-Python
    # helper types or `mantis.runner` cleanly.
    pass

from mantis.mlx.runtime import (
    CoarseToFineConfig,
    MantisMLXPointer,
    PointerClickResult,
    compute_zoom_crop_box,
    map_crop_norm_to_full_norm,
)

__all__ = [
    "CoarseToFineConfig",
    "CrossAttentionPointerHeadMLX",
    "ExportSummary",
    "MantisMLXExportConfig",
    "MantisMLXPointer",
    "PointerClickResult",
    "PointerHeadMLXOutput",
    "compute_zoom_crop_box",
    "export_mantis_to_mlx",
    "load_pointer_head_mlx",
    "local_window_soft_argmax_mlx",
    "map_crop_norm_to_full_norm",
]
