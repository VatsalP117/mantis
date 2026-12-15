"""Production MLX CrossAttentionPointerHead with local-window soft-argmax.

Mirrors `mantis/model/pointer_head.py` weight names and math verbatim:
- Direct 1-to-1 safetensors loading from Phase 4's `pointer_head.safetensors`
- Single-pass scaled dot-product heatmap over visual patch tokens
- Local `(2r+1)x(2r+1)` soft-argmax (`xy_local`) around peak patch for sub-patch precision
- Confidence diagnostics (`peak_prob`, `window_prob`, `entropy`) used by optional
  2-stage coarse-to-fine zoom refinement.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class PointerHeadMLXOutput:
    """Outputs of a single-pass MLX pointer head forward call."""

    logits: mx.array  # [N_vis] fp32 raw similarity scores
    probs: mx.array  # [N_vis] fp32 softmax probabilities over visual patches
    best_index: mx.array  # scalar int32 argmax patch index
    xy_local: mx.array  # [2] fp32 local-window soft-argmax in [0, 1]
    xy_soft: mx.array  # [2] fp32 global soft-argmax in [0, 1]
    xy_argmax: mx.array  # [2] fp32 hard peak patch center in [0, 1]
    peak_prob: mx.array  # scalar fp32 probability of winning patch
    window_prob: mx.array  # scalar fp32 total probability mass in local window
    entropy: mx.array  # scalar fp32 Shannon entropy of heatmap distribution


def build_patch_centers_mlx(grid_hw: tuple[int, int]) -> mx.array:
    """Return normalized (x, y) patch centers [H*W, 2] in row-major visual token order."""
    grid_h, grid_w = grid_hw
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_hw must be positive, got {grid_hw}")
    n_vis = grid_h * grid_w
    idx = mx.arange(n_vis, dtype=mx.float32)
    ys = (mx.floor(idx / float(grid_w)) + 0.5) / float(grid_h)
    xs = ((idx % grid_w) + 0.5) / float(grid_w)
    return mx.stack([xs, ys], axis=-1)


def local_window_soft_argmax_mlx(
    probs: mx.array,
    patch_centers: mx.array,
    best_index: mx.array,
    grid_hw: tuple[int, int],
    *,
    radius: int = 1,
) -> tuple[mx.array, mx.array]:
    """Compute (2*radius+1)x(2*radius+1) local soft-argmax around peak patch in pure MLX.

    Returns:
        (xy_local [2], window_prob scalar)
    """
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")

    grid_h, grid_w = grid_hw
    n_vis = grid_h * grid_w
    idx = mx.arange(n_vis, dtype=mx.int32)
    rows = idx // grid_w
    cols = idx % grid_w

    best_i32 = best_index.astype(mx.int32)
    peak_r = best_i32 // grid_w
    peak_c = best_i32 % grid_w

    in_window = (mx.abs(rows - peak_r) <= radius) & (mx.abs(cols - peak_c) <= radius)
    win_probs = mx.where(in_window, probs, mx.zeros_like(probs))
    win_sum = mx.sum(win_probs)
    safe_sum = mx.maximum(win_sum, mx.array(1e-8, dtype=mx.float32))
    weights = win_probs / safe_sum
    xy_weighted = mx.sum(weights[:, None] * patch_centers, axis=0)
    peak_xy = patch_centers[best_i32]
    xy_local = mx.where(win_sum > 1e-8, xy_weighted, peak_xy)
    return xy_local, win_sum


class CrossAttentionPointerHeadMLX(nn.Module):
    """Single-pass cross-attention head mapping (H_vis, H_query) -> 2D click heatmap."""

    def __init__(self, hidden_size: int, proj_dim: int = 256) -> None:
        super().__init__()
        if hidden_size <= 0 or proj_dim <= 0:
            raise ValueError(f"hidden_size ({hidden_size}) and proj_dim ({proj_dim}) must be > 0")
        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.scale = 1.0 / math.sqrt(self.proj_dim)

        self.vis_norm = nn.LayerNorm(self.hidden_size)
        self.vis_proj_1 = nn.Linear(self.hidden_size, self.proj_dim)
        self.vis_proj_2 = nn.Linear(self.proj_dim, self.proj_dim)

        self.qry_norm = nn.LayerNorm(self.hidden_size)
        self.qry_proj_1 = nn.Linear(self.hidden_size, self.proj_dim)
        self.qry_proj_2 = nn.Linear(self.proj_dim, self.proj_dim)

    def __call__(
        self,
        visual_hidden: mx.array,
        query_hidden: mx.array,
        grid_hw: tuple[int, int],
        *,
        local_window_radius: int = 1,
    ) -> PointerHeadMLXOutput:
        """Compute patch probabilities, confidence, and click coordinates."""
        if visual_hidden.ndim != 2:
            raise ValueError(f"Expected visual_hidden [N_vis, D], got {visual_hidden.shape}")
        if query_hidden.ndim == 1:
            query_hidden = query_hidden[None, :]
        elif query_hidden.ndim != 2 or query_hidden.shape[0] != 1:
            raise ValueError(f"Expected query_hidden [D] or [1, D], got {query_hidden.shape}")

        n_vis = int(visual_hidden.shape[0])
        if grid_hw[0] * grid_hw[1] != n_vis:
            raise ValueError(
                f"grid_hw={grid_hw} implies {grid_hw[0] * grid_hw[1]} visual patches, "
                f"got visual_hidden.shape[0]={n_vis}"
            )

        # Match PyTorch fp32 pointer-head precision for lossless sub-patch interpolation
        target_dtype = self.vis_proj_1.weight.dtype
        v_in = visual_hidden.astype(target_dtype)
        q_in = query_hidden.astype(target_dtype)

        k = self.vis_proj_2(nn.gelu(self.vis_proj_1(self.vis_norm(v_in))))
        q = self.qry_proj_2(nn.gelu(self.qry_proj_1(self.qry_norm(q_in))))

        logits = (q.astype(mx.float32) @ k.astype(mx.float32).T).squeeze(0) * self.scale
        probs = mx.softmax(logits, axis=-1)
        best_index = mx.argmax(logits)

        patch_centers = build_patch_centers_mlx(grid_hw)
        xy_soft = mx.sum(probs[:, None] * patch_centers, axis=0)
        xy_argmax = patch_centers[best_index.astype(mx.int32)]
        xy_local, window_prob = local_window_soft_argmax_mlx(
            probs,
            patch_centers,
            best_index,
            grid_hw,
            radius=local_window_radius,
        )

        peak_prob = probs[best_index.astype(mx.int32)]
        entropy = -mx.sum(probs * mx.log(mx.maximum(probs, mx.array(1e-12, dtype=mx.float32))))

        return PointerHeadMLXOutput(
            logits=logits,
            probs=probs,
            best_index=best_index,
            xy_local=xy_local,
            xy_soft=xy_soft,
            xy_argmax=xy_argmax,
            peak_prob=peak_prob,
            window_prob=window_prob,
            entropy=entropy,
        )


def resolve_pointer_head_dir(bundle_or_head_dir: str | Path) -> Path:
    """Resolve pointer_head directory whether stored at root or in pointer_head/ subdir."""
    base = Path(bundle_or_head_dir)
    if (base / "pointer_head.safetensors").is_file():
        return base
    sub = base / "pointer_head"
    if (sub / "pointer_head.safetensors").is_file():
        return sub
    raise FileNotFoundError(
        f"pointer_head.safetensors not found in {base} or {sub}"
    )


def load_pointer_head_mlx(
    load_dir: str | Path,
    *,
    dtype: mx.Dtype | None = mx.float32,
) -> tuple[CrossAttentionPointerHeadMLX, dict[str, Any]]:
    """Load CrossAttentionPointerHeadMLX + metadata from safetensors."""
    head_dir = resolve_pointer_head_dir(load_dir)
    cfg_path = head_dir / "pointer_head_config.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

    head = CrossAttentionPointerHeadMLX(
        hidden_size=int(cfg["hidden_size"]),
        proj_dim=int(cfg.get("proj_dim", 256)),
    )
    raw_weights = mx.load(str(head_dir / "pointer_head.safetensors"))
    if dtype is not None:
        weights = [(k, v.astype(dtype)) for k, v in raw_weights.items()]
    else:
        weights = list(raw_weights.items())
    head.load_weights(weights, strict=True)
    mx.eval(head.parameters())
    return head, cfg
