"""Lightweight MLX single-pass cross-attention pointer head for Phase 1 benchmarking.

Mirrors the exact Mantis Phase 2 pointer-head compute path:
  1. Project visual token hidden states H_vis [N_vis, D] -> K [N_vis, d_head]
  2. Project query hidden state       H_qry [1, D]     -> Q [1, d_head]
  3. Scaled dot-product similarity    logits = (Q @ K.T) / sqrt(d_head)
  4. Softmax over visual patches -> 2D heatmap + (x, y) normalized click coordinate

Using a real MLX module in Phase 1 ensures our end-to-end single-pass latency
includes the true pointer-head overhead (instead of guessing it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class PointerPrediction:
    """Output of a single-pass pointer head forward pass."""

    probs: mx.array  # [N_vis] probability distribution over visual patches
    best_index: mx.array  # scalar int32 index of peak patch
    xy_norm: mx.array  # [2] soft-argmax normalized (x, y) in [0, 1]


class CrossAttentionPointerHead(nn.Module):
    """Single-pass cross-attention head mapping (H_vis, H_query) -> 2D click probs."""

    def __init__(self, hidden_size: int, proj_dim: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.proj_dim = proj_dim
        self.scale = 1.0 / math.sqrt(proj_dim)

        self.vis_norm = nn.LayerNorm(hidden_size)
        self.vis_proj_1 = nn.Linear(hidden_size, proj_dim)
        self.vis_proj_2 = nn.Linear(proj_dim, proj_dim)

        self.qry_norm = nn.LayerNorm(hidden_size)
        self.qry_proj_1 = nn.Linear(hidden_size, proj_dim)
        self.qry_proj_2 = nn.Linear(proj_dim, proj_dim)

    def __call__(
        self,
        visual_hidden: mx.array,
        query_hidden: mx.array,
        grid_hw: tuple[int, int] | None = None,
    ) -> PointerPrediction:
        """Compute patch probability distribution and normalized (x, y) click point.

        Args:
            visual_hidden: [N_vis, D] hidden states at visual token positions.
            query_hidden:  [1, D] or [D] hidden state of the final instruction/pointer token.
            grid_hw:       Optional (grid_h, grid_w) where grid_h * grid_w == N_vis.
                           When omitted, falls back to an approximate square grid.
        """
        if query_hidden.ndim == 1:
            query_hidden = query_hidden[None, :]

        k = self.vis_proj_2(nn.gelu(self.vis_proj_1(self.vis_norm(visual_hidden))))
        q = self.qry_proj_2(nn.gelu(self.qry_proj_1(self.qry_norm(query_hidden))))

        # [1, d] @ [d, N_vis] -> [N_vis]
        logits = (q @ k.T).squeeze(0) * self.scale
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        best_index = mx.argmax(probs)

        n_vis = int(visual_hidden.shape[0])
        if grid_hw is not None and grid_hw[0] * grid_hw[1] == n_vis:
            grid_h, grid_w = grid_hw
        else:
            grid_w = max(1, int(round(math.sqrt(n_vis))))
            grid_h = max(1, (n_vis + grid_w - 1) // grid_w)

        idx = mx.arange(n_vis, dtype=mx.float32)
        ys = (mx.floor(idx / grid_w) + 0.5) / float(grid_h)
        xs = ((idx % grid_w) + 0.5) / float(grid_w)
        x_hat = mx.sum(probs * xs)
        y_hat = mx.sum(probs * ys)
        xy_norm = mx.stack([x_hat, y_hat])

        return PointerPrediction(probs=probs, best_index=best_index, xy_norm=xy_norm)
