"""Single-pass cross-attention pointer head for Mantis (PyTorch).

Maps visual patch hidden states H_vis [B, N_max, D] and the text-conditioned
query hidden state H_qry [B, D] directly to a 2D spatial probability heatmap
over visual patches and continuous normalized click coordinates (x, y) in [0, 1]
in a single forward pass (zero autoregressive decoding).

Weight names (vis_norm, vis_proj_1, vis_proj_2, qry_norm, qry_proj_1, qry_proj_2)
match benchmarks/pointer_head_mlx.py verbatim so Phase 5 MLX export is a direct
1-to-1 safetensors weight transfer with zero key remapping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PointerHeadOutput:
    """Outputs of a batched single-pass pointer head forward call."""

    logits: torch.Tensor  # [B, N_max] fp32 raw similarity scores (-inf on pad)
    log_probs: torch.Tensor  # [B, N_max] fp32 log-softmax over valid patches
    probs: torch.Tensor  # [B, N_max] fp32 probabilities summing to 1 per sample
    patch_centers: torch.Tensor  # [B, N_max, 2] normalized (x, y) patch centers
    visual_mask: torch.Tensor  # [B, N_max] bool mask (True = real visual token)
    best_index: torch.Tensor  # [B] int64 argmax patch index per sample
    xy_soft: torch.Tensor  # [B, 2] differentiable global soft-argmax in [0, 1]
    xy_local: torch.Tensor  # [B, 2] local-window soft-argmax around peak patch
    xy_argmax: torch.Tensor  # [B, 2] hard peak patch center (baseline reference)


def build_patch_centers(
    grid_hw: tuple[int, int],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return normalized (x, y) centers [H*W, 2] in row-major visual token order."""
    grid_h, grid_w = grid_hw
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_hw must be positive, got {grid_hw}")
    ys = (torch.arange(grid_h, device=device, dtype=dtype) + 0.5) / float(grid_h)
    xs = (torch.arange(grid_w, device=device, dtype=dtype) + 0.5) / float(grid_w)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)


def _pack_patch_centers_and_mask(
    grid_hws: Sequence[tuple[int, int]],
    n_max: int,
    *,
    device: torch.device,
    visual_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build padded [B, N_max, 2] patch centers and [B, N_max] boolean mask."""
    batch_size = len(grid_hws)
    centers = torch.zeros((batch_size, n_max, 2), device=device, dtype=torch.float32)
    auto_mask = torch.zeros((batch_size, n_max), device=device, dtype=torch.bool)

    for b, (gh, gw) in enumerate(grid_hws):
        n_vis = gh * gw
        if n_vis <= 0 or n_vis > n_max:
            raise ValueError(
                f"Sample {b}: grid_hw={gh}x{gw} ({n_vis} tokens) incompatible with N_max={n_max}"
            )
        centers[b, :n_vis] = build_patch_centers((gh, gw), device=device, dtype=torch.float32)
        auto_mask[b, :n_vis] = True

    if visual_mask is None:
        mask = auto_mask
    else:
        if visual_mask.shape != (batch_size, n_max):
            raise ValueError(
                f"visual_mask shape {tuple(visual_mask.shape)} != expected {(batch_size, n_max)}"
            )
        mask = visual_mask.to(device=device, dtype=torch.bool)
        if not torch.all(mask.any(dim=-1)):
            raise ValueError("Every sample in the batch must have at least one valid visual token")

    return centers, mask


def local_window_soft_argmax(
    probs: torch.Tensor,
    patch_centers: torch.Tensor,
    best_index: torch.Tensor,
    grid_hws: Sequence[tuple[int, int]],
    *,
    radius: int = 1,
) -> torch.Tensor:
    """Compute (2*radius+1)x(2*radius+1) local soft-argmax centered at each peak patch.

    Why this matters:
    - Hard argmax snaps clicks to coarse patch centers (+/-16 px error at 640x400).
    - Global soft-argmax can average two bimodal buttons into empty whitespace.
    - Local-window soft-argmax stays locked onto the winning mode while blending
      its immediate 2D neighbors for continuous sub-patch accuracy.
    """
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")

    batch_size = probs.shape[0]
    xy_local = probs.new_zeros((batch_size, 2))
    eps = 1e-8

    for b, (gh, gw) in enumerate(grid_hws):
        peak = int(best_index[b].item())
        peak_r = peak // gw
        peak_c = peak % gw

        r0 = max(0, peak_r - radius)
        r1 = min(gh - 1, peak_r + radius)
        c0 = max(0, peak_c - radius)
        c1 = min(gw - 1, peak_c + radius)

        rows = torch.arange(r0, r1 + 1, device=probs.device)
        cols = torch.arange(c0, c1 + 1, device=probs.device)
        rr, cc = torch.meshgrid(rows, cols, indexing="ij")
        win_idx = (rr * gw + cc).reshape(-1)

        win_probs = probs[b, win_idx]
        win_sum = win_probs.sum()
        if float(win_sum.item()) > eps:
            weights = win_probs / win_sum
            xy_local[b] = torch.sum(weights[:, None] * patch_centers[b, win_idx], dim=0)
        else:
            xy_local[b] = patch_centers[b, peak]

    return xy_local


class CrossAttentionPointerHead(nn.Module):
    """Single-pass cross-attention head mapping (H_vis, H_query) -> 2D click heatmap."""

    def __init__(self, hidden_size: int, proj_dim: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_size <= 0 or proj_dim <= 0:
            raise ValueError(f"hidden_size ({hidden_size}) and proj_dim ({proj_dim}) must be > 0")
        self.hidden_size = hidden_size
        self.proj_dim = proj_dim
        self.dropout_p = dropout
        self.scale = 1.0 / math.sqrt(proj_dim)

        self.vis_norm = nn.LayerNorm(hidden_size)
        self.vis_proj_1 = nn.Linear(hidden_size, proj_dim)
        self.vis_proj_2 = nn.Linear(proj_dim, proj_dim)

        self.qry_norm = nn.LayerNorm(hidden_size)
        self.qry_proj_1 = nn.Linear(hidden_size, proj_dim)
        self.qry_proj_2 = nn.Linear(proj_dim, proj_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        visual_hidden: torch.Tensor,
        query_hidden: torch.Tensor,
        grid_hws: Sequence[tuple[int, int]],
        *,
        visual_mask: torch.Tensor | None = None,
        local_window_radius: int = 1,
    ) -> PointerHeadOutput:
        """Compute batched patch logits, heatmap probabilities, and click coordinates.

        Args:
            visual_hidden: [B, N_max, D] visual patch hidden states (right-padded).
            query_hidden:  [B, D] final instruction/pointer hidden states.
            grid_hws:      Length-B sequence of (grid_h, grid_w) per image.
            visual_mask:   Optional [B, N_max] boolean mask (True = real patch).
            local_window_radius: Half-width of local soft-argmax window (1 -> 3x3).
        """
        if visual_hidden.ndim != 3:
            raise ValueError(
                f"Expected visual_hidden [B, N_max, D], got shape {tuple(visual_hidden.shape)}"
            )
        if query_hidden.ndim != 2:
            raise ValueError(
                f"Expected query_hidden [B, D], got shape {tuple(query_hidden.shape)}"
            )

        batch_size, n_max, hidden_dim = visual_hidden.shape
        if query_hidden.shape != (batch_size, hidden_dim):
            raise ValueError(
                f"query_hidden shape {tuple(query_hidden.shape)} incompatible with "
                f"visual_hidden {tuple(visual_hidden.shape)}"
            )
        if len(grid_hws) != batch_size:
            raise ValueError(f"Expected {batch_size} grid_hws entries, got {len(grid_hws)}")

        patch_centers, mask = _pack_patch_centers_and_mask(
            grid_hws, n_max, device=visual_hidden.device, visual_mask=visual_mask
        )

        # Two-layer GELU MLP projections on visual keys and instruction query
        k = self.vis_proj_2(self.dropout(F.gelu(self.vis_proj_1(self.vis_norm(visual_hidden)))))
        q = self.qry_proj_2(self.dropout(F.gelu(self.qry_proj_1(self.qry_norm(query_hidden)))))

        # Compute attention logits and softmax in fp32 for AMP/bf16 numerical stability
        logits = torch.einsum("bd,bnd->bn", q.float(), k.float()) * self.scale
        logits = logits.masked_fill(~mask, float("-inf"))

        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)

        # Zero out any masked entries defensively before expectation
        probs_valid = probs.masked_fill(~mask, 0.0)
        xy_soft = torch.einsum("bn,bnc->bc", probs_valid, patch_centers)

        best_index = logits.argmax(dim=-1)
        batch_arange = torch.arange(batch_size, device=visual_hidden.device)
        xy_argmax = patch_centers[batch_arange, best_index]

        xy_local = local_window_soft_argmax(
            probs_valid,
            patch_centers,
            best_index,
            grid_hws,
            radius=local_window_radius,
        )

        return PointerHeadOutput(
            logits=logits,
            log_probs=log_probs,
            probs=probs_valid,
            patch_centers=patch_centers,
            visual_mask=mask,
            best_index=best_index,
            xy_soft=xy_soft,
            xy_local=xy_local,
            xy_argmax=xy_argmax,
        )

    def predict_single(
        self,
        visual_hidden: torch.Tensor,
        query_hidden: torch.Tensor,
        grid_hw: tuple[int, int],
        *,
        local_window_radius: int = 1,
    ) -> PointerHeadOutput:
        """Convenience wrapper for single-image inference ([N_vis, D], [D] or [1, D])."""
        if visual_hidden.ndim != 2:
            raise ValueError(f"Expected visual_hidden [N_vis, D], got {tuple(visual_hidden.shape)}")
        if query_hidden.ndim == 1:
            query_hidden = query_hidden.unsqueeze(0)
        elif query_hidden.ndim != 2 or query_hidden.shape[0] != 1:
            raise ValueError(
                f"Expected query_hidden [D] or [1, D], got {tuple(query_hidden.shape)}"
            )
        return self.forward(
            visual_hidden.unsqueeze(0),
            query_hidden,
            grid_hws=[grid_hw],
            local_window_radius=local_window_radius,
        )
