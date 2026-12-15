"""2D spatial pointer loss functions and grounding evaluation metrics for Mantis.

Why plain 1-hot cross-entropy is suboptimal for visual GUI grounding:
1. Treats a near-miss 1 patch away (often still inside the button) as equally wrong
   as clicking the opposite corner of the screen.
2. Penalizes placing probability mass on adjacent patches of a multi-patch button.
3. Gives no sub-patch gradient signal to break the +/-16 px patch quantization floor
   at our target 640x400 operating resolution.

SpatialPointerLoss combines:
- 2D Spatial Soft-Target KL Divergence (box-aware Gaussian over the patch grid)
- Continuous Soft-Argmax Coordinate Smooth-L1 Loss (calibrates sub-patch precision)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mantis.model.pointer_head import PointerHeadOutput

TargetMode = Literal["box_gaussian", "gaussian", "onehot"]


@dataclass(frozen=True)
class SpatialLossOutput:
    """Loss breakdown returned by SpatialPointerLoss."""

    total: torch.Tensor  # scalar total loss (backprop target)
    kl_loss: torch.Tensor  # scalar 2D spatial KL divergence
    coord_loss: torch.Tensor  # scalar continuous Smooth-L1 coordinate loss
    target_probs: torch.Tensor  # [B, N_max] constructed 2D target heatmap


def _validate_bboxes_and_points(
    target_bboxes: torch.Tensor,
    target_points: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and normalize target bboxes [B, 4] and points [B, 2] to fp32."""
    if target_bboxes.ndim != 2 or target_bboxes.shape[1] != 4:
        raise ValueError(
            f"Expected target_bboxes [B, 4] (x1, y1, x2, y2), got {tuple(target_bboxes.shape)}"
        )
    bboxes = target_bboxes.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    if torch.any(bboxes[:, 0] > bboxes[:, 2]) or torch.any(bboxes[:, 1] > bboxes[:, 3]):
        raise ValueError("target_bboxes must satisfy x1 <= x2 and y1 <= y2")

    if target_points is None:
        points = torch.stack(
            [(bboxes[:, 0] + bboxes[:, 2]) * 0.5, (bboxes[:, 1] + bboxes[:, 3]) * 0.5],
            dim=-1,
        )
    else:
        if target_points.ndim != 2 or target_points.shape != (bboxes.shape[0], 2):
            raise ValueError(
                f"Expected target_points [{bboxes.shape[0]}, 2], got {tuple(target_points.shape)}"
            )
        points = target_points.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

    return bboxes, points


def build_spatial_target(
    patch_centers: torch.Tensor,
    grid_hws: Sequence[tuple[int, int]],
    visual_mask: torch.Tensor,
    target_bboxes: torch.Tensor,
    *,
    target_points: torch.Tensor | None = None,
    sigma_patches: float = 0.75,
    mode: TargetMode = "gaussian",
) -> torch.Tensor:
    """Build a normalized 2D target distribution [B, N_max] over visual patches.

    Modes:
    - "gaussian" (default): Smooth 2D isotropic Gaussian (in patch units) centered on
      target_points (or box center). Pulls clicks to the safest button center and
      teaches continuous sub-patch interpolation well below the 32 px patch stride.
    - "box_gaussian": Zero penalty for any patch center inside target_bboxes, with
      Gaussian decay outside. Useful ablation for wide multi-patch elements.
    - "onehot": Hard 1-hot distribution on the single patch nearest to target_points
      (useful baseline for Phase 4 loss ablations).
    """
    if sigma_patches <= 0.0:
        raise ValueError(f"sigma_patches must be > 0, got {sigma_patches}")

    device = patch_centers.device
    batch_size, n_max, _ = patch_centers.shape
    bboxes, points = _validate_bboxes_and_points(target_bboxes, target_points, device)

    gw = torch.tensor([w for _, w in grid_hws], device=device, dtype=torch.float32)[:, None]
    gh = torch.tensor([h for h, _ in grid_hws], device=device, dtype=torch.float32)[:, None]

    cx = patch_centers[:, :, 0]  # [B, N_max]
    cy = patch_centers[:, :, 1]  # [B, N_max]

    if mode == "box_gaussian":
        x1 = bboxes[:, 0:1]
        y1 = bboxes[:, 1:2]
        x2 = bboxes[:, 2:3]
        y2 = bboxes[:, 3:4]
        dx = torch.clamp(x1 - cx, min=0.0) + torch.clamp(cx - x2, min=0.0)
        dy = torch.clamp(y1 - cy, min=0.0) + torch.clamp(cy - y2, min=0.0)
        dx_p = dx * gw
        dy_p = dy * gh
        scores = -0.5 * ((dx_p / sigma_patches) ** 2 + (dy_p / sigma_patches) ** 2)
        scores = scores.masked_fill(~visual_mask, float("-inf"))
        return torch.softmax(scores, dim=-1).masked_fill(~visual_mask, 0.0)

    if mode == "gaussian":
        dx_p = (cx - points[:, 0:1]) * gw
        dy_p = (cy - points[:, 1:2]) * gh
        scores = -0.5 * ((dx_p / sigma_patches) ** 2 + (dy_p / sigma_patches) ** 2)
        scores = scores.masked_fill(~visual_mask, float("-inf"))
        return torch.softmax(scores, dim=-1).masked_fill(~visual_mask, 0.0)

    if mode == "onehot":
        dist_sq = ((cx - points[:, 0:1]) * gw) ** 2 + ((cy - points[:, 1:2]) * gh) ** 2
        dist_sq = dist_sq.masked_fill(~visual_mask, float("inf"))
        nearest = dist_sq.argmin(dim=-1)
        onehot = torch.zeros((batch_size, n_max), device=device, dtype=torch.float32)
        onehot[torch.arange(batch_size, device=device), nearest] = 1.0
        return onehot

    raise ValueError(f"Unsupported target mode: {mode!r}")


class SpatialPointerLoss(nn.Module):
    """Combined 2D spatial heatmap KL divergence + continuous soft-argmax Smooth-L1."""

    def __init__(
        self,
        *,
        kl_weight: float = 1.0,
        coord_weight: float = 5.0,
        sigma_patches: float = 0.75,
        target_mode: TargetMode = "gaussian",
        coord_beta: float = 0.02,
    ) -> None:
        super().__init__()
        if kl_weight < 0.0 or coord_weight < 0.0:
            raise ValueError("Loss weights must be non-negative")
        self.kl_weight = kl_weight
        self.coord_weight = coord_weight
        self.sigma_patches = sigma_patches
        self.target_mode = target_mode
        self.coord_beta = coord_beta

    def forward(
        self,
        output: PointerHeadOutput,
        grid_hws: Sequence[tuple[int, int]],
        target_bboxes: torch.Tensor,
        *,
        target_points: torch.Tensor | None = None,
    ) -> SpatialLossOutput:
        """Compute spatial KL + soft-argmax coordinate loss over a batch."""
        device = output.logits.device
        bboxes, points = _validate_bboxes_and_points(target_bboxes, target_points, device)

        target_probs = build_spatial_target(
            output.patch_centers,
            grid_hws,
            output.visual_mask,
            bboxes,
            target_points=points,
            sigma_patches=self.sigma_patches,
            mode=self.target_mode,
        )

        # Mask padded positions before multiplying so 0 * (-inf) never produces NaN
        mask = output.visual_mask
        safe_log_p = torch.where(mask, output.log_probs, torch.zeros_like(output.log_probs))
        safe_t = torch.where(mask, target_probs, torch.zeros_like(target_probs))

        eps = 1e-12
        target_entropy = -torch.sum(safe_t * torch.log(safe_t.clamp_min(eps)), dim=-1)
        cross_entropy = -torch.sum(safe_t * safe_log_p, dim=-1)
        kl_loss = (cross_entropy - target_entropy).clamp_min(0.0).mean()

        coord_loss = F.smooth_l1_loss(output.xy_soft, points, beta=self.coord_beta)
        total = self.kl_weight * kl_loss + self.coord_weight * coord_loss

        return SpatialLossOutput(
            total=total,
            kl_loss=kl_loss,
            coord_loss=coord_loss,
            target_probs=target_probs,
        )


@torch.no_grad()
def compute_grounding_metrics(
    output: PointerHeadOutput,
    target_bboxes: torch.Tensor,
    *,
    target_points: torch.Tensor | None = None,
    image_sizes: Sequence[tuple[int, int]] | None = None,
) -> dict[str, float]:
    """Compute standard GUI grounding accuracy and sub-patch error diagnostics."""
    device = output.probs.device
    bboxes, points = _validate_bboxes_and_points(target_bboxes, target_points, device)

    def _in_box(xy: torch.Tensor) -> torch.Tensor:
        return (
            (xy[:, 0] >= bboxes[:, 0])
            & (xy[:, 0] <= bboxes[:, 2])
            & (xy[:, 1] >= bboxes[:, 1])
            & (xy[:, 1] <= bboxes[:, 3])
        ).float()

    def _l2_norm(xy: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(xy - points, dim=-1)

    # Probability mass placed on patches whose center falls inside the target box
    cx = output.patch_centers[:, :, 0]
    cy = output.patch_centers[:, :, 1]
    patch_in_box = (
        output.visual_mask
        & (cx >= bboxes[:, 0:1])
        & (cx <= bboxes[:, 2:3])
        & (cy >= bboxes[:, 1:2])
        & (cy <= bboxes[:, 3:4])
    )
    in_box_mass = (output.probs * patch_in_box.float()).sum(dim=-1).mean()

    safe_p = output.probs.clamp_min(1e-12)
    entropy = -(torch.where(output.visual_mask, output.probs * torch.log(safe_p), 0.0)).sum(dim=-1).mean()

    metrics: dict[str, float] = {
        "in_box_acc_local": float(_in_box(output.xy_local).mean().item()),
        "in_box_acc_soft": float(_in_box(output.xy_soft).mean().item()),
        "in_box_acc_argmax": float(_in_box(output.xy_argmax).mean().item()),
        "l2_norm_local": float(_l2_norm(output.xy_local).mean().item()),
        "l2_norm_soft": float(_l2_norm(output.xy_soft).mean().item()),
        "l2_norm_argmax": float(_l2_norm(output.xy_argmax).mean().item()),
        "in_box_prob_mass": float(in_box_mass.item()),
        "heatmap_entropy": float(entropy.item()),
    }

    if image_sizes is not None:
        if len(image_sizes) != bboxes.shape[0]:
            raise ValueError(
                f"Expected {bboxes.shape[0]} image_sizes entries, got {len(image_sizes)}"
            )
        scale = torch.tensor(image_sizes, device=device, dtype=torch.float32)  # [B, 2] (W, H)
        for name, xy in (
            ("local", output.xy_local),
            ("soft", output.xy_soft),
            ("argmax", output.xy_argmax),
        ):
            px_err = torch.linalg.vector_norm((xy - points) * scale, dim=-1)
            metrics[f"l2_px_{name}"] = float(px_err.mean().item())

    return metrics
