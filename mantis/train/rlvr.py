"""Single-pass Spatial RLVR / GRPO refinement for Mantis's visual pointer head.

Unlike autoregressive LLM GRPO (which needs G slow multi-token decode rollouts per
prompt), Mantis's pointer head outputs an exact categorical distribution over all N
visual patches in ONE forward pass:
1. Sample G candidate patch clicks a_1..a_G ~ Categorical(softmax(logits / T)).
2. Score each candidate against the ground-truth UI bounding box with an exact
   verifiable reward:
   - +1.0 if the sampled patch center falls inside `bbox_norm`
   - +0.6 if the sampled patch's 32x32 cell intersects `bbox_norm` (crucial for
     <24px macOS micro-targets like traffic lights or checkboxes that sit between
     patch centers)
   - +0.15 * exp(-dist_patches) tiny proximity shaping only if box is completely
     missed? No — keep reward purely verifiable (in-box = 1.0, cell-overlap = 0.5,
     miss = 0.0) so GRPO directly optimizes true click accuracy without shaping drift!
3. Compute group-relative advantages A_i = (r_i - mean(r)) / (std(r) + eps)
   (zeroed for degenerate groups where all samples hit or all miss).
4. Optimize policy-gradient objective + exact analytical KL(pi_theta || pi_ref)
   over all N visual patches + lightweight continuous soft-argmax coordinate anchor.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mantis.model.mantis_model import MantisPointerModel
from mantis.model.pointer_head import PointerHeadOutput


@dataclass(frozen=True)
class SpatialGRPOConfig:
    group_size: int = 8
    temperature: float = 1.0
    kl_beta: float = 0.05
    coord_weight: float = 1.0
    coord_beta: float = 0.02
    cell_overlap_reward: float = 0.5
    adv_eps: float = 1e-6


@dataclass(frozen=True)
class SpatialGRPOOutput:
    total_loss: torch.Tensor
    pg_loss: torch.Tensor
    kl_loss: torch.Tensor
    coord_loss: torch.Tensor
    mean_reward: float
    hit_rate: float
    active_group_frac: float


def _verifiable_patch_rewards(
    patch_centers: torch.Tensor,
    grid_hws: Sequence[tuple[int, int]],
    visual_mask: torch.Tensor,
    target_bboxes: torch.Tensor,
    *,
    cell_overlap_reward: float = 0.5,
) -> torch.Tensor:
    """Compute exact verifiable grounding reward [B, N_max] for every visual patch.

    - 1.0 if patch center (cx, cy) lies inside target_bboxes [x1, y1, x2, y2].
    - `cell_overlap_reward` (default 0.5) if the patch's normalized cell rectangle
      overlaps target_bboxes (ensures micro-targets <32px always have >=1 positive
      patch even when no patch center lands inside the tiny box).
    - 0.0 otherwise (and on padded tokens).
    """
    device = patch_centers.device
    bboxes = target_bboxes.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    gw = torch.tensor([w for _, w in grid_hws], device=device, dtype=torch.float32)[:, None]
    gh = torch.tensor([h for h, _ in grid_hws], device=device, dtype=torch.float32)[:, None]

    cx = patch_centers[:, :, 0]
    cy = patch_centers[:, :, 1]
    half_w = 0.5 / gw
    half_h = 0.5 / gh

    x1 = bboxes[:, 0:1]
    y1 = bboxes[:, 1:2]
    x2 = bboxes[:, 2:3]
    y2 = bboxes[:, 3:4]

    center_inside = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
    cell_overlaps = (
        ((cx + half_w) >= x1)
        & ((cx - half_w) <= x2)
        & ((cy + half_h) >= y1)
        & ((cy - half_h) <= y2)
    )

    rewards = torch.zeros_like(cx)
    rewards = torch.where(cell_overlaps, torch.full_like(cx, float(cell_overlap_reward)), rewards)
    rewards = torch.where(center_inside, torch.ones_like(cx), rewards)
    return rewards.masked_fill(~visual_mask, 0.0)


def compute_spatial_grpo_loss(
    output: PointerHeadOutput,
    ref_log_probs: torch.Tensor,
    grid_hws: Sequence[tuple[int, int]],
    target_bboxes: torch.Tensor,
    *,
    target_points: torch.Tensor | None = None,
    config: SpatialGRPOConfig | None = None,
) -> SpatialGRPOOutput:
    """Compute single-pass Spatial GRPO loss with exact analytical KL regularization."""
    cfg = config or SpatialGRPOConfig()
    if cfg.group_size < 2:
        raise ValueError(f"group_size must be >= 2 for group-relative advantages, got {cfg.group_size}")
    if cfg.temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {cfg.temperature}")

    device = output.logits.device
    mask = output.visual_mask
    bboxes = target_bboxes.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    if target_points is None:
        points = torch.stack(
            [(bboxes[:, 0] + bboxes[:, 2]) * 0.5, (bboxes[:, 1] + bboxes[:, 3]) * 0.5],
            dim=-1,
        )
    else:
        points = target_points.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

    scaled_logits = output.logits / float(cfg.temperature)
    scaled_logits = scaled_logits.masked_fill(~mask, float("-inf"))
    log_probs = F.log_softmax(scaled_logits, dim=-1)
    probs = torch.softmax(scaled_logits, dim=-1).masked_fill(~mask, 0.0)

    # Exact verifiable reward lookup table for all patches [B, N_max]
    patch_rewards = _verifiable_patch_rewards(
        output.patch_centers,
        grid_hws,
        mask,
        bboxes,
        cell_overlap_reward=cfg.cell_overlap_reward,
    )

    # Sample G actions per example from current policy (no-grad sampling, grad via log_probs)
    with torch.no_grad():
        sample_probs = probs.clamp_min(0.0)
        # Ensure valid simplex rows even under aggressive fp16/bf16 rounding
        row_sums = sample_probs.sum(dim=-1, keepdim=True)
        fallback = mask.float() / mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        sample_probs = torch.where(row_sums > 1e-8, sample_probs / row_sums.clamp_min(1e-8), fallback)
        actions = torch.multinomial(sample_probs, num_samples=cfg.group_size, replacement=True)  # [B, G]
        rewards = torch.gather(patch_rewards, dim=1, index=actions)  # [B, G]

        mean_r = rewards.mean(dim=-1, keepdim=True)
        std_r = rewards.std(dim=-1, keepdim=True, unbiased=False)
        active = (std_r.squeeze(-1) > 1e-5).float()
        advantages = torch.where(
            std_r > 1e-5,
            (rewards - mean_r) / (std_r + cfg.adv_eps),
            torch.zeros_like(rewards),
        )

    sampled_log_probs = torch.gather(log_probs, dim=1, index=actions)  # [B, G]
    pg_loss = -(advantages.detach() * sampled_log_probs).mean()

    # Exact analytical KL(pi_theta || pi_ref) over valid patches (zero variance)
    safe_lp = torch.where(mask, output.log_probs, torch.zeros_like(output.log_probs))
    safe_ref_lp = torch.where(mask, ref_log_probs.detach().to(device=device, dtype=torch.float32), torch.zeros_like(output.log_probs))
    safe_p = torch.where(mask, output.probs, torch.zeros_like(output.probs))
    kl_per_sample = torch.sum(safe_p * (safe_lp - safe_ref_lp), dim=-1).clamp_min(0.0)
    kl_loss = kl_per_sample.mean()

    coord_loss = F.smooth_l1_loss(output.xy_soft, points, beta=cfg.coord_beta)
    total_loss = pg_loss + cfg.kl_beta * kl_loss + cfg.coord_weight * coord_loss

    return SpatialGRPOOutput(
        total_loss=total_loss,
        pg_loss=pg_loss,
        kl_loss=kl_loss,
        coord_loss=coord_loss,
        mean_reward=float(rewards.mean().item()),
        hit_rate=float((rewards >= 0.99).float().mean().item()),
        active_group_frac=float(active.mean().item()),
    )


def run_spatial_grpo_refinement(
    model: MantisPointerModel,
    dataloader: DataLoader,
    *,
    device: torch.device,
    steps: int,
    lr: float = 1e-4,
    max_grad_norm: float = 1.0,
    amp_dtype: torch.dtype | None = None,
    config: SpatialGRPOConfig | None = None,
    refine_backbone: bool = False,
    log_every: int = 10,
    on_step_log: Callable[[dict[str, float | int | str]], None] | None = None,
) -> list[dict[str, float | int | str]]:
    """Run Stage-C Spatial GRPO refinement keeping a lightweight SFT reference pointer head.

    By default (`refine_backbone=False`), freezes the pretrained/SFT backbone and refines
    the pointer head with a frozen deep copy of the SFT pointer head as the exact KL
    reference — adding <1 MB VRAM while sharpening patch selection on hard micro-targets.
    """
    if steps <= 0:
        return []

    cfg = config or SpatialGRPOConfig()
    ref_head = copy.deepcopy(model.pointer_head).to(device).eval()
    for p in ref_head.parameters():
        p.requires_grad = False

    # Snapshot original requires_grad flags so we restore cleanly after refinement
    saved_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    if not refine_backbone:
        model.freeze_backbone()
    for p in model.pointer_head.parameters():
        p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    use_fp16_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    autocast_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    history: list[dict[str, float | int | str]] = []
    model.train()
    data_iter = iter(dataloader)

    try:
        for step in range(1, steps + 1):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            image_grid_thw = batch["image_grid_thw"].to(device)
            mm_token_type_ids = (
                batch["mm_token_type_ids"].to(device)
                if "mm_token_type_ids" in batch
                else (input_ids == model.image_token_id).to(dtype=torch.int32)
            )
            target_bboxes = batch["target_bboxes"].to(device)
            target_points = batch["target_points"].to(device)
            grid_hws = batch["grid_hws"]

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda" if autocast_enabled else "cpu",
                dtype=amp_dtype if autocast_enabled else torch.float32,
                enabled=autocast_enabled,
            ):
                if not refine_backbone:
                    with torch.no_grad():
                        backbone_out = model.backbone(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            pixel_values=pixel_values,
                            image_grid_thw=image_grid_thw,
                            mm_token_type_ids=mm_token_type_ids,
                            use_cache=False,
                        )
                        vis_h, qry_h, vis_m, g_hws = model.extract_visual_and_query_states(
                            hidden_states=backbone_out.last_hidden_state,
                            input_ids=input_ids,
                            image_grid_thw=image_grid_thw,
                            attention_mask=attention_mask,
                        )
                        ref_out = ref_head(vis_h, qry_h, g_hws, visual_mask=vis_m)
                    out = model.pointer_head(vis_h.detach(), qry_h.detach(), g_hws, visual_mask=vis_m)
                else:
                    backbone_out = model.backbone(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                        mm_token_type_ids=mm_token_type_ids,
                        use_cache=False,
                    )
                    vis_h, qry_h, vis_m, g_hws = model.extract_visual_and_query_states(
                        hidden_states=backbone_out.last_hidden_state,
                        input_ids=input_ids,
                        image_grid_thw=image_grid_thw,
                        attention_mask=attention_mask,
                    )
                    with torch.no_grad():
                        ref_out = ref_head(vis_h.detach(), qry_h.detach(), g_hws, visual_mask=vis_m)
                    out = model.pointer_head(vis_h, qry_h, g_hws, visual_mask=vis_m)

                grpo_out = compute_spatial_grpo_loss(
                    out,
                    ref_log_probs=ref_out.log_probs,
                    grid_hws=grid_hws,
                    target_bboxes=target_bboxes,
                    target_points=target_points,
                    config=cfg,
                )

            if use_fp16_scaler:
                scaler.scale(grpo_out.total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                grpo_out.total_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()

            if step == 1 or step % log_every == 0 or step == steps:
                entry: dict[str, float | int | str] = {
                    "stage": "rlvr_grpo",
                    "step": step,
                    "loss": round(float(grpo_out.total_loss.item()), 4),
                    "pg_loss": round(float(grpo_out.pg_loss.item()), 4),
                    "kl_loss": round(float(grpo_out.kl_loss.item()), 4),
                    "coord_loss": round(float(grpo_out.coord_loss.item()), 4),
                    "mean_reward": round(grpo_out.mean_reward, 4),
                    "hit_rate": round(grpo_out.hit_rate, 4),
                    "active_group_frac": round(grpo_out.active_group_frac, 4),
                }
                history.append(entry)
                if on_step_log is not None:
                    on_step_log(entry)
    finally:
        for name, p in model.named_parameters():
            if name in saved_req_grad:
                p.requires_grad = saved_req_grad[name]

    return history
