"""Unit, numerical-parity, gradient, and Qwen3.5 integration tests for Phase 2."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2VLImageProcessorPil, Qwen3_5Model

from benchmarks.synthetic_screen import generate_macos_ui_screenshot
from mantis.model.losses import (
    SpatialPointerLoss,
    build_spatial_target,
    compute_grounding_metrics,
)
from mantis.model.mantis_model import MantisPointerModel, build_tiny_qwen3_5_config
from mantis.model.pointer_head import (
    CrossAttentionPointerHead,
    build_patch_centers,
    local_window_soft_argmax,
)


def test_build_patch_centers_row_major_geometry() -> None:
    centers = build_patch_centers((2, 4))
    assert centers.shape == (8, 2)
    # Row 0: y = 0.25, x = 0.125, 0.375, 0.625, 0.875
    assert torch.allclose(centers[0], torch.tensor([0.125, 0.25]))
    assert torch.allclose(centers[3], torch.tensor([0.875, 0.25]))
    # Row 1: y = 0.75
    assert torch.allclose(centers[4], torch.tensor([0.125, 0.75]))
    assert torch.allclose(centers[7], torch.tensor([0.875, 0.75]))


def test_pointer_head_variable_resolution_batch_and_masking() -> None:
    torch.manual_seed(0)
    head = CrossAttentionPointerHead(hidden_size=64, proj_dim=32)

    # Batch of 2 with different grids: 12x20 (240 tokens) and 10x16 (160 tokens)
    grid_hws = [(12, 20), (10, 16)]
    n_max = 240
    vis = torch.randn(2, n_max, 64, requires_grad=True)
    qry = torch.randn(2, 64, requires_grad=True)

    # Put huge garbage in padded tail of sample 1 to prove masking isolates it completely
    with torch.no_grad():
        vis[1, 160:] = 1e4

    out = head(vis, qry, grid_hws=grid_hws)

    assert out.probs.shape == (2, n_max)
    assert out.xy_soft.shape == (2, 2)
    assert out.xy_local.shape == (2, 2)
    assert out.xy_argmax.shape == (2, 2)
    assert torch.allclose(out.probs.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.all(out.probs[1, 160:] == 0.0)
    assert int(out.best_index[1].item()) < 160
    assert torch.all((out.xy_local >= 0.0) & (out.xy_local <= 1.0))

    # Gradients through loss must be finite and strictly zero on padded visual slots
    loss_fn = SpatialPointerLoss()
    bboxes = torch.tensor([[0.10, 0.20, 0.30, 0.35], [0.60, 0.50, 0.80, 0.70]])
    loss_out = loss_fn(out, grid_hws=grid_hws, target_bboxes=bboxes)
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()

    assert vis.grad is not None and torch.isfinite(vis.grad).all()
    assert qry.grad is not None and torch.isfinite(qry.grad).all()
    assert torch.all(vis.grad[1, 160:] == 0.0)


def test_local_window_soft_argmax_avoids_bimodal_whitespace_trap() -> None:
    # 1x10 horizontal grid: two competing buttons at col 1 (prob 0.55) and col 8 (prob 0.45)
    grid_hws = [(1, 10)]
    centers = build_patch_centers((1, 10)).unsqueeze(0)  # [1, 10, 2]
    probs = torch.zeros(1, 10)
    probs[0, 1] = 0.45  # peak button at x=0.15
    probs[0, 2] = 0.10  # right edge of peak button at x=0.25 -> local blend ~0.168
    probs[0, 8] = 0.45  # distant distractor button at x=0.85

    xy_soft = torch.einsum("bn,bnc->bc", probs, centers)
    best_idx = probs.argmax(dim=-1)
    xy_local = local_window_soft_argmax(probs, centers, best_idx, grid_hws, radius=1)

    # Global soft-argmax averages into empty middle whitespace (~0.475)
    assert 0.40 < float(xy_soft[0, 0]) < 0.55
    # Local 3x3 window locks onto peak button with sub-patch shift toward col 2
    expected_x = (0.45 * 0.15 + 0.10 * 0.25) / 0.55
    assert math.isclose(float(xy_local[0, 0]), expected_x, abs_tol=1e-5)


def test_pytorch_and_mlx_pointer_head_numerical_parity() -> None:
    """Verify exact weight-name & forward parity with Phase 1 MLX pointer head."""
    mx = pytest.importorskip("mlx.core")
    from benchmarks.pointer_head_mlx import CrossAttentionPointerHead as MLXPointerHead

    torch.manual_seed(7)
    hidden_size, proj_dim = 64, 32
    grid_hw = (6, 8)
    n_vis = grid_hw[0] * grid_hw[1]

    pt_head = CrossAttentionPointerHead(hidden_size=hidden_size, proj_dim=proj_dim, dropout=0.0)
    pt_head.eval()
    mlx_head = MLXPointerHead(hidden_size=hidden_size, proj_dim=proj_dim)

    # Copy weights 1-to-1 by identical parameter names (proves Phase 5 export path)
    pt_state = pt_head.state_dict()
    mlx_weights = [(k, mx.array(v.detach().cpu().numpy())) for k, v in pt_state.items()]
    mlx_head.load_weights(mlx_weights)

    vis_np = np.random.default_rng(7).standard_normal((n_vis, hidden_size)).astype(np.float32)
    qry_np = np.random.default_rng(8).standard_normal((1, hidden_size)).astype(np.float32)

    with torch.no_grad():
        pt_out = pt_head.predict_single(
            torch.from_numpy(vis_np), torch.from_numpy(qry_np), grid_hw=grid_hw
        )
    mlx_out = mlx_head(mx.array(vis_np), mx.array(qry_np), grid_hw=grid_hw)
    mx.eval(mlx_out.probs, mlx_out.best_index, mlx_out.xy_norm)

    np.testing.assert_allclose(pt_out.probs[0].numpy(), np.array(mlx_out.probs), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(pt_out.xy_soft[0].numpy(), np.array(mlx_out.xy_norm), atol=1e-5, rtol=1e-5)
    assert int(pt_out.best_index[0].item()) == int(mlx_out.best_index)


@pytest.mark.parametrize("mode", ["box_gaussian", "gaussian", "onehot"])
def test_spatial_target_and_zero_kl_at_optimum(mode: str) -> None:
    grid_hws = [(12, 20)]
    n_vis = 240
    centers = build_patch_centers((12, 20)).unsqueeze(0)
    mask = torch.ones(1, n_vis, dtype=torch.bool)
    # Wide 3-patch button in row 5
    bboxes = torch.tensor([[0.25, 0.42, 0.45, 0.50]])

    target = build_spatial_target(
        centers, grid_hws, mask, bboxes, sigma_patches=0.75, mode=mode  # type: ignore[arg-type]
    )
    assert target.shape == (1, n_vis)
    assert math.isclose(float(target.sum().item()), 1.0, abs_tol=1e-5)
    assert torch.all(target >= 0.0)

    if mode == "box_gaussian":
        # Multiple patches inside the wide button should share the maximum target density
        in_box = (
            (centers[0, :, 0] >= bboxes[0, 0])
            & (centers[0, :, 0] <= bboxes[0, 2])
            & (centers[0, :, 1] >= bboxes[0, 1])
            & (centers[0, :, 1] <= bboxes[0, 3])
        )
        assert int(in_box.sum().item()) >= 3
        inside_vals = target[0, in_box]
        assert torch.allclose(inside_vals, inside_vals.max().expand_as(inside_vals), atol=1e-6)

    # KL divergence must be 0 when predicted distribution matches target exactly
    logits = torch.log(target.clamp_min(1e-30))
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    xy_soft = torch.einsum("bn,bnc->bc", probs, centers)
    best_idx = probs.argmax(dim=-1)
    from mantis.model.pointer_head import PointerHeadOutput

    perfect_out = PointerHeadOutput(
        logits=logits,
        log_probs=log_probs,
        probs=probs,
        patch_centers=centers,
        visual_mask=mask,
        best_index=best_idx,
        xy_soft=xy_soft,
        xy_local=xy_soft,
        xy_argmax=centers[0, best_idx],
    )
    loss_fn = SpatialPointerLoss(kl_weight=1.0, coord_weight=0.0, target_mode=mode)  # type: ignore[arg-type]
    loss_out = loss_fn(perfect_out, grid_hws=grid_hws, target_bboxes=bboxes)
    assert float(loss_out.kl_loss.item()) < 1e-5


def test_grounding_metrics_exact_values() -> None:
    centers = build_patch_centers((4, 4)).unsqueeze(0)
    mask = torch.ones(1, 16, dtype=torch.bool)
    probs = torch.zeros(1, 16)
    probs[0, 5] = 1.0  # center (0.375, 0.375)
    from mantis.model.pointer_head import PointerHeadOutput

    out = PointerHeadOutput(
        logits=torch.zeros(1, 16),
        log_probs=torch.log(probs.clamp_min(1e-12)),
        probs=probs,
        patch_centers=centers,
        visual_mask=mask,
        best_index=torch.tensor([5]),
        xy_soft=torch.tensor([[0.375, 0.375]]),
        xy_local=torch.tensor([[0.375, 0.375]]),
        xy_argmax=torch.tensor([[0.375, 0.375]]),
    )
    bboxes = torch.tensor([[0.30, 0.30, 0.45, 0.45]])
    metrics = compute_grounding_metrics(out, bboxes, image_sizes=[(640, 400)])
    assert metrics["in_box_acc_local"] == 1.0
    assert metrics["in_box_prob_mass"] == 1.0
    assert metrics["l2_px_local"] < 1e-4
    assert metrics["heatmap_entropy"] < 1e-4


def test_mantis_pointer_model_qwen3_5_end_to_end_and_save_load(tmp_path: Path) -> None:
    torch.manual_seed(123)
    config = build_tiny_qwen3_5_config()
    backbone = Qwen3_5Model(config)
    model = MantisPointerModel(backbone=backbone, proj_dim=64)

    img_proc = Qwen2VLImageProcessorPil(
        patch_size=config.vision_config.patch_size,
        temporal_patch_size=config.vision_config.temporal_patch_size,
        merge_size=config.vision_config.spatial_merge_size,
        size={"shortest_edge": 64 * 64, "longest_edge": 1440 * 900},
    )

    # Variable resolutions in a single batch: 320x192 (6x10=60) and 256x160 (5x8=40)
    img1 = generate_macos_ui_screenshot(320, 192)
    img2 = generate_macos_ui_screenshot(256, 160)
    p1 = img_proc(images=img1, return_tensors="pt")
    p2 = img_proc(images=img2, return_tensors="pt")

    n1 = int(p1["image_grid_thw"][0, 1].item() // 2) * int(p1["image_grid_thw"][0, 2].item() // 2)
    n2 = int(p2["image_grid_thw"][0, 1].item() // 2) * int(p2["image_grid_thw"][0, 2].item() // 2)

    s1 = [config.vision_start_token_id] + [config.image_token_id] * n1 + [config.vision_end_token_id, 11, 12, 3]
    s2 = [config.vision_start_token_id] + [config.image_token_id] * n2 + [config.vision_end_token_id, 15, 3]

    max_len = max(len(s1), len(s2))
    input_ids = torch.zeros((2, max_len), dtype=torch.long)
    attention_mask = torch.zeros((2, max_len), dtype=torch.long)
    input_ids[0, : len(s1)] = torch.tensor(s1)
    attention_mask[0, : len(s1)] = 1
    input_ids[1, : len(s2)] = torch.tensor(s2)
    attention_mask[1, : len(s2)] = 1

    pixel_values = torch.cat([p1["pixel_values"], p2["pixel_values"]], dim=0)
    image_grid_thw = torch.cat([p1["image_grid_thw"], p2["image_grid_thw"]], dim=0)

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    assert out.probs.shape == (2, max(n1, n2))
    assert torch.allclose(out.probs.sum(dim=-1), torch.ones(2), atol=1e-5)

    loss_fn = SpatialPointerLoss()
    grid_hws = [
        (int(p1["image_grid_thw"][0, 1].item() // 2), int(p1["image_grid_thw"][0, 2].item() // 2)),
        (int(p2["image_grid_thw"][0, 1].item() // 2), int(p2["image_grid_thw"][0, 2].item() // 2)),
    ]
    bboxes = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.7, 0.7]])
    loss_out = loss_fn(out, grid_hws=grid_hws, target_bboxes=bboxes)
    loss_out.total.backward()

    # Confirm autograd reaches vision encoder, LLM embeddings, and pointer head
    assert model.backbone.visual.patch_embed.proj.weight.grad is not None
    assert float(model.backbone.visual.patch_embed.proj.weight.grad.abs().sum().item()) > 0.0
    assert model.backbone.language_model.embed_tokens.weight.grad is not None
    assert float(model.backbone.language_model.embed_tokens.weight.grad.abs().sum().item()) > 0.0
    assert model.pointer_head.vis_proj_2.weight.grad is not None
    assert float(model.pointer_head.vis_proj_2.weight.grad.abs().sum().item()) > 0.0

    # Freeze / unfreeze helpers
    model.freeze_backbone()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.pointer_head.parameters())
    model.unfreeze_backbone(unfreeze_vision=False, unfreeze_llm=True)
    assert not any(p.requires_grad for p in model.backbone.visual.parameters())
    assert all(p.requires_grad for p in model.backbone.language_model.parameters())

    # Save / reload pointer head roundtrip via safetensors
    ckpt_dir = model.save_pointer_head(tmp_path / "head_ckpt")
    model2 = MantisPointerModel(backbone=Qwen3_5Model(config), proj_dim=64)
    model2.load_pointer_head(ckpt_dir)
    for k, v in model.pointer_head.state_dict().items():
        assert torch.equal(v, model2.pointer_head.state_dict()[k])
