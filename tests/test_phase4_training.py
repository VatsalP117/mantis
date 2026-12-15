"""Unit tests for Phase 4 training harness, Spatial GRPO/RLVR, eval bridge, and Colab GPU poller.

All tests run locally with 0 Colab credits and zero network/HF model downloads.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import Qwen3_5Model

from mantis.data.hygiene import finalize_record_with_image
from mantis.data.schema import GroundingRecord, write_parquet_shard
from mantis.data.torch_dataset import MantisDataCollator, ParquetGroundingDataset
from mantis.model.mantis_model import MantisPointerModel, build_tiny_qwen3_5_config
from mantis.train.config import TrainConfig, build_preset_config, resolve_hardware_profile
from mantis.train.eval_bridge import build_model_predictor, evaluate_model_on_records
from mantis.train.rlvr import (
    SpatialGRPOConfig,
    _verifiable_patch_rewards,
    compute_spatial_grpo_loss,
    run_spatial_grpo_refinement,
)
from mantis.train.trainer import MantisTrainer
from scripts.colab_poll_and_train import (
    AttemptRecord,
    build_workspace_bundle,
    poll_until_gpu_available,
    try_allocate_gpu,
)


def _make_synthetic_records(n: int = 8) -> list[GroundingRecord]:
    records: list[GroundingRecord] = []
    for i in range(n):
        img = Image.new("RGB", (160, 96), color=(24 + i * 5, 28, 36))
        x1 = 0.1 + 0.08 * (i % 4)
        y1 = 0.15 + 0.2 * (i // 4)
        x2 = x1 + 0.12
        y2 = y1 + 0.16
        rec = GroundingRecord(
            sample_id=f"p4_test_{i:03d}",
            source="unit_test",
            split="train",
            width=160,
            height=96,
            instruction=f"click control {i}",
            raw_label=f"control {i}",
            bbox_norm=(x1, y1, x2, y2),
            point_norm=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
            element_type="icon" if i % 2 == 0 else "button",
            app_or_domain="slack" if i % 2 == 0 else "sheets",
            tags=("micro_target",) if i % 2 == 0 else ("form_field",),
        )
        records.append(finalize_record_with_image(rec, img, max_width=160, max_height=96))
    return records


def test_hardware_profile_auto_selection_across_colab_gpus() -> None:
    a100 = resolve_hardware_profile(
        device_type="cuda", gpu_name="NVIDIA A100-SXM4-40GB", vram_gb=40.0, bf16_supported=True
    )
    assert a100.precision == "bf16"
    assert a100.finetune_mode == "full"
    assert a100.micro_batch_size == 8

    l4 = resolve_hardware_profile(
        device_type="cuda", gpu_name="NVIDIA L4", vram_gb=22.5, bf16_supported=True
    )
    assert l4.precision == "bf16"
    assert l4.finetune_mode == "full"
    assert l4.gradient_checkpointing is True

    t4 = resolve_hardware_profile(
        device_type="cuda", gpu_name="Tesla T4", vram_gb=15.0, bf16_supported=False
    )
    assert t4.precision == "fp16"
    assert t4.finetune_mode == "lora"
    assert t4.gradient_checkpointing is True


def test_train_config_presets_and_json_roundtrip(tmp_path: Path) -> None:
    cfg = build_preset_config("colab_sft_640_rlvr", run_name="test_run", rlvr_steps=50, init_from="best/ckpt")
    out = cfg.save_json(tmp_path / "cfg.json")
    loaded = TrainConfig.from_json(out)
    assert loaded.run_name == "test_run"
    assert loaded.rlvr_steps == 50
    assert loaded.target_mode == "gaussian"
    assert loaded.init_from == "best/ckpt"
    assert loaded.rlvr_kl_beta == 0.3
    assert loaded.rlvr_hard_only is False


def test_spatial_grpo_loss_verifiable_rewards_and_gradients() -> None:
    torch.manual_seed(0)
    cfg = build_tiny_qwen3_5_config()
    model = MantisPointerModel(backbone=Qwen3_5Model(cfg), proj_dim=64)
    vis = torch.randn(2, 15, cfg.text_config.hidden_size)
    qry = torch.randn(2, cfg.text_config.hidden_size)
    grid_hws = [(3, 5), (3, 5)]
    out = model.pointer_head(vis, qry, grid_hws=grid_hws)

    # Micro-target smaller than one patch still gets cell-overlap reward > 0 on >=1 patch
    micro_bboxes = torch.tensor(
        [[0.21, 0.31, 0.23, 0.33], [0.60, 0.50, 0.85, 0.85]], dtype=torch.float32
    )
    patch_r = _verifiable_patch_rewards(out.patch_centers, grid_hws, out.visual_mask, micro_bboxes)
    assert float(patch_r[0].max().item()) >= 0.5
    assert float(patch_r[1].max().item()) == 1.0

    ref_log_probs = out.log_probs.detach().clone()
    grpo = compute_spatial_grpo_loss(
        out,
        ref_log_probs=ref_log_probs,
        grid_hws=grid_hws,
        target_bboxes=micro_bboxes,
        config=SpatialGRPOConfig(group_size=8, kl_beta=0.05),
    )
    assert torch.isfinite(grpo.total_loss)
    assert float(grpo.kl_loss.item()) < 1e-5  # pi == pi_ref initially

    grpo.total_loss.backward()
    grad_norm = sum(
        float(p.grad.norm().item())
        for p in model.pointer_head.parameters()
        if p.grad is not None
    )
    assert grad_norm > 0.0


def test_end_to_end_trainer_sft_eval_and_rlvr(tmp_path: Path) -> None:
    train_recs = _make_synthetic_records(8)
    eval_recs = _make_synthetic_records(4)
    train_shard = write_parquet_shard(train_recs, tmp_path / "train.parquet")
    eval_shard = write_parquet_shard(eval_recs, tmp_path / "everyday_macos_100.parquet")

    cfg = build_preset_config(
        "tiny_smoke",
        run_name="unit_smoke",
        stage_a_steps=2,
        stage_b_steps=3,
        rlvr_steps=2,
        eval_every_steps=3,
        log_every_steps=1,
        save_every_steps=5,
        train_shards=[str(train_shard)],
        eval_shards={"everyday_macos_100": str(eval_shard)},
        output_dir=str(tmp_path / "out"),
    )

    trainer = MantisTrainer(cfg)
    summary = trainer.fit()

    assert summary.total_train_samples == 8
    assert summary.stage_a_steps == 2
    assert summary.stage_b_steps == 3
    assert summary.rlvr_steps == 2
    assert "everyday_macos_100" in summary.baseline_evals
    assert "everyday_macos_100" in summary.post_sft_evals
    assert "everyday_macos_100" in summary.final_evals
    assert (tmp_path / "out" / "final" / "pointer_head.safetensors").exists()
    assert (tmp_path / "out" / "summary.md").exists()
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "metrics.jsonl").exists()

    # Verify single-sample predictor agrees with batched evaluator
    pred_fn = build_model_predictor(trainer.model, trainer.collator, device=trainer.device)
    batched_rep, batched_outcomes = evaluate_model_on_records(
        "check", eval_recs, model=trainer.model, collator=trainer.collator, device=trainer.device, batch_size=2
    )
    assert batched_rep.total_samples == 4
    single_xy = pred_fn(
        ParquetGroundingDataset([eval_shard])[0]["image"],
        eval_recs[0].instruction,
    )
    assert abs(single_xy[0] - batched_outcomes[0].pred_xy[0]) < 1e-4
    assert abs(single_xy[1] - batched_outcomes[0].pred_xy[1]) < 1e-4


def test_colab_poller_retries_priority_and_holds_session(tmp_path: Path) -> None:
    """Verify poller handles 503/TIMEOUT/400 and holds the first acquired GPU without stopping it."""
    responses = [
        ("A100", "TIMEOUT", None),
        ("L4", "UNAVAILABLE", 503),
        ("H100", "REJECTED", 400),
        ("A100", "REFUSED", 412),
        ("L4", "ACQUIRED", 200),
    ]
    call_log: list[tuple[int, str]] = []
    sleeps: list[float] = []

    def fake_alloc(
        colab_bin: str,
        session_name: str,
        gpu: str,
        *,
        timeout_s: int = 35,
        high_mem: bool = False,
        round_num: int = 1,
    ) -> AttemptRecord:
        call_log.append((round_num, gpu))
        exp_gpu, status, code = responses.pop(0)
        assert gpu == exp_gpu
        return AttemptRecord(
            round_num=round_num,
            timestamp_utc="2026-01-01T00:00:00Z",
            requested_gpu=gpu,
            status=status,
            assigned_gpu="L4" if status == "ACQUIRED" else None,
            http_status=code,
            elapsed_s=1.0,
            detail=status,
        )

    status_file = tmp_path / "poll_status.json"
    acquired = poll_until_gpu_available(
        "colab",
        session_name="mantis-test",
        gpus=["A100", "L4", "H100"],
        interval_s=5.0,
        jitter_s=0.0,
        status_file=status_file,
        notify=False,
        sleep_fn=lambda s: sleeps.append(s),
        allocate_fn=fake_alloc,
        ccu_fn=lambda _: {"currentBalance": 200.0, "assignmentsCount": 0, "eligibleGpus": []},
        inspect_gpu_fn=lambda _b, _s: ("NVIDIA L4", 23034),
        url_fn=lambda _b, _s: "https://colab.research.google.com/fake",
    )

    assert acquired.assigned_gpu == "L4"
    assert acquired.rounds_waited == 2
    assert acquired.gpu_hardware_name == "NVIDIA L4"
    assert acquired.vram_mb == 23034
    assert sleeps == [5.0]
    # H100 was rejected in round 1 and dropped before round 2
    assert call_log == [(1, "A100"), (1, "L4"), (1, "H100"), (2, "A100"), (2, "L4")]
    status_data = json.loads(status_file.read_text(encoding="utf-8"))
    assert status_data["state"] == "ACQUIRED"


def test_try_allocate_gpu_parses_503_and_200() -> None:
    def fake_503(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="",
            stderr="colab_cli.client - DEBUG - Request: POST\nResponse: 503 Service Unavailable\n",
        )

    r1 = try_allocate_gpu("colab", "s1", "A100", runner=fake_503)
    assert r1.status == "UNAVAILABLE"
    assert r1.http_status == 503
    assert r1.assigned_gpu is None

    def fake_200(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout='{"accelerator": "L4"}\n',
            stderr="colab_cli.client - DEBUG - Request: POST\nResponse: 200 OK\n",
        )

    r2 = try_allocate_gpu("colab", "s1", "L4", runner=fake_200)
    assert r2.status == "ACQUIRED"
    assert r2.assigned_gpu == "L4"
    assert r2.http_status == 200


def test_workspace_bundle_packs_code_and_eval(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    tar_path = build_workspace_bundle(repo_root, tmp_path / "bundle.tar.gz")
    assert tar_path.exists()
    assert tar_path.stat().st_size > 10_000
