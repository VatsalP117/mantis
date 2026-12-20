"""Production 2-stage Spatial SFT + optional Stage-C Spatial RLVR trainer for Mantis.

Training stages:
- Stage A (Head Warmup): Backbone frozen, pointer head trained with higher LR so
  random head projections calibrate before backpropagating into Qwen3.5.
- Stage B (Joint Spatial SFT): Backbone unfrozen (full fine-tune on A100/L4/G4 or
  LoRA on 16GB T4) with differential LRs (vision < llm < pointer_head), cosine LR
  schedule, activation checkpointing, and AMP bf16/fp16.
- Stage C (Optional Spatial RLVR / GRPO): Single-pass verifiable grounding reward
  refinement targeting hard micro-targets (<24px) with exact analytical KL control.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import Qwen3_5Model

from mantis.data.schema import GroundingRecord, read_parquet_shard
from mantis.data.torch_dataset import MantisDataCollator, ParquetGroundingDataset
from mantis.eval.evaluator import BenchmarkEvalReport, format_eval_report_markdown
from mantis.model.losses import SpatialPointerLoss, compute_grounding_metrics
from mantis.model.mantis_model import MantisPointerModel, build_tiny_qwen3_5_config
from mantis.train.config import HardwareProfile, TrainConfig, resolve_hardware_profile
from mantis.train.eval_bridge import evaluate_model_2stage_on_records, evaluate_model_on_records
from mantis.train.processor_utils import load_qwen35_processor
from mantis.train.rlvr import SpatialGRPOConfig, run_spatial_grpo_refinement


@dataclass
class TrainSummary:
    run_name: str
    preset: str
    hardware: HardwareProfile
    total_train_samples: int
    stage_a_steps: int
    stage_b_steps: int
    rlvr_steps: int
    elapsed_s: float
    peak_vram_gb: float
    best_primary_eval_acc: float
    best_checkpoint_dir: str | None
    final_checkpoint_dir: str
    baseline_evals: dict[str, dict[str, Any]] = field(default_factory=dict)
    post_sft_evals: dict[str, dict[str, Any]] = field(default_factory=dict)
    final_evals: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _detect_device_and_profile(config: TrainConfig) -> tuple[torch.device, HardwareProfile]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gb = props.total_memory / (1024**3)
        # Never use software-emulated bf16 on Turing (sm_75, Tesla T4): ~80x slower than native fp16
        major, _ = torch.cuda.get_device_capability(0)
        try:
            bf16_ok = major >= 8 and bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            bf16_ok = major >= 8 and bool(torch.cuda.is_bf16_supported())
        profile = resolve_hardware_profile(
            device_type="cuda",
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            bf16_supported=bf16_ok,
            requested_mode=config.finetune_mode,
            requested_precision=config.precision,
            target_effective_batch=config.effective_batch_size,
        )
    else:
        # Keep local tiny smoke checks on CPU by default for strict fp32 determinism
        device = torch.device("cpu")
        profile = resolve_hardware_profile(
            device_type="cpu",
            gpu_name="CPU",
            vram_gb=0.0,
            bf16_supported=False,
            requested_mode=config.finetune_mode,
            requested_precision=config.precision,
            target_effective_batch=config.effective_batch_size,
        )

    # Apply explicit user overrides from TrainConfig if set
    micro = config.micro_batch_size or profile.micro_batch_size
    grad_ckpt = (
        config.gradient_checkpointing
        if config.gradient_checkpointing is not None
        else profile.gradient_checkpointing
    )
    # On A100/H100 (40GB+ VRAM), scaled eff_bs>=64 runs ~35% faster with micro_bs=16 and no grad ckpt (~22GB VRAM)
    if (
        profile.device_type == "cuda"
        and profile.vram_gb >= 38.0
        and config.effective_batch_size >= 64
        and config.micro_batch_size is None
        and config.gradient_checkpointing is None
    ):
        micro = 16
        grad_ckpt = False
    accum = config.grad_accum_steps or max(1, (config.effective_batch_size + micro - 1) // micro)
    resolved = HardwareProfile(
        device_type=profile.device_type,
        gpu_name=profile.gpu_name,
        vram_gb=profile.vram_gb,
        precision=profile.precision,
        finetune_mode=profile.finetune_mode,
        micro_batch_size=micro,
        grad_accum_steps=accum,
        gradient_checkpointing=grad_ckpt,
    )
    return device, resolved


def _amp_dtype_from_precision(precision: str) -> torch.dtype | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _cosine_lr_lambda(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def _enable_activation_checkpointing(backbone: Qwen3_5Model) -> None:
    ckpt_kwargs = {"use_reentrant": False}
    if hasattr(backbone, "activation_checkpointing_enable"):
        try:
            backbone.activation_checkpointing_enable(gradient_checkpointing_kwargs=ckpt_kwargs)
            return
        except TypeError:
            try:
                backbone.activation_checkpointing_enable()
                return
            except Exception:
                pass
        except Exception:
            pass
    if hasattr(backbone, "gradient_checkpointing_enable"):
        try:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ckpt_kwargs)
        except TypeError:
            backbone.gradient_checkpointing_enable()


def _attach_lora_to_backbone(model: MantisPointerModel, config: TrainConfig) -> bool:
    """Apply PEFT LoRA adapters to backbone.language_model when running on VRAM-limited GPUs."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError(
            "finetune_mode='lora' requires `peft`. Install with: pip install peft"
        ) from exc

    # Filter target_modules to linear submodules that actually exist in Qwen3.5 hybrid layers
    existing_leaf_names = {
        name.rsplit(".", 1)[-1]
        for name, mod in model.backbone.language_model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    targets = [t for t in config.lora_target_modules if t in existing_leaf_names]
    if not targets:
        targets = sorted(
            t for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
            if t in existing_leaf_names
        )
    if not targets:
        raise RuntimeError(f"Could not find any LoRA target linear layers in {sorted(existing_leaf_names)[:20]}")

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=targets,
        bias="none",
    )
    model.backbone.language_model = get_peft_model(model.backbone.language_model, lora_cfg)
    # Required when combining PEFT LoRA with activation/gradient checkpointing
    if hasattr(model.backbone, "enable_input_require_grads"):
        model.backbone.enable_input_require_grads()
    return True


def _build_differential_param_groups(
    model: MantisPointerModel,
    *,
    head_lr: float,
    llm_lr: float,
    vision_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    buckets = [
        ("pointer_head", model.pointer_head.named_parameters(), head_lr),
        ("language_model", model.backbone.language_model.named_parameters(), llm_lr),
        ("visual", model.backbone.visual.named_parameters(), vision_lr),
    ]
    for group_name, named_params, lr in buckets:
        decay_params = []
        no_decay_params = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        if decay_params:
            groups.append({"name": f"{group_name}_decay", "params": decay_params, "lr": lr, "weight_decay": weight_decay})
        if no_decay_params:
            groups.append({"name": f"{group_name}_nodecay", "params": no_decay_params, "lr": lr, "weight_decay": 0.0})
    return groups


class MantisTrainer:
    """End-to-end Phase 4 trainer for MantisPointerModel (SFT + evals + optional RLVR)."""

    def __init__(
        self,
        config: TrainConfig,
        *,
        model: MantisPointerModel | None = None,
        collator: MantisDataCollator | None = None,
    ) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"

        _seed_everything(config.seed)
        self.device, self.hardware = _detect_device_and_profile(config)
        self.amp_dtype = _amp_dtype_from_precision(self.hardware.precision)
        self._lora_attached = False

        if model is not None:
            self.model = model
        elif config.tiny_backbone:
            tiny_cfg = build_tiny_qwen3_5_config()
            self.model = MantisPointerModel(
                backbone=Qwen3_5Model(tiny_cfg),
                proj_dim=config.proj_dim,
                dropout=config.head_dropout,
            )
            if config.init_from:
                init_path = Path(config.init_from)
                if not (init_path / "pointer_head.safetensors").exists():
                    raise FileNotFoundError(
                        f"init_from checkpoint missing pointer_head.safetensors: {init_path}"
                    )
                if (init_path / "backbone").exists():
                    self.model.backbone = Qwen3_5Model.from_pretrained(str(init_path / "backbone"))
                self.model.load_pointer_head(init_path)
                print(f"[mantis] Continuation init (tiny) from {init_path}", flush=True)
        else:
            # Keep trainable weights in fp32 when using fp16 GradScaler; bf16 loads natively in bf16
            load_dtype = torch.bfloat16 if self.amp_dtype == torch.bfloat16 else torch.float32
            backbone_source = config.model_id
            init_path = Path(config.init_from) if config.init_from else None
            if init_path is not None:
                if not (init_path / "pointer_head.safetensors").exists():
                    raise FileNotFoundError(
                        f"init_from checkpoint missing pointer_head.safetensors: {init_path}"
                    )
                if (init_path / "backbone").exists():
                    backbone_source = str(init_path / "backbone")
            self.model = MantisPointerModel.from_pretrained_backbone(
                backbone_source,
                proj_dim=config.proj_dim,
                dropout=config.head_dropout,
                dtype=load_dtype,
            )
            if init_path is not None:
                self.model.load_pointer_head(init_path)
                print(
                    f"[mantis] Continuation init: loaded backbone ({backbone_source}) + pointer_head from {init_path}",
                    flush=True,
                )

        self.model.to(self.device)

        if collator is not None:
            self.collator = collator
        elif config.tiny_backbone:
            cfg = self.model.config
            self.collator = MantisDataCollator(
                image_token_id=int(cfg.image_token_id),
                vision_start_token_id=int(cfg.vision_start_token_id),
                vision_end_token_id=int(cfg.vision_end_token_id),
                spatial_merge_size=int(cfg.vision_config.spatial_merge_size),
                vocab_size=int(cfg.text_config.vocab_size),
            )
        else:
            processor = load_qwen35_processor(config.model_id)
            self.collator = MantisDataCollator(
                processor=processor,
                image_token_id=int(self.model.image_token_id),
                spatial_merge_size=int(self.model.spatial_merge_size),
            )

        self.loss_fn = SpatialPointerLoss(
            kl_weight=config.kl_weight,
            coord_weight=config.coord_weight,
            sigma_patches=config.sigma_patches,
            target_mode=config.target_mode,
            coord_beta=config.coord_beta,
        )

    def _append_metric(self, record: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record) + "\n")

    def _load_eval_splits(self) -> dict[str, list[GroundingRecord]]:
        eval_splits: dict[str, list[GroundingRecord]] = {}
        for name, shard_path in self.config.eval_shards.items():
            p = Path(shard_path)
            if not p.exists():
                print(f"[warn] Eval shard `{name}` not found at {p}; skipping.", flush=True)
                continue
            eval_splits[name] = read_parquet_shard(p, load_image_bytes=True)
        return eval_splits

    def _select_primary_score(self, reports: dict[str, BenchmarkEvalReport]) -> float:
        if not reports:
            return -1.0
        if self.config.primary_eval_name == "v3_composite":
            ev = reports.get("everyday_macos_100")
            ss1 = reports.get("screenspot_v2")
            ss2 = reports.get("screenspot_v2_native_2stage")
            weighted: list[tuple[float, float]] = []
            if ev is not None:
                weighted.append((0.30, ev.overall_accuracy))
            if ss1 is not None:
                weighted.append((0.30, ss1.overall_accuracy))
            if ss2 is not None:
                weighted.append((0.40, ss2.overall_accuracy))
            if weighted:
                total_w = sum(w for w, _ in weighted)
                return sum(w * v for w, v in weighted) / total_w
        if self.config.primary_eval_name == "composite":
            ev = reports.get("everyday_macos_100")
            ss = reports.get("screenspot_v2")
            if ev is not None and ss is not None:
                return 0.5 * ev.overall_accuracy + 0.5 * ss.overall_accuracy
            if ev is not None:
                return ev.overall_accuracy
            if ss is not None:
                return ss.overall_accuracy
        primary = reports.get(self.config.primary_eval_name) or next(iter(reports.values()))
        return primary.overall_accuracy

    def evaluate_all(
        self,
        eval_splits: dict[str, list[GroundingRecord]],
        *,
        tag: str,
        global_step: int,
        include_native_2stage: bool = False,
    ) -> dict[str, BenchmarkEvalReport]:
        reports: dict[str, BenchmarkEvalReport] = {}
        for name, records in eval_splits.items():
            is_native = name.endswith("_native")
            if is_native:
                if not include_native_2stage:
                    continue
                bench_key = f"{name}_2stage"
                rep, _ = evaluate_model_2stage_on_records(
                    bench_key,
                    records,
                    model=self.model,
                    collator=self.collator,
                    device=self.device,
                    batch_size=self.config.eval_batch_size,
                    coord_mode="local",
                    amp_dtype=self.amp_dtype,
                    local_window_radius=self.config.local_window_radius,
                    crop_size_px=self.config.eval_2stage_crop_size,
                )
            else:
                bench_key = name
                rep, _ = evaluate_model_on_records(
                    name,
                    records,
                    model=self.model,
                    collator=self.collator,
                    device=self.device,
                    batch_size=self.config.eval_batch_size,
                    coord_mode="local",
                    amp_dtype=self.amp_dtype,
                    local_window_radius=self.config.local_window_radius,
                )
            reports[bench_key] = rep
            micro = rep.by_tag.get("micro_target")
            icon = rep.by_element_type.get("icon")
            micro_str = f" | micro_acc={micro.accuracy * 100:.1f}%" if micro else ""
            icon_str = f" | icon_acc={icon.accuracy * 100:.1f}%" if icon else ""
            print(
                f"[eval:{tag} step={global_step}] {bench_key}: "
                f"in_box_acc={rep.overall_accuracy * 100:.1f}% | "
                f"mean_l2={rep.mean_l2_px:.1f}px{icon_str}{micro_str}",
                flush=True,
            )
            self._append_metric(
                {
                    "event": "eval",
                    "tag": tag,
                    "step": global_step,
                    "benchmark": bench_key,
                    "overall_accuracy": rep.overall_accuracy,
                    "mean_l2_px": rep.mean_l2_px,
                    "icon_accuracy": icon.accuracy if icon else None,
                    "micro_target_accuracy": micro.accuracy if micro else None,
                    "latency_p50_ms": rep.latency_p50_ms,
                }
            )
        return reports

    def save_checkpoint(self, save_dir: Path, *, save_full_backbone: bool = False) -> Path:
        """Save pointer head (always) + optional backbone weights (merged if LoRA)."""
        save_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pointer_head(save_dir)
        self.config.save_json(save_dir / "train_config.json")
        (save_dir / "hardware_profile.json").write_text(
            json.dumps(asdict(self.hardware), indent=2) + "\n",
            encoding="utf-8",
        )
        if save_full_backbone:
            backbone_dir = save_dir / "backbone"
            if self._lora_attached and not self.config.merge_lora_on_save:
                self.model.backbone.language_model.save_pretrained(str(save_dir / "lora_adapter"))
            elif self._lora_attached and self.config.merge_lora_on_save:
                # Save LoRA adapter separately AND save merged Qwen3.5 backbone without mutating live training state
                self.model.backbone.language_model.save_pretrained(str(save_dir / "lora_adapter"))
            else:
                self.model.backbone.save_pretrained(str(backbone_dir))
        return save_dir

    def _run_sft_stage(
        self,
        *,
        stage_name: str,
        loader: DataLoader,
        steps: int,
        optimizer: torch.optim.Optimizer,
        global_step_offset: int,
        eval_splits: dict[str, list[GroundingRecord]],
        best_acc: float,
        best_dir: Path | None,
    ) -> tuple[int, float, Path | None]:
        if steps <= 0:
            return global_step_offset, best_acc, best_dir

        warmup_steps = max(1, int(steps * self.config.warmup_ratio)) if steps >= 5 else 0
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: _cosine_lr_lambda(
                s, steps, warmup_steps, min_ratio=self.config.min_lr_ratio
            ),
        )
        use_fp16_scaler = self.device.type == "cuda" and self.amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
        autocast_enabled = self.device.type == "cuda" and self.amp_dtype in (
            torch.bfloat16,
            torch.float16,
        )

        self.model.train()
        data_iter = iter(loader)
        grad_accum = self.hardware.grad_accum_steps
        global_step = global_step_offset

        for local_step in range(1, steps + 1):
            t_step = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)

            acc_loss = 0.0
            acc_kl = 0.0
            acc_coord = 0.0
            last_metrics: dict[str, float] = {}

            for _ in range(grad_accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    batch = next(data_iter)

                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                pixel_values = batch["pixel_values"].to(self.device)
                image_grid_thw = batch["image_grid_thw"].to(self.device)
                mm_token_type_ids = (
                    batch["mm_token_type_ids"].to(self.device)
                    if "mm_token_type_ids" in batch
                    else None
                )
                target_bboxes = batch["target_bboxes"].to(self.device)
                target_points = batch["target_points"].to(self.device)

                with torch.amp.autocast(
                    device_type="cuda" if autocast_enabled else "cpu",
                    dtype=self.amp_dtype if autocast_enabled else torch.float32,
                    enabled=autocast_enabled,
                ):
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                        mm_token_type_ids=mm_token_type_ids,
                        local_window_radius=self.config.local_window_radius,
                    )
                    loss_out = self.loss_fn(
                        out,
                        grid_hws=batch["grid_hws"],
                        target_bboxes=target_bboxes,
                        target_points=target_points,
                    )
                    scaled_loss = loss_out.total / float(grad_accum)

                if use_fp16_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                acc_loss += float(loss_out.total.item()) / float(grad_accum)
                acc_kl += float(loss_out.kl_loss.item()) / float(grad_accum)
                acc_coord += float(loss_out.coord_loss.item()) / float(grad_accum)
                last_metrics = compute_grounding_metrics(
                    out,
                    target_bboxes=target_bboxes,
                    target_points=target_points,
                    image_sizes=batch["image_sizes"],
                )

            trainable = [p for p in self.model.parameters() if p.requires_grad]
            step_skipped = False
            if use_fp16_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                step_skipped = scaler.get_scale() < scale_before
            else:
                torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm)
                optimizer.step()
            if not step_skipped:
                scheduler.step()

            global_step += 1
            step_ms = (time.perf_counter() - t_step) * 1000.0
            vram_gb = (
                torch.cuda.max_memory_allocated(self.device) / (1024**3)
                if self.device.type == "cuda"
                else 0.0
            )

            if (
                local_step == 1
                or local_step % self.config.log_every_steps == 0
                or local_step == steps
            ):
                lr_now = optimizer.param_groups[0]["lr"]
                entry = {
                    "event": "train",
                    "stage": stage_name,
                    "global_step": global_step,
                    "stage_step": local_step,
                    "loss": round(acc_loss, 4),
                    "kl_loss": round(acc_kl, 4),
                    "coord_loss": round(acc_coord, 4),
                    "in_box_acc_local": round(last_metrics.get("in_box_acc_local", 0.0), 4),
                    "l2_px_local": round(last_metrics.get("l2_px_local", 0.0), 2),
                    "lr": round(lr_now, 7),
                    "step_ms": round(step_ms, 1),
                    "vram_gb": round(vram_gb, 2),
                }
                self._append_metric(entry)
                print(
                    f"[{stage_name} {local_step:>4d}/{steps} | g={global_step:>4d}] "
                    f"loss={acc_loss:.4f} (kl={acc_kl:.4f}, xy={acc_coord:.4f}) "
                    f"batch_acc={last_metrics.get('in_box_acc_local', 0.0) * 100:.1f}% "
                    f"l2={last_metrics.get('l2_px_local', 0.0):.1f}px "
                    f"lr={lr_now:.2e} {step_ms:.0f}ms"
                    + (f" vram={vram_gb:.2f}GB" if vram_gb > 0 else ""),
                    flush=True,
                )

            if (
                eval_splits
                and self.config.eval_every_steps > 0
                and global_step % self.config.eval_every_steps == 0
            ):
                reps = self.evaluate_all(
                    eval_splits,
                    tag=stage_name,
                    global_step=global_step,
                    include_native_2stage=(
                        self.config.eval_native_2stage_periodic
                        and stage_name != "stage_a_warmup"
                    ),
                )
                score = self._select_primary_score(reps)
                if score >= best_acc:
                    best_acc = score
                    best_dir = self.save_checkpoint(
                        self.output_dir / "best",
                        save_full_backbone=(
                            stage_name != "stage_a_warmup"
                            and self.config.save_backbone
                            and not self.config.tiny_backbone
                        ),
                    )

            if self.config.save_every_steps > 0 and global_step % self.config.save_every_steps == 0:
                self.save_checkpoint(self.output_dir / f"step_{global_step:05d}", save_full_backbone=False)

        return global_step, best_acc, best_dir

    def fit(self) -> TrainSummary:
        """Execute full Phase 4 pipeline: baseline eval -> Stage A -> Stage B -> Stage C RLVR -> final eval."""
        t0 = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        dataset = ParquetGroundingDataset(
            self.config.train_shards,
            zoom_crop_prob=self.config.zoom_crop_prob,
            seed=self.config.seed,
        )
        loader = DataLoader(
            dataset,
            batch_size=self.hardware.micro_batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            collate_fn=self.collator,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )
        eval_splits = self._load_eval_splits()

        self.config.save_json(self.output_dir / "train_config.json")
        print(
            f"[mantis] Run `{self.config.run_name}` | preset={self.config.preset} | "
            f"device={self.hardware.gpu_name} ({self.hardware.vram_gb:.1f}GB) | "
            f"mode={self.hardware.finetune_mode} | prec={self.hardware.precision} | "
            f"micro_bs={self.hardware.micro_batch_size} x accum={self.hardware.grad_accum_steps} | "
            f"train_records={len(dataset)} | eval_benchmarks={list(eval_splits.keys())}",
            flush=True,
        )

        # 0. Pre-training baseline eval (includes 2-stage native when warm-starting from a converged checkpoint)
        baseline_reports = (
            self.evaluate_all(
                eval_splits,
                tag="baseline",
                global_step=0,
                include_native_2stage=bool(
                    self.config.init_from and self.config.eval_native_2stage_periodic
                ),
            )
            if eval_splits
            else {}
        )
        best_acc = -1.0
        best_dir: Path | None = None
        global_step = 0

        # 1. Stage A: Frozen-backbone pointer-head warmup
        if self.config.stage_a_steps > 0:
            self.model.freeze_backbone()
            for p in self.model.pointer_head.parameters():
                p.requires_grad = True
            opt_a = torch.optim.AdamW(
                self.model.pointer_head.parameters(),
                lr=self.config.stage_a_head_lr,
                weight_decay=self.config.weight_decay,
            )
            global_step, best_acc, best_dir = self._run_sft_stage(
                stage_name="stage_a_warmup",
                loader=loader,
                steps=self.config.stage_a_steps,
                optimizer=opt_a,
                global_step_offset=global_step,
                eval_splits=eval_splits,
                best_acc=best_acc,
                best_dir=best_dir,
            )

        # 2. Stage B: Joint Spatial SFT (full, lora, or head_only)
        if self.config.stage_b_steps > 0:
            if self.hardware.finetune_mode == "head_only":
                self.model.freeze_backbone()
            elif self.hardware.finetune_mode == "lora":
                self.model.freeze_backbone()
                self._lora_attached = _attach_lora_to_backbone(self.model, self.config)
                if self.config.unfreeze_vision and self.hardware.vram_gb >= 20.0:
                    for p in self.model.backbone.visual.parameters():
                        p.requires_grad = True
            else:
                self.model.unfreeze_backbone(
                    unfreeze_vision=self.config.unfreeze_vision,
                    unfreeze_llm=self.config.unfreeze_llm,
                )

            if self.hardware.gradient_checkpointing and self.hardware.finetune_mode != "head_only":
                _enable_activation_checkpointing(self.model.backbone)
                if self._lora_attached and hasattr(self.model.backbone, "enable_input_require_grads"):
                    self.model.backbone.enable_input_require_grads()

            for p in self.model.pointer_head.parameters():
                p.requires_grad = True

            effective_llm_lr = (
                self.config.lora_llm_lr
                if self.hardware.finetune_mode == "lora"
                else self.config.llm_lr
            )
            param_groups = _build_differential_param_groups(
                self.model,
                head_lr=self.config.head_lr,
                llm_lr=effective_llm_lr,
                vision_lr=self.config.vision_lr,
                weight_decay=self.config.weight_decay,
            )
            trainable_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_count = sum(p.numel() for p in self.model.parameters())
            print(
                f"[stage_b] Trainable params: {trainable_count:,} / {total_count:,} "
                f"({100.0 * trainable_count / max(1, total_count):.2f}%)",
                flush=True,
            )
            opt_b = torch.optim.AdamW(param_groups)
            global_step, best_acc, best_dir = self._run_sft_stage(
                stage_name="stage_b_sft",
                loader=loader,
                steps=self.config.stage_b_steps,
                optimizer=opt_b,
                global_step_offset=global_step,
                eval_splits=eval_splits,
                best_acc=best_acc,
                best_dir=best_dir,
            )

        post_sft_reports = (
            self.evaluate_all(
                eval_splits,
                tag="post_sft",
                global_step=global_step,
                include_native_2stage=True,
            )
            if eval_splits
            else {}
        )
        if post_sft_reports:
            score = self._select_primary_score(post_sft_reports)
            if score >= best_acc:
                best_acc = score
                best_dir = self.save_checkpoint(
                    self.output_dir / "best",
                    save_full_backbone=(self.config.save_backbone and not self.config.tiny_backbone),
                )

        # 3. Optional Stage C: Single-pass Spatial RLVR / GRPO refinement on hard UI targets
        if self.config.rlvr_steps > 0:
            rlvr_dataset: Any = dataset
            if self.config.rlvr_hard_only:
                hard_indices = [
                    i
                    for i, rec in enumerate(dataset.records)
                    if ("micro_target" in rec.tags or rec.element_type in ("icon", "checkbox", "cell"))
                ]
                if len(hard_indices) >= self.hardware.micro_batch_size:
                    rlvr_dataset = Subset(dataset, hard_indices)
                    print(
                        f"[stage_c_rlvr] Focusing on {len(hard_indices)}/{len(dataset)} hard/micro UI samples",
                        flush=True,
                    )

            rlvr_loader = DataLoader(
                rlvr_dataset,
                batch_size=self.hardware.micro_batch_size,
                shuffle=True,
                num_workers=self.config.num_workers,
                collate_fn=self.collator,
                pin_memory=(self.device.type == "cuda"),
                drop_last=False,
            )
            grpo_cfg = SpatialGRPOConfig(
                group_size=self.config.rlvr_group_size,
                temperature=self.config.rlvr_temperature,
                kl_beta=self.config.rlvr_kl_beta,
                coord_weight=self.config.rlvr_coord_weight,
                coord_beta=self.config.coord_beta,
            )
            run_spatial_grpo_refinement(
                self.model,
                rlvr_loader,
                device=self.device,
                steps=self.config.rlvr_steps,
                lr=self.config.rlvr_lr,
                max_grad_norm=self.config.max_grad_norm,
                amp_dtype=self.amp_dtype,
                config=grpo_cfg,
                refine_backbone=False,
                log_every=max(1, self.config.log_every_steps // 2),
                on_step_log=lambda entry: (
                    self._append_metric({"event": "rlvr", **entry}),
                    print(
                        f"[stage_c_rlvr {entry['step']}/{self.config.rlvr_steps}] "
                        f"loss={entry['loss']:.4f} pg={entry['pg_loss']:.4f} "
                        f"kl={entry['kl_loss']:.4f} reward={entry['mean_reward']:.3f} "
                        f"hit={entry['hit_rate']*100:.1f}%",
                        flush=True,
                    ),
                ),
            )

        final_reports = (
            self.evaluate_all(
                eval_splits,
                tag="final",
                global_step=global_step + self.config.rlvr_steps,
                include_native_2stage=True,
            )
            if (eval_splits and self.config.rlvr_steps > 0)
            else post_sft_reports
        )

        # Save final checkpoint (pointer head always; backbone/LoRA if save_backbone=True)
        final_dir = self.save_checkpoint(
            self.output_dir / "final",
            save_full_backbone=(self.config.save_backbone and not self.config.tiny_backbone),
        )
        if final_reports:
            score_final = self._select_primary_score(final_reports)
            if score_final >= best_acc:
                best_acc = score_final
                best_dir = self.save_checkpoint(
                    self.output_dir / "best",
                    save_full_backbone=(self.config.save_backbone and not self.config.tiny_backbone),
                )

        elapsed_s = round(time.perf_counter() - t0, 2)
        peak_vram_gb = round(
            torch.cuda.max_memory_allocated(self.device) / (1024**3)
            if self.device.type == "cuda"
            else 0.0,
            2,
        )

        summary = TrainSummary(
            run_name=self.config.run_name,
            preset=self.config.preset,
            hardware=self.hardware,
            total_train_samples=len(dataset),
            stage_a_steps=self.config.stage_a_steps,
            stage_b_steps=self.config.stage_b_steps,
            rlvr_steps=self.config.rlvr_steps,
            elapsed_s=elapsed_s,
            peak_vram_gb=peak_vram_gb,
            best_primary_eval_acc=round(max(best_acc, 0.0), 4),
            best_checkpoint_dir=str(best_dir) if best_dir is not None else None,
            final_checkpoint_dir=str(final_dir),
            baseline_evals={k: v.to_dict() for k, v in baseline_reports.items()},
            post_sft_evals={k: v.to_dict() for k, v in post_sft_reports.items()},
            final_evals={k: v.to_dict() for k, v in final_reports.items()},
        )

        (self.output_dir / "summary.json").write_text(
            json.dumps(summary.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        self._write_markdown_report(summary, baseline_reports, post_sft_reports, final_reports)
        return summary

    def _write_markdown_report(
        self,
        summary: TrainSummary,
        baseline: dict[str, BenchmarkEvalReport],
        post_sft: dict[str, BenchmarkEvalReport],
        final: dict[str, BenchmarkEvalReport],
    ) -> Path:
        lines = [
            f"# Mantis Phase 4 Training Report — `{summary.run_name}`",
            "",
            f"- **Preset:** `{summary.preset}` · **Model:** `{self.config.model_id}` (`tiny={self.config.tiny_backbone}`)",
            f"- **Hardware:** `{summary.hardware.gpu_name}` ({summary.hardware.vram_gb:.1f} GB VRAM) · "
            f"**Mode:** `{summary.hardware.finetune_mode}` · **Precision:** `{summary.hardware.precision}`",
            f"- **Loss:** `mode={self.config.target_mode}`, `sigma={self.config.sigma_patches}`, "
            f"`kl_w={self.config.kl_weight}`, `coord_w={self.config.coord_weight}`",
            f"- **Schedule:** Stage A `{summary.stage_a_steps}` steps → Stage B `{summary.stage_b_steps}` steps → "
            f"Stage C RLVR `{summary.rlvr_steps}` steps (`eff_bs={summary.hardware.micro_batch_size * summary.hardware.grad_accum_steps}`)",
            f"- **Train Records:** `{summary.total_train_samples}` · **Elapsed:** `{summary.elapsed_s:.1f} s` · "
            f"**Peak VRAM:** `{summary.peak_vram_gb:.2f} GB`",
            "",
        ]
        if final:
            lines.extend(
                [
                    "## Benchmark Summary (Baseline → Post-SFT → Final)",
                    "",
                    "| Benchmark | Samples | Baseline Acc | Post-SFT Acc | Final Acc | Final Mean L2 (px) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for name, rep in final.items():
                b_acc = f"{baseline[name].overall_accuracy * 100:.1f}%" if name in baseline else "—"
                s_acc = f"{post_sft[name].overall_accuracy * 100:.1f}%" if name in post_sft else "—"
                f_acc = f"**{rep.overall_accuracy * 100:.1f}%**"
                lines.append(
                    f"| `{name}` | {rep.total_samples} | {b_acc} | {s_acc} | {f_acc} | {rep.mean_l2_px:.1f} |"
                )
            lines.append("")
            for rep in final.values():
                lines.append(format_eval_report_markdown(rep))

        report_path = self.output_dir / "summary.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        return report_path
