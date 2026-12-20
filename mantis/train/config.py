"""Phase 4 training configuration, named presets, and GPU hardware auto-tuning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal

from mantis.model.losses import TargetMode

FinetuneMode = Literal["auto", "full", "lora", "head_only"]
PrecisionMode = Literal["auto", "bf16", "fp16", "fp32"]


@dataclass(frozen=True)
class HardwareProfile:
    """Resolved hardware-specific training knobs for A100 / L4 / G4 / T4 / MPS / CPU."""

    device_type: str  # cuda | mps | cpu
    gpu_name: str
    vram_gb: float
    precision: Literal["bf16", "fp16", "fp32"]
    finetune_mode: Literal["full", "lora", "head_only"]
    micro_batch_size: int
    grad_accum_steps: int
    gradient_checkpointing: bool


def resolve_hardware_profile(
    *,
    device_type: str,
    gpu_name: str = "",
    vram_gb: float = 0.0,
    bf16_supported: bool = False,
    requested_mode: FinetuneMode = "auto",
    requested_precision: PrecisionMode = "auto",
    target_effective_batch: int = 32,
) -> HardwareProfile:
    """Select safe VRAM-bounded batch size, precision, and finetune mode for any GPU.

    Design rationale (Qwen/Qwen3.5-0.8B ~0.85B params, ~1.7 GB in 16-bit):
    - A100 (40-80 GB): bf16 + full fine-tuning, micro_batch=8..16, fast throughput.
    - L4 / G4 (24+ GB): bf16 + full fine-tuning + activation checkpointing, micro_batch=4.
    - T4 (15-16 GB, Turing, no native bf16): fp16 + LoRA + activation checkpointing, micro_batch=4.
    - CPU / MPS (local sanity checks): fp32 + full (tiny backbone), micro_batch=4.
    """
    dev = device_type.lower()
    upper_name = gpu_name.upper()

    if dev != "cuda":
        prec: Literal["bf16", "fp16", "fp32"] = (
            "fp32" if requested_precision == "auto" else requested_precision  # type: ignore[assignment]
        )
        mode: Literal["full", "lora", "head_only"] = (
            "full" if requested_mode == "auto" else requested_mode  # type: ignore[assignment]
        )
        micro = min(4, max(1, target_effective_batch))
        accum = max(1, (target_effective_batch + micro - 1) // micro)
        return HardwareProfile(
            device_type=dev,
            gpu_name=gpu_name or dev.upper(),
            vram_gb=vram_gb,
            precision=prec,
            finetune_mode=mode,
            micro_batch_size=micro,
            grad_accum_steps=accum,
            gradient_checkpointing=False,
        )

    # CUDA hardware tiers
    if "A100" in upper_name or "H100" in upper_name or vram_gb >= 38.0:
        default_prec: Literal["bf16", "fp16", "fp32"] = "bf16" if bf16_supported else "fp16"
        default_mode: Literal["full", "lora", "head_only"] = "full"
        micro = 8 if vram_gb < 60.0 else 16
        grad_ckpt = vram_gb < 60.0
    elif "L4" in upper_name or "G4" in upper_name or vram_gb >= 22.0:
        default_prec = "bf16" if bf16_supported else "fp16"
        default_mode = "full"
        micro = 8
        grad_ckpt = True
    else:
        # T4 (15-16 GB, sm_75 Turing) or smaller GPU: fp16 + LoRA avoids OOM on 6.8 GB fp32 AdamW
        default_prec = "bf16" if bf16_supported else "fp16"
        default_mode = "lora"
        micro = 4
        grad_ckpt = True

    prec = default_prec if requested_precision == "auto" else requested_precision  # type: ignore[assignment]
    if prec == "bf16" and not bf16_supported:
        prec = "fp16"

    mode = default_mode if requested_mode == "auto" else requested_mode  # type: ignore[assignment]
    micro = min(micro, max(1, target_effective_batch))
    accum = max(1, (target_effective_batch + micro - 1) // micro)

    return HardwareProfile(
        device_type="cuda",
        gpu_name=gpu_name or "CUDA",
        vram_gb=round(vram_gb, 2),
        precision=prec,
        finetune_mode=mode,
        micro_batch_size=micro,
        grad_accum_steps=accum,
        gradient_checkpointing=grad_ckpt,
    )


@dataclass
class TrainConfig:
    """Complete reproducible configuration for a Mantis Phase 4 training run."""

    run_name: str = "phase4_run"
    preset: str = "colab_pilot"
    model_id: str = "Qwen/Qwen3.5-0.8B"
    tiny_backbone: bool = False  # True for 0-credit local smoke tests

    # Pointer head architecture
    proj_dim: int = 256
    head_dropout: float = 0.05
    local_window_radius: int = 1

    # Spatial SFT loss
    target_mode: TargetMode = "gaussian"
    sigma_patches: float = 0.75
    kl_weight: float = 1.0
    coord_weight: float = 5.0
    coord_beta: float = 0.02

    # Training schedule (Stage A: frozen-backbone head warmup -> Stage B: joint SFT)
    finetune_mode: FinetuneMode = "auto"
    precision: PrecisionMode = "auto"
    unfreeze_vision: bool = True
    unfreeze_llm: bool = True
    stage_a_steps: int = 100
    stage_b_steps: int = 900
    effective_batch_size: int = 32
    micro_batch_size: int | None = None  # None -> auto-selected by HardwareProfile
    grad_accum_steps: int | None = None
    gradient_checkpointing: bool | None = None
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    min_lr_ratio: float = 0.05

    # Differential learning rates
    stage_a_head_lr: float = 1e-3
    head_lr: float = 3e-4
    llm_lr: float = 3e-5
    vision_lr: float = 1.5e-5

    # LoRA config (active when finetune_mode resolves to "lora")
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_llm_lr: float = 2e-4
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    merge_lora_on_save: bool = True

    # Optional Stage C: Single-pass Spatial RLVR / GRPO refinement on hard UI examples
    rlvr_steps: int = 0
    rlvr_group_size: int = 8
    rlvr_lr: float = 2e-5
    rlvr_kl_beta: float = 0.3
    rlvr_coord_weight: float = 2.0
    rlvr_temperature: float = 1.0
    rlvr_hard_only: bool = False

    # Data & eval paths
    init_from: str | None = None
    train_shards: list[str] = field(default_factory=list)
    eval_shards: dict[str, str] = field(default_factory=dict)
    primary_eval_name: str = "everyday_macos_100"
    zoom_crop_prob: float = 0.0
    eval_2stage_crop_size: int = 384
    eval_native_2stage_periodic: bool = False
    eval_every_steps: int = 200
    eval_batch_size: int = 8
    log_every_steps: int = 20
    save_every_steps: int = 250
    num_workers: int = 2
    seed: int = 42

    # Output
    output_dir: str = "artifacts/phase4/phase4_run"
    save_backbone: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**raw)


def build_preset_config(preset: str, **overrides: object) -> TrainConfig:
    """Return a vetted TrainConfig preset for local smoke checks or Colab GPU runs."""
    presets: dict[str, TrainConfig] = {
        # 0 Colab credits: runs end-to-end locally on CPU/MPS in <30s with compact Qwen3.5
        "tiny_smoke": TrainConfig(
            preset="tiny_smoke",
            run_name="tiny_smoke",
            tiny_backbone=True,
            proj_dim=128,
            head_dropout=0.0,
            finetune_mode="full",
            precision="fp32",
            stage_a_steps=4,
            stage_b_steps=8,
            effective_batch_size=4,
            micro_batch_size=4,
            grad_accum_steps=1,
            gradient_checkpointing=False,
            stage_a_head_lr=3e-3,
            head_lr=2e-3,
            llm_lr=1e-3,
            vision_lr=1e-3,
            rlvr_steps=4,
            rlvr_group_size=4,
            rlvr_lr=5e-4,
            eval_every_steps=6,
            eval_batch_size=4,
            log_every_steps=2,
            save_every_steps=8,
            num_workers=0,
        ),
        # Fast Colab validation run (~15-25 min on T4/L4/A100, ~1-3 CUs)
        "colab_pilot": TrainConfig(
            preset="colab_pilot",
            run_name="colab_pilot",
            stage_a_steps=60,
            stage_b_steps=240,
            effective_batch_size=16,
            eval_every_steps=100,
            log_every_steps=15,
            save_every_steps=150,
            rlvr_steps=40,
        ),
        # Main Phase 4 SFT run at 640x400 (~235ms M4 target operating point)
        "colab_sft_640": TrainConfig(
            preset="colab_sft_640",
            run_name="colab_sft_640",
            sigma_patches=0.5,
            stage_a_steps=80,
            stage_b_steps=1400,
            effective_batch_size=32,
            eval_every_steps=350,
            log_every_steps=25,
            save_every_steps=700,
            rlvr_steps=0,
        ),
        # Main Phase 4 SFT + Spatial RLVR/GRPO refinement (tight KL control)
        "colab_sft_640_rlvr": TrainConfig(
            preset="colab_sft_640_rlvr",
            run_name="colab_sft_640_rlvr",
            sigma_patches=0.5,
            stage_a_steps=80,
            stage_b_steps=1400,
            effective_batch_size=32,
            eval_every_steps=350,
            log_every_steps=25,
            save_every_steps=700,
            rlvr_steps=100,
            rlvr_group_size=8,
            rlvr_kl_beta=0.3,
            rlvr_lr=2e-5,
            rlvr_hard_only=False,
        ),
        # Loss ablation: plain 1-hot CE baseline (no continuous soft-argmax loss)
        "colab_ablation_onehot": TrainConfig(
            preset="colab_ablation_onehot",
            run_name="colab_ablation_onehot",
            target_mode="onehot",
            coord_weight=0.0,
            stage_a_steps=80,
            stage_b_steps=500,
            effective_batch_size=32,
            eval_every_steps=250,
            log_every_steps=25,
            save_every_steps=250,
        ),
        # Loss ablation: box-aware Gaussian vs isotropic center Gaussian
        "colab_ablation_box_gaussian": TrainConfig(
            preset="colab_ablation_box_gaussian",
            run_name="colab_ablation_box_gaussian",
            target_mode="box_gaussian",
            sigma_patches=0.75,
            stage_a_steps=80,
            stage_b_steps=500,
            effective_batch_size=32,
            eval_every_steps=250,
            log_every_steps=25,
            save_every_steps=250,
        ),
        # Resolution ablation: 768x480 (24x15 = 360 visual tokens, ~339ms M4 Air)
        "colab_ablation_768": TrainConfig(
            preset="colab_ablation_768",
            run_name="colab_ablation_768",
            stage_a_steps=80,
            stage_b_steps=600,
            effective_batch_size=32,
            eval_every_steps=200,
            log_every_steps=25,
            save_every_steps=300,
        ),
        # Phase 6B: Scaled Mantis v2 (~100k-140k multi-domain + native 384x384 zoom crops)
        "colab_v2_scaled": TrainConfig(
            preset="colab_v2_scaled",
            run_name="mantis_v2_scaled",
            sigma_patches=0.5,
            stage_a_steps=100,
            stage_b_steps=3600,
            effective_batch_size=64,
            warmup_ratio=0.05,
            stage_a_head_lr=1e-3,
            head_lr=4e-4,
            llm_lr=4e-5,
            vision_lr=2e-5,
            primary_eval_name="composite",
            eval_every_steps=600,
            eval_batch_size=16,
            log_every_steps=25,
            save_every_steps=1200,
            num_workers=4,
            rlvr_steps=0,
        ),
        # Phase 8: ~1-2 CU L4 continuation pilot from mantis_v2_final/best (no Stage-A reset)
        "colab_v3_pilot": TrainConfig(
            preset="colab_v3_pilot",
            run_name="mantis_v3_pilot",
            sigma_patches=0.5,
            stage_a_steps=0,
            stage_b_steps=400,
            effective_batch_size=64,
            warmup_ratio=0.15,
            min_lr_ratio=0.05,
            head_lr=5e-5,
            llm_lr=2e-5,
            vision_lr=1e-5,
            primary_eval_name="v3_composite",
            eval_native_2stage_periodic=True,
            eval_every_steps=200,
            eval_batch_size=16,
            log_every_steps=20,
            save_every_steps=400,
            num_workers=4,
            rlvr_steps=0,
        ),
        # Phase 8: Full Mantis v3 continuation from mantis_v2_final/best (~20-28 CUs on L4)
        "colab_v3_continue": TrainConfig(
            preset="colab_v3_continue",
            run_name="mantis_v3_continue",
            sigma_patches=0.5,
            stage_a_steps=0,
            stage_b_steps=3600,
            effective_batch_size=64,
            warmup_ratio=0.03,
            min_lr_ratio=0.05,
            head_lr=5e-5,
            llm_lr=2e-5,
            vision_lr=1e-5,
            primary_eval_name="v3_composite",
            eval_native_2stage_periodic=True,
            eval_every_steps=450,
            eval_batch_size=16,
            log_every_steps=25,
            save_every_steps=900,
            num_workers=4,
            rlvr_steps=0,
        ),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset {preset!r}. Available: {sorted(presets)}")
    cfg = presets[preset]
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg
