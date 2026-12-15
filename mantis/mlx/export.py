"""Export a trained Phase 4 Mantis checkpoint (PyTorch Qwen3.5 + PointerHead) to MLX.

Handles:
1. Bridging `Qwen3_5Model` safetensors prefixes (`language_model.*` / `visual.*`) to
   `mlx_vlm`'s `qwen3_5.Model.sanitize()` conventions (conv1d transpose, Conv3d
   patch_embed NCDHW->NDHWC transpose, and Qwen3.5 +1.0 RMSNorm shift applied once).
2. Strict 1-to-1 weight verification (0 missing or unexpected backbone/head keys).
3. Optional 4-bit / 8-bit MLX quantization (`quantize_model`) keeping `vision_tower`
   unquantized (preserving spatial fidelity) and `pointer_head` in lossless fp32.
4. Bundling tokenizer & image-processor files so the exported MLX directory is 100%
   self-contained and offline-loadable on M4 Air.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map_with_path

PROCESSOR_SIDECAR_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)


@dataclass
class MantisMLXExportConfig:
    """Configuration for exporting a Phase 4 Mantis checkpoint to MLX."""

    checkpoint_dir: Path
    output_dir: Path
    processor_source: str = "Qwen/Qwen3.5-0.8B"
    quantize: bool = True
    q_bits: int = 4
    q_group_size: int = 64
    q_mode: str = "affine"
    dtype: str = "bfloat16"  # "bfloat16" or "float16" for non-quantized weights
    pointer_head_dtype: str = "float32"  # lossless fp32 for 2.5MB head
    max_width: int = 640
    max_height: int = 400
    local_window_radius: int = 1
    prompt_prefix: str = "Locate the UI element for this instruction: "
    local_files_only: bool = False


@dataclass(frozen=True)
class ExportSummary:
    """Structured summary of an exported MLX Mantis bundle."""

    checkpoint_dir: str
    output_dir: str
    quantized: bool
    q_bits: Optional[int]
    q_group_size: Optional[int]
    dtype: str
    backbone_tensor_count: int
    pointer_head_tensor_count: int
    total_disk_mb: float
    backbone_disk_mb: float
    pointer_head_disk_mb: float
    weights_active_gb: float
    manifest_path: str


def normalize_phase4_backbone_weights(raw_weights: dict[str, Any]) -> dict[str, Any]:
    """Prefix bare `Qwen3_5Model` keys (`language_model.*`, `visual.*`) with `model.`.

    Phase 4 saves `Qwen3_5Model` (without `lm_head`), so keys begin with
    `language_model.*` and `visual.*` rather than `model.language_model.*` and
    `model.visual.*`. Prefixing with `model.` ensures `mlx_vlm`'s `qwen3_5.Model.sanitize()`
    recognizes every backbone tensor, transposes `conv1d` and `patch_embed`, and
    applies Qwen3.5's `+1.0` RMSNorm offset cleanly.

    Idempotent: keys already prefixed with `model.` or already in MLX layout
    (`vision_tower.*`, `language_model.model.*`) are preserved unchanged.
    """
    normalized: dict[str, Any] = {}
    for key, value in raw_weights.items():
        if key.startswith("language_model.model.") or key.startswith("vision_tower."):
            normalized[key] = value
        elif key.startswith("language_model.") or key.startswith("visual."):
            normalized[f"model.{key}"] = value
        else:
            normalized[key] = value
    return normalized


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_processor_source_dir(source: str, *, local_files_only: bool = False) -> Path:
    src_path = Path(source)
    if src_path.is_dir():
        return src_path

    from huggingface_hub import snapshot_download

    try:
        cached = snapshot_download(source, local_files_only=True)
        return Path(cached)
    except Exception:
        if local_files_only:
            raise
    downloaded = snapshot_download(
        source,
        allow_patterns=list(PROCESSOR_SIDECAR_FILES),
    )
    return Path(downloaded)


def _copy_processor_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    for fname in PROCESSOR_SIDECAR_FILES:
        src = src_dir / fname
        if src.is_file():
            dst = dst_dir / fname
            dst.unlink(missing_ok=True)
            shutil.copyfile(src, dst)
            copied.append(fname)
    if "tokenizer.json" not in copied and "tokenizer_config.json" not in copied:
        raise FileNotFoundError(
            f"Processor source {src_dir} missing tokenizer files (copied={copied})"
        )
    if "preprocessor_config.json" not in copied:
        raise FileNotFoundError(
            f"Processor source {src_dir} missing preprocessor_config.json"
        )
    return copied


def _load_backbone_safetensors(backbone_dir: Path) -> dict[str, mx.array]:
    index_file = backbone_dir / "model.safetensors.index.json"
    shard_paths: list[Path] = []
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
        shard_paths = [
            backbone_dir / shard
            for shard in sorted(set(weight_map.values()))
            if (backbone_dir / shard).is_file()
        ]
    if not shard_paths:
        shard_paths = sorted(backbone_dir.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {backbone_dir}")

    weights: dict[str, mx.array] = {}
    for shard in shard_paths:
        weights.update(mx.load(str(shard)))
    return weights


def export_mantis_to_mlx(cfg: MantisMLXExportConfig) -> ExportSummary:
    """Export a Phase 4 Mantis checkpoint into a self-contained MLX bundle."""
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.quant_utils import quantize_model
    from mlx_vlm.utils import save_config, save_weights, skip_multimodal_module

    ckpt_dir = Path(cfg.checkpoint_dir)
    backbone_dir = ckpt_dir / "backbone"
    if not (backbone_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing backbone config at {backbone_dir / 'config.json'}")
    if not (ckpt_dir / "pointer_head.safetensors").is_file():
        raise FileNotFoundError(f"Missing pointer head at {ckpt_dir / 'pointer_head.safetensors'}")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load HF config & construct MLX Qwen3.5 model
    raw_config: dict[str, Any] = json.loads((backbone_dir / "config.json").read_text(encoding="utf-8"))
    raw_config.setdefault("text_config", {})
    raw_config.setdefault("vision_config", {})
    raw_config["dtype"] = cfg.dtype
    raw_config["text_config"]["dtype"] = cfg.dtype
    raw_config["vision_config"]["dtype"] = cfg.dtype

    model_config = ModelConfig.from_dict(raw_config)
    model = Model(model_config)

    # 2. Load PyTorch checkpoint weights, bridge key prefixes, sanitize, strict-load
    raw_weights = _load_backbone_safetensors(backbone_dir)
    bridged = normalize_phase4_backbone_weights(raw_weights)
    sanitized = model.sanitize(bridged)

    # Verify strict 1-to-1 key alignment (raises loudly on any mismatch)
    model.load_weights(list(sanitized.items()), strict=True)

    # 3. Cast floating weights cleanly (preserving A_log in float32 per Qwen3.5 cast_predicate)
    mlx_dtype = getattr(mx, cfg.dtype)
    cast_predicate = getattr(model, "cast_predicate", lambda _: True)

    def _cast_param(path: str, arr: mx.array) -> mx.array:
        if not mx.issubdtype(arr.dtype, mx.floating):
            return arr
        if not cast_predicate(path):
            return arr.astype(mx.float32)
        return arr.astype(mlx_dtype)

    model.update(tree_map_with_path(_cast_param, model.parameters()))
    mx.eval(model.parameters())

    # 4. Quantize language_model to 4-bit / 8-bit while keeping vision_tower unquantized
    export_config = dict(raw_config)
    if cfg.quantize:
        model_quant_predicate = getattr(model, "quant_predicate", None)

        def _quant_predicate(path: str, module: Any, **kwargs: Any) -> Any:
            if skip_multimodal_module(path):
                return False
            if model_quant_predicate is not None:
                return model_quant_predicate(path, module, **kwargs)
            return True

        model, export_config = quantize_model(
            model,
            export_config,
            cfg.q_group_size,
            cfg.q_bits,
            mode=cfg.q_mode,
            quant_predicate=_quant_predicate,
        )
        mx.eval(model.parameters())

    flat_params = tree_flatten(model.parameters())
    backbone_tensor_count = len(flat_params)
    weights_active_gb = sum(arr.nbytes for _, arr in flat_params) / 1e9

    # 5. Save MLX backbone weights + index + config
    # Clear stale safetensors from prior exports in out_dir
    for stale in out_dir.glob("*.safetensors"):
        stale.unlink()
    (out_dir / "model.safetensors.index.json").unlink(missing_ok=True)

    save_weights(out_dir, model, donate_weights=False)
    save_config(export_config, config_path=out_dir / "config.json")

    # 6. Copy tokenizer + image processor sidecars so bundle loads 100% offline
    proc_src_dir = _resolve_processor_source_dir(
        cfg.processor_source, local_files_only=cfg.local_files_only
    )
    copied_sidecars = _copy_processor_files(proc_src_dir, out_dir)

    # 7. Save pointer head in dedicated `pointer_head/` subdir (isolated from backbone globs)
    head_out_dir = out_dir / "pointer_head"
    head_out_dir.mkdir(parents=True, exist_ok=True)
    head_weights_raw = mx.load(str(ckpt_dir / "pointer_head.safetensors"))
    head_dtype = getattr(mx, cfg.pointer_head_dtype)
    head_weights = {k: v.astype(head_dtype) for k, v in head_weights_raw.items()}
    mx.eval(list(head_weights.values()))
    head_safetensors_path = head_out_dir / "pointer_head.safetensors"
    mx.save_safetensors(str(head_safetensors_path), head_weights)
    shutil.copyfile(
        ckpt_dir / "pointer_head_config.json",
        head_out_dir / "pointer_head_config.json",
    )

    # 8. Compute disk sizes and write Mantis export manifest
    backbone_bytes = sum(p.stat().st_size for p in out_dir.glob("*.safetensors"))
    head_bytes = head_safetensors_path.stat().st_size
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())

    train_meta: dict[str, Any] = {}
    train_cfg_path = ckpt_dir / "train_config.json"
    if train_cfg_path.is_file():
        train_meta = json.loads(train_cfg_path.read_text(encoding="utf-8"))

    manifest = {
        "format": "mantis_mlx_v1",
        "source_checkpoint_dir": str(ckpt_dir),
        "source_run_name": train_meta.get("run_name"),
        "source_model_id": train_meta.get("model_id", cfg.processor_source),
        "quantized": cfg.quantize,
        "q_bits": cfg.q_bits if cfg.quantize else None,
        "q_group_size": cfg.q_group_size if cfg.quantize else None,
        "q_mode": cfg.q_mode if cfg.quantize else None,
        "dtype": cfg.dtype,
        "pointer_head_dtype": cfg.pointer_head_dtype,
        "operating_resolution": {"max_width": cfg.max_width, "max_height": cfg.max_height},
        "local_window_radius": int(train_meta.get("local_window_radius", cfg.local_window_radius)),
        "prompt_prefix": cfg.prompt_prefix,
        "processor_files": copied_sidecars,
        "backbone_tensor_count": backbone_tensor_count,
        "pointer_head_tensor_count": len(head_weights),
        "pointer_head_sha256": _sha256_file(head_safetensors_path),
        "disk_mb": {
            "backbone": round(backbone_bytes / (1024 * 1024), 2),
            "pointer_head": round(head_bytes / (1024 * 1024), 2),
            "total": round(total_bytes / (1024 * 1024), 2),
        },
        "weights_active_gb": round(weights_active_gb, 3),
    }
    manifest_path = out_dir / "mantis_export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return ExportSummary(
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        quantized=cfg.quantize,
        q_bits=cfg.q_bits if cfg.quantize else None,
        q_group_size=cfg.q_group_size if cfg.quantize else None,
        dtype=cfg.dtype,
        backbone_tensor_count=backbone_tensor_count,
        pointer_head_tensor_count=len(head_weights),
        total_disk_mb=manifest["disk_mb"]["total"],
        backbone_disk_mb=manifest["disk_mb"]["backbone"],
        pointer_head_disk_mb=manifest["disk_mb"]["pointer_head"],
        weights_active_gb=round(weights_active_gb, 3),
        manifest_path=str(manifest_path),
    )
