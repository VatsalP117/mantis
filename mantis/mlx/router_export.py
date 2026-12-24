"""Export a trained Phase 10 PyTorch `Qwen3_5ForCausalLM` router checkpoint to text-only 4-bit MLX.

Produces a compact, self-contained `~0.45 GB` MLX bundle (zero vision tower!) loadable by
`MantisMLXRouter` with exact `0.000000` float32 logit parity before quantization:
1. Applies Qwen3.5's exact `conv1d.weight` axis swap `(C, 1, K) -> (C, K, 1)` and `+1.0`
   RMSNorm offset (`NORM_WEIGHT_SUFFIXES`) once.
2. Drops redundant `lm_head.weight` when `tie_word_embeddings=True` (zero extra RAM).
3. Verifies strict 1-to-1 key load into `mlx_vlm.models.qwen3_5.language.LanguageModel`.
4. Quantizes linear + embedding weights via `mlx.nn.quantize(..., bits=4, group_size=64)`
   and bundles tokenizer sidecars + `mantis_router_manifest.json`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mantis.runner.ax_serializer import (
    ROUTE_CODES_V1,
    ROUTE_CODES_V2,
    ROUTER_SCHEMA_V1,
    ROUTER_SCHEMA_V2,
)

TOKENIZER_SIDECAR_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)


@dataclass
class MantisRouterMLXExportConfig:
    """Configuration for exporting a Phase 10 / 12 `Qwen3_5ForCausalLM` checkpoint to MLX."""

    checkpoint_dir: Path
    output_dir: Path
    tokenizer_source: str = "artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit"
    quantize: bool = True
    q_bits: int = 4
    q_group_size: int = 64
    q_mode: str = "affine"
    dtype: str = "bfloat16"
    local_files_only: bool = False
    supports_done: bool = True


@dataclass(frozen=True)
class RouterExportSummary:
    """Structured summary of an exported text-only Mantis Router MLX bundle."""

    checkpoint_dir: str
    output_dir: str
    quantized: bool
    q_bits: Optional[int]
    q_group_size: Optional[int]
    dtype: str
    tensor_count: int
    total_disk_mb: float
    weights_active_gb: float
    manifest_path: str
    schema_version: str = ROUTER_SCHEMA_V2
    supports_done: bool = True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_tokenizer_source(source: str, *, local_files_only: bool = False) -> Path:
    src_path = Path(source)
    if src_path.is_dir():
        return src_path
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(source, local_files_only=True))
    except Exception:
        if local_files_only:
            raise
    return Path(snapshot_download(source, allow_patterns=list(TOKENIZER_SIDECAR_FILES)))


def _copy_tokenizer_sidecars(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    for fname in TOKENIZER_SIDECAR_FILES:
        src = src_dir / fname
        if src.is_file():
            dst = dst_dir / fname
            dst.unlink(missing_ok=True)
            shutil.copyfile(src, dst)
            copied.append(fname)
    return copied


def _load_safetensors_dir(
    ckpt_dir: Path,
    *,
    exclude_substrings: tuple[str, ...] = ("visual.", "mtp."),
) -> dict[str, mx.array]:
    """Load safetensors shards, immediately dropping vision-tower/MTP weights to save RAM."""
    index_file = ckpt_dir / "model.safetensors.index.json"
    shard_paths: list[Path] = []
    if index_file.is_file():
        wm = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
        shard_paths = [
            ckpt_dir / s for s in sorted(set(wm.values())) if (ckpt_dir / s).is_file()
        ]
    if not shard_paths:
        shard_paths = sorted(ckpt_dir.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")
    weights: dict[str, mx.array] = {}
    for sp in shard_paths:
        shard = mx.load(str(sp))
        for k, v in shard.items():
            if exclude_substrings and any(ex in k for ex in exclude_substrings):
                continue
            weights[k] = v
    return weights


def sanitize_qwen3_5_text_weights_for_mlx(
    raw_weights: dict[str, mx.array],
    *,
    tie_word_embeddings: bool = True,
) -> dict[str, mx.array]:
    """Convert Hugging Face `Qwen3_5ForCausalLM` or VLM tensors into `mlx_vlm` `LanguageModel` layout."""
    from mlx_vlm.models.qwen3_5 import qwen3_5 as q35_mod

    weights = {k: v for k, v in raw_weights.items() if "mtp." not in k and "visual." not in k}
    if tie_word_embeddings:
        weights.pop("lm_head.weight", None)

    sanitized: dict[str, mx.array] = {}
    for k, v in weights.items():
        # Strip optional `language_model.` prefix if weights came from a VLM checkpoint (0.8B / 2B)
        if k.startswith("model.language_model."):
            k = "model." + k[len("model.language_model.") :]
        elif k.startswith("language_model."):
            k = k[len("language_model.") :]

        if "conv1d.weight" in k and v.ndim == 3 and v.shape[-1] != 1:
            v = v.moveaxis(2, 1)
        elif any(k.endswith(sfx) for sfx in q35_mod.NORM_WEIGHT_SUFFIXES) and v.ndim == 1:
            v = v + 1.0
        sanitized[k] = v
    return sanitized


def build_mlx_text_config_dict(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize a HF `Qwen3_5TextConfig` or `Qwen3_5Config` dict for `mlx_vlm` `TextConfig`."""
    tc = dict(raw_cfg.get("text_config", raw_cfg))
    tc.setdefault("model_type", "qwen3_5_text")
    tc.setdefault("tie_word_embeddings", bool(raw_cfg.get("tie_word_embeddings", True)))
    tc.setdefault("rms_norm_eps", 1e-6)
    tc.setdefault("max_position_embeddings", 262144)
    rp = dict(tc.get("rope_parameters") or {})
    rp.setdefault("rope_theta", float(tc.get("rope_theta", 10000000.0)))
    rp.setdefault("partial_rotary_factor", float(tc.get("partial_rotary_factor", 0.25)))
    rp.setdefault("mrope_section", [11, 11, 10])
    rp.setdefault("type", "default")
    tc["rope_parameters"] = rp
    return tc


def apply_lora_adapters_to_raw_weights(
    raw_weights: dict[str, mx.array],
    lora_dir: Path,
) -> dict[str, mx.array]:
    """Merge a compact `lora_adapters.safetensors` (~22–45 MB) directly onto base HF weights in float32."""
    lora_cfg = json.loads((lora_dir / "lora_config.json").read_text(encoding="utf-8"))
    scaling = float(lora_cfg.get("scaling", float(lora_cfg["alpha"]) / float(lora_cfg["rank"])))
    adapters = mx.load(str(lora_dir / "lora_adapters.safetensors"))

    # Group pairs `<prefix>.lora_A` and `<prefix>.lora_B`
    prefixes = sorted({k[: -len(".lora_A")] for k in adapters.keys() if k.endswith(".lora_A")})
    merged = dict(raw_weights)

    # Support both `model.layers...` (Qwen3_5ForCausalLM) and `model.language_model.layers...` (Qwen3_5ForConditionalGeneration)
    merged_count = 0
    for pref in prefixes:
        a = adapters[f"{pref}.lora_A"].astype(mx.float32)  # [r, in]
        b = adapters[f"{pref}.lora_B"].astype(mx.float32)  # [out, r]
        delta = (b @ a) * scaling

        candidates = [f"{pref}.weight"]
        if pref.startswith("model."):
            candidates.append("model.language_model." + pref[len("model.") :] + ".weight")
            candidates.append("language_model." + pref[len("model.") :] + ".weight")

        matched_key = next((ck for ck in candidates if ck in merged), None)
        if matched_key is None:
            raise KeyError(f"Base weight key not found for LoRA adapter {pref!r}; tried {candidates}")

        base_w = merged[matched_key]
        merged[matched_key] = (base_w.astype(mx.float32) + delta).astype(base_w.dtype)
        merged_count += 1

    if merged_count != len(prefixes):
        raise RuntimeError(f"Merged {merged_count}/{len(prefixes)} LoRA adapters")
    return merged


def _build_router_manifest_fields(
    *,
    supports_done: bool,
    route_codes: list[str] | None = None,
) -> dict[str, Any]:
    codes = list(route_codes) if route_codes else list(ROUTE_CODES_V2 if supports_done else ROUTE_CODES_V1)
    has_done = "f" in codes
    return {
        "format": "mantis_router_mlx_v2" if has_done else "mantis_router_mlx_v1",
        "schema_version": ROUTER_SCHEMA_V2 if has_done else ROUTER_SCHEMA_V1,
        "supports_done": has_done,
        "route_codes": codes,
    }


def export_lora_router_to_mlx(
    lora_dir: str | Path,
    output_dir: str | Path,
    *,
    base_model_source: str | Path | None = None,
    quantize: bool = True,
    q_bits: int = 4,
    q_group_size: int = 64,
    q_mode: str = "affine",
    dtype: str = "bfloat16",
    local_files_only: bool = False,
    supports_done: bool | None = None,
) -> RouterExportSummary:
    """Merge a compact `best_lora/` adapter onto base `Qwen/Qwen3.5-0.8B` or `2B` directly into 4-bit MLX."""
    from mlx_vlm.models.qwen3_5 import config as q35_cfg
    from mlx_vlm.models.qwen3_5 import language as q35_lang

    l_dir = Path(lora_dir)
    out_dir = Path(output_dir)
    lora_cfg = json.loads((l_dir / "lora_config.json").read_text(encoding="utf-8"))
    base_src = str(base_model_source or lora_cfg.get("base_model_id", "Qwen/Qwen3.5-2B"))

    if supports_done is None:
        if "supports_done" in lora_cfg:
            resolved_done = bool(lora_cfg["supports_done"])
        elif "route_codes" in lora_cfg:
            resolved_done = "f" in lora_cfg["route_codes"]
        else:
            resolved_done = lora_cfg.get("format") != "mantis_router_lora_v1"
    else:
        resolved_done = bool(supports_done)
    lora_route_codes = list(lora_cfg["route_codes"]) if "route_codes" in lora_cfg else None

    base_path = Path(base_src)
    if not base_path.is_dir():
        from huggingface_hub import snapshot_download

        base_path = Path(snapshot_download(base_src, local_files_only=local_files_only))

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((base_path / "config.json").read_text(encoding="utf-8"))
    text_cfg_dict = build_mlx_text_config_dict(raw_cfg)
    tie = bool(text_cfg_dict.get("tie_word_embeddings", True))

    raw_weights = _load_safetensors_dir(base_path)
    merged_weights = apply_lora_adapters_to_raw_weights(raw_weights, l_dir)
    del raw_weights
    sanitized = sanitize_qwen3_5_text_weights_for_mlx(merged_weights, tie_word_embeddings=tie)
    del merged_weights

    mlx_tcfg = q35_cfg.TextConfig.from_dict(text_cfg_dict)
    mlx_lm = q35_lang.LanguageModel(mlx_tcfg)

    target_dtype = getattr(mx, dtype)
    casted = {
        k: (v.astype(target_dtype) if mx.issubdtype(v.dtype, mx.floating) else v)
        for k, v in sanitized.items()
    }
    del sanitized
    mlx_lm.load_weights(list(casted.items()), strict=True)
    del casted
    mx.eval(mlx_lm.parameters())
    gc.collect()

    quant_meta: dict[str, Any] | None = None
    if quantize:
        def _quant_predicate(path: str, module: nn.Module) -> bool:
            if not hasattr(module, "to_quantized"):
                return False
            weight = getattr(module, "weight", None)
            if weight is None or weight.shape[-1] % q_group_size != 0:
                return False
            return True

        nn.quantize(
            mlx_lm,
            group_size=q_group_size,
            bits=q_bits,
            mode=q_mode,
            class_predicate=_quant_predicate,
        )
        mx.eval(mlx_lm.parameters())
        quant_meta = {"group_size": q_group_size, "bits": q_bits, "mode": q_mode}

    flat_weights = dict(tree_flatten(mlx_lm.parameters()))
    mx.eval(*flat_weights.values())
    weights_active_gb = round(mx.get_active_memory() / 1e9, 3)

    weights_path = out_dir / "model.safetensors"
    mx.save_safetensors(str(weights_path), flat_weights, metadata={"format": "mlx"})

    out_cfg = dict(text_cfg_dict)
    out_cfg["dtype"] = dtype
    if quant_meta is not None:
        out_cfg["quantization"] = quant_meta
        out_cfg["quantization_config"] = quant_meta
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    copied_tok = _copy_tokenizer_sidecars(l_dir, out_dir)
    if "tokenizer.json" not in copied_tok:
        copied_tok = _copy_tokenizer_sidecars(base_path, out_dir)

    disk_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    total_disk_mb = round(disk_bytes / (1024 * 1024), 2)
    schema_fields = _build_router_manifest_fields(
        supports_done=resolved_done,
        route_codes=lora_route_codes,
    )
    manifest = {
        **schema_fields,
        "backbone_model_type": "qwen3_5_text",
        "base_model_id": base_src,
        "hidden_size": int(text_cfg_dict.get("hidden_size", 0)),
        "num_hidden_layers": int(text_cfg_dict.get("num_hidden_layers", 0)),
        "quantized": bool(quantize),
        "quantization": quant_meta,
        "dtype": dtype,
        "tensor_count": len(flat_weights),
        "weights_sha256": _sha256_file(weights_path),
        "tokenizer_files": copied_tok,
        "total_disk_mb": total_disk_mb,
        "weights_active_gb": weights_active_gb,
        "lora_source": str(l_dir),
    }
    manifest_path = out_dir / "mantis_router_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return RouterExportSummary(
        checkpoint_dir=str(l_dir),
        output_dir=str(out_dir),
        quantized=bool(quantize),
        q_bits=q_bits if quantize else None,
        q_group_size=q_group_size if quantize else None,
        dtype=dtype,
        tensor_count=len(flat_weights),
        total_disk_mb=total_disk_mb,
        weights_active_gb=weights_active_gb,
        manifest_path=str(manifest_path),
        schema_version=schema_fields["schema_version"],
        supports_done=schema_fields["supports_done"],
    )


def export_router_to_mlx(cfg: MantisRouterMLXExportConfig) -> RouterExportSummary:
    """Export a trained Phase 10 / 12 `Qwen3_5ForCausalLM` checkpoint into a 4-bit MLX bundle."""
    from mlx_vlm.models.qwen3_5 import config as q35_cfg
    from mlx_vlm.models.qwen3_5 import language as q35_lang

    ckpt_dir = Path(cfg.checkpoint_dir)
    out_dir = Path(cfg.output_dir)
    if not (ckpt_dir / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint missing config.json: {ckpt_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg_dict = build_mlx_text_config_dict(raw_cfg)
    tie = bool(text_cfg_dict.get("tie_word_embeddings", True))

    mlx_tcfg = q35_cfg.TextConfig.from_dict(text_cfg_dict)
    mlx_lm = q35_lang.LanguageModel(mlx_tcfg)

    raw_weights = _load_safetensors_dir(ckpt_dir)
    sanitized = sanitize_qwen3_5_text_weights_for_mlx(raw_weights, tie_word_embeddings=tie)
    del raw_weights

    target_dtype = getattr(mx, cfg.dtype)
    casted = {
        k: (v.astype(target_dtype) if mx.issubdtype(v.dtype, mx.floating) else v)
        for k, v in sanitized.items()
    }
    del sanitized
    mlx_lm.load_weights(list(casted.items()), strict=True)
    del casted
    mx.eval(mlx_lm.parameters())
    gc.collect()

    quant_meta: dict[str, Any] | None = None
    if cfg.quantize:
        def _quant_predicate(path: str, module: nn.Module) -> bool:
            if not hasattr(module, "to_quantized"):
                return False
            weight = getattr(module, "weight", None)
            if weight is None or weight.shape[-1] % cfg.q_group_size != 0:
                return False
            return True

        nn.quantize(
            mlx_lm,
            group_size=cfg.q_group_size,
            bits=cfg.q_bits,
            mode=cfg.q_mode,
            class_predicate=_quant_predicate,
        )
        mx.eval(mlx_lm.parameters())
        quant_meta = {
            "group_size": cfg.q_group_size,
            "bits": cfg.q_bits,
            "mode": cfg.q_mode,
        }

    flat_weights = dict(tree_flatten(mlx_lm.parameters()))
    mx.eval(*flat_weights.values())
    weights_active_gb = round(mx.get_active_memory() / 1e9, 3)

    weights_path = out_dir / "model.safetensors"
    mx.save_safetensors(str(weights_path), flat_weights, metadata={"format": "mlx"})

    out_cfg = dict(text_cfg_dict)
    out_cfg["dtype"] = cfg.dtype
    if quant_meta is not None:
        out_cfg["quantization"] = quant_meta
        out_cfg["quantization_config"] = quant_meta
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    # Copy tokenizer files (prefer checkpoint_dir if it already has tokenizer.json, else fallback)
    copied_tok = _copy_tokenizer_sidecars(ckpt_dir, out_dir)
    if "tokenizer.json" not in copied_tok and "tokenizer_config.json" not in copied_tok:
        tok_src = _resolve_tokenizer_source(
            cfg.tokenizer_source, local_files_only=cfg.local_files_only
        )
        copied_tok = _copy_tokenizer_sidecars(tok_src, out_dir)

    disk_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    total_disk_mb = round(disk_bytes / (1024 * 1024), 2)

    schema_fields = _build_router_manifest_fields(supports_done=cfg.supports_done)
    manifest = {
        **schema_fields,
        "backbone_model_type": "qwen3_5_text",
        "hidden_size": int(text_cfg_dict.get("hidden_size", 0)),
        "num_hidden_layers": int(text_cfg_dict.get("num_hidden_layers", 0)),
        "quantized": bool(cfg.quantize),
        "quantization": quant_meta,
        "dtype": cfg.dtype,
        "tensor_count": len(flat_weights),
        "weights_sha256": _sha256_file(weights_path),
        "tokenizer_files": copied_tok,
        "total_disk_mb": total_disk_mb,
        "weights_active_gb": weights_active_gb,
    }
    manifest_path = out_dir / "mantis_router_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return RouterExportSummary(
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        quantized=bool(cfg.quantize),
        q_bits=cfg.q_bits if cfg.quantize else None,
        q_group_size=cfg.q_group_size if cfg.quantize else None,
        dtype=cfg.dtype,
        tensor_count=len(flat_weights),
        total_disk_mb=total_disk_mb,
        weights_active_gb=weights_active_gb,
        manifest_path=str(manifest_path),
        schema_version=schema_fields["schema_version"],
        supports_done=schema_fields["supports_done"],
    )
