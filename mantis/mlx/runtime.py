"""Low-latency Apple Silicon MLX inference runtime for Mantis visual pointing.

Delivers:
- Single-pass click grounding (`preprocess -> vision -> LLM prefill (no lm_head) -> pointer head`)
- Exact training-inference parity with Phase 4 (`Locate the UI element for this instruction: ...`,
  stride-aligned `<= 640x400` operating resolution, `local_window_soft_argmax` radius=1)
- Optional 2-stage coarse-to-fine native-resolution zoom crop (`384x384` = 144 visual tokens,
  ~115 ms extra) for dense 2K/4K/Retina screens and low-confidence micro-targets
- Zero PyTorch or torchvision imports during inference.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import psutil
from PIL import Image

from mantis.data.hygiene import resize_image_for_mantis
from mantis.data.zoom_crop import compute_zoom_crop_box, map_crop_norm_to_full_norm

CoordMode = Literal["local", "soft", "argmax"]
CoarseToFineMode = Literal["off", "auto", "always"]

DEFAULT_PROMPT_PREFIX = "Locate the UI element for this instruction: "


@dataclass(frozen=True)
class CoarseToFineConfig:
    """Configuration for optional 2-stage coarse-to-fine zoom crop refinement."""

    mode: CoarseToFineMode = "off"
    crop_size_px: int = 384  # 384x384 -> 12x12 = 144 visual tokens (~115ms on M4 Air)
    crop_min_fraction: float = 0.30  # minimum fraction of image span to keep context
    crop_max_fraction: float = 0.65  # never crop larger than 65% of source image
    auto_min_image_width: int = 960  # trigger stage 2 on dense high-res screens
    auto_confidence_threshold: float = 0.50  # or when stage-1 local window mass is uncertain


@dataclass(frozen=True)
class PointerClickResult:
    """Full output of a Mantis MLX visual grounding prediction."""

    x_norm: float
    y_norm: float
    x_px: float
    y_px: float
    image_size: tuple[int, int]
    coord_mode: CoordMode
    peak_prob: float
    window_prob: float
    entropy: float
    num_visual_tokens: int
    visual_grid: tuple[int, int]
    used_coarse_to_fine: bool = False
    vision_cache_hit: bool = False
    stage1_xy_norm: tuple[float, float] = (0.0, 0.0)
    crop_box_px: tuple[int, int, int, int] | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


class _VisionFeatureCache:
    """Tiny LRU cache of MLX vision_tower features keyed by frame content hash.

    Skydive-inspired static-screen speedup: during multi-step form fills or repeated
    clicks on an unchanged screen, skips the ~95 ms vision encoder and drops follow-up
    M4 Air visual clicks from ~245 ms to ~150 ms with 100% bit-identical outputs.
    """

    def __init__(self, maxsize: int = 2) -> None:
        self.maxsize = max(0, int(maxsize))
        self._store: OrderedDict[str, Any] = OrderedDict()

    def get(self, key: str | None) -> Any | None:
        if key is None or self.maxsize <= 0:
            return None
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(self, key: str, value: Any) -> None:
        if self.maxsize <= 0:
            return
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


class _Qwen35NumpyProcessor:
    """Fast PyTorch-free Qwen3.5 image + text processor for MLX inference."""

    def __init__(
        self,
        bundle_dir: Path,
        *,
        image_token: str = "<|image_pad|>",
        prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
    ) -> None:
        from transformers import AutoTokenizer, Qwen2VLImageProcessorPil

        self.tokenizer = AutoTokenizer.from_pretrained(str(bundle_dir))
        self.image_processor = Qwen2VLImageProcessorPil.from_pretrained(str(bundle_dir))
        self.image_token = image_token
        self.image_token_id = int(self.tokenizer.convert_tokens_to_ids(image_token))
        self.merge_size = int(getattr(self.image_processor, "merge_size", 2))
        self.prompt_prefix = prompt_prefix

        # Ensure dynamic processor does not unexpectedly downscale our operating resolution
        if hasattr(self.image_processor, "max_pixels") and self.image_processor.max_pixels:
            self.image_processor.max_pixels = max(int(self.image_processor.max_pixels), 1440 * 900)
        size_cfg = getattr(self.image_processor, "size", None)
        if isinstance(size_cfg, dict) and "longest_edge" in size_cfg:
            size_cfg["longest_edge"] = max(int(size_cfg["longest_edge"]), 1440 * 900)

    def render_prompt(self, instruction: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"{self.prompt_prefix}{instruction}"},
                ],
            }
        ]
        try:
            return str(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

    def encode(self, image: Image.Image, instruction: str) -> dict[str, Any]:
        img_out = self.image_processor(images=image, return_tensors="np")
        pv = img_out["pixel_values"]
        thw = img_out["image_grid_thw"]
        gh = int(thw[0, 1]) // self.merge_size
        gw = int(thw[0, 2]) // self.merge_size
        n_vis = gh * gw

        prompt = self.render_prompt(instruction)
        if self.image_token not in prompt:
            raise ValueError(f"Rendered prompt missing image placeholder {self.image_token!r}")
        expanded = prompt.replace(self.image_token, self.image_token * n_vis, 1)

        tok = self.tokenizer([expanded], padding=False, return_tensors="np")
        input_ids = tok["input_ids"].astype(np.int32)
        attention_mask = tok["attention_mask"].astype(np.int32)
        vis_positions = np.where(input_ids[0] == self.image_token_id)[0].astype(np.int32)
        if len(vis_positions) != n_vis:
            raise ValueError(
                f"Expected {n_vis} image tokens ({gh}x{gw}), found {len(vis_positions)}"
            )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pv,
            "image_grid_thw": thw.astype(np.int32),
            "vis_positions": vis_positions,
            "grid_hw": (gh, gw),
        }


class MantisMLXPointer:
    """Resident Apple Silicon MLX visual pointer engine (~0.6-1.1 GB RAM, <300 ms/click)."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        max_width: int | None = None,
        max_height: int | None = None,
        local_window_radius: int | None = None,
        prompt_prefix: str | None = None,
        vision_cache_size: int = 2,
    ) -> None:
        import mlx.core as mx
        from mlx_vlm.utils import load_model

        from mantis.mlx.pointer_head import load_pointer_head_mlx

        self.bundle_dir = Path(bundle_dir)
        if not self.bundle_dir.is_dir():
            raise FileNotFoundError(f"Mantis MLX bundle directory not found: {self.bundle_dir}")

        manifest_path = self.bundle_dir / "mantis_export_manifest.json"
        self.manifest: dict[str, Any] = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        op_res = self.manifest.get("operating_resolution", {})
        self.max_width = int(max_width if max_width is not None else op_res.get("max_width", 640))
        self.max_height = int(max_height if max_height is not None else op_res.get("max_height", 400))
        self.local_window_radius = int(
            local_window_radius
            if local_window_radius is not None
            else self.manifest.get("local_window_radius", 1)
        )
        self.prompt_prefix = str(
            prompt_prefix
            if prompt_prefix is not None
            else self.manifest.get("prompt_prefix", DEFAULT_PROMPT_PREFIX)
        )

        self._proc = psutil.Process(os.getpid())
        self._vision_cache = _VisionFeatureCache(maxsize=vision_cache_size)
        mx.clear_cache()
        mx.reset_peak_memory()

        t0 = time.perf_counter()
        self.model = load_model(self.bundle_dir, lazy=False)
        self.pointer_head, self.pointer_head_config = load_pointer_head_mlx(
            self.bundle_dir, dtype=mx.float32
        )
        self.processor = _Qwen35NumpyProcessor(
            self.bundle_dir, prompt_prefix=self.prompt_prefix
        )
        mx.eval(self.model.parameters(), self.pointer_head.parameters())
        self.load_time_s = round(time.perf_counter() - t0, 3)
        self.weights_active_gb = round(mx.get_active_memory() / 1e9, 3)
        self.rss_after_load_gb = round(self._proc.memory_info().rss / 1e9, 3)

    def memory_stats(self) -> dict[str, float]:
        import mlx.core as mx

        return {
            "weights_active_gb": self.weights_active_gb,
            "active_mlx_gb": round(mx.get_active_memory() / 1e9, 3),
            "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 3),
            "rss_gb": round(self._proc.memory_info().rss / 1e9, 3),
        }

    def reset_peak_memory(self, *, clear_vision_cache: bool = False) -> None:
        import mlx.core as mx

        if clear_vision_cache:
            self._vision_cache.clear()
        mx.clear_cache()
        mx.reset_peak_memory()

    def warmup(self, instruction: str = "Click Save") -> PointerClickResult:
        """Run one dummy 640x384 forward pass to compile Metal shaders upfront."""
        dummy = Image.new("RGB", (self.max_width, (self.max_height // 32) * 32), color=(240, 240, 240))
        return self.predict(dummy, instruction)

    def _run_single_stage(
        self,
        image: Image.Image,
        instruction: str,
        *,
        max_width: int,
        max_height: int,
        coord_mode: CoordMode,
        local_window_radius: int,
    ) -> tuple[tuple[float, float], dict[str, float], dict[str, Any]]:
        import mlx.core as mx

        t0 = time.perf_counter()
        resized = resize_image_for_mantis(
            image, max_width=max_width, max_height=max_height, stride=32
        )
        t_resize = time.perf_counter()

        enc = self.processor.encode(resized, instruction)
        input_ids = mx.array(enc["input_ids"])
        mask = mx.array(enc["attention_mask"])
        pixel_values = mx.array(enc["pixel_values"])
        image_grid_thw = mx.array(enc["image_grid_thw"])
        vis_idx = mx.array(enc["vis_positions"])
        grid_hw: tuple[int, int] = enc["grid_hw"]
        t_pre = time.perf_counter()

        # Vision encoder + projector + token embedding merge (with static-screen feature cache)
        img_key = f"{grid_hw[0]}x{grid_hw[1]}:{hashlib.blake2b(resized.tobytes(), digest_size=16).hexdigest()}"
        vision_cache_hit = self._vision_cache.get(img_key) is not None
        emb_features = self.model.get_input_embeddings(
            input_ids,
            pixel_values,
            image_grid_thw=image_grid_thw,
            mask=mask,
            vision_cache=self._vision_cache,
            _image_key=img_key,
        )
        emb_dict = emb_features.to_dict()
        mx.eval(*[v for v in emb_dict.values() if isinstance(v, mx.array)])
        t_vis = time.perf_counter()

        # LLM backbone prefill ONLY (return_hidden=True, skip_logits=True -> zero lm_head)
        lm_out = self.model.language_model(
            input_ids,
            mask=mask,
            cache=None,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            return_hidden=True,
            skip_logits=True,
            **emb_dict,
        )
        hidden_states = lm_out.hidden_states[-1]
        mx.eval(hidden_states)
        t_llm = time.perf_counter()

        # Single-pass cross-attention pointer head
        visual_hidden = mx.take(hidden_states[0], vis_idx, axis=0)
        query_hidden = hidden_states[0, -1:, :]
        head_out = self.pointer_head(
            visual_hidden,
            query_hidden,
            grid_hw=grid_hw,
            local_window_radius=local_window_radius,
        )
        if coord_mode == "local":
            xy_arr = head_out.xy_local
        elif coord_mode == "soft":
            xy_arr = head_out.xy_soft
        elif coord_mode == "argmax":
            xy_arr = head_out.xy_argmax
        else:
            raise ValueError(f"Unsupported coord_mode: {coord_mode!r}")

        mx.eval(xy_arr, head_out.peak_prob, head_out.window_prob, head_out.entropy)
        t_ptr = time.perf_counter()

        xy = (float(xy_arr[0].item()), float(xy_arr[1].item()))
        timings = {
            "resize_ms": round((t_resize - t0) * 1000.0, 2),
            "preprocess_ms": round((t_pre - t_resize) * 1000.0, 2),
            "vision_ms": round((t_vis - t_pre) * 1000.0, 2),
            "llm_prefill_ms": round((t_llm - t_vis) * 1000.0, 2),
            "pointer_head_ms": round((t_ptr - t_llm) * 1000.0, 2),
            "stage_total_ms": round((t_ptr - t0) * 1000.0, 2),
        }
        meta = {
            "peak_prob": float(head_out.peak_prob.item()),
            "window_prob": float(head_out.window_prob.item()),
            "entropy": float(head_out.entropy.item()),
            "num_visual_tokens": grid_hw[0] * grid_hw[1],
            "visual_grid": grid_hw,
            "vision_cache_hit": vision_cache_hit,
        }
        return xy, timings, meta

    def predict(
        self,
        image: Image.Image,
        instruction: str,
        *,
        coord_mode: CoordMode = "local",
        local_window_radius: int | None = None,
        coarse_to_fine: CoarseToFineConfig | CoarseToFineMode | None = None,
    ) -> PointerClickResult:
        """Predict click coordinates `(x_norm, y_norm)` + pixel coords + timings."""
        radius = self.local_window_radius if local_window_radius is None else local_window_radius
        if isinstance(coarse_to_fine, str):
            ctf = CoarseToFineConfig(mode=coarse_to_fine)
        elif coarse_to_fine is None:
            ctf = CoarseToFineConfig(mode="off")
        else:
            ctf = coarse_to_fine

        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size

        t_all0 = time.perf_counter()
        xy1, t1, meta1 = self._run_single_stage(
            rgb,
            instruction,
            max_width=self.max_width,
            max_height=self.max_height,
            coord_mode=coord_mode,
            local_window_radius=radius,
        )

        should_zoom = False
        if ctf.mode == "always":
            should_zoom = True
        elif ctf.mode == "auto":
            should_zoom = (
                orig_w >= ctf.auto_min_image_width
                or meta1["window_prob"] < ctf.auto_confidence_threshold
            )

        final_xy = xy1
        final_meta = meta1
        crop_box: tuple[int, int, int, int] | None = None
        stage2_ms = 0.0

        if should_zoom and orig_w >= 128 and orig_h >= 128:
            crop_box = compute_zoom_crop_box(
                orig_w,
                orig_h,
                xy1,
                crop_size_px=ctf.crop_size_px,
                min_fraction=ctf.crop_min_fraction,
                max_fraction=ctf.crop_max_fraction,
            )
            crop_img = rgb.crop(crop_box)
            xy2_crop, t2, meta2 = self._run_single_stage(
                crop_img,
                instruction,
                max_width=ctf.crop_size_px,
                max_height=ctf.crop_size_px,
                coord_mode=coord_mode,
                local_window_radius=radius,
            )
            final_xy = map_crop_norm_to_full_norm(xy2_crop, crop_box, (orig_w, orig_h))
            final_meta = meta2
            stage2_ms = t2["stage_total_ms"]

        total_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
        timings = {
            "resize_ms": t1["resize_ms"],
            "preprocess_ms": t1["preprocess_ms"],
            "vision_ms": t1["vision_ms"],
            "llm_prefill_ms": t1["llm_prefill_ms"],
            "pointer_head_ms": t1["pointer_head_ms"],
            "stage1_total_ms": t1["stage_total_ms"],
            "stage2_total_ms": round(stage2_ms, 2),
            "total_ms": total_ms,
        }

        return PointerClickResult(
            x_norm=final_xy[0],
            y_norm=final_xy[1],
            x_px=round(final_xy[0] * orig_w, 2),
            y_px=round(final_xy[1] * orig_h, 2),
            image_size=(orig_w, orig_h),
            coord_mode=coord_mode,
            peak_prob=round(final_meta["peak_prob"], 4),
            window_prob=round(final_meta["window_prob"], 4),
            entropy=round(final_meta["entropy"], 4),
            num_visual_tokens=int(final_meta["num_visual_tokens"]),
            visual_grid=final_meta["visual_grid"],
            used_coarse_to_fine=crop_box is not None,
            vision_cache_hit=bool(meta1.get("vision_cache_hit", False)),
            stage1_xy_norm=xy1,
            crop_box_px=crop_box,
            timings_ms=timings,
        )

    def as_predictor_fn(
        self,
        *,
        coord_mode: CoordMode = "local",
        coarse_to_fine: CoarseToFineConfig | CoarseToFineMode = "off",
    ) -> Callable[[Image.Image, str], tuple[float, float]]:
        """Return a Phase 3 `evaluate_grounding_benchmark`-compatible predictor callable."""

        def _predict(image: Image.Image, instruction: str) -> tuple[float, float]:
            res = self.predict(
                image,
                instruction,
                coord_mode=coord_mode,
                coarse_to_fine=coarse_to_fine,
            )
            return res.x_norm, res.y_norm

        return _predict
