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

import json
import os
import threading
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
    prefix_cache_hit: bool = False
    frame_diff_ratio: float | None = None
    stage1_xy_norm: tuple[float, float] = (0.0, 0.0)
    crop_box_px: tuple[int, int, int, int] | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PrewarmResult:
    """Output of a speculative `MantisMLXPointer.prewarm_frame()` call."""

    already_warm: bool
    vision_cache_hit: bool
    prefix_cache_hit: bool
    num_visual_tokens: int
    visual_grid: tuple[int, int]
    frame_diff_ratio: float | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FrameSignature:
    """Lightweight (<0.3 ms) masked subsampled frame representation for fuzzy screen matching.

    Masks out the top macOS menu-bar strip (clock ticks, Wi-Fi/battery icons) and subsamples
    to a tiny uint8 grid so blinking carets (<0.5% pixel change) still hit the static-screen
    vision & LLM prefix KV-cache while real UI transitions immediately miss.
    """

    size: tuple[int, int]
    grid_hw: tuple[int, int]
    thumb: np.ndarray
    top_mask_rows: int = 0


def compute_frame_signature(
    image: Image.Image,
    *,
    grid_hw: tuple[int, int] | None = None,
    subsample_stride: int | None = None,
    target_thumb_width: int = 160,
    menu_bar_mask_fraction: float = 0.045,
) -> FrameSignature:
    """Compute a fast (~0.2–1.5 ms) masked thumbnail signature directly from an RGB frame.

    When `subsample_stride` is omitted, chooses an adaptive stride (~160 px wide thumb)
    so even 2940×1912 Retina frames fingerprint in ~1.4 ms without paying a ~19 ms
    LANCZOS resize before checking the static-screen KV-prefix cache.
    """
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.uint8)
    mask_frac = max(0.0, min(0.25, float(menu_bar_mask_fraction)))
    top_rows = int(round(h * mask_frac)) if mask_frac > 0.0 else 0
    if subsample_stride is None:
        stride = max(1, w // max(1, int(target_thumb_width)))
    else:
        stride = max(1, int(subsample_stride))
    if top_rows >= h - stride:
        top_rows = 0
    thumb = np.ascontiguousarray(arr[top_rows::stride, ::stride, :])
    resolved_grid = grid_hw if grid_hw is not None else (max(1, h // 32), max(1, w // 32))
    return FrameSignature(
        size=(w, h),
        grid_hw=resolved_grid,
        thumb=thumb,
        top_mask_rows=top_rows,
    )


def frame_diff_ratio(
    sig_a: FrameSignature,
    sig_b: FrameSignature,
    *,
    pixel_delta_threshold: int = 12,
) -> float:
    """Return fraction `[0.0, 1.0]` of unmasked pixels differing by `> pixel_delta_threshold`."""
    if (
        sig_a.size != sig_b.size
        or sig_a.grid_hw != sig_b.grid_hw
        or sig_a.thumb.shape != sig_b.thumb.shape
    ):
        return 1.0
    if sig_a.thumb.size == 0:
        return 0.0
    # Branchless uint8 absolute difference without allocating an int16 copy
    diff = np.maximum(sig_a.thumb, sig_b.thumb) - np.minimum(sig_a.thumb, sig_b.thumb)
    max_channel_diff = diff.max(axis=2)
    return float(np.count_nonzero(max_channel_diff > pixel_delta_threshold) / max_channel_diff.size)


def compute_local_patch_diff(
    image_before: Image.Image,
    image_after: Image.Image,
    x_norm: float,
    y_norm: float,
    *,
    patch_radius_px: int = 48,
    pixel_delta_threshold: int = 12,
) -> float:
    """Return fraction of pixels changed inside a local patch around `(x_norm, y_norm)`."""
    a = image_before if image_before.mode == "RGB" else image_before.convert("RGB")
    b = image_after if image_after.mode == "RGB" else image_after.convert("RGB")
    if a.size != b.size:
        return 1.0
    w, h = a.size
    if w <= 0 or h <= 0:
        return 0.0
    cx = int(round(min(max(float(x_norm), 0.0), 1.0) * (w - 1)))
    cy = int(round(min(max(float(y_norm), 0.0), 1.0) * (h - 1)))
    r = max(4, int(patch_radius_px))
    x1, y1 = max(0, cx - r), max(0, cy - r)
    x2, y2 = min(w, cx + r), min(h, cy + r)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop_a = np.asarray(a.crop((x1, y1, x2, y2)), dtype=np.uint8)
    crop_b = np.asarray(b.crop((x1, y1, x2, y2)), dtype=np.uint8)
    diff = np.maximum(crop_a, crop_b) - np.minimum(crop_a, crop_b)
    max_ch = diff.max(axis=2)
    return float(np.count_nonzero(max_ch > pixel_delta_threshold) / max_ch.size)


class _VisionFeatureCache:
    """LRU cache of MLX vision_tower features supporting both exact keys and fuzzy frame diffs.

    Skydive-inspired static-screen speedup: ignores top menu-bar clock ticks and tiny
    `<0.5%` blinking-caret changes via `FrameSignature` matching while remaining backward
    compatible with exact string keys.
    """

    def __init__(
        self,
        maxsize: int = 2,
        *,
        max_diff_fraction: float = 0.005,
        pixel_delta_threshold: int = 12,
    ) -> None:
        self.maxsize = max(0, int(maxsize))
        self.max_diff_fraction = float(max_diff_fraction)
        self.pixel_delta_threshold = int(pixel_delta_threshold)
        self._store: OrderedDict[str, Any] = OrderedDict()
        self._signatures: dict[str, FrameSignature] = {}

    def get(self, key: str | None) -> Any | None:
        if key is None or self.maxsize <= 0:
            return None
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def match_signature(
        self,
        signature: FrameSignature,
        *,
        max_diff_fraction: float | None = None,
    ) -> tuple[str, Any, float] | None:
        """Find most-recently-used cached entry within `max_diff_fraction` of `signature`."""
        if self.maxsize <= 0 or not self._store:
            return None
        thresh = self.max_diff_fraction if max_diff_fraction is None else float(max_diff_fraction)
        best_match: tuple[str, Any, float] | None = None
        for key in reversed(list(self._store.keys())):
            stored_sig = self._signatures.get(key)
            if stored_sig is None:
                continue
            diff = frame_diff_ratio(
                signature,
                stored_sig,
                pixel_delta_threshold=self.pixel_delta_threshold,
            )
            if diff <= thresh:
                best_match = (key, self._store[key], diff)
                break
        if best_match is not None:
            self._store.move_to_end(best_match[0])
        return best_match

    def put(
        self,
        key: str,
        value: Any,
        *,
        signature: FrameSignature | None = None,
    ) -> None:
        if self.maxsize <= 0:
            return
        self._store[key] = value
        if signature is not None:
            self._signatures[key] = signature
        else:
            self._signatures.pop(key, None)
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            evicted_key, _ = self._store.popitem(last=False)
            self._signatures.pop(evicted_key, None)

    def clear(self) -> None:
        self._store.clear()
        self._signatures.clear()

    def __len__(self) -> int:
        return len(self._store)


@dataclass
class _LLMPrefixCacheEntry:
    """Cached Qwen3.5 LLM prefix state after `[system + visual tokens + static prompt prefix]`."""

    key: str
    signature: FrameSignature
    grid_hw: tuple[int, int]
    prefix_ids: tuple[int, ...]
    visual_hidden: Any  # mx.array [n_vis, hidden_dim]
    cache_snapshots: list[dict[str, Any]]
    next_pos_id: int


class _LLMPrefixCache:
    """LRU cache of Qwen3.5 hybrid KV-cache + GatedDeltaNet recurrent prefix states.

    Reuses the prefilled `[system + visual tokens + static instruction prefix]` state across
    repeated clicks on a mostly static screen so follow-up clicks only prefill the short new
    instruction suffix (~10-20 tokens) instead of re-prefilling ~254 visual+prefix tokens.
    """

    def __init__(
        self,
        maxsize: int = 2,
        *,
        max_diff_fraction: float = 0.005,
        pixel_delta_threshold: int = 12,
    ) -> None:
        self.maxsize = max(0, int(maxsize))
        self.max_diff_fraction = float(max_diff_fraction)
        self.pixel_delta_threshold = int(pixel_delta_threshold)
        self._store: OrderedDict[str, _LLMPrefixCacheEntry] = OrderedDict()

    def match(
        self,
        signature: FrameSignature,
        *,
        max_diff_fraction: float | None = None,
    ) -> tuple[_LLMPrefixCacheEntry, float] | None:
        if self.maxsize <= 0 or not self._store:
            return None
        thresh = self.max_diff_fraction if max_diff_fraction is None else float(max_diff_fraction)
        for key in reversed(list(self._store.keys())):
            entry = self._store[key]
            diff = frame_diff_ratio(
                signature,
                entry.signature,
                pixel_delta_threshold=self.pixel_delta_threshold,
            )
            if diff <= thresh:
                self._store.move_to_end(key)
                return entry, diff
        return None

    def put(self, entry: _LLMPrefixCacheEntry) -> None:
        if self.maxsize <= 0:
            return
        self._store[entry.key] = entry
        self._store.move_to_end(entry.key)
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
        self._static_prefix_cache: dict[tuple[int, int], np.ndarray] = {}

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

    def _expand_ids_for_grid(self, compact_ids: np.ndarray, n_vis: int) -> tuple[np.ndarray, np.ndarray]:
        """Expand a single `<|image_pad|>` token ID into `n_vis` contiguous copies in O(n_vis)."""
        pos = np.where(compact_ids == self.image_token_id)[0]
        if len(pos) != 1:
            raise ValueError(
                f"Expected exactly 1 image placeholder token ({self.image_token_id}), found {len(pos)}"
            )
        idx = int(pos[0])
        vis_block = np.full(n_vis, self.image_token_id, dtype=np.int32)
        expanded = np.concatenate([compact_ids[:idx], vis_block, compact_ids[idx + 1 :]]).astype(np.int32)
        vis_positions = np.arange(idx, idx + n_vis, dtype=np.int32)
        return expanded[None, :], vis_positions

    def encode_text_only(self, grid_hw: tuple[int, int], instruction: str) -> dict[str, Any]:
        """Fast text-only tokenization skipping PIL image patching (~0.1 ms)."""
        gh, gw = grid_hw
        n_vis = gh * gw
        prompt = self.render_prompt(instruction)
        if self.image_token not in prompt:
            raise ValueError(f"Rendered prompt missing image placeholder {self.image_token!r}")
        tok = self.tokenizer([prompt], padding=False, return_tensors="np")
        compact_ids = tok["input_ids"][0].astype(np.int32)
        input_ids, vis_positions = self._expand_ids_for_grid(compact_ids, n_vis)
        attention_mask = np.ones_like(input_ids, dtype=np.int32)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "vis_positions": vis_positions,
            "grid_hw": (gh, gw),
        }

    def compute_static_prefix_ids(self, grid_hw: tuple[int, int]) -> np.ndarray:
        """Return token IDs for `[system + <|vision_start|> + visual_tokens + <|vision_end|> + static_prefix]`."""
        cached = self._static_prefix_cache.get(grid_hw)
        if cached is not None:
            return cached
        gh, gw = grid_hw
        n_vis = gh * gw
        sample_prompt = self.render_prompt("Click Save")
        marker = self.prompt_prefix.rstrip()
        if marker and marker in sample_prompt:
            prefix_str = sample_prompt[: sample_prompt.index(marker) + len(marker)]
        else:
            # Fall back to right after <|vision_end|> (or <|image_pad|>)
            img_idx = sample_prompt.index(self.image_token) + len(self.image_token)
            vis_end_idx = sample_prompt.find("<|vision_end|>", img_idx)
            prefix_str = (
                sample_prompt[: vis_end_idx + len("<|vision_end|>")]
                if vis_end_idx != -1
                else sample_prompt[:img_idx]
            )
        tok = self.tokenizer([prefix_str], padding=False, return_tensors="np")
        compact_ids = tok["input_ids"][0].astype(np.int32)
        prefix_ids, _ = self._expand_ids_for_grid(compact_ids, n_vis)
        self._static_prefix_cache[grid_hw] = prefix_ids
        return prefix_ids

    def encode_prefix_only(self, image: Image.Image) -> dict[str, Any]:
        """Encode image + static prompt prefix without requiring an instruction (for speculative prewarm)."""
        img_out = self.image_processor(images=image, return_tensors="np")
        pv = img_out["pixel_values"]
        thw = img_out["image_grid_thw"]
        gh = int(thw[0, 1]) // self.merge_size
        gw = int(thw[0, 2]) // self.merge_size
        prefix_ids = self.compute_static_prefix_ids((gh, gw))
        vis_positions = np.where(prefix_ids[0] == self.image_token_id)[0].astype(np.int32)
        return {
            "prefix_ids": prefix_ids,
            "pixel_values": pv,
            "image_grid_thw": thw.astype(np.int32),
            "vis_positions": vis_positions,
            "grid_hw": (gh, gw),
        }

    def encode(self, image: Image.Image, instruction: str) -> dict[str, Any]:
        img_out = self.image_processor(images=image, return_tensors="np")
        pv = img_out["pixel_values"]
        thw = img_out["image_grid_thw"]
        gh = int(thw[0, 1]) // self.merge_size
        gw = int(thw[0, 2]) // self.merge_size
        text_enc = self.encode_text_only((gh, gw), instruction)

        return {
            "input_ids": text_enc["input_ids"],
            "attention_mask": text_enc["attention_mask"],
            "pixel_values": pv,
            "image_grid_thw": thw.astype(np.int32),
            "vis_positions": text_enc["vis_positions"],
            "grid_hw": (gh, gw),
        }


def _collect_cache_arrays(snapshots: list[dict[str, Any]]) -> list[Any]:
    import mlx.core as mx

    arrays: list[Any] = []
    for snap in snapshots:
        st = snap.get("state")
        if isinstance(st, (list, tuple)):
            for item in st:
                if isinstance(item, mx.array):
                    arrays.append(item)
        elif isinstance(st, mx.array):
            arrays.append(st)
    return arrays


def _restore_prefix_cache(language_model: Any, snapshots: list[dict[str, Any]]) -> list[Any]:
    """Create a fresh working cache restored from immutable prefix snapshots."""
    work_cache = language_model.make_cache()
    for wc, snap in zip(work_cache, snapshots):
        st = snap.get("state")
        if isinstance(st, list):
            # Shallow-copy the list so GatedDeltaNet slot replacements never mutate snapshot
            wc.prefix_cache_restore({**snap, "state": list(st)})
        else:
            # KVCache snapshot is sliced to exact `offset`; any suffix append (`S >= 1`)
            # allocates a new concatenated buffer rather than writing into the snapshot.
            wc.prefix_cache_restore(snap)
    return work_cache


class MantisMLXPointer:
    """Resident Apple Silicon MLX visual pointer engine (~0.8 GB RAM, <250 ms fresh / <45 ms cached)."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        max_width: int | None = None,
        max_height: int | None = None,
        local_window_radius: int | None = None,
        prompt_prefix: str | None = None,
        vision_cache_size: int = 2,
        prefix_cache_size: int = 2,
        enable_prefix_cache: bool = True,
        fuzzy_max_diff_fraction: float = 0.005,
        fuzzy_menu_bar_mask_fraction: float = 0.045,
        fuzzy_pixel_delta_threshold: int = 12,
        mlx_lock: threading.RLock | None = None,
    ) -> None:
        import mlx.core as mx
        from mlx_vlm.utils import load_model

        from mantis.mlx.pointer_head import load_pointer_head_mlx

        self._mlx_lock: threading.RLock = mlx_lock if mlx_lock is not None else threading.RLock()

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
        self.enable_prefix_cache = bool(enable_prefix_cache)
        self.fuzzy_max_diff_fraction = float(fuzzy_max_diff_fraction)
        self.fuzzy_menu_bar_mask_fraction = float(fuzzy_menu_bar_mask_fraction)
        self.fuzzy_pixel_delta_threshold = int(fuzzy_pixel_delta_threshold)

        self._proc = psutil.Process(os.getpid())
        self._vision_cache = _VisionFeatureCache(
            maxsize=vision_cache_size,
            max_diff_fraction=self.fuzzy_max_diff_fraction,
            pixel_delta_threshold=self.fuzzy_pixel_delta_threshold,
        )
        self._prefix_cache = _LLMPrefixCache(
            maxsize=prefix_cache_size if self.enable_prefix_cache else 0,
            max_diff_fraction=self.fuzzy_max_diff_fraction,
            pixel_delta_threshold=self.fuzzy_pixel_delta_threshold,
        )
        self._frame_seq: int = 0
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

    def reset_peak_memory(
        self,
        *,
        clear_vision_cache: bool = False,
        clear_prefix_cache: bool | None = None,
    ) -> None:
        import mlx.core as mx

        if clear_vision_cache:
            self._vision_cache.clear()
        if clear_vision_cache if clear_prefix_cache is None else clear_prefix_cache:
            self._prefix_cache.clear()
        mx.clear_cache()
        mx.reset_peak_memory()

    def warmup(self, instruction: str = "Click Save") -> PointerClickResult:
        """Compile Metal shaders for both fresh prefix prefill and cached suffix paths."""
        dummy = Image.new("RGB", (self.max_width, (self.max_height // 32) * 32), color=(240, 240, 240))
        res = self.predict(dummy, instruction)
        if self.enable_prefix_cache and self._prefix_cache.maxsize > 0:
            # Second call on the same dummy frame compiles the suffix-only cached Metal graph
            self.predict(dummy, "Click Cancel")
        self._vision_cache.clear()
        self._prefix_cache.clear()
        return res

    def _select_coord_and_eval(
        self,
        visual_hidden: Any,
        query_hidden: Any,
        *,
        grid_hw: tuple[int, int],
        coord_mode: CoordMode,
        local_window_radius: int,
    ) -> tuple[tuple[float, float], Any]:
        import mlx.core as mx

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
        return (float(xy_arr[0].item()), float(xy_arr[1].item())), head_out

    def _run_suffix_with_cache(
        self,
        suffix_ids_np: np.ndarray,
        entry: _LLMPrefixCacheEntry,
    ) -> Any:
        import mlx.core as mx

        work_cache = _restore_prefix_cache(self.model.language_model, entry.cache_snapshots)
        suf_ids = mx.array(suffix_ids_np)
        suf_len = int(suf_ids.shape[1])
        pos = mx.broadcast_to(
            mx.arange(entry.next_pos_id, entry.next_pos_id + suf_len, dtype=mx.int32).reshape(1, 1, suf_len),
            (3, 1, suf_len),
        )
        lm_out = self.model.language_model(
            suf_ids,
            cache=work_cache,
            position_ids=pos,
            return_hidden=True,
            skip_logits=True,
        )
        query_hidden = lm_out.hidden_states[-1][0, -1:, :]
        mx.eval(query_hidden)
        return query_hidden

    def _prefill_prefix_entry(
        self,
        *,
        prefix_ids_np: np.ndarray,
        pixel_values: Any,
        image_grid_thw: Any,
        vis_idx: Any,
        grid_hw: tuple[int, int],
        sig: FrameSignature,
        cached_vis_features: Any | None,
    ) -> tuple[_LLMPrefixCacheEntry, float, float]:
        """Run vision encoder (if needed) + LLM static prefix prefill and store cache snapshot."""
        import mlx.core as mx

        prefix_ids = mx.array(prefix_ids_np)
        prefix_mask = mx.ones_like(prefix_ids)
        if cached_vis_features is not None:
            emb_features = self.model.get_input_embeddings(
                prefix_ids,
                pixel_values,
                image_grid_thw=image_grid_thw,
                mask=prefix_mask,
                cached_image_features=cached_vis_features,
            )
        else:
            self._frame_seq += 1
            vis_key = f"{grid_hw[0]}x{grid_hw[1]}:f{self._frame_seq}"
            emb_features = self.model.get_input_embeddings(
                prefix_ids,
                pixel_values,
                image_grid_thw=image_grid_thw,
                mask=prefix_mask,
                vision_cache=self._vision_cache,
                _image_key=vis_key,
            )
            fresh_vis = self._vision_cache.get(vis_key)
            if fresh_vis is not None:
                self._vision_cache.put(vis_key, fresh_vis, signature=sig)
        emb_dict = emb_features.to_dict()
        mx.eval(*[v for v in emb_dict.values() if isinstance(v, mx.array)])
        t_vis = time.perf_counter()

        cache = self.model.language_model.make_cache()
        lm_pref = self.model.language_model(
            prefix_ids,
            mask=prefix_mask,
            cache=cache,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            return_hidden=True,
            skip_logits=True,
            **emb_dict,
        )
        visual_hidden = mx.take(lm_pref.hidden_states[-1][0], vis_idx, axis=0)
        snapshots = [c.prefix_cache_snapshot() for c in cache]
        next_pos_id = int(emb_features.position_ids.max().item()) + 1
        mx.eval(visual_hidden, *_collect_cache_arrays(snapshots))
        t_pref = time.perf_counter()

        self._frame_seq += 1
        entry = _LLMPrefixCacheEntry(
            key=f"{grid_hw[0]}x{grid_hw[1]}:p{self._frame_seq}",
            signature=sig,
            grid_hw=grid_hw,
            prefix_ids=tuple(int(x) for x in prefix_ids_np[0].tolist()),
            visual_hidden=visual_hidden,
            cache_snapshots=snapshots,
            next_pos_id=next_pos_id,
        )
        self._prefix_cache.put(entry)
        return entry, t_vis, t_pref

    def prewarm_frame(self, image: Image.Image) -> PrewarmResult:
        """Speculatively prefill visual + LLM static prefix while the user is still speaking.

        On subsequent `predict()` against the same (or <=0.5% changed) screen, Mantis skips
        vision and prefix prefill completely and executes only the ~15 ms instruction suffix.
        Thread-safe via `self._mlx_lock` so Metal GPU ops never race with Whisper STT.
        """
        import mlx.core as mx

        with self._mlx_lock:
            t0 = time.perf_counter()
            rgb = image if image.mode == "RGB" else image.convert("RGB")
            sig = compute_frame_signature(
                rgb, menu_bar_mask_fraction=self.fuzzy_menu_bar_mask_fraction
            )
            if self.enable_prefix_cache and self._prefix_cache.maxsize > 0:
                existing = self._prefix_cache.match(sig)
                if existing is not None:
                    entry, diff_ratio = existing
                    t_done = time.perf_counter()
                    return PrewarmResult(
                        already_warm=True,
                        vision_cache_hit=True,
                        prefix_cache_hit=True,
                        num_visual_tokens=entry.grid_hw[0] * entry.grid_hw[1],
                        visual_grid=entry.grid_hw,
                        frame_diff_ratio=round(diff_ratio, 6),
                        timings_ms={
                            "resize_ms": 0.0,
                            "fuzzy_diff_ms": round((t_done - t0) * 1000.0, 2),
                            "preprocess_ms": 0.0,
                            "vision_ms": 0.0,
                            "llm_prefill_ms": 0.0,
                            "total_ms": round((t_done - t0) * 1000.0, 2),
                        },
                    )
            t_fuzzy = time.perf_counter()

            resized = resize_image_for_mantis(
                rgb, max_width=self.max_width, max_height=self.max_height, stride=32
            )
            t_resize = time.perf_counter()

            if not (
                self.enable_prefix_cache
                and self._prefix_cache.maxsize > 0
                and hasattr(self.model.language_model, "make_cache")
            ):
                t_done = time.perf_counter()
                return PrewarmResult(
                    already_warm=False,
                    vision_cache_hit=False,
                    prefix_cache_hit=False,
                    num_visual_tokens=sig.grid_hw[0] * sig.grid_hw[1],
                    visual_grid=sig.grid_hw,
                    timings_ms={"total_ms": round((t_done - t0) * 1000.0, 2)},
                )

            enc = self.processor.encode_prefix_only(resized)
            grid_hw: tuple[int, int] = enc["grid_hw"]
            pixel_values = mx.array(enc["pixel_values"])
            image_grid_thw = mx.array(enc["image_grid_thw"])
            vis_idx = mx.array(enc["vis_positions"])
            t_pre = time.perf_counter()

            vis_match = self._vision_cache.match_signature(sig)
            vision_cache_hit = vis_match is not None
            matched_diff = vis_match[2] if vis_match is not None else None
            cached_vis = vis_match[1] if vis_match is not None else None

            entry, t_vis, t_pref = self._prefill_prefix_entry(
                prefix_ids_np=enc["prefix_ids"],
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                vis_idx=vis_idx,
                grid_hw=grid_hw,
                sig=sig,
                cached_vis_features=cached_vis,
            )
            return PrewarmResult(
                already_warm=False,
                vision_cache_hit=vision_cache_hit,
                prefix_cache_hit=False,
                num_visual_tokens=entry.grid_hw[0] * entry.grid_hw[1],
                visual_grid=entry.grid_hw,
                frame_diff_ratio=round(matched_diff, 6) if matched_diff is not None else None,
                timings_ms={
                    "resize_ms": round((t_resize - t_fuzzy) * 1000.0, 2),
                    "fuzzy_diff_ms": round((t_fuzzy - t0) * 1000.0, 2),
                    "preprocess_ms": round((t_pre - t_resize) * 1000.0, 2),
                    "vision_ms": round((t_vis - t_pre) * 1000.0, 2),
                    "llm_prefill_ms": round((t_pref - t_vis) * 1000.0, 2),
                    "total_ms": round((t_pref - t0) * 1000.0, 2),
                },
            )

    def _run_single_stage(
        self,
        image: Image.Image,
        instruction: str,
        *,
        max_width: int,
        max_height: int,
        coord_mode: CoordMode,
        local_window_radius: int,
        is_zoom_crop: bool = False,
    ) -> tuple[tuple[float, float], dict[str, float], dict[str, Any]]:
        import mlx.core as mx

        t0 = time.perf_counter()
        # Check masked perceptual signature directly on input frame BEFORE LANCZOS resize
        # so Retina prefix-cache hits skip the ~19 ms resize completely!
        mask_frac = 0.0 if is_zoom_crop else self.fuzzy_menu_bar_mask_fraction
        sig = compute_frame_signature(image, menu_bar_mask_fraction=mask_frac)
        prefix_match = (
            self._prefix_cache.match(sig)
            if (self.enable_prefix_cache and self._prefix_cache.maxsize > 0 and not is_zoom_crop)
            else None
        )
        t_fuzzy = time.perf_counter()

        # Fast path: LLM prefix KV-cache + GatedDeltaNet recurrent state hit!
        if prefix_match is not None:
            entry, diff_ratio = prefix_match
            text_enc = self.processor.encode_text_only(entry.grid_hw, instruction)
            full_ids = text_enc["input_ids"]
            prefix_len = len(entry.prefix_ids)
            if (
                full_ids.shape[1] > prefix_len
                and tuple(int(x) for x in full_ids[0, :prefix_len].tolist()) == entry.prefix_ids
            ):
                t_pre = time.perf_counter()
                t_vis = t_pre
                query_hidden = self._run_suffix_with_cache(full_ids[:, prefix_len:], entry)
                t_llm = time.perf_counter()
                xy, head_out = self._select_coord_and_eval(
                    entry.visual_hidden,
                    query_hidden,
                    grid_hw=entry.grid_hw,
                    coord_mode=coord_mode,
                    local_window_radius=local_window_radius,
                )
                t_ptr = time.perf_counter()
                timings = {
                    "resize_ms": 0.0,
                    "fuzzy_diff_ms": round((t_fuzzy - t0) * 1000.0, 2),
                    "preprocess_ms": round((t_pre - t_fuzzy) * 1000.0, 2),
                    "vision_ms": 0.0,
                    "llm_prefill_ms": round((t_llm - t_vis) * 1000.0, 2),
                    "pointer_head_ms": round((t_ptr - t_llm) * 1000.0, 2),
                    "stage_total_ms": round((t_ptr - t0) * 1000.0, 2),
                }
                meta = {
                    "peak_prob": float(head_out.peak_prob.item()),
                    "window_prob": float(head_out.window_prob.item()),
                    "entropy": float(head_out.entropy.item()),
                    "num_visual_tokens": entry.grid_hw[0] * entry.grid_hw[1],
                    "visual_grid": entry.grid_hw,
                    "vision_cache_hit": True,
                    "prefix_cache_hit": True,
                    "frame_diff_ratio": round(diff_ratio, 6),
                }
                return xy, timings, meta

        # Cache miss path: resize with full LANCZOS quality and run image processor + vision encoder
        resized = resize_image_for_mantis(
            image, max_width=max_width, max_height=max_height, stride=32
        )
        t_resize = time.perf_counter()
        enc = self.processor.encode(resized, instruction)
        full_ids_np = enc["input_ids"]
        grid_hw: tuple[int, int] = enc["grid_hw"]
        pixel_values = mx.array(enc["pixel_values"])
        image_grid_thw = mx.array(enc["image_grid_thw"])
        vis_idx = mx.array(enc["vis_positions"])
        t_pre = time.perf_counter()

        # Fuzzy vision-tower feature cache lookup (replaces exact blake2b byte hashing)
        vis_match = self._vision_cache.match_signature(sig)
        vision_cache_hit = vis_match is not None
        matched_diff_ratio: float | None = vis_match[2] if vis_match is not None else None
        cached_vis_features = vis_match[1] if vis_match is not None else None

        can_split_prefix = (
            self.enable_prefix_cache
            and self._prefix_cache.maxsize > 0
            and not is_zoom_crop
            and hasattr(self.model.language_model, "make_cache")
        )
        prefix_ids_np: np.ndarray | None = None
        if can_split_prefix:
            cand_prefix = self.processor.compute_static_prefix_ids(grid_hw)
            p_len = int(cand_prefix.shape[1])
            if full_ids_np.shape[1] > p_len and np.array_equal(full_ids_np[0, :p_len], cand_prefix[0]):
                prefix_ids_np = cand_prefix
            else:
                # Safe fallback boundary right after <|vision_end|> (special token, never BPE-merged)
                p_fallback = int(enc["vis_positions"][-1]) + 2
                if p_fallback < full_ids_np.shape[1]:
                    prefix_ids_np = full_ids_np[:, :p_fallback]

        if prefix_ids_np is not None:
            prefix_len = int(prefix_ids_np.shape[1])
            # 1) Prefill static prefix (`[system + visual tokens + static prompt prefix]`) into cache
            entry, t_vis, _t_pref = self._prefill_prefix_entry(
                prefix_ids_np=prefix_ids_np,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                vis_idx=vis_idx,
                grid_hw=grid_hw,
                sig=sig,
                cached_vis_features=cached_vis_features,
            )
            visual_hidden = entry.visual_hidden

            # 2) Prefill short instruction suffix on a restored clone (leaves snapshot untouched)
            query_hidden = self._run_suffix_with_cache(full_ids_np[:, prefix_len:], entry)
            t_llm = time.perf_counter()
        else:
            input_ids = mx.array(full_ids_np)
            mask = mx.array(enc["attention_mask"])
            if cached_vis_features is not None:
                emb_features = self.model.get_input_embeddings(
                    input_ids,
                    pixel_values,
                    image_grid_thw=image_grid_thw,
                    mask=mask,
                    cached_image_features=cached_vis_features,
                )
            else:
                self._frame_seq += 1
                vis_key = f"{grid_hw[0]}x{grid_hw[1]}:f{self._frame_seq}"
                emb_features = self.model.get_input_embeddings(
                    input_ids,
                    pixel_values,
                    image_grid_thw=image_grid_thw,
                    mask=mask,
                    vision_cache=self._vision_cache,
                    _image_key=vis_key,
                )
                fresh_vis = self._vision_cache.get(vis_key)
                if fresh_vis is not None:
                    self._vision_cache.put(vis_key, fresh_vis, signature=sig)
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

            visual_hidden = mx.take(hidden_states[0], vis_idx, axis=0)
            query_hidden = hidden_states[0, -1:, :]

        # Single-pass cross-attention pointer head
        xy, head_out = self._select_coord_and_eval(
            visual_hidden,
            query_hidden,
            grid_hw=grid_hw,
            coord_mode=coord_mode,
            local_window_radius=local_window_radius,
        )
        t_ptr = time.perf_counter()

        timings = {
            "resize_ms": round((t_resize - t_fuzzy) * 1000.0, 2),
            "fuzzy_diff_ms": round((t_fuzzy - t0) * 1000.0, 2),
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
            "prefix_cache_hit": False,
            "frame_diff_ratio": round(matched_diff_ratio, 6) if matched_diff_ratio is not None else None,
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
        with self._mlx_lock:
            return self._predict_unlocked(
                image,
                instruction,
                coord_mode=coord_mode,
                local_window_radius=local_window_radius,
                coarse_to_fine=coarse_to_fine,
            )

    def _predict_unlocked(
        self,
        image: Image.Image,
        instruction: str,
        *,
        coord_mode: CoordMode = "local",
        local_window_radius: int | None = None,
        coarse_to_fine: CoarseToFineConfig | CoarseToFineMode | None = None,
    ) -> PointerClickResult:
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
            is_zoom_crop=False,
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
                is_zoom_crop=True,
            )
            final_xy = map_crop_norm_to_full_norm(xy2_crop, crop_box, (orig_w, orig_h))
            final_meta = meta2
            stage2_ms = t2["stage_total_ms"]

        total_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
        timings = {
            "resize_ms": t1["resize_ms"],
            "fuzzy_diff_ms": t1.get("fuzzy_diff_ms", 0.0),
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
            prefix_cache_hit=bool(meta1.get("prefix_cache_hit", False)),
            frame_diff_ratio=meta1.get("frame_diff_ratio"),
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
