"""Phase 10 — Ultra-Fast 4-Bit MLX Semantic 1-Token AX Router & Element Decider.

Runs a text-only `Qwen3.5-0.8B` (`4-bit`, `~0.45 GB` weights, zero vision tower) directly on
Apple Silicon MLX with shared screen-prefix KV + GatedDeltaNet recurrent state caching:
- `prewarm_screen(app_name, elements)`: prefills `[system + App + A..z elements]` once (~45 ms)
  and snapshots all 24 layer caches (`18` GatedDeltaNet + `6` KV).
- `route(request, ...)`: restores immutable prefix clone, prefills ~25 suffix tokens (~12 ms),
  scores all 8 route codes (`c/p/t/s/o/a/d/q`) in **1 forward pass** via softmax.
- `decide(request, ...)`: reuses the exact same cached screen prefix, scores all active
  element IDs (`A..z`) + `none` in **1 forward pass** (~10 ms).
- `verify(request, action_desc, ...)`: scores `yes` vs `no` in **1 forward pass** (~10 ms).
- `answer(...)` / `extract_argument(...)`: short greedy decode from the same cached prefix.

Thread-safe via shared `mlx_lock` so it coexists cleanly with `MantisMLXPointer` and Whisper.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import psutil

from mantis.runner.ax_grounding import LiveAXElement
from mantis.runner.ax_serializer import (
    CODE_TO_ROUTE,
    ELEMENT_IDS,
    NONE_ELEMENT_ID,
    ROUTE_CODES,
    ROUTE_CODES_V1,
    ROUTE_CODES_V2,
    ROUTER_SCHEMA_V1,
    ROUTER_SCHEMA_V2,
    VERIFY_LABELS,
    SerializedAXElement,
    SerializedScreen,
    build_answer_suffix,
    build_argument_suffix,
    build_decide_suffix,
    build_router_suffix,
    build_verify_suffix,
    serialize_screen_prefix,
)


@dataclass(frozen=True)
class RouterDecision:
    """Output of 1-token route classification (`click/press/type/scroll/open/answer/decline/ask`)."""

    route: str
    raw_code: str
    confidence: float
    abstained: bool
    probs: dict[str, float]
    prefix_cache_hit: bool
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DecideDecision:
    """Output of 1-token AX element selection (`A..z` or `none`)."""

    element_id: str
    element: SerializedAXElement | None
    confidence: float
    probs: dict[str, float]
    prefix_cache_hit: bool
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifyDecision:
    """Output of 1-token yes/no action verification."""

    approved: bool
    confidence: float
    yes_prob: float
    prefix_cache_hit: bool
    timings_ms: dict[str, float] = field(default_factory=dict)


class SemanticRouterBackend(Protocol):
    """Pluggable protocol supporting MLX 0.8B today and optional macOS 27+ Core AI NPU later."""

    def prewarm_screen(
        self,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        query: str = "",
        static_texts: Sequence[str] = (),
    ) -> SerializedScreen: ...

    def route(
        self,
        request: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        history: Sequence[str] = (),
        screen: SerializedScreen | None = None,
        route_threshold: float = 0.80,
    ) -> RouterDecision: ...

    def decide(
        self,
        request: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        history: Sequence[str] = (),
        screen: SerializedScreen | None = None,
        decide_threshold: float = 0.85,
    ) -> DecideDecision: ...

    def verify(
        self,
        request: str,
        action_desc: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        screen: SerializedScreen | None = None,
    ) -> VerifyDecision: ...

    def answer(
        self,
        request: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        screen: SerializedScreen | None = None,
        max_tokens: int = 48,
    ) -> tuple[str, float]: ...

    def extract_argument(
        self,
        request: str,
        route: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        screen: SerializedScreen | None = None,
        max_tokens: int = 24,
    ) -> tuple[str, float]: ...


@dataclass
class _RouterPrefixEntry:
    screen_hash: str
    prefix_len: int
    cache_snapshots: list[dict[str, Any]]


class _RouterPrefixCache:
    """LRU cache of prefilled screen-prefix KV + GatedDeltaNet snapshots keyed by `screen_hash`."""

    def __init__(self, maxsize: int = 4) -> None:
        self.maxsize = max(0, int(maxsize))
        self._store: OrderedDict[str, _RouterPrefixEntry] = OrderedDict()

    def get(self, screen_hash: str) -> _RouterPrefixEntry | None:
        if self.maxsize <= 0:
            return None
        entry = self._store.get(screen_hash)
        if entry is not None:
            self._store.move_to_end(screen_hash)
        return entry

    def put(self, entry: _RouterPrefixEntry) -> None:
        if self.maxsize <= 0:
            return
        self._store[entry.screen_hash] = entry
        self._store.move_to_end(entry.screen_hash)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


def _text_position_ids(start: int, length: int) -> Any:
    import mlx.core as mx

    return mx.broadcast_to(
        mx.arange(start, start + length, dtype=mx.int32).reshape(1, 1, length),
        (3, 1, length),
    )


def _collect_snapshot_arrays(snapshots: list[dict[str, Any]]) -> list[Any]:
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


def _restore_snapshots(lm: Any, snapshots: list[dict[str, Any]]) -> list[Any]:
    work_cache = lm.make_cache()
    for wc, snap in zip(work_cache, snapshots):
        st = snap.get("state")
        if isinstance(st, list):
            wc.prefix_cache_restore({**snap, "state": list(st)})
        else:
            wc.prefix_cache_restore(snap)
    return work_cache


def _softmax_subset(logits_1d: np.ndarray, label_to_tok: dict[str, int]) -> dict[str, float]:
    """Numerically stable softmax restricted strictly to allowed candidate token IDs."""
    if not label_to_tok:
        return {}
    labels = list(label_to_tok.keys())
    vals = np.array([float(logits_1d[label_to_tok[lbl]]) for lbl in labels], dtype=np.float64)
    vals -= vals.max()
    exps = np.exp(vals)
    denom = float(exps.sum()) or 1.0
    return {lbl: round(float(e / denom), 5) for lbl, e in zip(labels, exps)}


def load_mlx_router_language_model(bundle_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Load standalone text-only `mlx_vlm` `Qwen3.5 LanguageModel` (quantized or unquantized)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5 import config as q35_cfg
    from mlx_vlm.models.qwen3_5 import language as q35_lang

    cfg_path = bundle_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Router MLX bundle missing config.json: {bundle_dir}")
    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    mlx_tcfg = q35_cfg.TextConfig.from_dict(cfg_dict)
    lm = q35_lang.LanguageModel(mlx_tcfg)

    quant_cfg = cfg_dict.get("quantization") or cfg_dict.get("quantization_config")
    weights = mx.load(str(bundle_dir / "model.safetensors"))

    if isinstance(quant_cfg, dict) and "bits" in quant_cfg and "group_size" in quant_cfg:
        q_bits = int(quant_cfg["bits"])
        q_group = int(quant_cfg["group_size"])
        q_mode = str(quant_cfg.get("mode", "affine"))

        def _is_quantized_in_file(path: str, module: nn.Module) -> bool:
            return f"{path}.scales" in weights and hasattr(module, "to_quantized")

        nn.quantize(
            lm,
            group_size=q_group,
            bits=q_bits,
            mode=q_mode,
            class_predicate=_is_quantized_in_file,
        )

    lm.load_weights(list(weights.items()), strict=True)
    mx.eval(lm.parameters())
    return lm, cfg_dict


class MantisMLXRouter:
    """Resident 4-bit MLX Semantic 1-Token AX Router & Element Decider (`0.8B` v1 / `2B` v2)."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        prefix_cache_size: int = 4,
        mlx_lock: threading.RLock | None = None,
    ) -> None:
        import mlx.core as mx
        from transformers import AutoTokenizer

        self.bundle_dir = Path(bundle_dir)
        self._mlx_lock: threading.RLock = mlx_lock if mlx_lock is not None else threading.RLock()
        self._proc = psutil.Process(os.getpid())
        self._prefix_cache = _RouterPrefixCache(maxsize=prefix_cache_size)

        t0 = time.perf_counter()
        mx.clear_cache()
        self.lm, self.config_dict = load_mlx_router_language_model(self.bundle_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.bundle_dir))
        self.load_time_s = round(time.perf_counter() - t0, 3)
        self.weights_active_gb = round(mx.get_active_memory() / 1e9, 3)

        # Auto-detect v2 (`f=done`) vs legacy Phase 10 v1 (8 routes) from manifest for backward compatibility
        manifest_path = self.bundle_dir / "mantis_router_manifest.json"
        self.manifest: dict[str, Any] = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        if "supports_done" in self.manifest:
            self.supports_done: bool = bool(self.manifest["supports_done"])
        elif "route_codes" in self.manifest:
            self.supports_done = "f" in self.manifest["route_codes"]
        elif self.manifest.get("format") == "mantis_router_mlx_v1":
            self.supports_done = False
        else:
            self.supports_done = True

        self.route_codes: tuple[str, ...] = (
            tuple(str(c) for c in self.manifest["route_codes"])
            if self.manifest.get("route_codes")
            else (ROUTE_CODES_V2 if self.supports_done else ROUTE_CODES_V1)
        )
        self.schema_version: str = str(
            self.manifest.get("schema_version")
            or (ROUTER_SCHEMA_V2 if self.supports_done else ROUTER_SCHEMA_V1)
        )

        self._eos_ids: set[int] = set()
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                self._eos_ids.add(tid)
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self._eos_ids.add(int(self.tokenizer.eos_token_id))

        # Precompute exact single-token IDs for active routes, element IDs, none, and yes/no
        self._route_tok_ids: dict[str, int] = self._resolve_single_tokens(self.route_codes)
        self._elem_tok_ids: dict[str, int] = self._resolve_single_tokens(
            (*ELEMENT_IDS, NONE_ELEMENT_ID)
        )
        self._verify_tok_ids: dict[str, int] = self._resolve_single_tokens(VERIFY_LABELS)

    def _resolve_single_tokens(self, labels: Sequence[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for lbl in labels:
            ids = self.tokenizer.encode(lbl, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Expected single token for label {lbl!r}, got {ids}")
            out[lbl] = int(ids[0])
        return out

    def memory_stats(self) -> dict[str, float]:
        import mlx.core as mx

        return {
            "weights_active_gb": self.weights_active_gb,
            "active_mlx_gb": round(mx.get_active_memory() / 1e9, 3),
            "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 3),
            "rss_gb": round(self._proc.memory_info().rss / 1e9, 3),
        }

    def clear_cache(self) -> None:
        self._prefix_cache.clear()

    def warmup(self) -> None:
        """Compile Metal shaders for both fresh prefix prefill and cached suffix scoring."""
        dummy_els = [LiveAXElement("AXButton", "", "Save", "", (100, 100, 80, 30))]
        ser = self.prewarm_screen("Finder", dummy_els)
        self.route("click Save", "Finder", dummy_els, screen=ser)
        self.decide("click Save", "Finder", dummy_els, screen=ser)
        self._prefix_cache.clear()

    def _project_last_token_logits(self, last_hidden_1xH: Any) -> Any:
        """Project ONLY the single final hidden vector `[1, H]` to vocab logits (~2 ms)."""
        if self.lm.args.tie_word_embeddings:
            return self.lm.model.embed_tokens.as_linear(last_hidden_1xH)[0]
        return self.lm.lm_head(last_hidden_1xH)[0]

    def _get_or_prefill_prefix_unlocked(self, screen: SerializedScreen) -> tuple[_RouterPrefixEntry, bool, float]:
        import mlx.core as mx

        t0 = time.perf_counter()
        cached = self._prefix_cache.get(screen.screen_hash)
        if cached is not None:
            return cached, True, round((time.perf_counter() - t0) * 1000.0, 2)

        pref_ids_list = self.tokenizer.encode(screen.prefix_text, add_special_tokens=False)
        pref_ids = mx.array([pref_ids_list], dtype=mx.int32)
        pref_len = int(pref_ids.shape[1])
        cache = self.lm.make_cache()
        _ = self.lm(
            pref_ids,
            cache=cache,
            position_ids=_text_position_ids(0, pref_len),
            skip_logits=True,
        )
        snaps = [c.prefix_cache_snapshot() for c in cache]
        mx.eval(*_collect_snapshot_arrays(snaps))

        entry = _RouterPrefixEntry(
            screen_hash=screen.screen_hash,
            prefix_len=pref_len,
            cache_snapshots=snaps,
        )
        self._prefix_cache.put(entry)
        return entry, False, round((time.perf_counter() - t0) * 1000.0, 2)

    def _score_suffix_unlocked(
        self,
        screen: SerializedScreen,
        suffix_text: str,
        candidate_tok_ids: dict[str, int],
    ) -> tuple[dict[str, float], bool, dict[str, float]]:
        import mlx.core as mx

        t0 = time.perf_counter()
        entry, hit, prefix_ms = self._get_or_prefill_prefix_unlocked(screen)
        t_suf0 = time.perf_counter()
        suf_ids_list = self.tokenizer.encode(suffix_text, add_special_tokens=False)
        suf_ids = mx.array([suf_ids_list], dtype=mx.int32)
        suf_len = int(suf_ids.shape[1])

        work_cache = _restore_snapshots(self.lm, entry.cache_snapshots)
        out = self.lm(
            suf_ids,
            cache=work_cache,
            position_ids=_text_position_ids(entry.prefix_len, suf_len),
            return_hidden=True,
            skip_logits=True,
        )
        last_hidden = out.hidden_states[-1][0, -1:, :]
        last_logits = self._project_last_token_logits(last_hidden)
        mx.eval(last_logits)
        logits_np = np.asarray(last_logits.astype(mx.float32))
        probs = _softmax_subset(logits_np, candidate_tok_ids)
        t_done = time.perf_counter()

        timings = {
            "prefix_ms": prefix_ms,
            "suffix_ms": round((t_done - t_suf0) * 1000.0, 2),
            "total_ms": round((t_done - t0) * 1000.0, 2),
        }
        return probs, hit, timings

    def prewarm_screen(
        self,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        query: str = "",
        static_texts: Sequence[str] = (),
    ) -> SerializedScreen:
        screen = serialize_screen_prefix(
            app_name, elements, query=query, static_texts=static_texts
        )
        with self._mlx_lock:
            self._get_or_prefill_prefix_unlocked(screen)
        return screen

    def route(
        self,
        request: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        history: Sequence[str] = (),
        screen: SerializedScreen | None = None,
        route_threshold: float = 0.80,
    ) -> RouterDecision:
        ser = screen or serialize_screen_prefix(app_name, elements, query=request)
        suffix = build_router_suffix(
            request, history=history, include_done=self.supports_done
        )
        with self._mlx_lock:
            code_probs, hit, timings = self._score_suffix_unlocked(ser, suffix, self._route_tok_ids)
        best_code, best_prob = max(code_probs.items(), key=lambda kv: kv[1])
        route_name = CODE_TO_ROUTE[best_code]
        abstained = best_prob < float(route_threshold)
        final_route = "ask" if abstained else route_name
        named_probs = {CODE_TO_ROUTE[k]: v for k, v in code_probs.items()}
        return RouterDecision(
            route=final_route,
            raw_code=best_code,
            confidence=round(float(best_prob), 4),
            abstained=abstained,
            probs=named_probs,
            prefix_cache_hit=hit,
            timings_ms=timings,
        )

    def decide(
        self,
        request: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        history: Sequence[str] = (),
        screen: SerializedScreen | None = None,
        decide_threshold: float = 0.85,
    ) -> DecideDecision:
        ser = screen or serialize_screen_prefix(app_name, elements, query=request)
        active_labels = [*ser.active_element_ids, NONE_ELEMENT_ID]
        cand_toks = {lbl: self._elem_tok_ids[lbl] for lbl in active_labels}
        suffix = build_decide_suffix(request, history=history)
        with self._mlx_lock:
            probs, hit, timings = self._score_suffix_unlocked(ser, suffix, cand_toks)

        best_id, best_prob = max(probs.items(), key=lambda kv: kv[1])
        if best_id != NONE_ELEMENT_ID and best_prob < float(decide_threshold):
            chosen_id = NONE_ELEMENT_ID
            chosen_el = None
        else:
            chosen_id = best_id
            chosen_el = ser.id_to_element.get(best_id)

        top_probs = dict(sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:5])
        return DecideDecision(
            element_id=chosen_id,
            element=chosen_el,
            confidence=round(float(best_prob), 4),
            probs=top_probs,
            prefix_cache_hit=hit,
            timings_ms=timings,
        )

    def verify(
        self,
        request: str,
        action_desc: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        screen: SerializedScreen | None = None,
    ) -> VerifyDecision:
        ser = screen or serialize_screen_prefix(app_name, elements, query=request)
        suffix = build_verify_suffix(request, action_desc)
        with self._mlx_lock:
            probs, hit, timings = self._score_suffix_unlocked(ser, suffix, self._verify_tok_ids)
        yes_p = float(probs.get("yes", 0.0))
        no_p = float(probs.get("no", 0.0))
        approved = yes_p >= no_p
        return VerifyDecision(
            approved=approved,
            confidence=round(max(yes_p, no_p), 4),
            yes_prob=round(yes_p, 4),
            prefix_cache_hit=hit,
            timings_ms=timings,
        )

    def _greedy_generate_unlocked(
        self,
        screen: SerializedScreen,
        suffix_text: str,
        *,
        max_tokens: int = 48,
    ) -> tuple[str, float]:
        import mlx.core as mx

        t0 = time.perf_counter()
        entry, _, _ = self._get_or_prefill_prefix_unlocked(screen)
        suf_ids_list = self.tokenizer.encode(suffix_text, add_special_tokens=False)
        suf_ids = mx.array([suf_ids_list], dtype=mx.int32)
        pos = entry.prefix_len
        work_cache = _restore_snapshots(self.lm, entry.cache_snapshots)

        out = self.lm(
            suf_ids,
            cache=work_cache,
            position_ids=_text_position_ids(pos, int(suf_ids.shape[1])),
            return_hidden=True,
            skip_logits=True,
        )
        pos += int(suf_ids.shape[1])
        first_logits = self._project_last_token_logits(out.hidden_states[-1][0, -1:, :])
        next_tok = int(mx.argmax(first_logits).item())

        generated: list[int] = []
        for _ in range(max_tokens):
            if next_tok in self._eos_ids:
                break
            generated.append(next_tok)
            if len(generated) >= max_tokens:
                break
            step_in = mx.array([[next_tok]], dtype=mx.int32)
            step_out = self.lm(
                step_in,
                cache=work_cache,
                position_ids=_text_position_ids(pos, 1),
            )
            pos += 1
            next_tok = int(mx.argmax(step_out.logits[0, -1]).item())

        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        # Keep concise single-line responses clean
        if "\n" in text:
            text = text.splitlines()[0].strip()
        return text, round((time.perf_counter() - t0) * 1000.0, 2)

    def answer(
        self,
        request: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        screen: SerializedScreen | None = None,
        max_tokens: int = 48,
    ) -> tuple[str, float]:
        ser = screen or serialize_screen_prefix(app_name, elements, query=request)
        suffix = build_answer_suffix(request)
        with self._mlx_lock:
            return self._greedy_generate_unlocked(ser, suffix, max_tokens=max_tokens)

    def extract_argument(
        self,
        request: str,
        route: str,
        app_name: str,
        elements: Sequence[LiveAXElement],
        *,
        screen: SerializedScreen | None = None,
        max_tokens: int = 24,
    ) -> tuple[str, float]:
        ser = screen or serialize_screen_prefix(app_name, elements, query=request)
        suffix = build_argument_suffix(request, route)
        with self._mlx_lock:
            return self._greedy_generate_unlocked(ser, suffix, max_tokens=max_tokens)
