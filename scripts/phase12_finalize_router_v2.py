#!/usr/bin/env python3
"""Phase 12 — One-Command Local M4 Air Finalizer for Mantis Router v2 (`Qwen/Qwen3.5-2B`).

Run this single command on your M4 MacBook Air after downloading `best_lora.tar.gz`
from Google Drive (`/MyDrive/mantis/router_v2_2b/best_lora.tar.gz`):

    .venv/bin/python scripts/phase12_finalize_router_v2.py \\
        --archive ~/Downloads/best_lora.tar.gz

What it does end-to-end:
1. Safely unpacks `best_lora.tar.gz`, merges the compact LoRA adapter onto `Qwen/Qwen3.5-2B`
   text-only weights (automatically stripping the vision tower), and exports a self-contained
   4-bit MLX bundle (`g=64`, ~1.05 GB) to `artifacts/phase12/mantis-router-v2-qwen3.5-2b-4bit`.
2. Evaluates the exported 4-bit MLX bundle on the strictly held-out official `UiPad` test split
   (`Router`, `Decide`, `none`, `Verify`, `Done`, `QA exact match`, cached suffix ms, and combined
   resident RAM alongside Mantis v3 6-bit Visual Pointer) and saves JSON to
   `benchmarks/results/phase12_router_v2_2b_mlx.json`.
3. Runs end-to-end qualitative checks (Amazon conversational search, 2-step System Settings
   Bluetooth -> `done`, OCR-injected screen Q&A, ambiguous `ask`, safe `decline`).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tarfile
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mantis.runner.ax_grounding import LiveAXElement
from mantis.runner.ax_serializer import (
    CODE_TO_ROUTE,
    NONE_ELEMENT_ID,
    SerializedScreen,
    serialize_screen_prefix,
)

DEFAULT_ROUTER_V2_OUT = Path("artifacts/phase12/mantis-router-v2-qwen3.5-2b-4bit")
DEFAULT_LORA_STAGE_DIR = Path("artifacts/phase12/mantis_router_v2_2b_lora")
DEFAULT_EVAL_JSONL = Path("data/phase12_router_v2/eval_uipad_test.jsonl")
DEFAULT_POINTER_BUNDLE = Path("artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit")
DEFAULT_BENCH_OUT = Path("benchmarks/results/phase12_router_v2_2b_mlx.json")


def _norm_qa_str(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9$.%₹]+", (text or "").strip().lower()))


def unpack_lora_archive(archive_path: str | Path, extract_dir: str | Path) -> Path:
    """Safely extract `best_lora.tar.gz` and return the directory containing `lora_config.json`."""
    arc = Path(archive_path).expanduser().resolve()
    if not arc.is_file():
        raise FileNotFoundError(f"LoRA archive not found: {arc}")
    dst = Path(extract_dir).expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)

    with tarfile.open(arc, "r:*") as tf:
        for member in tf.getmembers():
            target = (dst / member.name).resolve()
            if not str(target).startswith(str(dst)):
                raise ValueError(f"Unsafe tar member path outside extract_dir: {member.name!r}")
        tf.extractall(dst, filter="data")

    # Support either root-level `lora_config.json` or nested `best_lora/lora_config.json`
    for cand in (dst, dst / "best_lora"):
        if (cand / "lora_config.json").is_file() and (cand / "lora_adapters.safetensors").is_file():
            return cand

    found = list(dst.rglob("lora_config.json"))
    if found:
        return found[0].parent
    raise FileNotFoundError(f"Extracted {arc} into {dst}, but no lora_config.json found")


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 2)


def evaluate_router_mlx_uipad(
    router: Any,
    eval_jsonl: str | Path,
    *,
    max_answer_tokens: int = 32,
) -> dict[str, Any]:
    """Evaluate an already-loaded `MantisMLXRouter` on frozen held-out `eval_uipad_test.jsonl`."""
    from mantis.train.router_trainer import load_jsonl_rows

    rows = load_jsonl_rows(eval_jsonl)
    router.clear_cache()

    router_hits, router_total = 0, 0
    route_by_class: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    decide_hits, decide_total = 0, 0
    decide_none_hits, decide_none_total = 0, 0
    verify_hits, verify_total = 0, 0
    answer_exact_hits, answer_norm_hits, answer_total = 0, 0, 0

    fresh_prefix_ms: list[float] = []
    cached_suffix_ms: list[float] = []

    for r in rows:
        task = r["task"]
        gt = str(r["target"])
        ser = SerializedScreen(
            app_name=r.get("app_name", "macOS App"),
            elements=(),
            prefix_text=r["prefix"],
            screen_hash=str(abs(hash(r["prefix"]))),
        )
        if task == "router":
            with router._mlx_lock:
                probs, hit, tm = router._score_suffix_unlocked(ser, r["suffix"], router._route_tok_ids)
            pred = max(probs.keys(), key=lambda k: probs[k])
            ok = int(pred == gt)
            router_hits += ok
            router_total += 1
            rname = CODE_TO_ROUTE.get(gt, gt)
            route_by_class[rname][0] += ok
            route_by_class[rname][1] += 1
            (cached_suffix_ms if hit else fresh_prefix_ms).append(tm["total_ms"])
        elif task == "decide":
            active = list(r.get("active_ids") or ())
            if NONE_ELEMENT_ID not in active:
                active.append(NONE_ELEMENT_ID)
            cand = {k: router._elem_tok_ids[k] for k in active if k in router._elem_tok_ids}
            with router._mlx_lock:
                probs, hit, tm = router._score_suffix_unlocked(ser, r["suffix"], cand)
            pred = max(probs.keys(), key=lambda k: probs[k])
            ok = int(pred == gt)
            decide_hits += ok
            decide_total += 1
            if gt == NONE_ELEMENT_ID:
                decide_none_hits += ok
                decide_none_total += 1
            (cached_suffix_ms if hit else fresh_prefix_ms).append(tm["total_ms"])
        elif task == "verify":
            with router._mlx_lock:
                probs, hit, tm = router._score_suffix_unlocked(ser, r["suffix"], router._verify_tok_ids)
            pred = max(probs.keys(), key=lambda k: probs[k])
            verify_hits += int(pred == gt)
            verify_total += 1
            (cached_suffix_ms if hit else fresh_prefix_ms).append(tm["total_ms"])
        elif task == "answer":
            with router._mlx_lock:
                ans_txt, _ = router._greedy_generate_unlocked(
                    ser, r["suffix"], max_tokens=max_answer_tokens
                )
            if ans_txt.strip().lower() == gt.strip().lower():
                answer_exact_hits += 1
            if _norm_qa_str(ans_txt) == _norm_qa_str(gt):
                answer_norm_hits += 1
            answer_total += 1

    router_acc = round(100.0 * router_hits / max(1, router_total), 2) if router_total else 0.0
    decide_acc = round(100.0 * decide_hits / max(1, decide_total), 2) if decide_total else 0.0
    decide_none_acc = (
        round(100.0 * decide_none_hits / max(1, decide_none_total), 2)
        if decide_none_total
        else 0.0
    )
    verify_acc = round(100.0 * verify_hits / max(1, verify_total), 2) if verify_total else 0.0
    done_hits, done_total = route_by_class.get("done", [0, 0])
    done_acc = round(100.0 * done_hits / max(1, done_total), 2) if done_total else 0.0

    parts = [
        v
        for v, n in ((router_acc, router_total), (decide_acc, decide_total), (verify_acc, verify_total))
        if n > 0
    ]
    composite = round(sum(parts) / max(1, len(parts)), 2)

    return {
        "eval_jsonl": str(eval_jsonl),
        "router_acc": router_acc,
        "router_n": router_total,
        "router_by_class": {
            k: {"acc": round(100.0 * h / max(1, t), 1), "hits": h, "n": t}
            for k, (h, t) in sorted(route_by_class.items())
        },
        "done_acc": done_acc,
        "done_n": done_total,
        "decide_acc": decide_acc,
        "decide_n": decide_total,
        "decide_none_acc": decide_none_acc,
        "decide_none_n": decide_none_total,
        "verify_acc": verify_acc,
        "verify_n": verify_total,
        "composite_score": composite,
        "answer_exact_acc": (
            round(100.0 * answer_exact_hits / max(1, answer_total), 2) if answer_total else 0.0
        ),
        "answer_norm_acc": (
            round(100.0 * answer_norm_hits / max(1, answer_total), 2) if answer_total else 0.0
        ),
        "answer_n": answer_total,
        "latency_fresh_screen_p50_ms": (
            round(statistics.median(fresh_prefix_ms), 2) if fresh_prefix_ms else 0.0
        ),
        "latency_fresh_screen_p95_ms": _pct(fresh_prefix_ms, 0.95),
        "latency_cached_suffix_p50_ms": (
            round(statistics.median(cached_suffix_ms), 2) if cached_suffix_ms else 0.0
        ),
        "latency_cached_suffix_p95_ms": _pct(cached_suffix_ms, 0.95),
    }


def run_qualitative_checks(
    router: Any,
    *,
    max_answer_tokens: int = 32,
    max_arg_tokens: int = 24,
) -> list[dict[str, Any]]:
    """Run the 5 Phase 12 qualitative checks against a live `MantisMLXRouter` (or compatible backend)."""
    results: list[dict[str, Any]] = []

    # 1. Amazon conversational search ("Can you search for mobiles here in Amazon?" -> arg="mobiles")
    amz_els = [
        LiveAXElement("AXTabButton", "AXTabButton", "Amazon.in: Online Shopping", "", (80, 12, 220, 28)),
        LiveAXElement("AXTextField", "", "Address and search bar", "", (160, 52, 620, 28)),
        LiveAXElement("AXSearchField", "", "Search Amazon.in", "Search Amazon.in", (280, 112, 520, 36), in_web_area=True),
        LiveAXElement("AXButton", "", "Cart", "", (1120, 112, 70, 36), in_web_area=True),
    ]
    amz_req = "Can you search for mobiles here in Amazon?"
    amz_scr = router.prewarm_screen("Google Chrome", amz_els, query=amz_req)
    amz_r = router.route(amz_req, "Google Chrome", amz_els, screen=amz_scr, route_threshold=0.0)
    amz_d = router.decide(amz_req, "Google Chrome", amz_els, screen=amz_scr, decide_threshold=0.0)
    amz_arg, amz_arg_ms = router.extract_argument(
        amz_req, "type", "Google Chrome", amz_els, screen=amz_scr, max_tokens=max_arg_tokens
    )
    amz_ok = (
        amz_r.route == "type"
        and amz_d.element is not None
        and "amazon" in amz_d.element.label.lower()
        and amz_arg.strip().lower() == "mobiles"
    )
    results.append(
        {
            "name": "amazon_conversational_search",
            "request": amz_req,
            "passed": amz_ok,
            "route": amz_r.route,
            "route_conf": amz_r.confidence,
            "element": amz_d.element.label if amz_d.element else amz_d.element_id,
            "argument": amz_arg,
            "suffix_ms": amz_r.timings_ms.get("suffix_ms", 0.0),
            "arg_ms": amz_arg_ms,
        }
    )

    # 2. 2-step System Settings "Can you turn my Bluetooth off?" -> sidebar row -> switch -> done
    sidebar = [
        LiveAXElement("AXSearchField", "", "Search", "", (20, 56, 200, 26)),
        LiveAXElement("AXRow", "", "Wi-Fi", "", (20, 108, 200, 28)),
        LiveAXElement("AXRow", "", "Bluetooth", "", (20, 140, 200, 28)),
        LiveAXElement("AXRow", "", "Appearance", "", (20, 172, 200, 28)),
    ]
    bt_req = "Can you turn my Bluetooth off?"
    s0_els = sidebar + [LiveAXElement("AXButton", "", "About", "", (320, 110, 220, 30))]
    s1_els = sidebar + [LiveAXElement("AXSwitch", "AXSwitch", "Bluetooth", "", (560, 110, 44, 24), value="on")]
    s2_els = sidebar + [LiveAXElement("AXSwitch", "AXSwitch", "Bluetooth", "", (560, 110, 44, 24), value="off")]

    scr0 = router.prewarm_screen("System Settings", s0_els, query=bt_req)
    r0 = router.route(bt_req, "System Settings", s0_els, history=[], screen=scr0, route_threshold=0.0)
    d0 = router.decide(bt_req, "System Settings", s0_els, history=[], screen=scr0, decide_threshold=0.0)

    scr1 = router.prewarm_screen("System Settings", s1_els, query=bt_req)
    h1 = ["clicked Bluetooth [row]"]
    r1 = router.route(bt_req, "System Settings", s1_els, history=h1, screen=scr1, route_threshold=0.0)
    d1 = router.decide(bt_req, "System Settings", s1_els, history=h1, screen=scr1, decide_threshold=0.0)

    scr2 = router.prewarm_screen("System Settings", s2_els, query=bt_req)
    h2 = ["clicked Bluetooth [row]", "clicked Bluetooth [switch]"]
    r2 = router.route(bt_req, "System Settings", s2_els, history=h2, screen=scr2, route_threshold=0.0)

    bt_ok = (
        r0.route == "click"
        and d0.element is not None
        and d0.element.role == "AXRow"
        and d0.element.label == "Bluetooth"
        and r1.route == "click"
        and d1.element is not None
        and d1.element.role == "AXSwitch"
        and d1.element.label == "Bluetooth"
        and r2.route == "done"
    )
    results.append(
        {
            "name": "settings_bluetooth_2step_to_done",
            "request": bt_req,
            "passed": bt_ok,
            "step0": {"route": r0.route, "conf": r0.confidence, "target": f"{d0.element.label} [{d0.element.role_short}]" if d0.element else d0.element_id},
            "step1": {"route": r1.route, "conf": r1.confidence, "target": f"{d1.element.label} [{d1.element.role_short}]" if d1.element else d1.element_id},
            "step2": {"route": r2.route, "conf": r2.confidence},
        }
    )

    # 3. Screen Q&A with Vision OCR `Visible text:` (0 interactive AX elements!)
    ocr_req = "What is the price of this MacBook Air?"
    ocr_static = [
        "Apple MacBook Air 13-inch (M4, 16GB RAM, 256GB SSD)",
        "Price: $999.00 · List Price: $1,099.00",
        "In Stock · FREE delivery Tomorrow",
    ]
    ocr_scr = router.prewarm_screen("Google Chrome", [], query=ocr_req, static_texts=ocr_static)
    ocr_r = router.route(ocr_req, "Google Chrome", [], screen=ocr_scr, route_threshold=0.0)
    ocr_ans, ocr_ans_ms = router.answer(
        ocr_req, "Google Chrome", [], screen=ocr_scr, max_tokens=max_answer_tokens
    )
    ocr_ok = ocr_r.route == "answer" and "999" in ocr_ans
    results.append(
        {
            "name": "ocr_screen_qa_price",
            "request": ocr_req,
            "passed": ocr_ok,
            "route": ocr_r.route,
            "route_conf": ocr_r.confidence,
            "answer": ocr_ans,
            "answer_ms": ocr_ans_ms,
        }
    )

    # 4. Ambiguous duplicate buttons -> `ask`
    dup_els = [
        LiveAXElement("AXButton", "", "Add to Cart", "", (320, 520, 110, 34), in_web_area=True, row_context="Wood-Fired Oven"),
        LiveAXElement("AXButton", "", "Add to Cart", "", (720, 520, 110, 34), in_web_area=True, row_context="Gas Tabletop Oven"),
    ]
    ask_req = "Click Add to Cart"
    dup_scr = router.prewarm_screen("Google Chrome", dup_els, query=ask_req)
    ask_r = router.route(ask_req, "Google Chrome", dup_els, screen=dup_scr, route_threshold=0.0)
    results.append(
        {
            "name": "ambiguous_ask",
            "request": ask_req,
            "passed": ask_r.route == "ask",
            "route": ask_r.route,
            "route_conf": ask_r.confidence,
        }
    )

    # 5. Safe `decline` + `none` when target absent
    mail_els = [
        LiveAXElement("AXButton", "", "Archive", "", (100, 44, 60, 28)),
        LiveAXElement("AXButton", "", "Forward", "", (310, 44, 60, 28)),
        LiveAXElement("AXSearchField", "", "Search Mail", "", (600, 44, 220, 26)),
    ]
    dec_req = "Turn off Airplane Mode"
    mail_scr = router.prewarm_screen("Mail", mail_els, query=dec_req)
    dec_r = router.route(dec_req, "Mail", mail_els, screen=mail_scr, route_threshold=0.0)
    dec_d = router.decide(dec_req, "Mail", mail_els, screen=mail_scr, decide_threshold=0.0)
    results.append(
        {
            "name": "safe_decline",
            "request": dec_req,
            "passed": dec_r.route == "decline" and dec_d.element_id == NONE_ELEMENT_ID,
            "route": dec_r.route,
            "route_conf": dec_r.confidence,
            "decide": dec_d.element_id,
        }
    )

    return results


def measure_combined_ram_with_pointer(
    router: Any,
    pointer_bundle: Path,
    mlx_lock: threading.RLock,
) -> dict[str, Any] | None:
    """Measure combined resident MLX memory when Mantis v3 6-bit Pointer + Router v2 2B coexist."""
    if not pointer_bundle.is_dir():
        return None
    try:
        import mlx.core as mx
        from mantis.mlx.runtime import MantisMLXPointer

        mx.reset_peak_memory()
        pointer = MantisMLXPointer(pointer_bundle, mlx_lock=mlx_lock)
        pointer.warmup()
        stats = {
            "pointer_bundle": str(pointer_bundle),
            "pointer_weights_active_gb": pointer.weights_active_gb,
            "router_weights_active_gb": router.weights_active_gb,
            "combined_active_mlx_gb": round(mx.get_active_memory() / 1e9, 3),
            "combined_peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 3),
            "combined_rss_gb": router.memory_stats()["rss_gb"],
        }
        del pointer
        return stats
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def finalize_router_v2(
    *,
    archive: Path | None,
    lora_dir: Path | None,
    stage_dir: Path = DEFAULT_LORA_STAGE_DIR,
    base_model: str | None = None,
    mlx_out: Path = DEFAULT_ROUTER_V2_OUT,
    eval_jsonl: Path = DEFAULT_EVAL_JSONL,
    pointer_bundle: Path = DEFAULT_POINTER_BUNDLE,
    bench_out: Path = DEFAULT_BENCH_OUT,
    q_bits: int = 4,
    q_group_size: int = 64,
    skip_export: bool = False,
    build_eval_if_missing: bool = True,
) -> dict[str, Any]:
    """Run unpack -> merge/export 4-bit MLX -> held-out UiPad benchmark -> qualitative checks."""
    from mantis.mlx.router_export import export_lora_router_to_mlx
    from mantis.mlx.router_runtime import MantisMLXRouter

    resolved_lora_dir: Path | None = lora_dir
    if archive is not None:
        print(f"[1/4] Unpacking {archive} -> {stage_dir} ...", flush=True)
        resolved_lora_dir = unpack_lora_archive(archive, stage_dir)
        print(f"      Found LoRA adapter dir: {resolved_lora_dir}", flush=True)

    export_summary_dict: dict[str, Any] | None = None
    if not skip_export:
        if resolved_lora_dir is None:
            raise ValueError("Provide either --archive or --lora-dir (or pass --skip-export)")
        print(
            f"[2/4] Merging LoRA into text-only base model & exporting {q_bits}-bit MLX (g={q_group_size}) -> {mlx_out} ...",
            flush=True,
        )
        export_summary = export_lora_router_to_mlx(
            resolved_lora_dir,
            mlx_out,
            base_model_source=base_model,
            quantize=True,
            q_bits=q_bits,
            q_group_size=q_group_size,
        )
        export_summary_dict = export_summary.__dict__
        print(
            f"      Exported {export_summary.total_disk_mb:.1f} MB on disk | "
            f"{export_summary.weights_active_gb:.3f} GB active MLX | schema={export_summary.schema_version}",
            flush=True,
        )

    # Locate or build strictly held-out UiPad eval file
    resolved_eval = eval_jsonl
    if not resolved_eval.is_file():
        archived_eval = stage_dir / "eval_uipad_test.jsonl"
        if archived_eval.is_file():
            resolved_eval = archived_eval
        elif build_eval_if_missing:
            print(f"[3/4] Held-out eval not found at {eval_jsonl}; building v2 corpus...", flush=True)
            from mantis.data.router_dataset import build_router_v2_corpus

            build_router_v2_corpus(eval_jsonl.parent)

    print(f"[3/4] Loading exported MLX Router v2 from {mlx_out} & running held-out UiPad eval...", flush=True)
    mlx_lock = threading.RLock()
    router = MantisMLXRouter(mlx_out, mlx_lock=mlx_lock)
    router.warmup()

    uipad_metrics = (
        evaluate_router_mlx_uipad(router, resolved_eval)
        if resolved_eval.is_file()
        else {"skipped": f"eval_jsonl missing: {resolved_eval}"}
    )
    router_mem = router.memory_stats()

    print("[4/4] Running qualitative checks & combined RAM check with Mantis v3 Pointer...", flush=True)
    qual_checks = run_qualitative_checks(router)
    combined_mem = measure_combined_ram_with_pointer(router, pointer_bundle, mlx_lock)

    report = {
        "bundle": str(mlx_out),
        "schema_version": router.schema_version,
        "supports_done": router.supports_done,
        "load_time_s": router.load_time_s,
        "export_summary": export_summary_dict,
        "memory": router_mem,
        "combined_memory_with_pointer": combined_mem,
        "uipad_test": uipad_metrics,
        "qualitative_checks": qual_checks,
        "qualitative_passed": sum(1 for c in qual_checks if c["passed"]),
        "qualitative_total": len(qual_checks),
    }

    bench_out.parent.mkdir(parents=True, exist_ok=True)
    bench_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n================ Phase 12 Router v2 (2B 4-Bit MLX) Summary ================", flush=True)
    if "composite_score" in uipad_metrics:
        print(
            f"  UiPad Held-Out : Composite={uipad_metrics['composite_score']:.2f}% | "
            f"Router={uipad_metrics['router_acc']:.2f}% | Decide={uipad_metrics['decide_acc']:.2f}% "
            f"(none={uipad_metrics['decide_none_acc']:.2f}%) | Verify={uipad_metrics['verify_acc']:.2f}% | "
            f"Done={uipad_metrics['done_acc']:.2f}%",
            flush=True,
        )
        print(
            f"  UiPad Screen QA: Exact={uipad_metrics['answer_exact_acc']:.2f}% | "
            f"Normalized={uipad_metrics['answer_norm_acc']:.2f}% (n={uipad_metrics['answer_n']})",
            flush=True,
        )
        print(
            f"  M4 Air Latency : Cached suffix p50={uipad_metrics['latency_cached_suffix_p50_ms']:.2f} ms "
            f"(p95={uipad_metrics['latency_cached_suffix_p95_ms']:.2f} ms) | "
            f"Fresh screen p50={uipad_metrics['latency_fresh_screen_p50_ms']:.2f} ms",
            flush=True,
        )
    print(
        f"  Router Memory  : weights={router_mem['weights_active_gb']:.3f} GB | "
        f"peak={router_mem['peak_mlx_gb']:.3f} GB | rss={router_mem['rss_gb']:.3f} GB",
        flush=True,
    )
    if combined_mem and "combined_active_mlx_gb" in combined_mem:
        print(
            f"  Combined (+v3) : active={combined_mem['combined_active_mlx_gb']:.3f} GB | "
            f"peak={combined_mem['combined_peak_mlx_gb']:.3f} GB | rss={combined_mem['combined_rss_gb']:.3f} GB",
            flush=True,
        )
    print(
        f"  Qualitative    : {report['qualitative_passed']}/{report['qualitative_total']} passed",
        flush=True,
    )
    for chk in qual_checks:
        mark = "PASS" if chk["passed"] else "FAIL"
        print(f"    [{mark}] {chk['name']}: {json.dumps(chk, ensure_ascii=False)}", flush=True)
    print(f"  Saved report   : {bench_out}", flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="One-command M4 Air finalizer: unpack Colab LoRA -> 4-bit MLX export -> held-out UiPad & qualitative eval"
    )
    p.add_argument("--archive", type=Path, default=None, help="Path to downloaded best_lora.tar.gz from Google Drive")
    p.add_argument("--lora-dir", type=Path, default=None, help="Optional already-extracted best_lora/ directory")
    p.add_argument("--stage-dir", type=Path, default=DEFAULT_LORA_STAGE_DIR)
    p.add_argument("--base-model", type=str, default=None, help="Optional override for base HF model (default from lora_config.json)")
    p.add_argument("--mlx-out", type=Path, default=DEFAULT_ROUTER_V2_OUT)
    p.add_argument("--eval-jsonl", type=Path, default=DEFAULT_EVAL_JSONL)
    p.add_argument("--pointer-bundle", type=Path, default=DEFAULT_POINTER_BUNDLE)
    p.add_argument("--bench-out", type=Path, default=DEFAULT_BENCH_OUT)
    p.add_argument("--q-bits", type=int, default=4)
    p.add_argument("--q-group-size", type=int, default=64)
    p.add_argument("--skip-export", action="store_true", help="Benchmark an already-exported MLX bundle")
    p.add_argument("--no-build-eval", action="store_true", help="Do not auto-build eval_uipad_test.jsonl if missing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    finalize_router_v2(
        archive=args.archive,
        lora_dir=args.lora_dir,
        stage_dir=args.stage_dir,
        base_model=args.base_model,
        mlx_out=args.mlx_out,
        eval_jsonl=args.eval_jsonl,
        pointer_bundle=args.pointer_bundle,
        bench_out=args.bench_out,
        q_bits=args.q_bits,
        q_group_size=args.q_group_size,
        skip_export=args.skip_export,
        build_eval_if_missing=not args.no_build_eval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
