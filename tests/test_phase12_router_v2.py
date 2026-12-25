"""Phase 12 unit & integration tests: Router v2 (`Qwen/Qwen3.5-2B`), `f=done`, OCR Q&A & Colab Notebook.

Covers (0 Colab CUs):
1. Single-token verification of `f=done` + all 9 route codes / 51 element IDs / `none` / `yes`/`no`
   in `Qwen/Qwen3.5-2B`'s tokenizer and `Qwen3.5-2B` MLX `TextConfig` compatibility
2. Router v2 dataset quality: conversational spoken paraphrases, clean argument extraction
   ("Can you search for mobiles here in Amazon?" -> "mobiles"), 2-3 step `history` chains + `done`
   (including contrastive NOT-done steps with non-empty history), OCR/state Q&A, and strict
   `verify_no_uipad_leak()` enforcement
3. Closed-loop `run_closed_loop()` with v2 model-predicted `done` stop route, cycle/stagnation
   guards, `max_steps` cap, and 100% backward compatibility with v1 8-route bundles
4. 0-CU Apple Vision OCR Q&A text injection (`format_ocr_boxes_for_qa`, pre-route & post-route
   injection when AX `static_texts` is sparse, zero redundant OCR when AX is rich)
5. End-to-end tiny PyTorch LoRA (`save_merged_checkpoint=False`) -> `best_lora.tar.gz` ->
   `unpack_lora_archive` -> `export_lora_router_to_mlx` (fp32 + 4-bit) -> `MantisMLXRouter`
   verifying exact PyTorch-vs-MLX 9-route logit parity (incl. `f=done`), prefix KV-cache parity,
   v1-vs-v2 manifest auto-detection, bundle auto-discovery priority, and M4 finalizer pipeline
6. Self-contained Google Colab L4 notebook JSON schema, cell AST syntax, and required workflow checks.
"""

from __future__ import annotations

import ast
import json
import random
import tarfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

from mantis.data.router_dataset import (
    RouterTrainingRow,
    build_multistep_trajectory_rows,
    build_ocr_and_state_qa_rows,
    build_synthetic_everyday_rows,
    generate_examples_for_screen,
    verify_no_uipad_leak,
)
from mantis.mlx.router_export import (
    MantisRouterMLXExportConfig,
    build_mlx_text_config_dict,
    export_lora_router_to_mlx,
    export_router_to_mlx,
)
from mantis.mlx.router_runtime import (
    DecideDecision,
    MantisMLXRouter,
    RouterDecision,
    VerifyDecision,
)
from mantis.mlx.runtime import PointerClickResult
from mantis.runner.ax_grounding import LiveAXElement
from mantis.runner.ax_serializer import (
    CODE_TO_ROUTE,
    ELEMENT_IDS,
    NONE_ELEMENT_ID,
    ROUTE_CODES,
    ROUTE_CODES_V1,
    ROUTE_CODES_V2,
    ROUTE_TO_CODE,
    VERIFY_LABELS,
    SerializedScreen,
    build_router_suffix,
    serialize_screen_prefix,
)
from mantis.runner.cli import _resolve_default_router_bundle
from mantis.runner.executor import (
    MantisEverydayRunner,
    StepExecutionLog,
    TaskExecutionReport,
    is_question_like_intent,
    is_sparse_static_texts,
)
from mantis.runner.macos_os import DryRunMacOSBackend, ScreenRegion
from mantis.runner.menubar_app import build_answer_card_state
from mantis.runner.ocr_grounding import OCRTextBox, format_ocr_boxes_for_qa
from mantis.train.router_trainer import (
    RouterTrainConfig,
    build_tiny_router_text_config,
    train_router,
)
from scripts.phase12_finalize_router_v2 import (
    evaluate_router_mlx_uipad,
    run_qualitative_checks,
    unpack_lora_archive,
)


def _load_qwen35_tokenizer() -> Any:
    """Load Qwen3.5 tokenizer from local cache / HF Hub (or skip if strictly offline)."""
    local_v3 = Path("artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit")
    if (local_v3 / "tokenizer.json").is_file():
        return AutoTokenizer.from_pretrained(str(local_v3))
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    except Exception:
        pytest.skip("Qwen/Qwen3.5-2B tokenizer unavailable offline")


# ---------------------------------------------------------------------------
# 1. Schema, Tokenizer & Qwen3.5-2B Config Verification
# ---------------------------------------------------------------------------


def test_v2_done_route_schema_and_qwen35_2b_tokenizer_single_tokens() -> None:
    assert ROUTE_CODES == ROUTE_CODES_V2
    assert len(ROUTE_CODES_V1) == 8 and "f" not in ROUTE_CODES_V1
    assert len(ROUTE_CODES_V2) == 9 and "f" in ROUTE_CODES_V2
    assert CODE_TO_ROUTE["f"] == "done"
    assert ROUTE_TO_CODE["done"] == "f"

    suf_v2 = build_router_suffix("Turn off Bluetooth", history=["clicked Bluetooth [row]"], include_done=True)
    suf_v1 = build_router_suffix("Turn off Bluetooth", history=["clicked Bluetooth [row]"], include_done=False)
    assert "f=done" in suf_v2
    assert "f=done" not in suf_v1
    assert "Done so far: clicked Bluetooth [row]" in suf_v2

    # Verify single-token encoding in Qwen3.5-2B tokenizer
    tok = _load_qwen35_tokenizer()
    for lbl in (*ROUTE_CODES_V2, *ELEMENT_IDS, NONE_ELEMENT_ID, *VERIFY_LABELS):
        ids = tok.encode(lbl, add_special_tokens=False)
        assert len(ids) == 1, f"Label {lbl!r} did not encode to 1 token: {ids}"

    # Verify Qwen/Qwen3.5-2B full text_config parses cleanly into mlx_vlm TextConfig
    from mlx_vlm.models.qwen3_5 import config as q35_cfg

    qwen2b_raw_cfg = {
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_value_head_dim": 128,
            "vocab_size": 248320,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
            },
        },
    }
    mlx_cfg = q35_cfg.TextConfig.from_dict(build_mlx_text_config_dict(qwen2b_raw_cfg))
    assert mlx_cfg.hidden_size == 2048
    assert mlx_cfg.num_hidden_layers == 24
    assert mlx_cfg.tie_word_embeddings is True


# ---------------------------------------------------------------------------
# 2. Router v2 Dataset Upgrades & Strict Held-Out UiPad Leak Check
# ---------------------------------------------------------------------------


def test_v2_dataset_paraphrases_clean_args_multistep_done_and_ocr_qa() -> None:
    # 1. Conversational everyday scenarios: clean Amazon search arg extraction
    everyday = build_synthetic_everyday_rows(seed=42, include_done=True)
    amz_args = [
        r for r in everyday
        if r.task == "argument" and "mobiles here in Amazon" in r.suffix
    ]
    assert amz_args, "Expected conversational Amazon search argument example"
    assert all(r.target == "mobiles" for r in amz_args)
    mouse_args = [
        r for r in everyday
        if r.task == "argument" and "Search for mouse here" in r.suffix
    ]
    assert mouse_args and all(r.target == "mouse" for r in mouse_args)

    # 2. Multi-step trajectories: MUST contain BOTH non-empty-history continue steps AND done (`f`) steps!
    traj = build_multistep_trajectory_rows(seed=42, include_done=True, repeat=1)
    assert len(traj) > 80
    hist_router_rows = [r for r in traj if r.task == "router" and "Done so far:" in r.suffix]
    hist_continue = [r for r in hist_router_rows if r.target != "f"]
    hist_done = [r for r in hist_router_rows if r.target == "f"]
    assert len(hist_continue) >= 10, "Must include contrastive NOT-done steps with history"
    assert len(hist_done) >= 10, "Must include done (`f`) termination steps with history"
    # Immediate already-in-state done (no history needed)
    zero_hist_done = [r for r in traj if r.task == "router" and r.target == "f" and "Done so far:" not in r.suffix]
    assert len(zero_hist_done) >= 3

    # 3. OCR-style & switch-state Q&A rows (includes empty-element screens with Visible text)
    ocr_qa = build_ocr_and_state_qa_rows(seed=42, include_done=True, repeat=1)
    assert any("(no interactive elements)" in r.prefix and "Visible text:" in r.prefix for r in ocr_qa)
    assert any(r.task == "answer" and "$999.00" in r.target for r in ocr_qa)
    assert any(r.task == "answer" and "$1,420.50" in r.target for r in ocr_qa)
    assert any(r.task == "answer" and r.target == "No" and "Bluetooth" in r.suffix for r in ocr_qa)

    # 4. Real-screen generator emits state-aware `done`, contrastive 2-step history, and conversational search args
    els = [
        LiveAXElement("AXSearchField", "", "Search Store", "", (200, 40, 260, 28)),
        LiveAXElement("AXSwitch", "AXSwitch", "Bluetooth", "", (500, 120, 44, 24), value="on"),
        LiveAXElement("AXButton", "", "Checkout", "", (600, 120, 90, 28)),
        LiveAXElement("AXButton", "", "Help", "", (700, 120, 60, 28)),
    ]
    ser = serialize_screen_prefix("Settings", els)
    gen_rows = generate_examples_for_screen(
        ser,
        screen_id="unit_s1",
        source="unit",
        other_labels=["Format Disk"],
        rng=random.Random(11),
        max_clicks_per_screen=4,
        include_done=True,
    )
    gen_routes = {r.target for r in gen_rows if r.task == "router"}
    assert {"c", "t", "d", "f"}.issubset(gen_routes)
    # Argument targets must never echo conversational suffixes like "here" or "on this page"
    for arg_r in (r for r in gen_rows if r.task == "argument" and r.route == "type"):
        assert "here" not in arg_r.target.lower()
        assert "on this page" not in arg_r.target.lower()


def test_verify_no_uipad_leak_passes_disjoint_and_catches_leak() -> None:
    scr_tr = serialize_screen_prefix("Finder", [LiveAXElement("AXButton", "", "Back", "", (10, 10, 40, 24))])
    scr_te = serialize_screen_prefix("Notes", [LiveAXElement("AXButton", "", "New Note", "", (10, 10, 80, 24))])

    tr = [RouterTrainingRow("router", scr_tr.prefix_text, build_router_suffix("click Back"), "c", "uipad_train", "uipad_finder_001", "Finder", "click", ("A",))]
    va = [RouterTrainingRow("router", scr_tr.prefix_text, build_router_suffix("click Back"), "c", "uipad_train", "uipad_finder_002", "Finder", "click", ("A",))]
    te = [RouterTrainingRow("router", scr_te.prefix_text, build_router_suffix("click New Note"), "c", "uipad_test", "uipad_test_notes_099", "Notes", "click", ("A",))]

    audit = verify_no_uipad_leak(tr, va, te, test_screen_keys={("notes", "099")})
    assert audit["passed"] is True and audit["overlap_screens"] == 0

    # Inject a leaked screen ID into train -> MUST raise AssertionError!
    leaked_tr = tr + [
        RouterTrainingRow("answer", scr_te.prefix_text, "q", "Yes", "uipad_qa_train", "uipad_qa_notes_099", "Notes", "answer", ("A",))
    ]
    with pytest.raises(AssertionError, match="leak detected"):
        verify_no_uipad_leak(leaked_tr, va, te, test_screen_keys={("notes", "099")})


# ---------------------------------------------------------------------------
# 3. Closed-Loop `done` Route Execution & Cycle Safety Guards
# ---------------------------------------------------------------------------


class _FixedPointer:
    def predict(self, image: Image.Image, instruction: str, **kw: Any) -> PointerClickResult:
        return PointerClickResult(0.5, 0.5, 320.0, 192.0, (640, 384), "local", 0.9, 0.95, 0.1, 240, (12, 20))


class _RecordingBackend(DryRunMacOSBackend):
    def __init__(self, *, app_name: str = "System Settings", image: Image.Image | None = None) -> None:
        super().__init__(
            static_image=image or Image.new("RGB", (640, 384), color=(240, 240, 240)),
            frontmost_app=app_name,
        )
        self.events: list[tuple[Any, ...]] = []
        self.capture_calls: int = 0

    def capture(self, *, window_only: bool = False) -> tuple[Image.Image, ScreenRegion]:
        self.capture_calls += 1
        return super().capture(window_only=window_only)

    def click_at(self, x_pt: float, y_pt: float, *, button: str = "left", clicks: int = 1) -> None:
        self.events.append(("click", x_pt, y_pt))


def test_closed_loop_v2_done_route_multistep_already_done_and_cycle_guard() -> None:
    state = {"stage": 0}
    sidebar = [
        LiveAXElement("AXRow", "", "Wi-Fi", "", (20, 108, 200, 28)),
        LiveAXElement("AXRow", "", "Bluetooth", "", (20, 140, 200, 28)),
    ]

    def _cur_els() -> tuple[list[LiveAXElement], str]:
        if state["stage"] == 0:
            return (sidebar + [LiveAXElement("AXButton", "", "About", "", (320, 110, 220, 30))], "System Settings")
        if state["stage"] == 1:
            return (sidebar + [LiveAXElement("AXSwitch", "AXSwitch", "Bluetooth", "", (560, 110, 44, 24), value="on")], "System Settings")
        return (sidebar + [LiveAXElement("AXSwitch", "AXSwitch", "Bluetooth", "", (560, 110, 44, 24), value="off")], "System Settings")

    class _SettingsBackend(_RecordingBackend):
        def click_at(self, x_pt: float, y_pt: float, *, button: str = "left", clicks: int = 1) -> None:
            super().click_at(x_pt, y_pt, button=button, clicks=clicks)
            if state["stage"] == 0 and abs(y_pt - 154.0) < 20.0:
                state["stage"] = 1
            elif state["stage"] == 1 and abs(y_pt - 122.0) < 20.0:
                state["stage"] = 2

    class _V2BluetoothRouter:
        supports_done = True

        def __init__(self) -> None:
            self.histories: list[tuple[str, ...]] = []

        def prewarm_screen(self, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> SerializedScreen:
            return serialize_screen_prefix(app_name, elements)

        def route(self, req: str, app_name: str, elements: Sequence[LiveAXElement], *, history: Sequence[str] = (), screen: SerializedScreen | None = None, route_threshold: float = 0.80) -> RouterDecision:
            self.histories.append(tuple(history))
            scr = screen or serialize_screen_prefix(app_name, elements)
            # If Bluetooth switch is already off -> `done`!
            if any(el.role == "AXSwitch" and el.label == "Bluetooth" and el.value == "off" for el in scr.elements):
                return RouterDecision("done", "f", 0.99, False, {"done": 0.99}, True, {"suffix_ms": 8.0})
            return RouterDecision("click", "c", 0.97, False, {"click": 0.97}, True, {"suffix_ms": 8.0})

        def decide(self, req: str, app_name: str, elements: Sequence[LiveAXElement], *, history: Sequence[str] = (), screen: SerializedScreen | None = None, decide_threshold: float = 0.85) -> DecideDecision:
            scr = screen or serialize_screen_prefix(app_name, elements)
            for el in scr.elements:
                if el.role == "AXSwitch" and el.label == "Bluetooth":
                    return DecideDecision(el.element_id, el, 0.98, {el.element_id: 0.98}, True, {"suffix_ms": 7.0})
            for el in scr.elements:
                if el.role == "AXRow" and el.label == "Bluetooth":
                    return DecideDecision(el.element_id, el, 0.99, {el.element_id: 0.99}, True, {"suffix_ms": 7.0})
            return DecideDecision("none", None, 0.5, {"none": 0.5}, True)

        def verify(self, *a: Any, **kw: Any) -> VerifyDecision:
            return VerifyDecision(True, 0.99, 0.99, True)

        def answer(self, *a: Any, **kw: Any) -> tuple[str, float]:
            return "OK", 5.0

        def extract_argument(self, *a: Any, **kw: Any) -> tuple[str, float]:
            return "", 5.0

    router = _V2BluetoothRouter()
    backend = _SettingsBackend()
    runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        router=router,
        ax_elements_fn=_cur_els,
        os_backend=backend,
        verify_clicks=False,
    )

    # 1. Full 2-step -> model-predicted `done` stop
    rep = runner.run_task("Can you turn my Bluetooth off?", dry_run=False)
    assert rep.succeeded is True
    assert [s.kind for s in rep.steps] == ["click", "click", "done"]
    assert rep.steps[-1].grounding_source == "router:done"
    assert len(backend.events) == 2
    assert router.histories[0] == ()
    assert router.histories[1] == ("clicked Bluetooth [row]",)
    assert router.histories[2] == ("clicked Bluetooth [row]", "clicked Bluetooth [switch]")

    # Answer card counts real action steps (2) cleanly rather than inflating to 3!
    card = build_answer_card_state(rep)
    assert card["visible"] is True
    assert "Done (2 steps)" in card["title"]
    assert card["can_undo"] is True

    # 2. Immediate Step-0 `done` when Bluetooth is already off (0 clicks!)
    backend.events.clear()
    rep_already = runner.run_task("Can you turn my Bluetooth off?", dry_run=False)
    assert rep_already.succeeded is True
    assert len(rep_already.steps) == 1
    assert rep_already.steps[0].kind == "done"
    assert backend.events == []

    # 3. Cycle/stagnation safety guard: even if a broken v2 router keeps saying `click`, never spins!
    class _StuckV2Router(_V2BluetoothRouter):
        def route(self, req: str, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> RouterDecision:
            return RouterDecision("click", "c", 0.95, False, {"click": 0.95}, True)

    static_btn = [LiveAXElement("AXButton", "", "Apply", "", (100, 100, 80, 28))]
    class _ApplyRouter(_StuckV2Router):
        def decide(self, req: str, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> DecideDecision:
            scr = kw["screen"]
            return DecideDecision("A", scr.elements[0], 0.99, {"A": 0.99}, True)

    stuck_backend = _RecordingBackend(app_name="Notes")
    stuck_runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        router=_ApplyRouter(),
        ax_elements_fn=lambda: (static_btn, "Notes"),
        os_backend=stuck_backend,
        verify_clicks=False,
    )
    rep_stuck = stuck_runner.run_closed_loop("Click Apply", dry_run=False, max_steps=6, settle_s=0.0)
    assert rep_stuck.succeeded is True
    assert len(rep_stuck.steps) == 1  # Executed once, cycle guard caught repeat on step 1!


# ---------------------------------------------------------------------------
# 4. 0-CU Apple Vision OCR Text Injection for Screen Q&A
# ---------------------------------------------------------------------------


def test_ocr_qa_box_formatting_and_executor_injection() -> None:
    # 1. Line grouping & column separation in format_ocr_boxes_for_qa
    boxes = [
        OCRTextBox("Apple MacBook Air M4", 0.96, (0.10, 0.12, 0.45, 0.16)),
        OCRTextBox("$999.00", 0.98, (0.65, 0.12, 0.78, 0.16)),  # same row, wide gap -> " · "
        OCRTextBox("In Stock", 0.92, (0.10, 0.22, 0.22, 0.25)),
        OCRTextBox("Delivery Tomorrow", 0.94, (0.24, 0.22, 0.46, 0.25)),  # close gap -> " "
        OCRTextBox("noisy garbage", 0.10, (0.10, 0.80, 0.30, 0.84)),  # filtered low confidence
    ]
    lines = format_ocr_boxes_for_qa(boxes, min_confidence=0.25)
    assert lines == [
        "Apple MacBook Air M4 · $999.00",
        "In Stock Delivery Tomorrow",
    ]
    assert is_question_like_intent("What is the price of this MacBook Air?") is True
    assert is_question_like_intent("Tell me what the error says") is True
    assert is_question_like_intent("Turn off Bluetooth") is False
    assert is_question_like_intent("Search for mobiles here") is False
    assert is_sparse_static_texts([]) is True
    assert is_sparse_static_texts(["OK"]) is True
    assert is_sparse_static_texts(["MacBook Air M4", "Price: $999.00", "Free delivery Tomorrow, Dec 25"]) is False

    # 2. Pre-route OCR injection on Chrome with 0 AX elements & 0 static_texts
    seen_prefixes: list[str] = []

    class _OCRQARouter:
        supports_done = True

        def prewarm_screen(self, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> SerializedScreen:
            return serialize_screen_prefix(app_name, elements)

        def route(self, req: str, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> RouterDecision:
            seen_prefixes.append(kw["screen"].prefix_text)
            return RouterDecision("answer", "a", 0.98, False, {"answer": 0.98}, True, {"suffix_ms": 9.0})

        def decide(self, *a: Any, **kw: Any) -> DecideDecision:
            return DecideDecision("none", None, 0.5, {"none": 0.5}, True)

        def verify(self, *a: Any, **kw: Any) -> VerifyDecision:
            return VerifyDecision(True, 0.99, 0.99, True)

        def answer(self, req: str, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> tuple[str, float]:
            scr = kw["screen"]
            assert "$999.00" in scr.prefix_text
            assert "Visible text:" in scr.prefix_text
            return "$999.00", 11.0

        def extract_argument(self, *a: Any, **kw: Any) -> tuple[str, float]:
            return "", 5.0

    ocr_calls = [0]

    def _fake_ocr_extract(img: Image.Image) -> tuple[list[str], float]:
        ocr_calls[0] += 1
        return ["Apple MacBook Air M4 · $999.00", "In Stock · Free Delivery"], 8.2

    backend = _RecordingBackend(app_name="Google Chrome")
    runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        router=_OCRQARouter(),
        ax_elements_fn=lambda: ([], "Google Chrome"),
        os_backend=backend,
        ocr_text_extractor=_fake_ocr_extract,
        verify_clicks=False,
    )

    rep = runner.run_task("What is the price of this MacBook Air?", dry_run=False)
    assert rep.succeeded is True
    assert rep.steps[0].kind == "answer"
    assert rep.steps[0].detail == "$999.00"
    assert rep.steps[0].grounding_source == "router:answer+ocr"
    assert rep.steps[0].timings_ms["ocr_ms"] == 8.2
    assert ocr_calls[0] == 1  # Captured once pre-route and reused for answer!
    assert "$999.00" in seen_prefixes[0]

    # 3. Post-route OCR injection when phrasing isn't caught as question-like upfront, yet router routes `answer`!
    ocr_calls[0] = 0
    seen_prefixes.clear()
    rep_post = runner.run_task("invoice total banner", dry_run=False)
    assert rep_post.succeeded is True
    assert rep_post.steps[0].grounding_source == "router:answer+ocr"
    assert ocr_calls[0] == 1
    assert "Visible text:" not in seen_prefixes[0]  # Not injected pre-route, injected right before answer()!


# ---------------------------------------------------------------------------
# 5. Tiny PyTorch LoRA -> Archive -> MLX Export Parity + v1/v2 Compat + Discovery
# ---------------------------------------------------------------------------


def test_tiny_v2_lora_archive_to_mlx_parity_v1_compat_and_finalizer(tmp_path: Path) -> None:
    tokenizer = _load_qwen35_tokenizer()

    # Mix everyday + multi-step `done` + OCR Q&A rows so all 9 routes (incl. `f=done`) are exercised!
    rows = (
        build_synthetic_everyday_rows(seed=2, include_done=True)[:12]
        + build_multistep_trajectory_rows(seed=2, include_done=True, repeat=1)[:12]
        + build_ocr_and_state_qa_rows(seed=2, include_done=True, repeat=1)[:8]
    )
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval_uipad_test.jsonl"
    with train_p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.to_dict()) + "\n")
    with eval_p.open("w", encoding="utf-8") as f:
        for r in rows[:16]:
            f.write(json.dumps(r.to_dict()) + "\n")

    tiny_cfg = build_tiny_router_text_config(
        vocab_size=max(len(tokenizer), int(getattr(tokenizer, "vocab_size", 0)), 248320),
        hidden_size=128,
        num_hidden_layers=4,
    )
    torch.manual_seed(0)
    pt_model = Qwen3_5ForCausalLM(tiny_cfg)
    base_dir = tmp_path / "base_2b_sim"
    pt_model.save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)

    # Train compact LoRA-only (save_merged_checkpoint=False, mirroring Colab!)
    run_dir = tmp_path / "run_v2"
    summary = train_router(
        RouterTrainConfig(
            model_id=str(base_dir),
            train_jsonl=train_p,
            eval_jsonl=eval_p,
            output_dir=run_dir,
            max_seq_len=384,
            max_steps=4,
            eval_every=4,
            batch_size=4,
            grad_accum=1,
            lr=5e-4,
            warmup_steps=1,
            bf16=False,
            save_merged_checkpoint=False,
        ),
        model=pt_model,
        tokenizer=tokenizer,
    )
    assert not (run_dir / "best").exists()
    best_lora = Path(summary["best_lora_dir"])
    assert (best_lora / "lora_adapters.safetensors").is_file()
    lora_meta = json.loads((best_lora / "lora_config.json").read_text(encoding="utf-8"))
    assert lora_meta["supports_done"] is True
    assert lora_meta["schema_version"] == "v2"
    assert "f" in lora_meta["route_codes"]

    # Pack into best_lora.tar.gz and verify safe unpack via phase12_finalize_router_v2.unpack_lora_archive
    arc_path = tmp_path / "best_lora.tar.gz"
    with tarfile.open(arc_path, "w:gz") as tf:
        for p in sorted(best_lora.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(run_dir)))
    unpacked_lora = unpack_lora_archive(arc_path, tmp_path / "unpacked")
    assert (unpacked_lora / "lora_config.json").is_file()

    # Export lossless fp32 MLX bundle via export_lora_router_to_mlx and verify exact 9-route PyTorch parity!
    fp32_out = tmp_path / "mlx_v2_fp32"
    fp32_sum = export_lora_router_to_mlx(
        unpacked_lora,
        fp32_out,
        base_model_source=base_dir,
        quantize=False,
        dtype="float32",
        local_files_only=True,
    )
    assert fp32_sum.schema_version == "v2" and fp32_sum.supports_done is True

    mlx_v2 = MantisMLXRouter(fp32_out)
    assert mlx_v2.supports_done is True
    assert mlx_v2.route_codes == ROUTE_CODES_V2

    sample = next(r for r in rows if r.task == "router" and r.target == "f")
    ser = SerializedScreen("System Settings", (), sample.prefix, "h_v2")
    with mlx_v2._mlx_lock:
        probs_1, hit1, _ = mlx_v2._score_suffix_unlocked(ser, sample.suffix, mlx_v2._route_tok_ids)
        probs_2, hit2, _ = mlx_v2._score_suffix_unlocked(ser, sample.suffix, mlx_v2._route_tok_ids)
    assert hit1 is False and hit2 is True

    # Compare against PyTorch model with merged LoRA weights
    pt_model.eval()
    pt_dev = next(pt_model.parameters()).device
    ids = tokenizer.encode(f"{sample.prefix}{sample.suffix}", add_special_tokens=False)
    with torch.no_grad():
        pt_logits = pt_model(torch.tensor([ids], device=pt_dev)).logits[0, -1].detach().cpu().float().numpy()
    vals = np.array([pt_logits[mlx_v2._route_tok_ids[c]] for c in ROUTE_CODES_V2], dtype=np.float64)
    vals -= vals.max()
    pt_probs = {c: float(e / np.exp(vals).sum()) for c, e in zip(ROUTE_CODES_V2, np.exp(vals))}
    for c in ROUTE_CODES_V2:
        assert abs(probs_1[c] - pt_probs[c]) < 2e-3, f"Mismatch on route {c}: {probs_1[c]} vs {pt_probs[c]}"
        assert abs(probs_1[c] - probs_2[c]) < 1e-4

    # Export 4-bit MLX bundle and verify M4 finalizer eval + qualitative helpers run cleanly
    q4_out = tmp_path / "mlx_v2_4bit"
    q4_sum = export_lora_router_to_mlx(
        unpacked_lora,
        q4_out,
        base_model_source=base_dir,
        quantize=True,
        q_bits=4,
        q_group_size=64,
        dtype="bfloat16",
        local_files_only=True,
    )
    assert q4_sum.quantized is True and q4_sum.q_bits == 4
    mlx_q4 = MantisMLXRouter(q4_out)
    uipad_ev = evaluate_router_mlx_uipad(mlx_q4, eval_p, max_answer_tokens=3)
    assert "done_acc" in uipad_ev and "composite_score" in uipad_ev
    quals = run_qualitative_checks(mlx_q4, max_answer_tokens=3, max_arg_tokens=3)
    assert len(quals) == 5

    # Verify legacy Phase 10 v1 manifest (`mantis_router_mlx_v1`, no `supports_done`) loads cleanly as 8-route!
    v1_out = tmp_path / "mlx_v1_compat"
    export_router_to_mlx(
        MantisRouterMLXExportConfig(
            checkpoint_dir=base_dir,
            output_dir=v1_out,
            tokenizer_source=str(base_dir),
            quantize=False,
            dtype="float32",
            local_files_only=True,
            supports_done=False,
        )
    )
    # Strip explicit `supports_done` / `route_codes` to emulate an untouched Phase 10 manifest on disk!
    m_path = v1_out / "mantis_router_manifest.json"
    legacy_m = json.loads(m_path.read_text(encoding="utf-8"))
    legacy_m.pop("supports_done", None)
    legacy_m.pop("route_codes", None)
    legacy_m["format"] = "mantis_router_mlx_v1"
    m_path.write_text(json.dumps(legacy_m, indent=2), encoding="utf-8")

    mlx_v1 = MantisMLXRouter(v1_out)
    assert mlx_v1.supports_done is False
    assert mlx_v1.route_codes == ROUTE_CODES_V1
    assert "f" not in mlx_v1._route_tok_ids

    # Verify auto-discovery prefers Phase 12 v2 bundle over Phase 10 v1 bundle, falling back cleanly!
    fake_repo = tmp_path / "fake_repo"
    v1_dir = fake_repo / "artifacts/phase10/mantis-router-qwen3.5-0.8b-4bit"
    v2_dir = fake_repo / "artifacts/phase12/mantis-router-v2-qwen3.5-2b-4bit"
    assert _resolve_default_router_bundle(base_dir=fake_repo) is None

    v1_dir.mkdir(parents=True)
    (v1_dir / "mantis_router_manifest.json").write_text('{"format":"mantis_router_mlx_v1"}\n', encoding="utf-8")
    assert _resolve_default_router_bundle(base_dir=fake_repo) == v1_dir

    v2_dir.mkdir(parents=True)
    (v2_dir / "mantis_router_manifest.json").write_text('{"format":"mantis_router_mlx_v2"}\n', encoding="utf-8")
    assert _resolve_default_router_bundle(base_dir=fake_repo) == v2_dir


# ---------------------------------------------------------------------------
# 6. Self-Contained Colab L4 Notebook JSON & Python AST Validation
# ---------------------------------------------------------------------------


def test_colab_l4_notebook_json_and_code_cells_are_valid() -> None:
    nb_path = Path("notebooks/phase12_train_router_v2_2b_colab.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells", [])
    assert len(cells) >= 8

    all_code: list[str] = []
    for idx, cell in enumerate(cells):
        assert cell.get("cell_type") in ("markdown", "code")
        assert isinstance(cell.get("source"), list)
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src, filename=f"{nb_path}:cell_{idx}")
            all_code.append(src)

    joined = "\n".join(all_code)
    for required_snippet in (
        "Qwen/Qwen3.5-2B",
        "drive.mount",
        "/content/drive/MyDrive/mantis/router_v2_2b",
        "build_router_v2_corpus",
        "leak_check",
        "PILOT_GATE_STEP",
        "SAVE_EVERY",
        "resume_from",
        "train_router",
        "best_lora.tar.gz",
        "phase12_finalize_router_v2.py",
    ):
        assert required_snippet in joined, f"Colab notebook missing required snippet: {required_snippet!r}"


# ---------------------------------------------------------------------------
# 7. Low-RAM Meta-Device VLM Streaming Loader, Checkpoint/Resume & Colab CLI
# ---------------------------------------------------------------------------


def test_meta_device_vlm_streaming_loader_exact_parity(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5Config, Qwen3_5ForCausalLM

    from mantis.train.router_trainer import (
        build_tiny_router_text_config,
        load_qwen3_5_text_causal_lm,
    )

    text_cfg = build_tiny_router_text_config(vocab_size=2048, hidden_size=128, num_hidden_layers=4)
    ref = Qwen3_5ForCausalLM(text_cfg).eval()

    vlm_dir = tmp_path / "tiny_vlm"
    vlm_cfg = Qwen3_5Config(text_config=text_cfg.to_dict(), tie_word_embeddings=True)
    vlm_cfg.save_pretrained(vlm_dir)
    vlm_sd = {f"model.language_model.{k}": v.clone() for k, v in ref.model.state_dict().items()}
    vlm_sd["model.visual.patch_embed.weight"] = torch.randn(8, 8)
    vlm_sd["mtp.fc.weight"] = torch.randn(8, 8)
    save_file(vlm_sd, str(vlm_dir / "model.safetensors"))

    loaded = load_qwen3_5_text_causal_lm(vlm_dir, dtype=torch.float32).eval()
    assert not any(p.is_meta for p in loaded.parameters())
    assert not any(b.is_meta for b in loaded.buffers())

    ids = torch.tensor([[1, 42, 7, 19, 100]])
    with torch.no_grad():
        diff = float((ref(input_ids=ids).logits - loaded(input_ids=ids).logits).abs().max().item())
    assert diff == 0.0, f"Expected exact 0.0 logit parity from VLM streaming load, got {diff}"


def test_lora_periodic_save_every_and_resume_from(tmp_path: Path) -> None:
    import torch
    from transformers import Qwen3_5ForCausalLM

    from mantis.train.router_trainer import (
        RouterTrainConfig,
        build_tiny_router_text_config,
        train_router,
    )

    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 1
        pad_token = "<pad>"
        eos_token = "<eos>"

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 1 if tok == "<|im_end|>" else 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [max(2, (ord(ch) % 200) + 2) for ch in text[:32]] or [2]

        def save_pretrained(self, save_dir: str | Path) -> None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            (Path(save_dir) / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")

    train_jsonl = tmp_path / "train.jsonl"
    rows = [
        {"task": "router", "prefix": f"App: Finder\nA button Open {i}\n", "suffix": "User: Open\nRoute: ", "target": "c"}
        for i in range(8)
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg_model = build_tiny_router_text_config(vocab_size=256, hidden_size=64, num_hidden_layers=2)
    out_dir = tmp_path / "run_ckpt"
    tok = _MiniTok()

    # Phase A: train steps 1..2 with save_every=2 -> writes latest_lora + trainer_state.json
    torch.manual_seed(7)
    m1 = Qwen3_5ForCausalLM(cfg_model)
    s1 = train_router(
        RouterTrainConfig(
            model_id="tiny-test",
            train_jsonl=train_jsonl,
            eval_jsonl=tmp_path / "no_eval.jsonl",
            output_dir=out_dir,
            max_seq_len=64,
            max_steps=2,
            eval_every=10,
            save_every=2,
            batch_size=2,
            grad_accum=1,
            lr=1e-3,
            lora_rank=4,
            lora_alpha=8.0,
            bf16=False,
            save_merged_checkpoint=False,
        ),
        model=m1,
        tokenizer=tok,
    )
    assert s1["resumed_from_step"] == 0
    latest_dir = out_dir / "latest_lora"
    assert (latest_dir / "lora_adapters.safetensors").is_file()
    state1 = json.loads((latest_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert state1["step"] == 2

    # Phase B: resume fresh base model from out_dir (auto-finds latest_lora) through step 4
    torch.manual_seed(7)
    m2 = Qwen3_5ForCausalLM(cfg_model)
    s2 = train_router(
        RouterTrainConfig(
            model_id="tiny-test",
            train_jsonl=train_jsonl,
            eval_jsonl=tmp_path / "no_eval.jsonl",
            output_dir=out_dir,
            max_seq_len=64,
            max_steps=4,
            eval_every=10,
            save_every=2,
            resume_from=out_dir,
            batch_size=2,
            grad_accum=1,
            lr=1e-3,
            lora_rank=4,
            lora_alpha=8.0,
            bf16=False,
            save_merged_checkpoint=False,
        ),
        model=m2,
        tokenizer=tok,
    )
    assert s2["resumed_from_step"] == 2
    state2 = json.loads((latest_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert state2["step"] == 4


def test_phase12_colab_cli_runner_remote_scripts_ast() -> None:
    from scripts.phase12_colab_train import (
        _remote_autonomous_runner_script,
        _remote_gpu_eval_script,
    )

    runner_path = Path("scripts/phase12_colab_train.py")
    assert runner_path.is_file()
    ast.parse(runner_path.read_text(encoding="utf-8"), filename=str(runner_path))

    eval_src = _remote_gpu_eval_script(
        model_id="Qwen/Qwen3.5-2B",
        lora_dir="/tmp/lora",
        eval_jsonl="/tmp/eval.jsonl",
        out_json="/tmp/out.json",
    )
    ast.parse(eval_src, filename="remote_gpu_eval.py")

    auto_src = _remote_autonomous_runner_script(
        remote_work="/content/mantis",
        remote_data_abs="/content/mantis/data/phase12_router",
        remote_out="/content/mantis/outputs/test",
        remote_log="/content/mantis/logs/test.log",
        train_cmd=["python3", "-u", "scripts/phase10_train_router.py", "--save-every", "50"],
        eval_script_remote="/content/mantis/outputs/test/run_gpu_eval.py",
        done_json_remote="/content/mantis/outputs/test/REMOTE_DONE.json",
        grace_minutes=90,
        hf_repo_id="vatsal4011/mantis-router-v2-qwen3.5-2b-lora",
        hf_token_file="/content/.mantis_hf_token",
    )
    ast.parse(auto_src, filename="remote_autonomous.py")
    assert "latest_lora.tar.gz" in auto_src
    assert "best_lora.tar.gz" in auto_src
    assert "runtime.unassign()" in auto_src

