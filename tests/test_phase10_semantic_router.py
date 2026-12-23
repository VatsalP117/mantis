"""Phase 10 unit & integration tests: Semantic 1-Token AX Router + Closed-Loop Runner.

Covers (0 Colab CUs):
1. AX JSON tree parsing (both UiPad `visible_bbox` + `"None"` and Screen2AX `position`/`size`) & 51-element cap
2. Dataset generation across all 8 routes (`c/p/t/s/o/a/d/q`), `decide` (incl. `none`), `verify`, `answer`, `argument`
3. Full PyTorch tiny `Qwen3_5ForCausalLM` train -> save -> `export_router_to_mlx` (fp32 + 4-bit) -> `MantisMLXRouter`
   verifying exact PyTorch-vs-MLX logit parity and prefix-KV-cache suffix parity
4. `MantisEverydayRunner.run_closed_loop()` across semantic clicks, destructive confirmation, screen Q&A,
   safe decline, clarification ask, `none` -> Mantis visual fallback, and multi-step re-observation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

from mantis.data.router_dataset import build_synthetic_everyday_rows, generate_examples_for_screen
from mantis.mlx.router_export import (
    MantisRouterMLXExportConfig,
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
    MAX_ROUTER_ELEMENTS,
    NONE_ELEMENT_ID,
    ROUTE_CODES,
    SerializedScreen,
    build_router_suffix,
    parse_macos_ax_json_tree,
    serialize_screen_prefix,
)
from mantis.runner.executor import MantisEverydayRunner
from mantis.runner.macos_os import DryRunMacOSBackend
from mantis.train.router_trainer import (
    RouterTrainConfig,
    build_tiny_router_text_config,
    train_router,
)


# ---------------------------------------------------------------------------
# 1. AX Serializer & Dataset Parsing
# ---------------------------------------------------------------------------


def test_ax_serializer_parses_uipad_and_screen2ax_and_caps_51() -> None:
    uipad_tree = {
        "name": "Almighty",
        "role": "AXWindow",
        "description": "None",
        "value": "None",
        "children": [
            {
                "name": "None",
                "role": "AXRow",
                "bbox": [0, 100, 300, 40],
                "children": [
                    {
                        "name": "None",
                        "role": "AXCell",
                        "children": [
                            {"name": "None", "role": "AXStaticText", "value": "Hide Desktop Icons"},
                        ],
                    },
                    {"name": "Toggle", "role": "AXCheckBox", "value": "1", "visible_bbox": [240, 108, 24, 24]},
                ],
            },
            {"name": "Search tweaks", "role": "AXSearchField", "visible_bbox": [20, 40, 220, 28]},
        ],
    }
    app, els, vmap, rmap, stxts = parse_macos_ax_json_tree(uipad_tree)
    assert app == "Almighty"
    assert any(e.role == "AXSearchField" and e.label == "Search tweaks" for e in els)
    assert any(e.role == "AXCheckBox" for e in els)
    assert "Hide Desktop Icons" in stxts
    assert any(v == "1" for v in vmap.values())

    s2ax_tree = {
        "name": "Mail",
        "role": "AXWindow",
        "position": "100.00;40.00",
        "size": "1200;800",
        "children": [
            {"name": "Forward", "role": "AXButton", "position": "300.00;50.00", "size": "70;28"},
            {"name": "Archive", "role": "AXButton", "position": "120.00;50.00", "size": "70;28"},
        ],
    }
    app2, els2, _, _, _ = parse_macos_ax_json_tree(s2ax_tree)
    assert app2 == "Mail"
    assert len(els2) == 2

    # 80 elements must cap cleanly to 51 while prioritizing query match and search inputs!
    many = [
        LiveAXElement("AXButton", "", f"Item {i}", "", (10.0, float(i * 25), 100.0, 20.0))
        for i in range(78)
    ]
    many.append(LiveAXElement("AXSearchField", "", "Filter results", "", (500.0, 10.0, 200.0, 24.0)))
    many.append(LiveAXElement("AXButton", "", "Export Report PDF", "", (500.0, 1950.0, 140.0, 24.0)))
    ser = serialize_screen_prefix("BigApp", many, query="export report")
    assert len(ser.elements) == MAX_ROUTER_ELEMENTS == 51
    assert ser.total_elements_before_cap == 80
    labels = {e.label for e in ser.elements}
    assert "Export Report PDF" in labels
    assert "Filter results" in labels
    assert all(e.element_id in ELEMENT_IDS for e in ser.elements)
    assert "n" not in {e.element_id for e in ser.elements}


def test_router_dataset_generator_covers_all_routes_and_synthetic_everyday() -> None:
    els = [
        LiveAXElement("AXButton", "", "Forward", "", (100, 40, 60, 28)),
        LiveAXElement("AXButton", "", "Archive", "", (170, 40, 60, 28)),
        LiveAXElement("AXSearchField", "", "Search Mail", "", (400, 40, 200, 26)),
        LiveAXElement("AXButton", "", "Delete", "", (100, 120, 60, 28)),
        LiveAXElement("AXButton", "", "Delete", "", (100, 170, 60, 28)),
    ]
    ser = serialize_screen_prefix("Mail", els, row_contexts={3: "Spam Row", 4: "Newsletter Row"})
    rng = random.Random(7)
    rows = generate_examples_for_screen(
        ser,
        screen_id="test_mail",
        source="unit",
        other_labels=["Connect Bluetooth", "Empty Trash"],
        rng=rng,
        max_clicks_per_screen=3,
    )
    tasks = {r.task for r in rows}
    assert {"router", "decide", "verify", "argument"}.issubset(tasks)
    routes = {r.target for r in rows if r.task == "router"}
    assert {"c", "t", "d", "q"}.issubset(routes)
    # Decline always pairs with Decide=none
    assert any(r.task == "decide" and r.target == NONE_ELEMENT_ID for r in rows)

    synth = build_synthetic_everyday_rows(seed=42)
    assert len(synth) > 60
    assert any(r.task == "answer" and r.target == "Yes" for r in synth)
    assert any(r.task == "router" and r.target == "q" for r in synth)


# ---------------------------------------------------------------------------
# 2. End-to-End Tiny PyTorch Train -> MLX Export (fp32 + 4-bit) -> Parity
# ---------------------------------------------------------------------------


def test_tiny_pytorch_router_overfit_export_to_mlx_and_prefix_cache_parity(tmp_path: Path) -> None:
    tok_dir = Path("artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit")
    if not (tok_dir / "tokenizer.json").is_file():
        pytest.skip("Local Qwen3.5 tokenizer bundle not present")

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    rows = build_synthetic_everyday_rows(seed=1)[:24]
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    with train_p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.to_dict()) + "\n")
    with eval_p.open("w", encoding="utf-8") as f:
        for r in rows[:12]:
            f.write(json.dumps(r.to_dict()) + "\n")

    tiny_cfg = build_tiny_router_text_config(
        vocab_size=max(len(tokenizer), int(getattr(tokenizer, "vocab_size", 0)), 248320),
        hidden_size=128,
        num_hidden_layers=4,
    )
    torch.manual_seed(0)
    pt_model = Qwen3_5ForCausalLM(tiny_cfg)
    base_dir = tmp_path / "base_ckpt"
    pt_model.save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)

    run_dir = tmp_path / "tiny_run"
    train_cfg = RouterTrainConfig(
        model_id=str(tok_dir),
        train_jsonl=train_p,
        eval_jsonl=eval_p,
        output_dir=run_dir,
        max_seq_len=384,
        max_steps=6,
        eval_every=6,
        batch_size=4,
        grad_accum=1,
        lr=5e-4,
        warmup_steps=2,
        bf16=False,
    )
    summary = train_router(train_cfg, model=pt_model, tokenizer=tokenizer)
    best_dir = Path(summary["best_dir"])
    assert (best_dir / "config.json").is_file()

    # Export lossless float32 MLX bundle and verify EXACT PyTorch vs MLX logit parity!
    fp32_out = tmp_path / "mlx_fp32"
    export_router_to_mlx(
        MantisRouterMLXExportConfig(
            checkpoint_dir=best_dir,
            output_dir=fp32_out,
            tokenizer_source=str(tok_dir),
            quantize=False,
            dtype="float32",
            local_files_only=True,
        )
    )
    mlx_fp32 = MantisMLXRouter(fp32_out)

    sample = rows[0]
    ser = SerializedScreen("Mail", (), sample.prefix, "h1")
    with mlx_fp32._mlx_lock:
        probs_mlx_1, hit1, _ = mlx_fp32._score_suffix_unlocked(
            ser, sample.suffix, mlx_fp32._route_tok_ids
        )
        # Second call MUST hit prefix KV+GatedDeltaNet cache and match 1-to-1!
        probs_mlx_2, hit2, _ = mlx_fp32._score_suffix_unlocked(
            ser, sample.suffix, mlx_fp32._route_tok_ids
        )
    assert hit1 is False and hit2 is True

    # Compare against PyTorch reloaded checkpoint
    pt_reload = Qwen3_5ForCausalLM.from_pretrained(best_dir).eval()
    ids = tokenizer.encode(f"{sample.prefix}{sample.suffix}", add_special_tokens=False)
    with torch.no_grad():
        pt_logits = pt_reload(torch.tensor([ids])).logits[0, -1].float().numpy()
    vals = np.array([pt_logits[mlx_fp32._route_tok_ids[c]] for c in ROUTE_CODES], dtype=np.float64)
    vals -= vals.max()
    pt_probs = {c: float(e / np.exp(vals).sum()) for c, e in zip(ROUTE_CODES, np.exp(vals))}

    for c in ROUTE_CODES:
        assert abs(probs_mlx_1[c] - pt_probs[c]) < 1e-3
        assert abs(probs_mlx_1[c] - probs_mlx_2[c]) < 1e-4

    # Verify compact LoRA-only (~22 MB) export merges locally to exact same logits as full merged ckpt!
    lora_dir = run_dir / "best_lora"
    assert (lora_dir / "lora_adapters.safetensors").is_file()
    lora_fp32_out = tmp_path / "mlx_lora_fp32"
    export_lora_router_to_mlx(
        lora_dir,
        lora_fp32_out,
        base_model_source=base_dir,
        quantize=False,
        dtype="float32",
        local_files_only=True,
    )
    mlx_lora = MantisMLXRouter(lora_fp32_out)
    with mlx_lora._mlx_lock:
        probs_lora, _, _ = mlx_lora._score_suffix_unlocked(
            ser, sample.suffix, mlx_lora._route_tok_ids
        )
    for c in ROUTE_CODES:
        assert abs(probs_lora[c] - probs_mlx_1[c]) < 1e-3

    # Export 4-bit quantized MLX bundle and verify all API methods run cleanly!
    q4_out = tmp_path / "mlx_4bit"
    q4_summary = export_router_to_mlx(
        MantisRouterMLXExportConfig(
            checkpoint_dir=best_dir,
            output_dir=q4_out,
            tokenizer_source=str(tok_dir),
            quantize=True,
            q_bits=4,
            q_group_size=64,
            dtype="bfloat16",
            local_files_only=True,
        )
    )
    assert q4_summary.quantized is True and q4_summary.q_bits == 4
    mlx_q4 = MantisMLXRouter(q4_out)
    els = [LiveAXElement("AXButton", "", "Forward", "", (100, 40, 60, 28))]
    screen_pw = mlx_q4.prewarm_screen("Mail", els)
    rd = mlx_q4.route("Pass this message on", "Mail", els, screen=screen_pw, route_threshold=0.0)
    dd = mlx_q4.decide("Pass this message on", "Mail", els, screen=screen_pw, decide_threshold=0.0)
    vd = mlx_q4.verify("Pass this message on", "click A Forward", "Mail", els, screen=screen_pw)
    assert rd.prefix_cache_hit is True and dd.prefix_cache_hit is True and vd.prefix_cache_hit is True
    assert rd.route in CODE_TO_ROUTE.values()
    assert dd.element_id in ("A", NONE_ELEMENT_ID)
    assert isinstance(vd.approved, bool)


# ---------------------------------------------------------------------------
# 3. Closed-Loop Multi-Step Runner Integration
# ---------------------------------------------------------------------------


class _ScriptedRouter:
    """Deterministic SemanticRouterBackend for closed-loop runner unit tests."""

    def __init__(self, script: dict[str, dict[str, Any]]) -> None:
        self.script = script
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    def prewarm_screen(self, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> SerializedScreen:
        return serialize_screen_prefix(app_name, elements)

    def _entry(self, request: str, history: Sequence[str]) -> dict[str, Any]:
        key_with_hist = f"{request}|step={len(history)}"
        if key_with_hist in self.script:
            return self.script[key_with_hist]
        return self.script[request]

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
        self.calls.append(("route", request, tuple(history)))
        spec = self._entry(request, history)
        r = spec["route"]
        conf = float(spec.get("route_conf", 0.96))
        abstained = conf < route_threshold
        return RouterDecision(
            route="ask" if abstained else r,
            raw_code="c",
            confidence=conf,
            abstained=abstained,
            probs={r: conf},
            prefix_cache_hit=False,
            timings_ms={"suffix_ms": 10.0, "total_ms": 22.0},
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
        self.calls.append(("decide", request, tuple(history)))
        spec = self._entry(request, history)
        ser = screen or serialize_screen_prefix(app_name, elements)
        eid = spec.get("element_id", NONE_ELEMENT_ID)
        return DecideDecision(
            element_id=eid,
            element=ser.id_to_element.get(eid),
            confidence=float(spec.get("decide_conf", 0.95)),
            probs={eid: 0.95},
            prefix_cache_hit=True,
            timings_ms={"suffix_ms": 9.0, "total_ms": 9.0},
        )

    def verify(self, request: str, action_desc: str, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> VerifyDecision:
        return VerifyDecision(approved=True, confidence=0.98, yes_prob=0.98, prefix_cache_hit=True)

    def answer(self, request: str, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> tuple[str, float]:
        return str(self.script[request].get("answer", "OK")), 14.0

    def extract_argument(self, request: str, route: str, app_name: str, elements: Sequence[LiveAXElement], **kw: Any) -> tuple[str, float]:
        return str(self.script[request].get("arg", "")), 12.0


def test_closed_loop_runner_semantic_click_answer_decline_ask_visual_fallback_and_multistep() -> None:
    pointer_calls = [0]

    class _FakePointer:
        def predict(self, image: Image.Image, instruction: str, **kw: Any) -> PointerClickResult:
            pointer_calls[0] += 1
            return PointerClickResult(0.5, 0.5, 320.0, 192.0, (640, 384), "local", 0.9, 0.95, 0.1, 240, (12, 20))

    screen_state = {
        "app": "Notes",
        "els": [
            LiveAXElement("AXButton", "", "Forward", "", (300, 40, 70, 28)),
            LiveAXElement("AXButton", "", "Delete", "", (400, 40, 70, 28)),
            LiveAXElement("AXSearchField", "", "Search Notes", "", (600, 40, 200, 28)),
        ],
    }

    router = _ScriptedRouter(
        {
            "Pass this message on to someone": {"route": "click", "element_id": "A"},
            "Get rid of this note": {"route": "click", "element_id": "B"},
            "Is there a search bar?": {"route": "answer", "answer": "Yes"},
            "Turn off Airplane Mode": {"route": "decline"},
            "Click Add to Cart": {"route": "ask", "route_conf": 0.91},
            "Click the heart icon": {"route": "click", "element_id": "none"},
            "Click Forward then click Delete|step=0": {"route": "click", "element_id": "A"},
            "Click Forward then click Delete|step=1": {"route": "click", "element_id": "B"},
            "Click Forward then click Delete|step=2": {"route": "click", "element_id": "B"},
        }
    )

    img = Image.new("RGB", (640, 384), color=(245, 245, 245))
    backend = DryRunMacOSBackend(static_image=img, frontmost_app="Notes")
    runner = MantisEverydayRunner(
        pointer=_FakePointer(),
        router=router,
        ax_elements_fn=lambda: (screen_state["els"], screen_state["app"]),
        os_backend=backend,
        use_ax_grounding=False,
        use_closed_menus=False,
        use_ocr_grounding=False,
        verify_clicks=False,
    )

    # 1. Semantic click ("Pass this message on to someone" -> Forward @ A!)
    r_click = runner.run_task("Pass this message on to someone", dry_run=False)
    assert r_click.succeeded is True
    assert r_click.steps[0].grounding_source == "router:decide:A"
    assert r_click.steps[0].click_xy_pt == (335.0, 54.0)
    assert pointer_calls[0] == 0

    # 2. Destructive click from indirect phrasing ("Get rid of this note" -> Delete) MUST confirm!
    r_del = runner.run_task("Get rid of this note", dry_run=False, confirm_fn=lambda s, r: False)
    assert r_del.succeeded is False and r_del.steps[0].status == "denied"

    # 3. Screen Q&A ("Is there a search bar?" -> "Yes")
    r_ans = runner.run_task("Is there a search bar?", dry_run=False)
    assert r_ans.succeeded is True and r_ans.steps[0].kind == "answer" and r_ans.steps[0].detail == "Yes"

    # 4. Safe decline (0 clicks, 0 visual pointer calls)
    r_dec = runner.run_task("Turn off Airplane Mode", dry_run=False)
    assert r_dec.succeeded is False and r_dec.steps[0].status == "declined"

    # 5. Clarification ask (0 clicks)
    r_ask = runner.run_task("Click Add to Cart", dry_run=False)
    assert r_ask.succeeded is False and r_ask.steps[0].status == "needs_clarification"

    # 6. AX Decide == "none" -> seamless fallback to Mantis v3 MLX visual pointer!
    r_vis = runner.run_task("Click the heart icon", dry_run=False, static_image=img)
    assert r_vis.succeeded is True
    assert r_vis.steps[0].grounding_source == "mlx_visual"
    assert pointer_calls[0] == 1

    # 7. Multi-step closed loop re-observes after step 1 and executes step 2 (with confirm)!
    r_multi = runner.run_task(
        "Click Forward then click Delete",
        dry_run=False,
        confirm_fn=lambda s, r: True,
    )
    assert r_multi.succeeded is True
    assert len(r_multi.steps) == 2
    assert r_multi.steps[0].grounding_source == "router:decide:A"
    assert r_multi.steps[1].grounding_source == "router:decide:B"
