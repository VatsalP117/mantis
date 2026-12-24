"""Phase 11 tests: UX pill/card/tags, per-app trust policies, voice VAD/Parakeet, local MCP server."""

from __future__ import annotations

import io
import json
import os
import socket
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mantis.mlx.router_runtime import DecideDecision, RouterDecision
from mantis.mlx.runtime import PointerClickResult
from mantis.runner.ax_grounding import AXMatchResult, LiveAXElement
from mantis.runner.cli import build_parser
from mantis.runner.executor import MantisEverydayRunner, StepExecutionLog, TaskExecutionReport
from mantis.runner.macos_os import ScreenRegion
from mantis.runner.mcp_server import MantisMCPServer
from mantis.runner.menubar_app import (
    build_answer_card_state,
    compute_answer_card_geometry,
    format_action_tag,
    format_pill_status,
    reticle_style_for_mode,
)
from mantis.runner.planner import ActionStep
from mantis.runner.safety import (
    AppPolicyStore,
    assess_step_safety,
    is_mcp_blocked_app,
    is_system_security_prompt,
)
from mantis.runner.voice import (
    SAMPLE_RATE,
    SherpaOnnxParakeetTranscriber,
    SpeechEndpointDetector,
    strip_wake_phrase,
)


class _RecordingBackend:
    def __init__(self, app_name: str = "Google Chrome", bundle_id: str = "com.google.Chrome") -> None:
        self.app_name = app_name
        self.bundle_id = bundle_id
        self.events: list[tuple] = []
        self._img = Image.new("RGB", (800, 600), color=(30, 32, 38))
        self._region = ScreenRegion(0.0, 0.0, 800.0, 600.0, scale_factor=1.0, app_name=app_name)

    def get_frontmost_app(self) -> str | None:
        return self.app_name

    def get_frontmost_bundle_id(self) -> str | None:
        return self.bundle_id

    def capture(self, *, window_only: bool = False) -> tuple[Image.Image, ScreenRegion]:
        return self._img, self._region

    def open_app(self, app_name: str) -> None:
        self.events.append(("open_app", app_name))

    def click_at(self, x_pt: float, y_pt: float, *, button: str = "left", clicks: int = 1) -> None:
        self.events.append(("click", x_pt, y_pt, button, clicks))

    def press_hotkey(self, keys: tuple[str, ...] | list[str]) -> None:
        self.events.append(("hotkey", tuple(keys)))

    def type_text(self, text: str) -> None:
        self.events.append(("type", text))

    def scroll(self, dy: int, dx: int = 0) -> None:
        self.events.append(("scroll", dy, dx))

    def wait(self, seconds: float) -> None:
        self.events.append(("wait", seconds))


class _FixedPointer:
    def predict(self, image: Image.Image, instruction: str, **kwargs) -> PointerClickResult:
        return PointerClickResult(
            0.5, 0.5, 400.0, 300.0, (800, 600), "local", 0.9, 0.95, 0.1, 240, (12, 20),
            timings_ms={"total_ms": 18.0},
        )


class _StubRouter:
    def __init__(self, route_val: str = "click", el_id: str = "A", arg: str = "pizza ovens", ans: str = "Yes") -> None:
        self.route_val = route_val
        self.el_id = el_id
        self.arg = arg
        self.ans = ans

    def prewarm_screen(self, app_name: str, elements) -> bool:
        return True

    def route(self, intent, app_name, elements, **kwargs) -> RouterDecision:
        return RouterDecision(
            route=self.route_val,
            raw_code=self.route_val[:1],
            confidence=0.98,
            abstained=False,
            probs={self.route_val: 0.98},
            prefix_cache_hit=True,
            timings_ms={"suffix_ms": 12.0, "total_ms": 12.0},
        )

    def decide(self, intent, app_name, elements, **kwargs) -> DecideDecision:
        screen = kwargs.get("screen")
        el = screen.id_to_element.get(self.el_id) if screen is not None else None
        return DecideDecision(
            element_id=self.el_id if el is not None else "none",
            element=el,
            confidence=0.97,
            probs={self.el_id: 0.97},
            prefix_cache_hit=True,
            timings_ms={"suffix_ms": 10.0, "total_ms": 10.0},
        )

    def extract_argument(self, intent, route, app_name, elements, **kwargs) -> tuple[str, float]:
        return self.arg, 8.0

    def answer(self, intent, app_name, elements, **kwargs) -> tuple[str, float]:
        return self.ans, 14.0


# ---------------------------------------------------------------------------
# Pillar 1: Per-App Trust Policies & System Security Prompt Guardrails
# ---------------------------------------------------------------------------


def test_app_policy_store_persistence_and_session_allow_once(tmp_path: Path) -> None:
    p = tmp_path / "app_policies.json"
    store = AppPolicyStore(p)
    assert store.get_policy("Google Chrome", bundle_id="com.google.Chrome") == "ask"

    # allow_once stays strictly in memory and never persists to disk
    store.set_policy("allow_once", app_name="Google Chrome", bundle_id="com.google.Chrome")
    assert store.get_policy("Google Chrome", bundle_id="com.google.Chrome") == "allow_once"
    assert not p.is_file()

    # always_allow & show_only persist cleanly across reloads
    store.set_policy("always_allow", app_name="Finder", bundle_id="com.apple.finder")
    store.set_policy("show_only", app_name="Safari", bundle_id="com.apple.Safari")
    assert p.is_file()

    reloaded = AppPolicyStore(p)
    assert reloaded.get_policy("Finder", bundle_id="com.apple.finder") == "always_allow"
    assert reloaded.get_policy("Safari", bundle_id="com.apple.Safari") == "show_only"
    assert reloaded.get_policy("Google Chrome", bundle_id="com.google.Chrome") == "ask"

    # Setting back to "ask" removes the persisted override
    reloaded.set_policy("ask", app_name="Safari", bundle_id="com.apple.Safari")
    assert AppPolicyStore(p).get_policy("Safari", bundle_id="com.apple.Safari") == "ask"


def test_security_prompt_and_mcp_blocklist() -> None:
    assert is_system_security_prompt("SecurityAgent") is True
    assert is_system_security_prompt("Chrome", focused_role="AXSecureTextField") is True
    assert is_system_security_prompt("Google Chrome", focused_role="AXTextField") is False

    # AXSecureTextField blocks even if allow_sensitive_apps=True
    step = ActionStep(kind="click", target="Continue")
    sec = assess_step_safety(
        step,
        frontmost_app="Google Chrome",
        focused_role="AXSecureTextField",
        allow_sensitive_apps=True,
    )
    assert sec.allowed is False
    assert sec.security_prompt_active is True

    # MCP hard-blocks terminals, System Settings, and sensitive apps
    for blocked in ("Terminal", "iTerm2", "Warp", "System Settings", "1Password", "SecurityAgent"):
        assert is_mcp_blocked_app(blocked) is True
    for allowed in ("Google Chrome", "Finder", "Calculator", "Notes"):
        assert is_mcp_blocked_app(allowed) is False

    mcp_term = assess_step_safety(step, frontmost_app="Terminal", mcp_mode=True)
    assert mcp_term.allowed is False


def test_executor_trust_policies_show_only_and_secure_field(tmp_path: Path) -> None:
    store = AppPolicyStore(tmp_path / "policies.json")
    backend = _RecordingBackend(app_name="Safari", bundle_id="com.apple.Safari")
    visuals: list[tuple] = []
    progress: list[dict] = []
    prompts: list[str] = []

    def _ask_perm(app_name: str, bundle_id: str | None, intent: str):
        prompts.append(app_name)
        return "show_only"

    el = LiveAXElement(role="AXButton", subrole="", label="Forward", extra_text="", frame_pt=(100.0, 200.0, 80.0, 30.0))
    runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        os_backend=backend,
        policy_store=store,
        app_permission_fn=_ask_perm,
        ax_resolver=lambda t, pi: AXMatchResult(el, 140.0, 215.0, 0.96, "label_match"),
        on_action_tag_callback=lambda x, y, tag, src, prev: visuals.append((x, y, tag, src, prev)),
        on_step_progress_callback=lambda ev: progress.append(ev),
        verify_clicks=False,
    )

    # First live call prompts -> user chooses "show_only" -> preview reticle fires, ZERO clicks injected!
    rep = runner.run_task("click Forward", dry_run=False)
    assert rep.succeeded is True
    assert rep.frontmost_app == "Safari"
    assert prompts == ["Safari"]
    assert rep.steps[0].status == "preview"
    assert backend.events == []
    assert len(visuals) == 1
    assert visuals[0][4] is True  # preview_only=True
    assert 'preview click "Forward"' in visuals[0][2]
    assert len(progress) == 1

    # Second call uses persisted "show_only" without prompting again
    rep2 = runner.run_task("click Forward", dry_run=False)
    assert rep2.succeeded is True
    assert prompts == ["Safari"]
    assert backend.events == []

    # Switching to AXSecureTextField automatically pauses even with "always_allow"!
    store.set_policy("always_allow", app_name="Safari", bundle_id="com.apple.Safari")
    runner.focused_role_fn = lambda: "AXSecureTextField"
    rep_sec = runner.run_task("click Forward", dry_run=False)
    assert rep_sec.succeeded is False
    assert rep_sec.steps[0].status == "blocked"
    assert backend.events == []


def test_closed_loop_action_tags_and_show_only(tmp_path: Path) -> None:
    store = AppPolicyStore(tmp_path / "policies.json")
    store.set_policy("show_only", app_name="Shop", bundle_id="com.example.Shop")
    backend = _RecordingBackend(app_name="Shop", bundle_id="com.example.Shop")
    tags: list[tuple] = []
    search_el = LiveAXElement(role="AXSearchField", subrole="", label="Search products", extra_text="", frame_pt=(200.0, 80.0, 260.0, 32.0))

    runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        router=_StubRouter(route_val="type", el_id="A", arg="pizza ovens"),
        ax_elements_fn=lambda: ([search_el], "Shop"),
        os_backend=backend,
        policy_store=store,
        on_action_tag_callback=lambda x, y, tag, src, prev: tags.append((x, y, tag, src, prev)),
        verify_clicks=False,
    )
    rep = runner.run_task("look up pizza ovens in the catalog", dry_run=False)
    assert rep.succeeded is True
    assert rep.steps[0].status == "preview"
    assert backend.events == []
    assert tags and tags[0][2] == 'preview type "pizza ovens"' and tags[0][4] is True


# ---------------------------------------------------------------------------
# Pillar 2: Pill App Chip, Action Tag Reticle & Floating Answer/Step Card
# ---------------------------------------------------------------------------


def test_pill_status_action_tags_and_reticle_styles() -> None:
    assert format_pill_status("listening", app_name="Chrome") == "Listening · Chrome"
    assert format_pill_status("done", app_name="Finder", detail="Forward", latency_ms=84.2) == "✓ Forward · Finder · 84 ms"
    assert format_pill_status("answer", app_name="Settings", latency_ms=74.0) == "Answer · Settings · 74 ms"
    assert format_pill_status("blocked", app_name="SecurityAgent") == "Paused · SecurityAgent"

    assert format_action_tag("type", text="pizza ovens") == 'type "pizza ovens"'
    assert format_action_tag("click", target="Forward") == 'click "Forward"'
    assert format_action_tag("click", target="Forward", preview_only=True) == 'preview click "Forward"'

    # Backward-compatible plain strike (no tag) keeps show_badge=False
    plain = reticle_style_for_mode("strike", source="mlx_visual")
    assert plain["show_badge"] is False
    assert plain["auto_hide_s"] == 0.45

    # Action-tagged strike shows tooltip pill
    tagged = reticle_style_for_mode("strike", source="router:decide:A", action_tag='type "pizza ovens"')
    assert tagged["show_badge"] is True
    assert tagged["badge_text"] == 'type "pizza ovens"'
    assert tagged["auto_hide_s"] == 0.95

    # Preview mode uses purple ring + badge
    prev = reticle_style_for_mode("preview", target="Forward")
    assert prev["show_badge"] is True
    assert "Preview" in prev["badge_text"]
    assert prev["auto_hide_s"] == 2.2


def test_answer_card_geometry_and_state() -> None:
    geom = compute_answer_card_geometry(
        550.0,
        24.0,
        340.0,
        44.0,
        card_width=380.0,
        card_height=136.0,
        screen_frame=(0.0, 0.0, 1440.0, 900.0),
    )
    assert geom["y"] == 80.0  # 24 + 44 + 12 gap
    assert geom["x"] == 530.0  # centered directly above pill

    # Clamps cleanly near left screen edge
    clamped = compute_answer_card_geometry(
        0.0, 24.0, 200.0, 44.0, card_width=380.0, screen_frame=(0.0, 0.0, 1440.0, 900.0)
    )
    assert clamped["x"] == 12.0

    # Screen Q&A report -> visible Answer card, no Undo
    ans_rep = TaskExecutionReport(
        intent="Is Bluetooth currently on?",
        dry_run=False,
        planner_backend="semantic_closed_loop",
        planning_ms=12.0,
        total_ms=92.0,
        succeeded=True,
        frontmost_app="System Settings",
        steps=(StepExecutionLog(0, "answer", "ok", 90.0, "Yes"),),
    )
    card_ans = build_answer_card_state(ans_rep)
    assert card_ans["visible"] is True
    assert card_ans["kind"] == "answer"
    assert card_ans["body"] == "Yes"
    assert card_ans["can_undo"] is False

    # Live mutating click -> Undo button enabled!
    click_rep = TaskExecutionReport(
        intent="click Forward",
        dry_run=False,
        planner_backend="semantic_closed_loop",
        planning_ms=10.0,
        total_ms=82.0,
        succeeded=True,
        frontmost_app="Mail",
        steps=(StepExecutionLog(0, "click", "ok", 80.0, "click 'Forward'"),),
    )
    card_click = build_answer_card_state(click_rep)
    assert card_click["visible"] is True
    assert card_click["can_undo"] is True


# ---------------------------------------------------------------------------
# Pillar 3: Voice VAD Endpointing, Wake Phrase & Parakeet TDT Adapter
# ---------------------------------------------------------------------------


def test_wake_phrase_and_vad_endpoint_detector() -> None:
    assert strip_wake_phrase("Hey Mantis, open Finder") == (True, "open Finder")
    assert strip_wake_phrase("Mantis click Forward") == (True, "click Forward")
    assert strip_wake_phrase("Hey Mantis") == (True, "")
    assert strip_wake_phrase("the praying mantis") == (False, "the praying mantis")
    assert strip_wake_phrase("open Safari") == (False, "open Safari")

    # Streaming VAD endpointing: silence -> 240ms speech -> 360ms silence -> emits utterance
    vad = SpeechEndpointDetector(
        sample_rate=SAMPLE_RATE,
        start_rms=0.02,
        end_rms=0.01,
        min_speech_ms=160.0,
        silence_timeout_ms=300.0,
    )
    chunk_samples = int(SAMPLE_RATE * 0.08)  # 80 ms per chunk
    quiet = np.zeros(chunk_samples, dtype=np.float32)
    loud = np.full(chunk_samples, 0.08, dtype=np.float32)

    assert vad.push_frame(quiet) is None
    for _ in range(3):  # 240 ms speech
        assert vad.push_frame(loud) is None
    assert vad.is_speaking is True
    emitted = None
    for _ in range(4):  # 320 ms trailing silence
        emitted = vad.push_frame(quiet)
        if emitted is not None:
            break
    assert emitted is not None
    assert len(emitted) == chunk_samples * 7
    assert vad.is_speaking is False

    # Short transient pop (< min_speech_ms) is dropped cleanly
    assert vad.push_frame(loud) is None  # 80 ms < 160 ms
    for _ in range(4):
        assert vad.push_frame(quiet) is None


def test_parakeet_transcriber_adapter_with_mock_recognizer() -> None:
    class _FakeStream:
        def __init__(self) -> None:
            self.result = SimpleNamespace(text="")

        def accept_waveform(self, sr: int, audio: np.ndarray) -> None:
            self.sr = sr
            self.n = len(audio)

    class _FakeRecognizer:
        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def decode_stream(self, stream: _FakeStream) -> None:
            stream.result.text = "open System Settings"

    stt = SherpaOnnxParakeetTranscriber(recognizer=_FakeRecognizer())
    stt.warmup()

    # Silence filtered cleanly
    silent_res = stt.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
    assert silent_res.filtered_as_silence is True
    assert silent_res.zero_signal is True
    assert silent_res.backend == "parakeet_onnx"

    # Voiced audio transcribed cleanly
    voiced = np.full(SAMPLE_RATE // 2, 0.05, dtype=np.float32)
    res = stt.transcribe(voiced)
    assert res.text == "open System Settings"
    assert res.backend == "parakeet_onnx"
    assert res.filtered_as_silence is False

    with pytest.raises(FileNotFoundError):
        SherpaOnnxParakeetTranscriber(model_dir="/tmp/does_not_exist_parakeet_dir")


# ---------------------------------------------------------------------------
# Pillar 4: Local-Only MCP JSON-RPC Server (stdio + AF_UNIX) & CLI
# ---------------------------------------------------------------------------


def test_mcp_server_protocol_look_and_act_safety() -> None:
    btn = LiveAXElement(role="AXButton", subrole="", label="Export CSV", extra_text="", frame_pt=(120.0, 240.0, 90.0, 28.0))
    state = {"app": "Google Chrome", "bundle": "com.google.Chrome", "role": "AXButton"}
    backend = _RecordingBackend(app_name="Google Chrome", bundle_id="com.google.Chrome")

    def _look_fn(include_menus: bool):
        return ([btn], state["app"], state["bundle"], [])

    runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        os_backend=backend,
        ax_resolver=lambda t, pi: AXMatchResult(btn, 165.0, 254.0, 0.97, "label_match"),
        focused_role_fn=lambda: state["role"],
        verify_clicks=False,
    )

    approved_calls: list[tuple] = []
    allow_flag = {"ok": False}

    def _approve(intent: str, app_name: str | None, mode: str) -> bool:
        approved_calls.append((intent, app_name, mode))
        return allow_flag["ok"]

    srv = MantisMCPServer(
        runner=runner,
        look_fn=_look_fn,
        focused_role_fn=lambda: state["role"],
        approval_fn=_approve,
        live_enabled=True,
    )

    # 1. initialize + notification + ping + tools/list
    init_resp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "mantis"
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}

    tools_resp = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert tool_names == {"look", "act"}

    # 2. look on benign app returns serialized elements
    look_resp = srv.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "look", "arguments": {}}}
    )
    look_data = look_resp["result"]["structuredContent"]
    assert look_data["redacted"] is False
    assert look_data["element_count"] == 1
    assert look_data["elements"][0]["label"] == "Export CSV"

    # 3. look auto-redacts on Terminal / 1Password / AXSecureTextField
    for app_name, role in (("Terminal", "AXTextArea"), ("1Password", "AXButton"), ("Google Chrome", "AXSecureTextField")):
        state["app"], state["role"] = app_name, role
        red_resp = srv.handle_message(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "look", "arguments": {}}}
        )
        assert red_resp["result"]["structuredContent"]["redacted"] is True
        assert red_resp["result"]["structuredContent"]["elements"] == []

    # 4. act hard-blocks Terminal even before asking user
    state["app"], state["bundle"], state["role"] = "Terminal", "com.apple.Terminal", "AXTextArea"
    term_act = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "act", "arguments": {"intent": "click Export CSV", "mode": "execute"}},
        }
    )
    assert term_act["result"]["isError"] is True
    assert term_act["result"]["structuredContent"]["status"] == "blocked"
    assert approved_calls == []

    # 5. act on benign app: denied when human declines approval
    state["app"], state["bundle"], state["role"] = "Google Chrome", "com.google.Chrome", "AXButton"
    allow_flag["ok"] = False
    denied_act = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "act", "arguments": {"intent": "click Export CSV", "mode": "execute"}},
        }
    )
    assert denied_act["result"]["isError"] is True
    assert denied_act["result"]["structuredContent"]["status"] == "denied"
    assert backend.events == []

    # 6. act in preview mode runs dry-run without requiring live approval
    prev_act = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "act", "arguments": {"intent": "click Export CSV", "mode": "preview"}},
        }
    )
    assert prev_act["result"]["isError"] is False
    assert prev_act["result"]["structuredContent"]["mode"] == "preview"
    assert backend.events == []

    # 7. act in execute mode succeeds once human approves
    allow_flag["ok"] = True
    ok_act = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "act", "arguments": {"intent": "click Export CSV", "mode": "execute"}},
        }
    )
    assert ok_act["result"]["isError"] is False
    assert ok_act["result"]["structuredContent"]["succeeded"] is True
    assert any(ev[0] == "click" for ev in backend.events)


def test_mcp_server_stdio_and_unix_socket(tmp_path: Path) -> None:
    btn = LiveAXElement(role="AXButton", subrole="", label="Save", extra_text="", frame_pt=(50.0, 50.0, 60.0, 24.0))
    srv = MantisMCPServer(
        look_fn=lambda inc: ([btn], "Notes", "com.apple.Notes", []),
        focused_role_fn=lambda: "AXButton",
    )

    # stdio stream check
    inp = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "look", "arguments": {}}})
        + "\n"
    )
    out = io.StringIO()
    assert srv.serve_streams(inp, out) == 0
    lines = [json.loads(line) for line in out.getvalue().strip().splitlines()]
    assert len(lines) == 2
    assert lines[1]["result"]["structuredContent"]["app_name"] == "Notes"

    # Local AF_UNIX socket roundtrip + 0o600 permission verification (short /tmp path for macOS 104B sun_path limit)
    sock_path = Path(f"/tmp/mantis_mcp_test_{os.getpid()}.sock")
    sock_path.unlink(missing_ok=True)
    err_holder: list[Exception] = []

    def _run_srv() -> None:
        try:
            srv.serve_unix_socket(sock_path, max_connections=1)
        except Exception as exc:
            err_holder.append(exc)

    th = threading.Thread(target=_run_srv, daemon=True)
    th.start()
    try:
        for _ in range(50):
            if sock_path.exists():
                break
            time.sleep(0.02)
        assert not err_holder, f"Unix socket server error: {err_holder}"
        assert sock_path.exists()
        mode = stat.S_IMODE(os.stat(sock_path).st_mode)
        assert mode == 0o600

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
            cli.connect(str(sock_path))
            cli.sendall((json.dumps({"jsonrpc": "2.0", "id": 42, "method": "tools/list"}) + "\n").encode("utf-8"))
            cli.shutdown(socket.SHUT_WR)
            raw = b""
            while chunk := cli.recv(4096):
                raw += chunk
        th.join(timeout=2.0)
        assert not err_holder
        resp = json.loads(raw.decode("utf-8").strip())
        assert resp["id"] == 42
        assert {t["name"] for t in resp["result"]["tools"]} == {"look", "act"}
        assert not sock_path.exists()  # cleaned up on exit
    finally:
        sock_path.unlink(missing_ok=True)


def test_cli_mcp_flag_and_subcommand_parsing() -> None:
    parser = build_parser()
    args_flag = parser.parse_args(["--mcp"])
    assert args_flag.mcp is True
    assert args_flag.command is None

    args_sub = parser.parse_args(["mcp", "--live", "--socket", "/tmp/mantis.sock"])
    assert args_sub.command == "mcp"
    assert args_sub.live is True
    assert args_sub.socket == Path("/tmp/mantis.sock")

    args_app = parser.parse_args(["app", "--stt-backend", "parakeet_onnx", "--dry-run"])
    assert args_app.command == "app"
    assert args_app.stt_backend == "parakeet_onnx"
    assert args_app.dry_run is True


def test_contextual_search_recognizes_ask_google_on_secondary_display() -> None:
    from mantis.runner.ax_grounding import find_contextual_search_field

    el = LiveAXElement(
        role="AXTextArea",
        subrole="",
        label="Ask Google",
        extra_text="",
        frame_pt=(-1281.0, 307.0, 504.0, 56.0),
        in_web_area=True,
    )
    match = find_contextual_search_field([el])
    assert match is not None
    assert match.strategy == "contextual_web_search"
    assert match.x_pt == -1029.0
    assert match.y_pt == 335.0


def test_systemic_ax_enrichment_dedup_toggle_hint_and_spoken_normalization() -> None:
    from mantis.runner.ax_grounding import enrich_and_deduplicate_live_elements, match_ax_element
    from mantis.runner.ax_serializer import serialize_screen_prefix
    from mantis.runner.planner import normalize_spoken_intent

    # 1. Spoken conversational wrapper cleanup (preserves '?' on real questions, strips on imperatives)
    assert normalize_spoken_intent("Hey, is Bluetooth turned on?") == "is Bluetooth turned on?"
    assert normalize_spoken_intent("Can you turn on Bluetooth?") == "turn on Bluetooth"
    assert normalize_spoken_intent("Can you then turn it off?") == "turn it off"

    # 2. SwiftUI sibling label linking + AXRow/AXCell dedup + toggle role_hint
    raw_els = [
        LiveAXElement("AXCheckBox", "", "", "", (1396.0, 94.0, 44.0, 20.0), value="on"),
        LiveAXElement("AXRow", "", "Bluetooth", "", (760.0, 250.0, 200.0, 32.0)),
        LiveAXElement("AXCell", "", "Bluetooth", "", (760.0, 250.0, 200.0, 32.0)),
        # Repeated Chrome toolbar duplicates should collapse
        LiveAXElement("AXButton", "", "New tab", "", (10.0, 10.0, 30.0, 30.0)),
        LiveAXElement("AXButton", "", "New tab", "", (40.0, 10.0, 30.0, 30.0)),
        LiveAXElement("AXButton", "", "New tab", "", (70.0, 10.0, 30.0, 30.0)),
    ]
    static = [("Bluetooth", (1038.0, 95.0, 59.0, 16.0))]
    enriched = enrich_and_deduplicate_live_elements(raw_els, static)
    switches = [e for e in enriched if e.role == "AXCheckBox"]
    assert len(switches) == 1
    assert switches[0].label == "Bluetooth"
    assert switches[0].value == "on"
    # AXRow + identical-box AXCell collapsed to 1, and 3x non-web "New tab" collapsed to 1
    assert sum(1 for e in enriched if e.label == "Bluetooth") == 2  # switch + 1 sidebar row
    assert sum(1 for e in enriched if e.label == "New tab") == 1

    # Serializer picks up LiveAXElement.value automatically (`[checkbox:on] Bluetooth` or `[switch:on]`)
    scr = serialize_screen_prefix("System Settings", enriched, query="is Bluetooth turned on?")
    assert "[checkbox:on] Bluetooth" in scr.prefix_text

    # "Turn off Bluetooth" picks the toggle switch (not the sidebar row!)
    m_toggle = match_ax_element(enriched, "Turn off Bluetooth")
    assert m_toggle is not None
    assert m_toggle.element.role == "AXCheckBox"


def test_low_confidence_click_falls_through_instead_of_dead_ending() -> None:
    """When router abstains at p=0.79 on an explicit click (raw_code='c'), fall through to AX/visual!"""

    class _LowConfClickRouter(_StubRouter):
        def route(self, intent, app_name, elements, **kwargs) -> RouterDecision:
            return RouterDecision(
                route="ask",
                raw_code="c",
                confidence=0.78,
                abstained=True,
                probs={"click": 0.78, "ask": 0.12, "decline": 0.05},
                prefix_cache_hit=True,
                timings_ms={"suffix_ms": 12.0, "total_ms": 12.0},
            )

        def decide(self, intent, app_name, elements, **kwargs) -> DecideDecision:
            return DecideDecision(
                element_id="none",
                element=None,
                confidence=0.55,
                probs={"none": 0.55},
                prefix_cache_hit=True,
                timings_ms={"suffix_ms": 10.0, "total_ms": 10.0},
            )

    backend = _RecordingBackend(app_name="Google Chrome")
    first_link = LiveAXElement(
        "AXLink", "", "Mechanical Keyboards - Flipkart", "", (100.0, 420.0, 320.0, 24.0),
        in_web_area=True, is_heading_link=True,
    )
    runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        router=_LowConfClickRouter(),
        ax_elements_fn=lambda: ([first_link], "Google Chrome"),
        ax_resolver=lambda t, pi: AXMatchResult(first_link, 260.0, 432.0, 0.96, "ordinal_link"),
        os_backend=backend,
        verify_clicks=False,
    )
    rep = runner.run_task("Click on the first keyboard link.", dry_run=False)
    assert rep.succeeded is True
    assert rep.steps[0].kind == "click"
    assert rep.steps[0].grounding_source == "ax:ordinal_link"
    assert any(ev[0] == "click" and ev[1] == 260.0 for ev in backend.events)


def test_unified_closed_loop_nav_then_toggle_in_one_command() -> None:
    """Single command 'Can you turn my Bluetooth off?' navigates sidebar row -> flips switch automatically."""
    pane = {"name": "general"}
    general_els = [
        LiveAXElement("AXRow", "", "Wi-Fi", "", (755.0, 222.0, 215.0, 32.0)),
        LiveAXElement("AXRow", "", "Bluetooth", "", (755.0, 254.0, 215.0, 32.0)),
    ]
    bt_els = [
        LiveAXElement("AXRow", "", "Wi-Fi", "", (755.0, 222.0, 215.0, 32.0)),
        LiveAXElement("AXRow", "", "Bluetooth", "", (755.0, 254.0, 215.0, 32.0)),
        LiveAXElement("AXCheckBox", "AXSwitch", "Bluetooth", "", (1396.0, 94.0, 44.0, 20.0), value="on"),
    ]

    class _NavBackend(_RecordingBackend):
        def click_at(self, x_pt: float, y_pt: float, *, button: str = "left", clicks: int = 1) -> None:
            super().click_at(x_pt, y_pt, button=button, clicks=clicks)
            if abs(y_pt - 270.0) < 20.0:
                pane["name"] = "bluetooth"

    class _TwoStepRouter(_StubRouter):
        def route(self, intent, app_name, elements, **kwargs) -> RouterDecision:
            return RouterDecision("click", "c", 0.98, False, {"click": 0.98}, True, {"suffix_ms": 10.0})

        def decide(self, intent, app_name, elements, **kwargs) -> DecideDecision:
            scr = kwargs["screen"]
            # On Bluetooth pane pick the switch; on General pane pick the Bluetooth row
            for el in scr.elements:
                if el.role == "AXCheckBox" and el.label == "Bluetooth":
                    return DecideDecision(el.element_id, el, 0.96, {el.element_id: 0.96}, True, {"suffix_ms": 10.0})
            for el in scr.elements:
                if el.role == "AXRow" and el.label == "Bluetooth":
                    return DecideDecision(el.element_id, el, 0.99, {el.element_id: 0.99}, True, {"suffix_ms": 10.0})
            return DecideDecision("none", None, 0.5, {"none": 0.5}, True, {"suffix_ms": 10.0})

    backend = _NavBackend(app_name="System Settings", bundle_id="com.apple.systempreferences")
    runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        router=_TwoStepRouter(),
        ax_elements_fn=lambda: (bt_els if pane["name"] == "bluetooth" else general_els, "System Settings"),
        os_backend=backend,
        verify_clicks=False,
    )
    rep = runner.run_task("Can you turn my Bluetooth off?", dry_run=False)
    assert rep.succeeded is True
    assert rep.planner_backend == "semantic_closed_loop"
    assert len(rep.steps) == 2
    assert rep.steps[0].click_xy_pt == (862.5, 270.0)   # Step 0: Bluetooth sidebar row
    assert rep.steps[1].click_xy_pt == (1418.0, 104.0)  # Step 1: Bluetooth toggle switch


def test_unified_closed_loop_search_uses_router_and_visual_fallback_without_new_tab() -> None:
    """'search for ...' flows through unified closed loop (not regex hijack) and falls back to visual pointer."""

    class _NearThreshTypeRouter(_StubRouter):
        def route(self, intent, app_name, elements, **kwargs) -> RouterDecision:
            return RouterDecision(
                "ask", "t", 0.78, True, {"type": 0.78, "ask": 0.10, "decline": 0.05}, True, {"suffix_ms": 11.0}
            )

        def decide(self, intent, app_name, elements, **kwargs) -> DecideDecision:
            return DecideDecision("none", None, 0.60, {"none": 0.60}, True, {"suffix_ms": 10.0})

        def extract_argument(self, intent, route, app_name, elements, **kwargs) -> tuple[str, float]:
            return "mobiles", 9.0

    backend = _RecordingBackend(app_name="Google Chrome", bundle_id="com.google.Chrome")
    runner = MantisEverydayRunner(
        pointer=_FixedPointer(),
        router=_NearThreshTypeRouter(),
        ax_elements_fn=lambda: ([], "Google Chrome"),
        use_ax_grounding=False,
        os_backend=backend,
        verify_clicks=False,
    )
    rep = runner.run_task("Can you search for mobiles here in Amazon?", dry_run=False)
    assert rep.succeeded is True
    assert rep.planner_backend == "semantic_closed_loop"
    assert rep.steps[0].kind == "type"
    assert rep.steps[0].grounding_source == "mlx_visual"
    assert ("hotkey", ("cmd", "t")) not in backend.events  # NEVER hijacks with a new Google tab!
    assert ("type", "mobiles") in backend.events
    assert ("hotkey", ("enter",)) in backend.events



