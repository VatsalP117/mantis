"""Invisible background Wispr-Flow-style voice & visual agent for Mantis on macOS.

UX design (zero windows in your way, works over Chrome, Slack, VS Code, fullscreen):
- Runs invisibly in the background (`NSApplicationActivationPolicyAccessory`).
- **Hold Right Option (`Right ⌥`)** anywhere on macOS:
  1. A sleek dark translucent capsule pill appears at the bottom center of your screen
     with a live 5-bar mic waveform (`Listening...`), NEVER stealing focus from your app.
  2. Release **Right ⌥**: Mantis transcribes 100% locally on M4 MLX (`whisper-base.en-mlx`,
     ~65 ms, 0.15 GB) and executes directly on the active app:
     - OS/browser shortcuts (`"open Finder"`, `"open Maps"`, `"close this tab"`,
       `"new tab"`, `"refresh"`, `"scroll down"`) finish in ~80–120 ms.
     - Visual clicks (`"click Export CSV"`, `"turn off Bluetooth"`, `"mute Slack"`)
       run Mantis 6-bit MLX pointer (~245 ms) -> ~310 ms total.
  3. Pill briefly confirms (`✓ Close this tab · 82 ms`) and vanishes back to invisible.
- **Backup silent text bar (`Cmd+Shift+M`):** compact floating input pill when you prefer
  typing in a quiet room (Enter to run, Esc to hide).
- **Safety:** native macOS `NSAlert` confirmation before destructive/send/submit actions,
  and sensitive-app blocklist (`1Password`, `Keychain`, `Mail`, `Messages`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from mantis.mlx.router_runtime import MantisMLXRouter
from mantis.mlx.runtime import MantisMLXPointer
from mantis.runner.ax_grounding import get_live_ax_cache
from mantis.runner.cli import _resolve_default_bundle, _resolve_default_router_bundle
from mantis.runner.executor import MantisEverydayRunner, TaskExecutionReport
from mantis.runner.hotkey_tap import GlobalHotkeyTap, KEYCODE_RIGHT_OPTION
from mantis.runner.macos_os import (
    LiveMacOSBackend,
    check_macos_permissions,
    open_macos_privacy_pane,
    request_macos_permissions,
)
from mantis.runner.planner import ActionStep, RulePlanner
from mantis.runner.profile import DEFAULT_PROFILE_PATH, UserProfile
from mantis.runner.safety import (
    DEFAULT_APP_POLICIES_PATH,
    AppPolicyStore,
    AppTrustPolicy,
)
from mantis.runner.voice import (
    DEFAULT_STT_MODEL,
    LocalMLXTranscriber,
    MicRecorder,
    STTBackend,
    create_transcriber,
)

TRACE_LOG_PATH = Path("/tmp/mantis_voice_trace.log")


def apply_screenshot_exclusion(panel: Any, appkit_mod: Any | None = None) -> bool:
    """Set `NSWindowSharingNone` so macOS Quartz/ScreenCaptureKit automatically excludes our panel.

    Eliminates the old 50 ms hide-and-sleep hack before screen capture and keeps
    speculative prefill completely clean while the floating pill is visible.
    """
    if panel is None or not hasattr(panel, "setSharingType_"):
        return False
    sharing_none = 0
    if appkit_mod is not None:
        sharing_none = int(getattr(appkit_mod, "NSWindowSharingNone", 0))
    try:
        panel.setSharingType_(sharing_none)
        return True
    except Exception:
        return False


class SpeculativePrewarmCoordinator:
    """Runs speculative AX warm-up + Quartz capture + Mantis KV-prefix prefill while user speaks.

    Serializes Metal GPU access through a shared `mlx_lock` so background visual prefill
    never races with Whisper STT or Mantis suffix execution if the user releases quickly.
    """

    def __init__(
        self,
        *,
        mlx_lock: threading.RLock | None = None,
        capture_fn: Any | None = None,
        ax_prewarm_fn: Any | None = None,
        router_fn: Any | None = None,
    ) -> None:
        self.mlx_lock: threading.RLock = mlx_lock if mlx_lock is not None else threading.RLock()
        self._capture_fn = capture_fn
        self._ax_prewarm_fn = ax_prewarm_fn
        self._router_fn = router_fn
        self._state_lock = threading.Lock()
        self._generation: int = 0
        self._in_flight: bool = False
        self.runs: int = 0
        self.skipped: int = 0
        self.last_prewarm_ms: float = 0.0
        self.last_ax_prewarm_ms: float = 0.0
        self.last_already_warm: bool = False
        self.last_error: str | None = None

    def cancel_pending(self) -> None:
        with self._state_lock:
            self._generation += 1

    def trigger(
        self,
        pointer: Any | None,
        *,
        is_busy_fn: Any | None = None,
        async_run: bool = True,
    ) -> int:
        """Start a speculative prewarm pass if idle; returns generation token."""
        with self._state_lock:
            self._generation += 1
            gen = self._generation
            if pointer is None or self._in_flight or (is_busy_fn is not None and is_busy_fn()):
                self.skipped += 1
                return gen
            self._in_flight = True

        if async_run:
            threading.Thread(
                target=self._run_bg,
                args=(gen, pointer, is_busy_fn),
                name="mantis-speculative-prewarm",
                daemon=True,
            ).start()
        else:
            self._run_bg(gen, pointer, is_busy_fn)
        return gen

    def _is_stale(self, gen: int, is_busy_fn: Any | None) -> bool:
        with self._state_lock:
            if gen != self._generation:
                return True
        return bool(is_busy_fn is not None and is_busy_fn())

    def _run_bg(self, gen: int, pointer: Any, is_busy_fn: Any | None) -> None:
        try:
            # 1. Warm live AX tree cache on CPU while mic is recording (~0 ms if observer cache hit)
            if self._ax_prewarm_fn is not None and not self._is_stale(gen, is_busy_fn):
                t_ax0 = time.perf_counter()
                try:
                    self._ax_prewarm_fn()
                except Exception:
                    pass
                self.last_ax_prewarm_ms = round((time.perf_counter() - t_ax0) * 1000.0, 2)

            if self._is_stale(gen, is_busy_fn) or self._capture_fn is None:
                return

            # 2. Zero-disk Quartz screen capture (~8-10 ms, panel excluded via NSWindowSharingNone)
            img, _region = self._capture_fn()
            if img is None or self._is_stale(gen, is_busy_fn):
                return

            # 3. Speculatively prefill Mantis visual + LLM static KV-prefix (and router AX prefix)
            with self.mlx_lock:
                if self._is_stale(gen, is_busy_fn):
                    return
                res = pointer.prewarm_frame(img)
                self.runs += 1
                self.last_prewarm_ms = float(res.timings_ms.get("total_ms", 0.0))
                self.last_already_warm = bool(res.already_warm)
                self.last_error = None
                router = self._router_fn() if self._router_fn is not None else None
                if router is not None and not self._is_stale(gen, is_busy_fn):
                    ax_cache = get_live_ax_cache()
                    els, app_name, _, _ = ax_cache.get_elements()
                    if app_name:
                        router.prewarm_screen(
                            app_name, els, static_texts=ax_cache.get_cached_static_texts()
                        )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._state_lock:
                self._in_flight = False


def compute_reticle_geometry(
    x_pt: float,
    y_pt: float,
    *,
    primary_screen_height: float,
    ring_size: float = 48.0,
    panel_width: float = 220.0,
    panel_height: float = 84.0,
) -> dict[str, float]:
    """Convert Quartz top-left logical `(x_pt, y_pt)` to AppKit bottom-left panel origin.

    Places the circular target ring centered directly on `(x_pt, y_pt)` with room for a
    compact warning badge above the ring for destructive confirmation previews.
    """
    ring_origin_x = (panel_width - ring_size) / 2.0
    ring_origin_y = (panel_height - ring_size) / 2.0
    appkit_center_y = float(primary_screen_height) - float(y_pt)
    panel_x = float(x_pt) - panel_width / 2.0
    panel_y = appkit_center_y - panel_height / 2.0
    return {
        "panel_x": round(panel_x, 2),
        "panel_y": round(panel_y, 2),
        "panel_w": float(panel_width),
        "panel_h": float(panel_height),
        "ring_x": round(ring_origin_x, 2),
        "ring_y": round(ring_origin_y, 2),
        "ring_size": float(ring_size),
    }


def format_pill_status(
    state: str,
    *,
    app_name: str | None = None,
    detail: str = "",
    latency_ms: float | None = None,
) -> str:
    """Format compact Skyfall-style bottom-pill copy with optional target-app chip & latency."""
    app_chip = (app_name or "").strip()[:18]
    clean_detail = (detail or "").strip()
    parts: list[str] = []

    if state == "listening":
        parts.append("Listening")
        if app_chip:
            parts.append(app_chip)
        return " · ".join(parts)
    if state == "thinking":
        parts.append("Thinking")
        if app_chip:
            parts.append(app_chip)
        return " · ".join(parts)
    if state == "preview":
        parts.append("👁 Preview")
        if app_chip:
            parts.append(app_chip)
        if clean_detail:
            parts.append(clean_detail[:22])
        return " · ".join(parts)
    if state == "done":
        parts.append("✓ Done" if not clean_detail else f"✓ {clean_detail[:24]}")
        if app_chip:
            parts.append(app_chip)
        if latency_ms is not None:
            parts.append(f"{latency_ms:.0f} ms")
        return " · ".join(parts)
    if state == "answer":
        parts.append("Answer")
        if app_chip:
            parts.append(app_chip)
        if latency_ms is not None:
            parts.append(f"{latency_ms:.0f} ms")
        return " · ".join(parts)
    if state == "ask":
        parts.append("Clarify")
        if app_chip:
            parts.append(app_chip)
        return " · ".join(parts)
    if state == "blocked":
        parts.append("Paused")
        if app_chip:
            parts.append(app_chip)
        return " · ".join(parts)

    base = clean_detail or state.capitalize()
    if app_chip:
        return f"{base[:26]} · {app_chip}"
    return base[:44]


def format_action_tag(
    kind: str,
    *,
    target: str = "",
    text: str = "",
    keys: tuple[str, ...] = (),
    preview_only: bool = False,
) -> str:
    """Format concise floating action tooltip beside the click reticle (`type \"pizza ovens\"`)."""
    prefix = "preview " if preview_only else ""
    if kind == "type" and text:
        return f'{prefix}type "{text.strip()[:22]}"'
    if kind == "fill_field" and target:
        return f'{prefix}fill "{target.strip()[:22]}"'
    if kind == "hotkey" and keys:
        return f"{prefix}press {'+'.join(k.capitalize() for k in keys)}"
    if target:
        return f'{prefix}{kind} "{target.strip()[:22]}"'
    return f"{prefix}{kind}".strip()


def compute_answer_card_geometry(
    pill_x: float,
    pill_y: float,
    pill_w: float,
    pill_h: float,
    *,
    card_width: float = 380.0,
    card_height: float = 136.0,
    gap: float = 12.0,
    screen_frame: tuple[float, float, float, float] | None = None,
) -> dict[str, float]:
    """Position the non-activating Answer/Step Card cleanly above the bottom voice pill."""
    card_x = float(pill_x) + (float(pill_w) - float(card_width)) / 2.0
    card_y = float(pill_y) + float(pill_h) + float(gap)
    if screen_frame is not None:
        sx, sy, sw, sh = screen_frame
        margin = 12.0
        card_x = max(sx + margin, min(card_x, sx + sw - card_width - margin))
        card_y = max(sy + margin, min(card_y, sy + sh - card_height - margin))
    return {
        "x": round(card_x, 2),
        "y": round(card_y, 2),
        "w": float(card_width),
        "h": float(card_height),
    }


def build_answer_card_state(
    report: TaskExecutionReport,
    *,
    frontmost_app: str | None = None,
) -> dict[str, Any]:
    """Derive floating Answer / Step Card view-model from a `TaskExecutionReport`."""
    app_chip = (frontmost_app or report.frontmost_app or "").strip()
    steps = report.steps
    if not steps:
        return {
            "visible": False,
            "kind": "done",
            "title": "Done",
            "body": "",
            "app_chip": app_chip,
            "can_undo": False,
            "can_stop": False,
            "auto_hide_s": 2.5,
        }

    last = steps[-1]
    if last.kind == "answer":
        return {
            "visible": True,
            "kind": "answer",
            "title": f"Answer · {app_chip}" if app_chip else "Answer",
            "body": last.detail,
            "app_chip": app_chip,
            "can_undo": False,
            "can_stop": False,
            "auto_hide_s": 8.0,
        }
    if last.kind == "ask" or last.status == "needs_clarification":
        return {
            "visible": True,
            "kind": "ask",
            "title": f"Need Clarification · {app_chip}" if app_chip else "Need Clarification",
            "body": last.detail,
            "app_chip": app_chip,
            "can_undo": False,
            "can_stop": False,
            "auto_hide_s": 6.0,
        }
    if last.kind == "decline" or last.status == "declined":
        return {
            "visible": True,
            "kind": "decline",
            "title": f"Declined · {app_chip}" if app_chip else "Declined",
            "body": last.detail,
            "app_chip": app_chip,
            "can_undo": False,
            "can_stop": False,
            "auto_hide_s": 5.0,
        }
    if last.status == "blocked":
        return {
            "visible": True,
            "kind": "blocked",
            "title": f"Safety Pause · {app_chip}" if app_chip else "Safety Pause",
            "body": last.detail,
            "app_chip": app_chip,
            "can_undo": False,
            "can_stop": False,
            "auto_hide_s": 6.0,
        }
    if last.status == "preview":
        return {
            "visible": True,
            "kind": "preview",
            "title": f"Just Show Me · {app_chip}" if app_chip else "Just Show Me",
            "body": last.detail,
            "app_chip": app_chip,
            "can_undo": False,
            "can_stop": False,
            "auto_hide_s": 4.0,
        }

    # Show compact summary card for multi-step completions or live undoable actions
    action_steps = [s for s in steps if s.kind != "done"]
    display_steps = action_steps or list(steps)
    mutated = any(
        s.status == "ok" and s.kind in ("click", "type", "fill_field", "hotkey", "contextual_search")
        for s in action_steps
    )
    if len(action_steps) > 1 or (mutated and not report.dry_run) or (not action_steps and last.kind == "done"):
        lines = [f"{i + 1}. {s.detail[:64]}" for i, s in enumerate(display_steps[-3:])]
        n_actions = len(action_steps)
        return {
            "visible": True,
            "kind": "done" if report.succeeded else "error",
            "title": (
                f"Done ({n_actions} steps) · {app_chip}"
                if n_actions > 1 and app_chip
                else (f"Done · {app_chip}" if app_chip else "Done")
            ),
            "body": "\n".join(lines),
            "app_chip": app_chip,
            "can_undo": mutated and not report.dry_run,
            "can_stop": False,
            "auto_hide_s": 4.2,
        }

    return {
        "visible": False,
        "kind": "done",
        "title": "Done",
        "body": last.detail,
        "app_chip": app_chip,
        "can_undo": False,
        "can_stop": False,
        "auto_hide_s": 2.0,
    }


def reticle_style_for_mode(
    mode: str,
    source: str = "mlx_visual",
    target: str = "",
    action_tag: str = "",
) -> dict[str, Any]:
    """Return RGBA styling and badge copy for normal strike, preview, action-tag, or destructive reticles."""
    if mode == "destructive":
        label = f"⚠ Confirm: {target[:22]}" if target else "⚠ Confirm Action"
        return {
            "border_rgba": (0.96, 0.28, 0.25, 0.96),
            "fill_rgba": (0.96, 0.28, 0.25, 0.22),
            "crosshair_rgba": (0.98, 0.72, 0.22, 0.95),
            "badge_bg_rgba": (0.80, 0.14, 0.14, 0.92),
            "border_width": 3.5,
            "badge_text": label,
            "show_badge": True,
            "auto_hide_s": None,
        }
    if mode == "preview":
        label = action_tag[:28] if action_tag else (f"👁 Preview: {target[:20]}" if target else "👁 Preview")
        return {
            "border_rgba": (0.62, 0.45, 0.98, 0.96),
            "fill_rgba": (0.62, 0.45, 0.98, 0.20),
            "crosshair_rgba": (0.76, 0.64, 1.00, 0.92),
            "badge_bg_rgba": (0.34, 0.20, 0.74, 0.94),
            "border_width": 3.2,
            "badge_text": label,
            "show_badge": True,
            "auto_hide_s": 2.2,
        }
    has_tag = bool(action_tag.strip())
    tag_text = action_tag.strip()[:28] if has_tag else ""
    if source.startswith("ax") or source.startswith("router:"):
        return {
            "border_rgba": (0.06, 0.73, 0.51, 0.92),
            "fill_rgba": (0.06, 0.73, 0.51, 0.16),
            "crosshair_rgba": (0.06, 0.73, 0.51, 0.85),
            "badge_bg_rgba": (0.08, 0.10, 0.13, 0.92),
            "border_width": 3.0,
            "badge_text": tag_text,
            "show_badge": has_tag,
            "auto_hide_s": 0.95 if has_tag else 0.45,
        }
    return {
        "border_rgba": (0.22, 0.74, 0.97, 0.95),
        "fill_rgba": (0.22, 0.74, 0.97, 0.18),
        "crosshair_rgba": (0.22, 0.74, 0.97, 0.88),
        "badge_bg_rgba": (0.08, 0.10, 0.13, 0.92),
        "border_width": 3.0,
        "badge_text": tag_text,
        "show_badge": has_tag,
        "auto_hide_s": 0.95 if has_tag else 0.45,
    }


def _trace(msg: str) -> None:
    try:
        ts = time.strftime("%H:%M:%S")
        with TRACE_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except Exception:
        pass


def run_menubar_app(
    *,
    bundle_dir: Path | None = None,
    profile_path: Path = DEFAULT_PROFILE_PATH,
    stt_model: str = DEFAULT_STT_MODEL,
    stt_backend: str = "whisper_mlx",
    parakeet_dir: Path | None = None,
    policies_path: Path = DEFAULT_APP_POLICIES_PATH,
    start_live: bool = True,
    trigger_keycode: int = KEYCODE_RIGHT_OPTION,
) -> int:
    """Launch the invisible background Mantis voice pill + global hold-to-talk daemon."""
    import AppKit  # type: ignore[import-not-found]
    import Foundation  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    resolved_bundle = bundle_dir or _resolve_default_bundle()
    overlay_dir = Path("/tmp/mantis_overlays")
    overlay_dir.mkdir(parents=True, exist_ok=True)

    class _TextPillDelegate(Foundation.NSObject):
        def initWithController_(self, controller: Any) -> Any:
            self = objc.super(_TextPillDelegate, self).init()
            if self is None:
                return None
            self.controller = controller
            return self

        def control_textView_doCommandBySelector_(
            self, control: Any, text_view: Any, selector: Any
        ) -> bool:
            sel_name = str(selector)
            if sel_name == "insertNewline:":
                cmd = str(control.stringValue() or "").strip()
                self.controller.submitTextCommand_(cmd)
                return True
            if sel_name == "cancelOperation:":
                self.controller.hideTextPill_(None)
                return True
            return False

    class MantisBackgroundAgent(Foundation.NSObject):
        def initWithConfig_(self, cfg: dict[str, Any]) -> Any:
            self = objc.super(MantisBackgroundAgent, self).init()
            if self is None:
                return None
            self.bundle_dir: Path = cfg["bundle_dir"]
            self.profile_path: Path = cfg["profile_path"]
            self.overlay_dir: Path = cfg["overlay_dir"]
            self.stt_model_id: str = cfg["stt_model"]
            self.stt_backend: str = str(cfg.get("stt_backend", "whisper_mlx"))
            self.parakeet_dir: Path | None = cfg.get("parakeet_dir")
            self.policy_store = AppPolicyStore(cfg.get("policies_path", DEFAULT_APP_POLICIES_PATH))
            self.trigger_keycode: int = int(cfg["trigger_keycode"])
            self.live_mode: bool = bool(cfg["start_live"])
            self._user_set_dry_run: bool = False

            self.pointer: MantisMLXPointer | None = None
            self.router: MantisMLXRouter | None = None
            self.transcriber: STTBackend | None = None
            self.runner: MantisEverydayRunner | None = None
            self.recorder = MicRecorder()
            self.hotkey_tap: GlobalHotkeyTap | None = None

            self.stt_ready: bool = False
            self.pointer_ready: bool = False
            self._last_ax_ok: bool = False
            self.busy: bool = False
            self.last_status: str = "Starting Mantis..."
            self.last_transcript: str = ""
            self.last_total_ms: float = 0.0
            self._last_front_app: str = ""
            self._last_front_bundle_id: str | None = None

            self._confirm_event = threading.Event()
            self._confirm_result: bool = False
            self._pending_confirm: dict[str, Any] | None = None
            self._perm_prompt_event = threading.Event()
            self._perm_prompt_result: AppTrustPolicy | None = None
            self._pending_perm_prompt: dict[str, Any] | None = None
            self._abort_event = threading.Event()
            self._mlx_lock = threading.RLock()
            self._os_backend = LiveMacOSBackend()
            self._prewarm = SpeculativePrewarmCoordinator(
                mlx_lock=self._mlx_lock,
                capture_fn=lambda: self._os_backend.capture(window_only=False),
                ax_prewarm_fn=lambda: get_live_ax_cache().prewarm_frontmost(include_menus=False),
                router_fn=lambda: self.router,
            )

            self._status_item = None
            self._status_menu_item = None
            self._perm_menu_item = None
            self._live_menu_item = None
            self._trust_menu_item = None

            # Sleek invisible-by-default bottom voice pill
            self._voice_pill = None
            self._pill_dot = None
            self._pill_label = None
            self._pill_bars: list[Any] = []
            self._meter_timer = None
            self._hide_timer = None

            # Non-activating floating Answer / Step Card above the bottom pill
            self._answer_card = None
            self._card_title = None
            self._card_body = None
            self._card_stop_btn = None
            self._card_undo_btn = None
            self._card_hide_timer = None

            # Compact Cmd+Shift+M text pill backup
            self._text_pill = None
            self._text_field = None
            self._text_delegate = None

            # Skydive-style translucent click-through target reticle (strike pulse + destructive confirm)
            self._reticle_panel = None
            self._reticle_ring = None
            self._reticle_h_line = None
            self._reticle_v_line = None
            self._reticle_badge = None
            self._reticle_hide_timer = None

            self._perm_timer = None
            return self

        def applicationDidFinishLaunching_(self, _notification: Any) -> None:
            try:
                # Accessory policy: lives invisibly in background (no Dock clutter, never steals focus)
                AppKit.NSApp.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
                self._build_status_bar()
                self._build_voice_pill()
                self._build_answer_card()
                self._build_text_pill()
                self._build_reticle_panel()

                perms = check_macos_permissions()
                self._last_ax_ok = bool(perms["accessibility"])
                if self._last_ax_ok:
                    self._start_hotkey_tap(force_restart=True)
                self.live_mode = bool(perms["ready_for_live_control"]) and not self._user_set_dry_run
                self._sync_menu_and_telemetry()

                # Recreate CGEventTap automatically after macOS sleep/wake
                ws = AppKit.NSWorkspace.sharedWorkspace()
                ws.notificationCenter().addObserver_selector_name_object_(
                    self, "handleSystemWake:", AppKit.NSWorkspaceDidWakeNotification, None
                )

                if not perms["ready_for_live_control"]:
                    self._show_pill("Permissions needed · Open Mantis menu", dot_color="amber", auto_hide_s=5.0)
                else:
                    self._show_pill("Loading Mantis voice + pointer...", dot_color="amber", auto_hide_s=None)

                # Poll permissions every 2s so enabling Accessibility auto-starts CGEventTap
                self._perm_timer = (
                    Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                        2.0, self, "pollPermissions:", None, True
                    )
                )

                threading.Thread(target=self._load_models_bg, daemon=True).start()
            except Exception:
                import traceback

                msg = traceback.format_exc()
                Path("/tmp/mantis_app_error.log").write_text(msg, encoding="utf-8")
                print(msg, flush=True)

        def _start_hotkey_tap(self, *, force_restart: bool = False) -> None:
            if not force_restart and self.hotkey_tap is not None and self.hotkey_tap.active:
                return
            if self.hotkey_tap is not None:
                self.hotkey_tap.stop()
                self.hotkey_tap = None
            tap = GlobalHotkeyTap(
                on_voice_start=lambda: self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "handleVoiceStart:", None, False
                ),
                on_voice_stop=lambda: self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "handleVoiceStop:", None, False
                ),
                on_voice_cancel=lambda: self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "handleVoiceCancel:", None, False
                ),
                on_text_bar=lambda: self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "toggleTextPill:", None, False
                ),
                on_abort=self._on_global_esc_abort,
                trigger_keycode=self.trigger_keycode,
            )
            tap.start()
            self.hotkey_tap = tap
            _trace(f"hotkey_tap started active={tap.active} error={tap.error}")

        def _on_global_esc_abort(self) -> None:
            if not self.busy:
                return
            self._abort_event.set()
            _trace("global_esc_abort -> signaled abort_event")
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "handleInstantAbort:", None, False
            )

        def handleInstantAbort_(self, _sender: Any) -> None:
            self.hideReticle_(None)
            self._show_pill("✗ Aborted (Esc)", dot_color="amber", show_bars=False, auto_hide_s=1.4)

        def handleSystemWake_(self, _notif: Any) -> None:
            _trace("system_wake -> restarting CGEventTap")
            if check_macos_permissions()["accessibility"]:
                self._start_hotkey_tap(force_restart=True)

        def pollPermissions_(self, _timer: Any) -> None:
            perms = check_macos_permissions()
            ax_now = bool(perms["accessibility"])
            # Restart CGEventTap cleanly if Accessibility just flipped False -> True
            if ax_now and (not self._last_ax_ok or self.hotkey_tap is None or not self.hotkey_tap.active):
                self._start_hotkey_tap(force_restart=True)
            self._last_ax_ok = ax_now
            if perms["ready_for_live_control"] and not self.live_mode and not self._user_set_dry_run:
                self.live_mode = True
                if self.stt_ready and self.pointer_ready:
                    self._show_pill("Mantis live · Hold Right ⌥ to speak", dot_color="green", auto_hide_s=2.5)
            self._sync_menu_and_telemetry()

        # ------------------------------------------------------------------
        # UI: Minimal Menu Bar (optional control) + Sleek Bottom Voice Pill
        # ------------------------------------------------------------------

        def _build_status_bar(self) -> None:
            bar = AppKit.NSStatusBar.systemStatusBar()
            self._status_item = bar.statusItemWithLength_(AppKit.NSVariableStatusItemLength)
            btn = self._status_item.button()
            if btn is not None:
                btn.setTitle_("M")
                btn.setToolTip_("Mantis: Hold Right ⌥ to speak · Cmd+Shift+M to type")

            menu = AppKit.NSMenu.alloc().init()

            hint = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Hold Right ⌥ anywhere to speak", None, ""
            )
            hint.setEnabled_(False)
            menu.addItem_(hint)

            type_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Type Command...  (Cmd+Shift+M)", "toggleTextPill:", ""
            )
            type_item.setTarget_(self)
            menu.addItem_(type_item)

            menu.addItem_(AppKit.NSMenuItem.separatorItem())

            self._status_menu_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                self.last_status, None, ""
            )
            self._status_menu_item.setEnabled_(False)
            menu.addItem_(self._status_menu_item)

            self._perm_menu_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Grant Permissions...", "requestPermissions:", ""
            )
            self._perm_menu_item.setTarget_(self)
            menu.addItem_(self._perm_menu_item)

            self._live_menu_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Live Control (Unchecked = Dry-Run)", "toggleLiveMode:", ""
            )
            self._live_menu_item.setTarget_(self)
            menu.addItem_(self._live_menu_item)

            # Per-app trust policy submenu
            trust_root = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "App Trust Policies", None, ""
            )
            trust_sub = AppKit.NSMenu.alloc().init()
            for title, action in (
                ("Always Allow Active App", "trustAlwaysAllowActiveApp:"),
                ("Just Show Me (Preview) Active App", "trustShowOnlyActiveApp:"),
                ("Ask Before Acting on Active App", "trustAskActiveApp:"),
                ("Reset All App Trust Policies", "trustResetAll:"),
            ):
                it = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, "")
                it.setTarget_(self)
                trust_sub.addItem_(it)
            trust_root.setSubmenu_(trust_sub)
            self._trust_menu_item = trust_root
            menu.addItem_(trust_root)

            menu.addItem_(AppKit.NSMenuItem.separatorItem())

            quit_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Quit Mantis", "quitApp:", "q"
            )
            quit_item.setTarget_(self)
            menu.addItem_(quit_item)

            self._status_item.setMenu_(menu)

        def _build_voice_pill(self) -> None:
            width, height = 340.0, 44.0
            screen = AppKit.NSScreen.mainScreen()
            frame = screen.visibleFrame() if screen else Foundation.NSMakeRect(0, 0, 1440, 900)
            x = frame.origin.x + (frame.size.width - width) / 2.0
            y = frame.origin.y + 24.0

            style = (
                AppKit.NSWindowStyleMaskBorderless
                | AppKit.NSWindowStyleMaskNonactivatingPanel
            )
            pill = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                Foundation.NSMakeRect(x, y, width, height),
                style,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            pill.setOpaque_(False)
            pill.setBackgroundColor_(AppKit.NSColor.clearColor())
            pill.setHasShadow_(True)
            pill.setIgnoresMouseEvents_(True)
            pill.setHidesOnDeactivate_(False)
            pill.setLevel_(AppKit.NSStatusWindowLevel)
            apply_screenshot_exclusion(pill, AppKit)
            # Visible over all apps & fullscreen Spaces WITHOUT conflicting MoveToActiveSpace
            pill.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                | AppKit.NSWindowCollectionBehaviorStationary
            )

            bg = AppKit.NSView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, width, height))
            bg.setWantsLayer_(True)
            layer = bg.layer()
            layer.setCornerRadius_(height / 2.0)
            layer.setBackgroundColor_(
                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.08, 0.09, 0.11, 0.92).CGColor()
            )
            layer.setBorderWidth_(1.0)
            layer.setBorderColor_(
                AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.14).CGColor()
            )

            # Status dot
            dot = AppKit.NSView.alloc().initWithFrame_(Foundation.NSMakeRect(16.0, 17.0, 10.0, 10.0))
            dot.setWantsLayer_(True)
            dot.layer().setCornerRadius_(5.0)
            dot.layer().setBackgroundColor_(
                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.20, 0.85, 0.45, 1.0).CGColor()
            )
            bg.addSubview_(dot)

            # 5 live audio level bars (hidden when not recording)
            bars: list[Any] = []
            for i in range(5):
                bar_v = AppKit.NSView.alloc().initWithFrame_(
                    Foundation.NSMakeRect(34.0 + i * 6.0, 18.0, 3.5, 8.0)
                )
                bar_v.setWantsLayer_(True)
                bar_v.layer().setCornerRadius_(1.75)
                bar_v.layer().setBackgroundColor_(
                    AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.28, 0.90, 0.56, 0.95).CGColor()
                )
                bar_v.setHidden_(True)
                bg.addSubview_(bar_v)
                bars.append(bar_v)

            # Pill text label
            lbl = AppKit.NSTextField.labelWithString_("Mantis")
            lbl.setFrame_(Foundation.NSMakeRect(36.0, 11.0, width - 52.0, 22.0))
            lbl.setFont_(AppKit.NSFont.systemFontOfSize_weight_(13.0, AppKit.NSFontWeightMedium))
            lbl.setTextColor_(AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.96, 1.0))
            lbl.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
            bg.addSubview_(lbl)

            pill.setContentView_(bg)
            self._voice_pill = pill
            self._pill_dot = dot
            self._pill_label = lbl
            self._pill_bars = bars

        def _build_answer_card(self) -> None:
            card_w, card_h = 380.0, 136.0
            style = (
                AppKit.NSWindowStyleMaskBorderless
                | AppKit.NSWindowStyleMaskNonactivatingPanel
            )
            card = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                Foundation.NSMakeRect(0, 0, card_w, card_h),
                style,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            card.setOpaque_(False)
            card.setBackgroundColor_(AppKit.NSColor.clearColor())
            card.setHasShadow_(True)
            card.setHidesOnDeactivate_(False)
            card.setBecomesKeyOnlyIfNeeded_(True)
            card.setLevel_(AppKit.NSStatusWindowLevel)
            apply_screenshot_exclusion(card, AppKit)
            card.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                | AppKit.NSWindowCollectionBehaviorStationary
            )

            bg = AppKit.NSView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, card_w, card_h))
            bg.setWantsLayer_(True)
            layer = bg.layer()
            layer.setCornerRadius_(16.0)
            layer.setBackgroundColor_(
                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.08, 0.09, 0.12, 0.94).CGColor()
            )
            layer.setBorderWidth_(1.0)
            layer.setBorderColor_(
                AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.16).CGColor()
            )

            title = AppKit.NSTextField.labelWithString_("Mantis")
            title.setFrame_(Foundation.NSMakeRect(16.0, card_h - 30.0, card_w - 52.0, 18.0))
            title.setFont_(AppKit.NSFont.systemFontOfSize_weight_(12.0, AppKit.NSFontWeightSemibold))
            title.setTextColor_(AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.62, 0.86, 1.0, 1.0))
            bg.addSubview_(title)

            close_btn = AppKit.NSButton.alloc().initWithFrame_(
                Foundation.NSMakeRect(card_w - 30.0, card_h - 32.0, 20.0, 20.0)
            )
            close_btn.setTitle_("✕")
            close_btn.setBordered_(False)
            close_btn.setTarget_(self)
            close_btn.setAction_("hideAnswerCard:")
            bg.addSubview_(close_btn)

            body = AppKit.NSTextField.wrappingLabelWithString_("")
            body.setFrame_(Foundation.NSMakeRect(16.0, 38.0, card_w - 32.0, card_h - 72.0))
            body.setFont_(AppKit.NSFont.systemFontOfSize_(13.0))
            body.setTextColor_(AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.95, 1.0))
            bg.addSubview_(body)

            undo_btn = AppKit.NSButton.alloc().initWithFrame_(Foundation.NSMakeRect(16.0, 8.0, 96.0, 24.0))
            undo_btn.setTitle_("Undo (⌘Z)")
            undo_btn.setBezelStyle_(AppKit.NSBezelStyleRounded)
            undo_btn.setTarget_(self)
            undo_btn.setAction_("handleCardUndo:")
            undo_btn.setHidden_(True)
            bg.addSubview_(undo_btn)

            stop_btn = AppKit.NSButton.alloc().initWithFrame_(Foundation.NSMakeRect(120.0, 8.0, 92.0, 24.0))
            stop_btn.setTitle_("Stop (Esc)")
            stop_btn.setBezelStyle_(AppKit.NSBezelStyleRounded)
            stop_btn.setTarget_(self)
            stop_btn.setAction_("handleCardStop:")
            stop_btn.setHidden_(True)
            bg.addSubview_(stop_btn)

            card.setContentView_(bg)
            card.orderOut_(None)
            self._answer_card = card
            self._card_title = title
            self._card_body = body
            self._card_undo_btn = undo_btn
            self._card_stop_btn = stop_btn

        def showAnswerCard_(self, state: dict[str, Any]) -> None:
            if self._card_hide_timer is not None:
                self._card_hide_timer.invalidate()
                self._card_hide_timer = None
            if self._answer_card is None or not state.get("visible", False):
                return
            self._position_voice_pill_on_active_screen()
            if self._voice_pill is not None:
                pf = self._voice_pill.frame()
                scr = AppKit.NSScreen.mainScreen()
                sf = None
                if scr is not None:
                    vf = scr.visibleFrame()
                    sf = (float(vf.origin.x), float(vf.origin.y), float(vf.size.width), float(vf.size.height))
                geom = compute_answer_card_geometry(
                    float(pf.origin.x),
                    float(pf.origin.y),
                    float(pf.size.width),
                    float(pf.size.height),
                    screen_frame=sf,
                )
                self._answer_card.setFrameOrigin_(Foundation.NSMakePoint(geom["x"], geom["y"]))
            if self._card_title is not None:
                self._card_title.setStringValue_(str(state.get("title", "Mantis")))
            if self._card_body is not None:
                self._card_body.setStringValue_(str(state.get("body", ""))[:260])
            if self._card_undo_btn is not None:
                self._card_undo_btn.setHidden_(not bool(state.get("can_undo", False)))
            if self._card_stop_btn is not None:
                self._card_stop_btn.setHidden_(not bool(state.get("can_stop", False)))
            self._answer_card.orderFrontRegardless()

            auto_hide = state.get("auto_hide_s")
            if auto_hide is not None and float(auto_hide) > 0:
                self._card_hide_timer = (
                    Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                        float(auto_hide), self, "hideAnswerCard:", None, False
                    )
                )

        def hideAnswerCard_(self, _sender: Any) -> None:
            if self._card_hide_timer is not None:
                self._card_hide_timer.invalidate()
                self._card_hide_timer = None
            if self._answer_card is not None:
                self._answer_card.orderOut_(None)

        def handleCardStop_(self, _sender: Any) -> None:
            self._on_global_esc_abort()
            self.hideAnswerCard_(None)

        def handleCardUndo_(self, _sender: Any) -> None:
            self.hideAnswerCard_(None)
            try:
                self._os_backend.press_hotkey(["cmd", "z"])
                self._show_pill("↶ Undid last action", dot_color="blue", auto_hide_s=1.4)
            except Exception as exc:
                self._show_pill(f"Undo failed: {exc}", dot_color="red", auto_hide_s=2.0)

        def _build_reticle_panel(self) -> None:
            panel_w, panel_h, ring_size = 220.0, 84.0, 48.0
            ring_x = (panel_w - ring_size) / 2.0
            ring_y = (panel_h - ring_size) / 2.0
            style = (
                AppKit.NSWindowStyleMaskBorderless
                | AppKit.NSWindowStyleMaskNonactivatingPanel
            )
            panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                Foundation.NSMakeRect(0, 0, panel_w, panel_h),
                style,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            panel.setOpaque_(False)
            panel.setBackgroundColor_(AppKit.NSColor.clearColor())
            panel.setHasShadow_(False)
            panel.setIgnoresMouseEvents_(True)
            panel.setHidesOnDeactivate_(False)
            panel.setLevel_(AppKit.NSStatusWindowLevel)
            apply_screenshot_exclusion(panel, AppKit)
            panel.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                | AppKit.NSWindowCollectionBehaviorStationary
            )

            container = AppKit.NSView.alloc().initWithFrame_(
                Foundation.NSMakeRect(0, 0, panel_w, panel_h)
            )
            container.setWantsLayer_(True)

            ring = AppKit.NSView.alloc().initWithFrame_(
                Foundation.NSMakeRect(ring_x, ring_y, ring_size, ring_size)
            )
            ring.setWantsLayer_(True)
            layer = ring.layer()
            layer.setCornerRadius_(ring_size / 2.0)
            layer.setBorderWidth_(3.0)
            layer.setBorderColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(0.22, 0.74, 0.97, 0.92).CGColor()
            )
            layer.setBackgroundColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(0.22, 0.74, 0.97, 0.16).CGColor()
            )
            container.addSubview_(ring)

            # Subtle crosshair lines inside the ring
            h_line = AppKit.NSView.alloc().initWithFrame_(
                Foundation.NSMakeRect(ring_x + 12.0, panel_h / 2.0 - 1.0, ring_size - 24.0, 2.0)
            )
            h_line.setWantsLayer_(True)
            h_line.layer().setBackgroundColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(0.22, 0.74, 0.97, 0.88).CGColor()
            )
            container.addSubview_(h_line)

            v_line = AppKit.NSView.alloc().initWithFrame_(
                Foundation.NSMakeRect(panel_w / 2.0 - 1.0, ring_y + 12.0, 2.0, ring_size - 24.0)
            )
            v_line.setWantsLayer_(True)
            v_line.layer().setBackgroundColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(0.22, 0.74, 0.97, 0.88).CGColor()
            )
            container.addSubview_(v_line)

            # Translucent warning pill badge above the ring (shown only for destructive confirm)
            badge = AppKit.NSTextField.labelWithString_("")
            badge.setFrame_(Foundation.NSMakeRect(8.0, panel_h - 19.0, panel_w - 16.0, 18.0))
            badge.setAlignment_(AppKit.NSTextAlignmentCenter)
            badge.setFont_(AppKit.NSFont.systemFontOfSize_weight_(11.0, AppKit.NSFontWeightSemibold))
            badge.setTextColor_(AppKit.NSColor.whiteColor())
            badge.setWantsLayer_(True)
            badge.layer().setCornerRadius_(9.0)
            badge.layer().setBackgroundColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(0.80, 0.14, 0.14, 0.92).CGColor()
            )
            badge.setHidden_(True)
            container.addSubview_(badge)

            panel.setContentView_(container)
            panel.orderOut_(None)
            self._reticle_panel = panel
            self._reticle_ring = ring
            self._reticle_h_line = h_line
            self._reticle_v_line = v_line
            self._reticle_badge = badge

        def _render_reticle(self, payload: dict[str, Any], *, mode: str) -> None:
            if self._reticle_panel is None or self._reticle_ring is None:
                return
            x_pt = float(payload.get("x_pt", 0.0))
            y_pt = float(payload.get("y_pt", 0.0))
            source = str(payload.get("source", "mlx_visual"))
            target = str(payload.get("target", ""))
            action_tag = str(payload.get("action_tag", ""))
            screens = AppKit.NSScreen.screens()
            primary_h = float(screens[0].frame().size.height) if screens else 900.0
            geom = compute_reticle_geometry(
                x_pt,
                y_pt,
                primary_screen_height=primary_h,
                ring_size=48.0,
                panel_width=220.0,
                panel_height=84.0,
            )
            st = reticle_style_for_mode(mode, source=source, target=target, action_tag=action_tag)
            br, bg, bb, ba = st["border_rgba"]
            fr, fg, fb, fa = st["fill_rgba"]
            cr, cg, cb, ca = st["crosshair_rgba"]
            tr, tg, tb, ta = st.get("badge_bg_rgba", (0.80, 0.14, 0.14, 0.92))

            layer = self._reticle_ring.layer()
            layer.setBorderWidth_(float(st["border_width"]))
            layer.setBorderColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(br, bg, bb, ba).CGColor()
            )
            layer.setBackgroundColor_(
                AppKit.NSColor.colorWithRed_green_blue_alpha_(fr, fg, fb, fa).CGColor()
            )
            cross_cg = AppKit.NSColor.colorWithRed_green_blue_alpha_(cr, cg, cb, ca).CGColor()
            if self._reticle_h_line is not None:
                self._reticle_h_line.layer().setBackgroundColor_(cross_cg)
            if self._reticle_v_line is not None:
                self._reticle_v_line.layer().setBackgroundColor_(cross_cg)
            if self._reticle_badge is not None:
                self._reticle_badge.layer().setBackgroundColor_(
                    AppKit.NSColor.colorWithRed_green_blue_alpha_(tr, tg, tb, ta).CGColor()
                )
                self._reticle_badge.setStringValue_(str(st["badge_text"]))
                self._reticle_badge.setHidden_(not bool(st["show_badge"]))

            self._reticle_panel.setFrameOrigin_(
                Foundation.NSMakePoint(geom["panel_x"], geom["panel_y"])
            )
            self._reticle_panel.orderFrontRegardless()

            if self._reticle_hide_timer is not None:
                self._reticle_hide_timer.invalidate()
                self._reticle_hide_timer = None
            auto_hide = st["auto_hide_s"]
            if auto_hide is not None and auto_hide > 0:
                self._reticle_hide_timer = (
                    Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                        float(auto_hide), self, "hideReticle:", None, False
                    )
                )

        def flashClickReticle_(self, payload: dict[str, Any]) -> None:
            mode = "preview" if payload.get("preview_only") else "strike"
            self._render_reticle(payload, mode=mode)

        def showDestructiveReticle_(self, payload: dict[str, Any]) -> None:
            self._render_reticle(payload, mode="destructive")

        def hideReticle_(self, _timer: Any) -> None:
            if self._reticle_hide_timer is not None:
                self._reticle_hide_timer.invalidate()
                self._reticle_hide_timer = None
            if self._reticle_panel is not None:
                self._reticle_panel.orderOut_(None)

        def _build_text_pill(self) -> None:
            width, height = 500.0, 50.0
            screen = AppKit.NSScreen.mainScreen()
            frame = screen.visibleFrame() if screen else Foundation.NSMakeRect(0, 0, 1440, 900)
            x = frame.origin.x + (frame.size.width - width) / 2.0
            y = frame.origin.y + frame.size.height * 0.72

            style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
            panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                Foundation.NSMakeRect(x, y, width, height),
                style,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            panel.setOpaque_(False)
            panel.setBackgroundColor_(AppKit.NSColor.clearColor())
            panel.setHasShadow_(True)
            panel.setLevel_(AppKit.NSFloatingWindowLevel)
            apply_screenshot_exclusion(panel, AppKit)
            panel.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            )

            bg = AppKit.NSView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, width, height))
            bg.setWantsLayer_(True)
            bg.layer().setCornerRadius_(14.0)
            bg.layer().setBackgroundColor_(
                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.10, 0.11, 0.13, 0.96).CGColor()
            )
            bg.layer().setBorderWidth_(1.0)
            bg.layer().setBorderColor_(
                AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.18).CGColor()
            )

            field = AppKit.NSTextField.alloc().initWithFrame_(
                Foundation.NSMakeRect(16.0, 10.0, width - 32.0, 30.0)
            )
            field.setPlaceholderString_("Mantis · Type command (Enter to run, Esc to close)")
            field.setFont_(AppKit.NSFont.systemFontOfSize_(15.0))
            field.setDrawsBackground_(False)
            field.setBordered_(False)
            field.setFocusRingType_(AppKit.NSFocusRingTypeNone)
            field.setTextColor_(AppKit.NSColor.whiteColor())
            self._text_delegate = _TextPillDelegate.alloc().initWithController_(self)
            field.setDelegate_(self._text_delegate)
            bg.addSubview_(field)

            panel.setContentView_(bg)
            self._text_pill = panel
            self._text_field = field

        def _position_voice_pill_on_active_screen(self) -> None:
            if self._voice_pill is None:
                return
            # Center on whichever display the mouse cursor is currently on
            mouse_pt = AppKit.NSEvent.mouseLocation()
            target_screen = AppKit.NSScreen.mainScreen()
            for scr in AppKit.NSScreen.screens() or []:
                if Foundation.NSPointInRect(mouse_pt, scr.frame()):
                    target_screen = scr
                    break
            if target_screen is None:
                return
            vf = target_screen.visibleFrame()
            pf = self._voice_pill.frame()
            x = vf.origin.x + (vf.size.width - pf.size.width) / 2.0
            y = vf.origin.y + 24.0
            self._voice_pill.setFrameOrigin_(Foundation.NSMakePoint(x, y))

        def _set_pill_dot_color(self, color_name: str) -> None:
            if self._pill_dot is None:
                return
            palette = {
                "green": (0.20, 0.88, 0.48),
                "amber": (0.98, 0.72, 0.22),
                "red": (0.95, 0.34, 0.34),
                "blue": (0.32, 0.68, 1.00),
            }
            r, g, b = palette.get(color_name, palette["green"])
            self._pill_dot.layer().setBackgroundColor_(
                AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, 1.0).CGColor()
            )

        def _show_pill(
            self,
            text: str,
            *,
            dot_color: str = "green",
            show_bars: bool = False,
            auto_hide_s: float | None = 1.6,
        ) -> None:
            if self._hide_timer is not None:
                self._hide_timer.invalidate()
                self._hide_timer = None
            if self._voice_pill is None or self._pill_label is None:
                return

            self._position_voice_pill_on_active_screen()
            self._set_pill_dot_color(dot_color)
            for b in self._pill_bars:
                b.setHidden_(not show_bars)

            label_x = 70.0 if show_bars else 34.0
            width = float(self._voice_pill.frame().size.width)
            self._pill_label.setFrame_(Foundation.NSMakeRect(label_x, 11.0, width - label_x - 16.0, 22.0))
            self._pill_label.setStringValue_(text)
            # orderFrontRegardless never steals focus from Chrome/Slack/VS Code
            self._voice_pill.orderFrontRegardless()

            if auto_hide_s is not None and auto_hide_s > 0:
                self._hide_timer = (
                    Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                        float(auto_hide_s), self, "hideVoicePill:", None, False
                    )
                )

        def hideVoicePill_(self, _sender: Any) -> None:
            if self._hide_timer is not None:
                self._hide_timer.invalidate()
                self._hide_timer = None
            if self._voice_pill is not None:
                self._voice_pill.orderOut_(None)

        def _start_meter_timer(self) -> None:
            self._stop_meter_timer()
            self._meter_timer = (
                Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                    0.05, self, "updateMicBars:", None, True
                )
            )

        def _stop_meter_timer(self) -> None:
            if self._meter_timer is not None:
                self._meter_timer.invalidate()
                self._meter_timer = None

        def updateMicBars_(self, _timer: Any) -> None:
            lvl = self.recorder.current_level
            # Subtle wave across the 5 bars
            t = time.monotonic() * 10.0
            weights = (0.55, 0.85, 1.0, 0.80, 0.50)
            for idx, (bar, w) in enumerate(zip(self._pill_bars, weights)):
                pulse = 0.25 + 0.75 * abs(((t + idx * 0.9) % 2.0) - 1.0)
                h = max(4.0, min(22.0, 4.0 + lvl * 20.0 * w * pulse))
                y = (44.0 - h) / 2.0
                bar.setFrame_(Foundation.NSMakeRect(34.0 + idx * 6.0, y, 3.5, h))

        # ------------------------------------------------------------------
        # Background Model Loading (Local MLX Whisper + Mantis 6-bit Pointer)
        # ------------------------------------------------------------------

        def _load_models_bg(self) -> None:
            try:
                # 1. Load local voice STT backend (default: 150 MB MLX Whisper; optional: sherpa-onnx Parakeet TDT)
                transcriber = create_transcriber(
                    backend=self.stt_backend,
                    model_id=self.stt_model_id,
                    parakeet_dir=self.parakeet_dir,
                )
                transcriber.warmup()
                self.transcriber = transcriber
                self.stt_ready = True

                # 2. Load Mantis 6-bit visual pointer (~0.82 GB) + auto-discovered Router v2 (2B) / v1 (0.8B)
                pointer = MantisMLXPointer(self.bundle_dir, mlx_lock=self._mlx_lock)
                pointer.warmup()
                router: MantisMLXRouter | None = None
                repo_root = Path(__file__).resolve().parent.parent.parent
                default_router_dir = _resolve_default_router_bundle(base_dir=repo_root)
                if default_router_dir is not None:
                    try:
                        router = MantisMLXRouter(default_router_dir, mlx_lock=self._mlx_lock)
                        router.warmup()
                        _trace(
                            f"router loaded dir={default_router_dir.name} "
                            f"schema={router.schema_version} supports_done={router.supports_done} "
                            f"weights_gb={router.weights_active_gb}"
                        )
                    except Exception as exc:
                        _trace(f"router load failed ({default_router_dir}): {type(exc).__name__}: {exc}")
                        router = None
                self.router = router
                profile = UserProfile.load(self.profile_path)
                runner = MantisEverydayRunner(
                    pointer=pointer,
                    planner=RulePlanner(),
                    router=router,
                    profile=profile,
                    os_backend=self._os_backend,
                    abort_event=self._abort_event,
                    policy_store=self.policy_store,
                    app_permission_fn=self._prompt_app_permission_on_main_thread,
                    on_click_callback=lambda x_pt, y_pt, src: (
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "flashClickReticle:",
                            {"x_pt": x_pt, "y_pt": y_pt, "source": src},
                            False,
                        )
                    ),
                    on_action_tag_callback=lambda x_pt, y_pt, tag, src, preview_only: (
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "flashClickReticle:",
                            {
                                "x_pt": x_pt,
                                "y_pt": y_pt,
                                "source": src,
                                "action_tag": tag,
                                "preview_only": preview_only,
                            },
                            False,
                        )
                    ),
                    on_step_progress_callback=lambda ev: (
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "showAnswerCard:",
                            {
                                "visible": True,
                                "kind": "progress",
                                "title": f"Working · {ev.get('app_name') or self._last_front_app}".strip(" ·"),
                                "body": f"Step {int(ev.get('step_index', 0)) + 1}: {ev.get('detail', '')}",
                                "can_undo": False,
                                "can_stop": True,
                                "auto_hide_s": None,
                            },
                            False,
                        )
                    ),
                    on_destructive_preview_callback=lambda x_pt, y_pt, tgt, src: (
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "showDestructiveReticle:",
                            {"x_pt": x_pt, "y_pt": y_pt, "target": tgt, "source": src},
                            True,
                        )
                    ),
                    on_destructive_preview_clear_callback=lambda: (
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "hideReticle:", None, False
                        )
                    ),
                )
                self.pointer = pointer
                self.runner = runner
                self.pointer_ready = True

                mem = pointer.memory_stats()
                self.last_status = (
                    f"Ready · {self.bundle_dir.name} ({mem['weights_active_gb']:.2f} GB) + Whisper base.en"
                )
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "onModelsReady:", None, False
                )
            except Exception as exc:
                self.last_status = f"Load error: {type(exc).__name__}: {exc}"
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "onModelError:", self.last_status, False
                )

        def onModelsReady_(self, _sender: Any) -> None:
            self._sync_menu_and_telemetry()
            perms = check_macos_permissions()
            if perms["ready_for_live_control"]:
                self._show_pill("Mantis ready · Hold Right ⌥ to speak", dot_color="green", auto_hide_s=2.4)
            else:
                self._show_pill("Mantis ready (Dry-Run) · Hold Right ⌥", dot_color="amber", auto_hide_s=3.0)

        def onModelError_(self, msg: str) -> None:
            self._sync_menu_and_telemetry()
            self._show_pill(str(msg)[:48], dot_color="red", auto_hide_s=4.0)

        # ------------------------------------------------------------------
        # Hold-to-Talk Voice Pipeline (Right Option)
        # ------------------------------------------------------------------

        def handleVoiceStart_(self, _sender: Any) -> None:
            _trace(f"voice_start busy={self.busy} stt_ready={self.stt_ready}")
            if self.busy:
                return
            if not self.stt_ready:
                self._show_pill("Loading local voice model...", dot_color="amber", auto_hide_s=1.2)
                return
            try:
                self._last_front_app = self._os_backend.get_frontmost_app() or ""
                self._last_front_bundle_id = self._os_backend.get_frontmost_bundle_id()
                self.recorder.start()
                self._start_meter_timer()
                self._show_pill(
                    format_pill_status("listening", app_name=self._last_front_app),
                    dot_color="green",
                    show_bars=True,
                    auto_hide_s=None,
                )
                # Speculatively warm AX tree + Quartz capture + Mantis KV-prefix while speaking
                if self.pointer_ready and self.pointer is not None:
                    self._prewarm.trigger(self.pointer, is_busy_fn=lambda: self.busy)
            except Exception as exc:
                self._stop_meter_timer()
                self.last_status = f"Mic error: {type(exc).__name__}: {exc}"
                _trace(f"mic_error: {self.last_status}")
                self._sync_menu_and_telemetry()
                self._show_pill("Mic permission needed — opening Settings", dot_color="red", auto_hide_s=3.5)
                open_macos_privacy_pane("microphone")

        def handleVoiceCancel_(self, _sender: Any) -> None:
            _trace("voice_cancel")
            self._prewarm.cancel_pending()
            self._stop_meter_timer()
            if self.recorder.is_recording:
                self.recorder.stop()
            self.hideVoicePill_(None)

        def handleVoiceStop_(self, _sender: Any) -> None:
            self._stop_meter_timer()
            if not self.recorder.is_recording:
                return
            audio = self.recorder.stop()
            _trace(f"voice_stop frames={len(audio)}")
            if self.busy or self.transcriber is None:
                self.hideVoicePill_(None)
                return
            self.busy = True
            self._show_pill(
                format_pill_status("thinking", app_name=self._last_front_app),
                dot_color="amber",
                show_bars=False,
                auto_hide_s=None,
            )
            threading.Thread(target=self._transcribe_and_execute_bg, args=(audio,), daemon=True).start()

        def _transcribe_and_execute_bg(self, audio: Any) -> None:
            assert self.transcriber is not None
            try:
                t_all0 = time.perf_counter()
                with self._mlx_lock:
                    tr = self.transcriber.transcribe(audio)
                _trace(
                    f"transcribe dur={tr.audio_duration_s}s rms={tr.rms} "
                    f"zero={tr.zero_signal} filtered={tr.filtered_as_silence} "
                    f"ms={tr.latency_ms} raw={tr.raw_text!r} clean={tr.text!r}"
                )
                if tr.zero_signal:
                    self.last_status = "Mic blocked (0.0 signal) — allow Microphone for Mantis"
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "handleMicBlocked:", None, False
                    )
                    return
                if tr.filtered_as_silence or not tr.text:
                    self.last_status = f"No speech heard (dur={tr.audio_duration_s}s, rms={tr.rms:.4f})"
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "showResultPill:",
                        {"text": "Didn't hear speech — hold & speak", "color": "amber"},
                        False,
                    )
                    return

                cmd = tr.text
                self.last_transcript = cmd
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "showHeardPill:", cmd, False
                )

                self._execute_command_inner(cmd, stt_ms=tr.latency_ms, t_all0=t_all0)
            except Exception as exc:
                self.last_status = f"Error: {type(exc).__name__}: {exc}"
                _trace(f"exec_error: {self.last_status}")
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "showResultPill:", {"text": self.last_status[:48], "color": "red"}, False
                )
            finally:
                self.busy = False
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "syncMenuMain:", None, False
                )

        def handleMicBlocked_(self, _sender: Any) -> None:
            self._show_pill("Allow Microphone for Mantis in Settings", dot_color="red", auto_hide_s=4.0)
            open_macos_privacy_pane("microphone")

        def showHeardPill_(self, text: str) -> None:
            self._show_pill(f"“{str(text)[:36]}”", dot_color="blue", show_bars=False, auto_hide_s=None)

        def showResultPill_(self, payload: dict[str, str]) -> None:
            self._show_pill(
                payload.get("text", "Done"),
                dot_color=payload.get("color", "green"),
                show_bars=False,
                auto_hide_s=1.8,
            )

        # ------------------------------------------------------------------
        # Silent Text Pill Backup (Cmd+Shift+M)
        # ------------------------------------------------------------------

        def toggleTextPill_(self, _sender: Any) -> None:
            if self._text_pill is None or self._text_field is None:
                return
            if self._text_pill.isVisible():
                self._text_pill.orderOut_(None)
                return
            self._text_field.setStringValue_("")
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            self._text_pill.makeKeyAndOrderFront_(None)
            self._text_pill.makeFirstResponder_(self._text_field)
            if self.pointer_ready and self.pointer is not None and not self.busy:
                self._prewarm.trigger(self.pointer, is_busy_fn=lambda: self.busy)

        def hideTextPill_(self, _sender: Any) -> None:
            if self._text_pill is not None:
                self._text_pill.orderOut_(None)

        def submitTextCommand_(self, cmd: str) -> None:
            self.hideTextPill_(None)
            if not cmd or self.busy:
                return
            self.busy = True
            self._show_pill(f"“{cmd[:36]}”", dot_color="blue", auto_hide_s=None)
            threading.Thread(target=self._run_text_cmd_bg, args=(cmd,), daemon=True).start()

        def _run_text_cmd_bg(self, cmd: str) -> None:
            try:
                # Let previous app regain focus after text pill hides
                time.sleep(0.14)
                self._execute_command_inner(cmd, stt_ms=0.0, t_all0=time.perf_counter())
            except Exception as exc:
                self.last_status = f"Error: {type(exc).__name__}: {exc}"
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "showResultPill:", {"text": self.last_status[:48], "color": "red"}, False
                )
            finally:
                self.busy = False
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "syncMenuMain:", None, False
                )

        # ------------------------------------------------------------------
        # Shared Command Execution (OS Primitives <20ms + Mantis MLX ~245ms)
        # ------------------------------------------------------------------

        def _execute_command_inner(self, cmd: str, *, stt_ms: float, t_all0: float) -> None:
            self._abort_event.clear()
            if self.runner is None:
                # Pointer still loading — allow instant OS-only commands (open app / hotkey) anyway!
                from mantis.runner.executor import MantisEverydayRunner

                plan = RulePlanner().plan(cmd)
                needs_vision = any(s.kind in ("click", "fill_field") for s in plan.steps)
                if needs_vision:
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "showResultPill:",
                        {"text": "Visual pointer warming up (~1s)...", "color": "amber"},
                        False,
                    )
                    return
                temp_runner = MantisEverydayRunner(pointer=None, abort_event=self._abort_event)  # type: ignore[arg-type]
                rep = temp_runner.execute_plan(
                    plan,
                    dry_run=not self.live_mode,
                    confirm_fn=self._confirm_on_main_thread if self.live_mode else None,
                )
            else:
                dry_run = not self.live_mode
                confirm_cb = self._confirm_on_main_thread if not dry_run else None
                # Panels use NSWindowSharingNone, so Quartz screenshots exclude them with 0 ms sleep!
                if cmd.lower().startswith("click:"):
                    target = cmd.split(":", 1)[1].strip()
                    overlay = self.overlay_dir / "last_click.png" if dry_run else None
                    rep = self.runner.click_anything(
                        target,
                        dry_run=dry_run,
                        coarse_to_fine="off",
                        overlay_path=overlay,
                        confirm_fn=confirm_cb,
                    )
                else:
                    rep = self.runner.run_task(
                        cmd,
                        dry_run=dry_run,
                        overlay_dir=self.overlay_dir if dry_run else None,
                        confirm_fn=confirm_cb,
                    )

            total_ms = round((time.perf_counter() - t_all0) * 1000.0, 0)
            front_app = rep.frontmost_app or self._last_front_app
            _trace(
                f"exec cmd={cmd!r} app={front_app!r} live={self.live_mode} ok={rep.succeeded} "
                f"ms={total_ms} steps={[(s.kind, s.status, s.grounding_source, s.detail) for s in rep.steps]}"
            )
            self.last_total_ms = total_ms
            card_state = build_answer_card_state(rep, frontmost_app=front_app)
            last_step = rep.steps[-1] if rep.steps else None
            if last_step is not None and last_step.kind == "answer":
                pill_text = format_pill_status("answer", app_name=front_app, latency_ms=total_ms)
                color = "blue"
            elif last_step is not None and last_step.status == "preview":
                pill_text = format_pill_status("preview", app_name=front_app, detail=cmd)
                color = "blue"
            elif rep.succeeded:
                if self.live_mode:
                    pill_text = format_pill_status("done", app_name=front_app, detail=cmd, latency_ms=total_ms)
                    color = "green"
                else:
                    pill_text = f"Dry-Run · {front_app or 'App'} · {total_ms:.0f} ms"
                    color = "amber"
            elif last_step is not None and last_step.status == "blocked":
                pill_text = format_pill_status("blocked", app_name=front_app)
                color = "amber"
            elif last_step is not None and last_step.kind == "ask":
                pill_text = format_pill_status("ask", app_name=front_app)
                color = "amber"
            else:
                reason = last_step.detail if last_step else "Stopped"
                pill_text = f"✗ {reason[:42]}"
                color = "red"

            self.last_status = pill_text
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "showResultPill:", {"text": pill_text, "color": color}, False
            )
            if card_state.get("visible"):
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "showAnswerCard:", card_state, False
                )

            if not self.live_mode:
                overlays = [s.overlay_path for s in rep.steps if s.overlay_path]
                if overlays:
                    subprocess.run(["open", overlays[-1]], check=False)

        # ------------------------------------------------------------------
        # Menu Actions, Native Safety Gate & Telemetry
        # ------------------------------------------------------------------

        def syncMenuMain_(self, _sender: Any) -> None:
            self._sync_menu_and_telemetry()

        def _sync_menu_and_telemetry(self) -> None:
            perms = check_macos_permissions()
            ax_ok = bool(perms["accessibility"])
            sr_ok = bool(perms["screen_recording"])
            ready = bool(perms["ready_for_live_control"])
            tap_ok = bool(self.hotkey_tap is not None and self.hotkey_tap.active)

            if self._status_menu_item is not None:
                self._status_menu_item.setTitle_(self.last_status[:60])
            if self._perm_menu_item is not None:
                if ready:
                    self._perm_menu_item.setTitle_("Permissions: Accessibility + Screen OK")
                else:
                    missing = []
                    if not ax_ok:
                        missing.append("Accessibility")
                    if not sr_ok:
                        missing.append("Screen Recording")
                    self._perm_menu_item.setTitle_(f"Grant {' + '.join(missing)}...")
            if self._live_menu_item is not None:
                self._live_menu_item.setState_(
                    AppKit.NSControlStateValueOn if self.live_mode else AppKit.NSControlStateValueOff
                )

            try:
                Path("/tmp/mantis_live_status.json").write_text(
                    json.dumps(
                        {
                            "mode": "invisible_voice_pill",
                            "hotkey": "Hold Right Option (backup: Cmd+Shift+M)",
                            "hotkey_tap_active": tap_ok,
                            "hotkey_tap_error": self.hotkey_tap.error if self.hotkey_tap else None,
                            "accessibility": ax_ok,
                            "screen_recording": sr_ok,
                            "ready_for_live_control": ready,
                            "live_mode": self.live_mode,
                            "stt_ready": self.stt_ready,
                            "stt_model": self.stt_model_id,
                            "pointer_ready": self.pointer_ready,
                            "last_transcript": self.last_transcript,
                            "last_total_ms": self.last_total_ms,
                            "last_status": self.last_status,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            except Exception:
                pass

        def toggleLiveMode_(self, _sender: Any) -> None:
            if not self.live_mode:
                perms = check_macos_permissions()
                if not perms["ready_for_live_control"]:
                    self.requestPermissions_(None)
                    return
                self._user_set_dry_run = False
                self.live_mode = True
                self._show_pill("Live Control ON", dot_color="green", auto_hide_s=1.5)
            else:
                self._user_set_dry_run = True
                self.live_mode = False
                self._show_pill("Dry-Run mode ON", dot_color="amber", auto_hide_s=1.5)
            self._sync_menu_and_telemetry()

        def requestPermissions_(self, _sender: Any) -> None:
            perms = request_macos_permissions(open_settings=False)
            if perms["ready_for_live_control"]:
                self.live_mode = True
                self._user_set_dry_run = False
                self._start_hotkey_tap()
                self._show_pill("Permissions OK · Hold Right ⌥", dot_color="green", auto_hide_s=2.0)
            elif not perms["accessibility"]:
                open_macos_privacy_pane("accessibility")
                self._show_pill("Enable Mantis under Accessibility", dot_color="amber", auto_hide_s=3.5)
            else:
                open_macos_privacy_pane("screen_recording")
                self._show_pill("Enable Mantis under Screen Recording", dot_color="amber", auto_hide_s=3.5)
            self._sync_menu_and_telemetry()

        def trustAlwaysAllowActiveApp_(self, _sender: Any) -> None:
            app = self._last_front_app or self._os_backend.get_frontmost_app()
            bid = self._last_front_bundle_id or self._os_backend.get_frontmost_bundle_id()
            if app or bid:
                self.policy_store.set_policy("always_allow", app_name=app, bundle_id=bid)
                self._show_pill(f"Always Allow · {app or bid}", dot_color="green", auto_hide_s=1.8)

        def trustShowOnlyActiveApp_(self, _sender: Any) -> None:
            app = self._last_front_app or self._os_backend.get_frontmost_app()
            bid = self._last_front_bundle_id or self._os_backend.get_frontmost_bundle_id()
            if app or bid:
                self.policy_store.set_policy("show_only", app_name=app, bundle_id=bid)
                self._show_pill(f"Just Show Me · {app or bid}", dot_color="blue", auto_hide_s=1.8)

        def trustAskActiveApp_(self, _sender: Any) -> None:
            app = self._last_front_app or self._os_backend.get_frontmost_app()
            bid = self._last_front_bundle_id or self._os_backend.get_frontmost_bundle_id()
            if app or bid:
                self.policy_store.set_policy("ask", app_name=app, bundle_id=bid)
                self._show_pill(f"Ask First · {app or bid}", dot_color="amber", auto_hide_s=1.8)

        def trustResetAll_(self, _sender: Any) -> None:
            self.policy_store.reset_all()
            self._show_pill("Reset all app trust policies", dot_color="amber", auto_hide_s=1.8)

        def _prompt_app_permission_on_main_thread(
            self, app_name: str, bundle_id: str | None, intent: str
        ) -> AppTrustPolicy | None:
            self._pending_perm_prompt = {
                "app_name": app_name,
                "bundle_id": bundle_id,
                "intent": intent,
            }
            self._perm_prompt_event.clear()
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "showAppPermissionAlert:", None, False
            )
            self._perm_prompt_event.wait()
            return self._perm_prompt_result

        def showAppPermissionAlert_(self, _sender: Any) -> None:
            payload = self._pending_perm_prompt or {}
            app_name = str(payload.get("app_name") or "this app")
            intent = str(payload.get("intent") or "")
            alert = AppKit.NSAlert.alloc().init()
            alert.setMessageText_(f"Allow Mantis to control {app_name}?")
            alert.setInformativeText_(
                f"Command: “{intent[:100]}”\n\n"
                "Choose whether Mantis can act in this app, preview clicks only, or always allow."
            )
            alert.addButtonWithTitle_("Allow Once")
            alert.addButtonWithTitle_("Always Allow")
            alert.addButtonWithTitle_("Just Show Me")
            alert.addButtonWithTitle_("Cancel")
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            resp = alert.runModal()
            if resp == AppKit.NSAlertFirstButtonReturn:
                self._perm_prompt_result = "allow_once"
            elif resp == AppKit.NSAlertSecondButtonReturn:
                self._perm_prompt_result = "always_allow"
            elif resp == AppKit.NSAlertThirdButtonReturn:
                self._perm_prompt_result = "show_only"
            else:
                self._perm_prompt_result = None
            self._perm_prompt_event.set()

        def quitApp_(self, _sender: Any) -> None:
            if self.hotkey_tap is not None:
                self.hotkey_tap.stop()
            AppKit.NSApp.terminate_(None)

        def _confirm_on_main_thread(self, step: ActionStep, reasons: tuple[str, ...]) -> bool:
            self._pending_confirm = {"step": step, "reasons": reasons}
            self._confirm_event.clear()
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "showConfirmAlert:", None, False
            )
            self._confirm_event.wait()
            return self._confirm_result

        def showConfirmAlert_(self, _sender: Any) -> None:
            payload = self._pending_confirm or {}
            step: ActionStep | None = payload.get("step")
            reasons: tuple[str, ...] = payload.get("reasons", ())
            alert = AppKit.NSAlert.alloc().init()
            alert.setMessageText_("Mantis Safety Gate — Confirm Action")
            info_lines = [f"Step: {step.to_dict() if step else ''}"]
            info_lines.extend(f"- {r}" for r in reasons)
            alert.setInformativeText_("\n".join(info_lines))
            alert.addButtonWithTitle_("Proceed")
            alert.addButtonWithTitle_("Cancel")
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            resp = alert.runModal()
            self._confirm_result = bool(resp == AppKit.NSAlertFirstButtonReturn)
            self._confirm_event.set()

    app = AppKit.NSApplication.sharedApplication()
    controller = MantisBackgroundAgent.alloc().initWithConfig_(
        {
            "bundle_dir": resolved_bundle,
            "profile_path": profile_path,
            "overlay_dir": overlay_dir,
            "stt_model": stt_model,
            "stt_backend": stt_backend,
            "parakeet_dir": parakeet_dir,
            "policies_path": policies_path,
            "start_live": start_live,
            "trigger_keycode": trigger_keycode,
        }
    )
    app.setDelegate_(controller)
    app.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Launch invisible background Mantis voice + pointer agent")
    p.add_argument("--bundle", type=Path, default=_resolve_default_bundle())
    p.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH)
    p.add_argument("--stt-backend", type=str, default="whisper_mlx", choices=["whisper_mlx", "parakeet_onnx"])
    p.add_argument("--stt-model", type=str, default=DEFAULT_STT_MODEL)
    p.add_argument("--parakeet-dir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="Start in safe dry-run overlay mode")
    args = p.parse_args(argv)
    return run_menubar_app(
        bundle_dir=args.bundle,
        profile_path=args.profile,
        stt_model=args.stt_model,
        stt_backend=args.stt_backend,
        parakeet_dir=args.parakeet_dir,
        start_live=not args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
