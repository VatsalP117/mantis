"""Global macOS CGEventTap listener for hold-to-talk (Right Option) and Cmd+Shift+M.

Works invisibly across EVERY macOS app (Chrome, Slack, VS Code, fullscreen Spaces)
without stealing focus or requiring a visible window or menu bar icon.

Pure state-machine logic (`HoldToTalkStateMachine`) is decoupled from Quartz so all
press/release/cancel edge cases are 100% unit-testable.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable

# macOS virtual keycodes (Carbon/HIToolbox)
KEYCODE_RIGHT_OPTION = 61
KEYCODE_LEFT_OPTION = 58
KEYCODE_M = 46
KEYCODE_ESCAPE = 53

# Modifier bitmasks matching Quartz CGEventFlags
FLAG_SHIFT = 1 << 17
FLAG_CTRL = 1 << 18
FLAG_ALT = 1 << 19
FLAG_CMD = 1 << 20


@dataclass
class HoldToTalkStateMachine:
    """Deterministic hold-to-talk state machine for a single modifier trigger key.

    Safely cancels voice recording if another key is pressed while holding the modifier
    (e.g. typing an accented character with Right Option + key), so Mantis never
    interferes with normal keyboard usage.
    """

    trigger_keycode: int = KEYCODE_RIGHT_OPTION
    trigger_flag_mask: int = FLAG_ALT
    state: str = "idle"  # "idle" | "recording" | "cancelled"

    def on_flags_changed(self, keycode: int, flags: int) -> str | None:
        """Process a modifier flags-changed event.

        Returns:
            "start" | "stop" | "cancel" | None
        """
        is_trigger_down = bool(flags & self.trigger_flag_mask)
        other_mods = bool(flags & (FLAG_CMD | FLAG_CTRL | FLAG_SHIFT))

        if keycode == self.trigger_keycode:
            if is_trigger_down and not other_mods and self.state == "idle":
                self.state = "recording"
                return "start"
            if not is_trigger_down:
                if self.state == "recording":
                    self.state = "idle"
                    return "stop"
                if self.state == "cancelled":
                    self.state = "idle"
                    return None
        elif self.state == "recording" and other_mods:
            self.state = "cancelled"
            return "cancel"

        return None

    def on_key_down(self, keycode: int, flags: int) -> str | None:
        """Process a regular key-down event.

        Returns:
            "cancel" (if a regular key was pressed during hold-to-talk),
            "abort" (if bare Esc was pressed for instant plan killswitch),
            "text_bar" (if Cmd+Shift+M was pressed), or None.
        """
        if self.state == "recording":
            self.state = "cancelled"
            return "cancel"

        any_mods = bool(flags & (FLAG_CMD | FLAG_CTRL | FLAG_ALT | FLAG_SHIFT))
        if keycode == KEYCODE_ESCAPE and not any_mods:
            return "abort"

        cmd_shift = FLAG_CMD | FLAG_SHIFT
        if keycode == KEYCODE_M and (flags & cmd_shift) == cmd_shift and not (flags & (FLAG_ALT | FLAG_CTRL)):
            return "text_bar"
        return None


class GlobalHotkeyTap:
    """Background Quartz CGEventTap listening globally for Hold Right ⌥, Cmd+Shift+M, and Esc abort."""

    def __init__(
        self,
        *,
        on_voice_start: Callable[[], None],
        on_voice_stop: Callable[[], None],
        on_voice_cancel: Callable[[], None],
        on_text_bar: Callable[[], None],
        on_abort: Callable[[], None] | None = None,
        trigger_keycode: int = KEYCODE_RIGHT_OPTION,
    ) -> None:
        self.on_voice_start = on_voice_start
        self.on_voice_stop = on_voice_stop
        self.on_voice_cancel = on_voice_cancel
        self.on_text_bar = on_text_bar
        self.on_abort = on_abort
        self.sm = HoldToTalkStateMachine(trigger_keycode=trigger_keycode)
        self._thread: threading.Thread | None = None
        self._run_loop: Any = None
        self._tap: Any = None
        self._started = threading.Event()
        self.active: bool = False
        self.error: str | None = None

    def start(self, timeout_s: float = 2.0) -> bool:
        """Start the passive global CGEventTap on a daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return self.active
        self._started.clear()
        self._thread = threading.Thread(target=self._run, name="mantis-hotkey-tap", daemon=True)
        self._thread.start()
        self._started.wait(timeout=timeout_s)
        return self.active

    def stop(self) -> None:
        if self._run_loop is not None:
            try:
                import Quartz  # type: ignore[import-not-found]

                Quartz.CFRunLoopStop(self._run_loop)
            except Exception:
                pass
        self.active = False

    def _run(self) -> None:
        try:
            import Quartz  # type: ignore[import-not-found]

            mask = (1 << Quartz.kCGEventFlagsChanged) | (1 << Quartz.kCGEventKeyDown)

            def _callback(proxy: Any, event_type: int, event: Any, _refcon: Any) -> Any:
                # Re-enable tap automatically if macOS disables it after a brief stall
                if event_type in (
                    Quartz.kCGEventTapDisabledByTimeout,
                    Quartz.kCGEventTapDisabledByUserInput,
                ):
                    if self._tap is not None:
                        Quartz.CGEventTapEnable(self._tap, True)
                    return event

                keycode = int(
                    Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
                )
                flags = int(Quartz.CGEventGetFlags(event))

                if event_type == Quartz.kCGEventFlagsChanged:
                    action = self.sm.on_flags_changed(keycode, flags)
                    if action == "start":
                        self.on_voice_start()
                    elif action == "stop":
                        self.on_voice_stop()
                    elif action == "cancel":
                        self.on_voice_cancel()
                elif event_type == Quartz.kCGEventKeyDown:
                    action = self.sm.on_key_down(keycode, flags)
                    if action == "cancel":
                        self.on_voice_cancel()
                    elif action == "abort":
                        if self.on_abort is not None:
                            self.on_abort()
                    elif action == "text_bar":
                        self.on_text_bar()

                return event

            tap = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap,
                Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionListenOnly,
                mask,
                _callback,
                None,
            )
            if tap is None:
                self.error = "CGEventTapCreate returned None (Accessibility permission required)"
                self.active = False
                self._started.set()
                return

            self._tap = tap
            source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
            self._run_loop = Quartz.CFRunLoopGetCurrent()
            Quartz.CFRunLoopAddSource(self._run_loop, source, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(tap, True)
            self.active = True
            self.error = None
            self._started.set()
            Quartz.CFRunLoopRun()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.active = False
            self._started.set()
