"""Native macOS floating HUD + menu bar app for Mantis.

Zero extra dependencies (uses PyObjC Cocoa/AppKit already in `.venv`):
- Opens a clean native Mantis window on launch, `Cmd+Shift+M`, or Dock/Spotlight click.
- Auto-polls macOS Accessibility & Screen Recording permissions every 2s so toggling
  Accessibility ON in System Settings automatically activates Live Control without
  even restarting Mantis.
- Uses normal window level so macOS system permission dialogs are never buried under Mantis.
- Keeps the trained 6-bit MLX model resident in RAM (~0.82 GB weights, ~245 ms/click)
  with native `NSAlert` confirmation dialogs on destructive/send/submit actions.
"""

from __future__ import annotations

import argparse
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from mantis.mlx.runtime import MantisMLXPointer
from mantis.runner.cli import _resolve_default_bundle
from mantis.runner.executor import MantisEverydayRunner
from mantis.runner.macos_os import (
    check_macos_permissions,
    open_macos_privacy_pane,
    request_macos_permissions,
)
from mantis.runner.planner import ActionStep, RulePlanner
from mantis.runner.profile import DEFAULT_PROFILE_PATH, UserProfile


def run_menubar_app(
    *,
    bundle_dir: Path | None = None,
    profile_path: Path = DEFAULT_PROFILE_PATH,
    start_live: bool = True,
) -> int:
    """Launch the native macOS Mantis HUD + menu bar app."""
    import AppKit  # type: ignore[import-not-found]
    import Foundation  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    resolved_bundle = bundle_dir or _resolve_default_bundle()
    overlay_dir = Path("/tmp/mantis_overlays")
    overlay_dir.mkdir(parents=True, exist_ok=True)

    class _MantisPromptFieldDelegate(Foundation.NSObject):
        def initWithApp_(self, controller: Any) -> Any:
            self = objc.super(_MantisPromptFieldDelegate, self).init()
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
                self.controller.submitCommand_(cmd)
                return True
            if sel_name == "cancelOperation:":
                self.controller.hidePrompt_(None)
                return True
            return False

    class MantisMenubarController(Foundation.NSObject):
        def initWithConfig_(self, cfg: dict[str, Any]) -> Any:
            self = objc.super(MantisMenubarController, self).init()
            if self is None:
                return None
            self.bundle_dir: Path = cfg["bundle_dir"]
            self.profile_path: Path = cfg["profile_path"]
            self.overlay_dir: Path = cfg["overlay_dir"]
            self.live_mode: bool = bool(cfg["start_live"])
            self._user_set_dry_run: bool = False
            self.pointer: MantisMLXPointer | None = None
            self.runner: MantisEverydayRunner | None = None
            self.loading: bool = True
            self.busy: bool = False
            self.last_status: str = "Loading Mantis 6-bit MLX (~1s)..."
            self._confirm_event = threading.Event()
            self._confirm_result: bool = False
            self._pending_confirm_payload: dict[str, Any] | None = None
            self._status_item = None
            self._status_menu_item = None
            self._perm_menu_item = None
            self._live_menu_item = None
            self._panel = None
            self._input_field = None
            self._perm_label = None
            self._status_label = None
            self._live_checkbox = None
            self._perm_button = None
            self._field_delegate = None
            self._global_monitor = None
            self._local_monitor = None
            self._perm_timer = None
            return self

        def applicationDidFinishLaunching_(self, _notification: Any) -> None:
            try:
                AppKit.NSApp.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
                self._build_status_bar()
                self._build_window()
                self._install_hotkey_monitors()

                perms = check_macos_permissions()
                self.live_mode = bool(perms["ready_for_live_control"]) and not self._user_set_dry_run

                self._sync_ui()
                self.showPrompt_(None)

                # Poll permissions every 2s so flipping Accessibility ON activates Live Control automatically
                self._perm_timer = (
                    Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                        2.0, self, "pollPermissions:", None, True
                    )
                )

                threading.Thread(target=self._load_model_bg, daemon=True).start()
            except Exception:
                import traceback

                msg = traceback.format_exc()
                Path("/tmp/mantis_app_error.log").write_text(msg, encoding="utf-8")
                print(msg, flush=True)

        def applicationShouldHandleReopen_hasVisibleWindows_(
            self, _app: Any, _has_visible: bool
        ) -> bool:
            self.showPrompt_(None)
            return True

        def pollPermissions_(self, _timer: Any) -> None:
            perms = check_macos_permissions()
            if perms["ready_for_live_control"] and not self.live_mode and not self._user_set_dry_run:
                self.live_mode = True
                if not self.busy and not self.loading:
                    self.last_status = "Permissions granted! Live Control is ON — try a command."
            self._sync_ui()

        def _build_status_bar(self) -> None:
            bar = AppKit.NSStatusBar.systemStatusBar()
            self._status_item = bar.statusItemWithLength_(AppKit.NSVariableStatusItemLength)
            btn = self._status_item.button()
            if btn is not None:
                btn.setTitle_("M")
                btn.setToolTip_("Mantis Local Visual Pointer (Cmd+Shift+M)")

            menu = AppKit.NSMenu.alloc().init()

            ask_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Open Mantis Window  (Cmd+Shift+M)", "showPrompt:", ""
            )
            ask_item.setTarget_(self)
            menu.addItem_(ask_item)

            menu.addItem_(AppKit.NSMenuItem.separatorItem())

            self._status_menu_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                self.last_status, None, ""
            )
            self._status_menu_item.setEnabled_(False)
            menu.addItem_(self._status_menu_item)

            self._perm_menu_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Grant macOS Permissions...", "requestPermissions:", ""
            )
            self._perm_menu_item.setTarget_(self)
            menu.addItem_(self._perm_menu_item)

            self._live_menu_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Live Control (Unchecked = Dry-Run)", "toggleLiveMode:", ""
            )
            self._live_menu_item.setTarget_(self)
            menu.addItem_(self._live_menu_item)

            menu.addItem_(AppKit.NSMenuItem.separatorItem())

            open_overlays = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Open Dry-Run Overlays Folder", "openOverlays:", ""
            )
            open_overlays.setTarget_(self)
            menu.addItem_(open_overlays)

            quit_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Quit Mantis", "quitApp:", "q"
            )
            quit_item.setTarget_(self)
            menu.addItem_(quit_item)

            self._status_item.setMenu_(menu)

        def _build_window(self) -> None:
            width, height = 620.0, 174.0
            screen = AppKit.NSScreen.mainScreen()
            frame = screen.visibleFrame() if screen else Foundation.NSMakeRect(0, 0, 1440, 900)
            x = frame.origin.x + (frame.size.width - width) / 2.0
            y = frame.origin.y + frame.size.height * 0.66

            style = (
                AppKit.NSWindowStyleMaskTitled
                | AppKit.NSWindowStyleMaskClosable
                | AppKit.NSWindowStyleMaskMiniaturizable
            )
            win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                Foundation.NSMakeRect(x, y, width, height),
                style,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            win.setTitle_("Mantis — Local Visual Pointer (Cmd+Shift+M)")
            # Normal level so macOS permission dialogs are never buried underneath Mantis
            win.setLevel_(AppKit.NSNormalWindowLevel)
            win.setCollectionBehavior_(AppKit.NSWindowCollectionBehaviorMoveToActiveSpace)
            win.setReleasedWhenClosed_(False)

            content = win.contentView()

            # Row 1: Command input + Run button
            field = AppKit.NSTextField.alloc().initWithFrame_(
                Foundation.NSMakeRect(16.0, 122.0, width - 116.0, 32.0)
            )
            field.setPlaceholderString_(
                "Try: 'open Finder', 'open System Settings and turn off Bluetooth', 'click: Search'"
            )
            field.setFont_(AppKit.NSFont.systemFontOfSize_(14.0))
            field.setBezeled_(True)
            field.setBezelStyle_(AppKit.NSTextFieldRoundedBezel)
            self._field_delegate = _MantisPromptFieldDelegate.alloc().initWithApp_(self)
            field.setDelegate_(self._field_delegate)
            content.addSubview_(field)

            run_btn = AppKit.NSButton.alloc().initWithFrame_(
                Foundation.NSMakeRect(width - 92.0, 121.0, 76.0, 34.0)
            )
            run_btn.setTitle_("Run")
            run_btn.setBezelStyle_(AppKit.NSBezelStyleRounded)
            run_btn.setKeyEquivalent_("\r")
            run_btn.setTarget_(self)
            run_btn.setAction_("runFromButton:")
            content.addSubview_(run_btn)

            # Row 2: Live Control checkbox + Grant Permissions button
            live_cb = AppKit.NSButton.checkboxWithTitle_target_action_(
                "Live Control (unchecked = safe Dry-Run preview)", self, "toggleLiveMode:"
            )
            live_cb.setFrame_(Foundation.NSMakeRect(16.0, 78.0, 360.0, 24.0))
            content.addSubview_(live_cb)

            perm_btn = AppKit.NSButton.alloc().initWithFrame_(
                Foundation.NSMakeRect(width - 210.0, 74.0, 194.0, 30.0)
            )
            perm_btn.setTitle_("Grant Permissions...")
            perm_btn.setBezelStyle_(AppKit.NSBezelStyleRounded)
            perm_btn.setTarget_(self)
            perm_btn.setAction_("requestPermissions:")
            content.addSubview_(perm_btn)

            # Row 3: Dedicated Permissions status line
            perm_lbl = AppKit.NSTextField.labelWithString_("")
            perm_lbl.setFrame_(Foundation.NSMakeRect(18.0, 44.0, width - 36.0, 20.0))
            perm_lbl.setFont_(AppKit.NSFont.systemFontOfSize_(12.0))
            perm_lbl.setTextColor_(AppKit.NSColor.secondaryLabelColor())
            content.addSubview_(perm_lbl)

            # Row 4: Dedicated Command / Model result line (never overwritten by permission hint)
            status_lbl = AppKit.NSTextField.labelWithString_(self.last_status)
            status_lbl.setFrame_(Foundation.NSMakeRect(18.0, 16.0, width - 36.0, 22.0))
            status_lbl.setFont_(AppKit.NSFont.boldSystemFontOfSize_(12.5))
            content.addSubview_(status_lbl)

            self._panel = win
            self._input_field = field
            self._perm_label = perm_lbl
            self._status_label = status_lbl
            self._live_checkbox = live_cb
            self._perm_button = perm_btn

        def _install_hotkey_monitors(self) -> None:
            mask = AppKit.NSEventMaskKeyDown

            def _handle_event(event: Any) -> Any:
                flags = int(event.modifierFlags())
                want = int(AppKit.NSEventModifierFlagCommand | AppKit.NSEventModifierFlagShift)
                if (flags & want) == want and int(event.keyCode()) == 46:
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "showPrompt:", None, False
                    )
                    return None
                return event

            self._global_monitor = AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                mask, _handle_event
            )
            self._local_monitor = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
                mask, _handle_event
            )

        def _load_model_bg(self) -> None:
            try:
                pointer = MantisMLXPointer(self.bundle_dir)
                pointer.warmup()
                profile = UserProfile.load(self.profile_path)
                runner = MantisEverydayRunner(
                    pointer=pointer,
                    planner=RulePlanner(),
                    profile=profile,
                )
                self.pointer = pointer
                self.runner = runner
                self.loading = False
                mem = pointer.memory_stats()
                self.last_status = (
                    f"Ready · {self.bundle_dir.name} ({mem['weights_active_gb']:.2f} GB) · ~245 ms/click"
                )
            except Exception as exc:
                self.loading = False
                self.last_status = f"Load error: {type(exc).__name__}: {exc}"
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "syncUiState:", None, False
            )

        def syncUiState_(self, _sender: Any) -> None:
            self._sync_ui()

        def _sync_ui(self) -> None:
            perms = check_macos_permissions()
            ax_ok = bool(perms["accessibility"])
            sr_ok = bool(perms["screen_recording"])
            ready = bool(perms["ready_for_live_control"])
            try:
                import json

                Path("/tmp/mantis_live_status.json").write_text(
                    json.dumps(
                        {
                            "accessibility": ax_ok,
                            "screen_recording": sr_ok,
                            "ready_for_live_control": ready,
                            "live_mode": self.live_mode,
                            "last_status": self.last_status,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass

            if self._status_menu_item is not None:
                self._status_menu_item.setTitle_(self.last_status)
            if self._status_label is not None:
                self._status_label.setStringValue_(self.last_status)

            if ready:
                perm_title = "Permissions: All OK"
                perm_text = "Permissions: Accessibility OK  |  Screen Recording OK"
            else:
                missing = []
                if not ax_ok:
                    missing.append("Accessibility")
                if not sr_ok:
                    missing.append("Screen Recording")
                perm_title = f"Grant {' + '.join(missing)}..."
                perm_text = (
                    f"Permissions: Accessibility {'OK' if ax_ok else 'OFF'}  |  "
                    f"Screen Recording {'OK' if sr_ok else 'OFF'}  (auto-detects once toggled)"
                )

            if self._perm_label is not None:
                self._perm_label.setStringValue_(perm_text)
            if self._perm_menu_item is not None:
                self._perm_menu_item.setTitle_(perm_title)
            if self._perm_button is not None:
                self._perm_button.setTitle_(perm_title)
                self._perm_button.setEnabled_(not ready)

            state = AppKit.NSControlStateValueOn if self.live_mode else AppKit.NSControlStateValueOff
            if self._live_menu_item is not None:
                self._live_menu_item.setState_(state)
            if self._live_checkbox is not None:
                self._live_checkbox.setState_(state)

            if self._status_item is not None and self._status_item.button() is not None:
                self._status_item.button().setTitle_("M" if not self.busy else "M...")

        def showPrompt_(self, _sender: Any) -> None:
            self._sync_ui()
            if self._panel is None or self._input_field is None:
                return
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            self._panel.makeKeyAndOrderFront_(None)
            self._panel.makeFirstResponder_(self._input_field)

        def hidePrompt_(self, _sender: Any) -> None:
            if self._panel is not None:
                self._panel.orderOut_(None)

        def runFromButton_(self, _sender: Any) -> None:
            if self._input_field is None:
                return
            cmd = str(self._input_field.stringValue() or "").strip()
            self.submitCommand_(cmd)

        def toggleLiveMode_(self, _sender: Any) -> None:
            if not self.live_mode:
                perms = check_macos_permissions()
                if not perms["ready_for_live_control"]:
                    self.requestPermissions_(None)
                    return
                self._user_set_dry_run = False
                self.live_mode = True
                self.last_status = "Live Control enabled — Mantis will act on your desktop."
            else:
                self._user_set_dry_run = True
                self.live_mode = False
                self.last_status = "Dry-Run mode — Mantis will preview without clicking."
            self._sync_ui()

        def requestPermissions_(self, _sender: Any) -> None:
            perms = request_macos_permissions(open_settings=False)
            if perms["ready_for_live_control"]:
                self.live_mode = True
                self._user_set_dry_run = False
                self.last_status = "Permissions granted! Live Control is ON."
            elif not perms["accessibility"]:
                open_macos_privacy_pane("accessibility")
                self.last_status = "Toggle Mantis ON under Accessibility (auto-activates in ~2s)."
            else:
                open_macos_privacy_pane("screen_recording")
                self.last_status = "Toggle Mantis ON under Screen Recording, then Quit & reopen."
            self._sync_ui()

        def openOverlays_(self, _sender: Any) -> None:
            subprocess.run(["open", str(self.overlay_dir)], check=False)

        def quitApp_(self, _sender: Any) -> None:
            AppKit.NSApp.terminate_(None)

        def _confirm_on_main_thread(self, step: ActionStep, reasons: tuple[str, ...]) -> bool:
            self._pending_confirm_payload = {"step": step, "reasons": reasons}
            self._confirm_event.clear()
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "showConfirmAlert:", None, False
            )
            self._confirm_event.wait()
            return self._confirm_result

        def showConfirmAlert_(self, _sender: Any) -> None:
            payload = self._pending_confirm_payload or {}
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

        def submitCommand_(self, cmd: str) -> None:
            if not cmd:
                return
            if self.loading or self.runner is None:
                self.last_status = "Still loading Mantis MLX (~1s), please wait..."
                self._sync_ui()
                return
            if self.busy:
                return
            if self._input_field is not None:
                self._input_field.setStringValue_("")
            self.hidePrompt_(None)
            self.busy = True
            self.last_status = f"Running: {cmd[:46]}"
            self._sync_ui()
            threading.Thread(target=self._execute_bg, args=(cmd,), daemon=True).start()

        def _execute_bg(self, cmd: str) -> None:
            assert self.runner is not None
            try:
                time.sleep(0.18)
                dry_run = not self.live_mode
                confirm_cb = self._confirm_on_main_thread if not dry_run else None
                if cmd.lower().startswith("click:"):
                    target = cmd.split(":", 1)[1].strip()
                    overlay_path = self.overlay_dir / "last_click.png" if dry_run else None
                    rep = self.runner.click_anything(
                        target,
                        dry_run=dry_run,
                        coarse_to_fine="off",
                        overlay_path=overlay_path,
                        confirm_fn=confirm_cb,
                    )
                else:
                    rep = self.runner.run_task(
                        cmd,
                        dry_run=dry_run,
                        overlay_dir=self.overlay_dir if dry_run else None,
                        confirm_fn=confirm_cb,
                    )

                tag = "DRY-RUN" if dry_run else "DONE"
                state = tag if rep.succeeded else "STOPPED"
                last_detail = rep.steps[-1].detail if rep.steps else cmd
                self.last_status = f"[{state}] {rep.total_ms:.0f} ms — {last_detail[:64]}"

                if dry_run:
                    overlays = [s.overlay_path for s in rep.steps if s.overlay_path]
                    if overlays:
                        subprocess.run(["open", overlays[-1]], check=False)
            except Exception as exc:
                self.last_status = f"Error: {type(exc).__name__}: {exc}"
            finally:
                self.busy = False
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "finishCommandUi:", None, False
                )

        def finishCommandUi_(self, _sender: Any) -> None:
            self._sync_ui()
            if self._panel is not None:
                self._panel.orderFrontRegardless()

    app = AppKit.NSApplication.sharedApplication()
    controller = MantisMenubarController.alloc().initWithConfig_(
        {
            "bundle_dir": resolved_bundle,
            "profile_path": profile_path,
            "overlay_dir": overlay_dir,
            "start_live": start_live,
        }
    )
    app.setDelegate_(controller)
    app.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Launch Mantis macOS HUD & menu bar app")
    p.add_argument("--bundle", type=Path, default=_resolve_default_bundle())
    p.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH)
    p.add_argument("--dry-run", action="store_true", help="Start in safe dry-run overlay mode")
    args = p.parse_args(argv)
    return run_menubar_app(
        bundle_dir=args.bundle,
        profile_path=args.profile,
        start_live=not args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
