"""Native macOS menu bar app + Spotlight-style floating command HUD for Mantis.

Zero extra dependencies (uses PyObjC Cocoa/AppKit already in `.venv`):
- Sits in the macOS menu bar (`Mantis`) with status, Dry-Run toggle, and 1-click
  Permission Setup (auto-registers `Mantis.app` in Accessibility & Screen Recording).
- Press `Cmd+Shift+M` (or click menu bar -> "Ask Mantis...") from any app to open a
  floating prompt box. Type or dictate (e.g. Wispr Flow) a command and press Enter.
- Mantis hides its prompt, captures the screen underneath, and executes via the
  resident 6-bit MLX pointer (~245 ms/click, <1.3 GB peak RAM) with native macOS
  `NSAlert` confirmation dialogs on destructive/send/submit actions.
"""

from __future__ import annotations

import argparse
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
    """Launch the native macOS menu bar app and floating Spotlight HUD."""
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
            self.pointer: MantisMLXPointer | None = None
            self.runner: MantisEverydayRunner | None = None
            self.loading: bool = True
            self.busy: bool = False
            self.last_status: str = "Loading Mantis MLX..."
            self._confirm_event = threading.Event()
            self._confirm_result: bool = False
            self._pending_confirm_payload: dict[str, Any] | None = None
            self._status_item = None
            self._status_menu_item = None
            self._perm_menu_item = None
            self._live_menu_item = None
            self._panel = None
            self._input_field = None
            self._hint_label = None
            self._field_delegate = None
            self._global_monitor = None
            self._local_monitor = None
            return self

        def applicationDidFinishLaunching_(self, _notification: Any) -> None:
            # Accessory policy: lives in the menu bar without cluttering the Dock
            AppKit.NSApp.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
            self._build_status_bar()
            self._build_floating_panel()
            self._install_hotkey_monitors()

            # Request permissions cleanly on first launch if missing
            perms = check_macos_permissions()
            if not perms["ready_for_live_control"]:
                self.live_mode = False
                self._sync_menu_labels()
                request_macos_permissions(open_settings=False)

            # Warm up Mantis MLX in background so UI opens instantaneously
            threading.Thread(target=self._load_model_bg, daemon=True).start()

        def _build_status_bar(self) -> None:
            bar = AppKit.NSStatusBar.systemStatusBar()
            self._status_item = bar.statusItemWithLength_(AppKit.NSVariableStatusItemLength)
            btn = self._status_item.button()
            if btn is not None:
                btn.setTitle_("Mantis")
                btn.setToolTip_("Mantis Local Visual Pointer (Cmd+Shift+M)")

            menu = AppKit.NSMenu.alloc().init()

            ask_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "Ask Mantis...  (Cmd+Shift+M)", "showPrompt:", ""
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
                "Live Control (Unchecked = Safe Dry-Run)", "toggleLiveMode:", ""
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
            self._sync_menu_labels()

        def _build_floating_panel(self) -> None:
            width, height = 560.0, 96.0
            screen = AppKit.NSScreen.mainScreen()
            frame = screen.visibleFrame() if screen else Foundation.NSMakeRect(0, 0, 1440, 900)
            x = frame.origin.x + (frame.size.width - width) / 2.0
            y = frame.origin.y + frame.size.height * 0.72

            style = (
                AppKit.NSWindowStyleMaskTitled
                | AppKit.NSWindowStyleMaskClosable
                | AppKit.NSWindowStyleMaskFullSizeContentView
            )
            panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                Foundation.NSMakeRect(x, y, width, height),
                style,
                AppKit.NSBackingStoreBuffered,
                False,
            )
            panel.setTitle_("Mantis — Local Visual Pointer")
            panel.setTitlebarAppearsTransparent_(True)
            panel.setLevel_(AppKit.NSFloatingWindowLevel)
            panel.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorTransient
            )
            panel.setHidesOnDeactivate_(False)

            content = panel.contentView()

            field = AppKit.NSTextField.alloc().initWithFrame_(
                Foundation.NSMakeRect(16.0, 36.0, width - 32.0, 32.0)
            )
            field.setPlaceholderString_(
                "Type or dictate (e.g. 'open Finder and click Downloads', 'click: Search')"
            )
            field.setFont_(AppKit.NSFont.systemFontOfSize_(15.0))
            field.setBezeled_(True)
            field.setBezelStyle_(AppKit.NSTextFieldRoundedBezel)
            self._field_delegate = _MantisPromptFieldDelegate.alloc().initWithApp_(self)
            field.setDelegate_(self._field_delegate)
            content.addSubview_(field)

            hint = AppKit.NSTextField.labelWithString_(
                "Enter to run  |  Esc to close  |  100% local Apple MLX"
            )
            hint.setFrame_(Foundation.NSMakeRect(18.0, 10.0, width - 36.0, 18.0))
            hint.setFont_(AppKit.NSFont.systemFontOfSize_(11.5))
            hint.setTextColor_(AppKit.NSColor.secondaryLabelColor())
            content.addSubview_(hint)

            self._panel = panel
            self._input_field = field
            self._hint_label = hint

        def _install_hotkey_monitors(self) -> None:
            # Global & local Cmd+Shift+M hotkey (keycode 46 = 'm')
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
                    f"Ready: {self.bundle_dir.name} ({mem['weights_active_gb']:.2f} GB)"
                )
            except Exception as exc:
                self.loading = False
                self.last_status = f"Load error: {type(exc).__name__}: {exc}"
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "syncUiState:", None, False
            )

        def syncUiState_(self, _sender: Any) -> None:
            self._sync_menu_labels()

        def _sync_menu_labels(self) -> None:
            perms = check_macos_permissions()
            if self._status_menu_item is not None:
                self._status_menu_item.setTitle_(self.last_status)
            if self._perm_menu_item is not None:
                if perms["ready_for_live_control"]:
                    self._perm_menu_item.setTitle_("Permissions: Accessibility + Screen OK")
                else:
                    missing = []
                    if not perms["accessibility"]:
                        missing.append("Accessibility")
                    if not perms["screen_recording"]:
                        missing.append("Screen Recording")
                    self._perm_menu_item.setTitle_(
                        f"Grant Permissions (Missing: {', '.join(missing)})..."
                    )
            if self._live_menu_item is not None:
                self._live_menu_item.setState_(
                    AppKit.NSControlStateValueOn if self.live_mode else AppKit.NSControlStateValueOff
                )
            if self._status_item is not None and self._status_item.button() is not None:
                badge = "Mantis" if not self.busy else "Mantis..."
                self._status_item.button().setTitle_(badge)
            if self._hint_label is not None:
                mode_str = "LIVE control" if self.live_mode else "SAFE DRY-RUN (saves crosshair PNG)"
                self._hint_label.setStringValue_(
                    f"Mode: {mode_str}  |  Enter to run  |  Esc to close"
                )

        def showPrompt_(self, _sender: Any) -> None:
            self._sync_menu_labels()
            if self._panel is None or self._input_field is None:
                return
            self._input_field.setStringValue_("")
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            self._panel.makeKeyAndOrderFront_(None)
            self._panel.makeFirstResponder_(self._input_field)

        def hidePrompt_(self, _sender: Any) -> None:
            if self._panel is not None:
                self._panel.orderOut_(None)

        def toggleLiveMode_(self, _sender: Any) -> None:
            if not self.live_mode:
                perms = check_macos_permissions()
                if not perms["ready_for_live_control"]:
                    request_macos_permissions(open_settings=True)
                    self.last_status = "Enable Accessibility & Screen Recording, then restart Mantis"
                    self._sync_menu_labels()
                    return
            self.live_mode = not self.live_mode
            self._sync_menu_labels()

        def requestPermissions_(self, _sender: Any) -> None:
            perms = request_macos_permissions(open_settings=True)
            if perms["ready_for_live_control"]:
                self.live_mode = True
                self.last_status = "Permissions granted! Live mode enabled."
            else:
                if not perms["accessibility"]:
                    open_macos_privacy_pane("accessibility")
                if not perms["screen_recording"]:
                    open_macos_privacy_pane("screen_recording")
                self.last_status = "Toggle Mantis in System Settings, then quit & reopen Mantis"
            self._sync_menu_labels()

        def openOverlays_(self, _sender: Any) -> None:
            import subprocess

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
            self.hidePrompt_(None)
            if not cmd:
                return
            if self.loading or self.runner is None:
                self.last_status = "Still loading Mantis MLX (~1s)..."
                self._sync_menu_labels()
                return
            if self.busy:
                return
            self.busy = True
            self.last_status = f"Running: {cmd[:36]}"
            self._sync_menu_labels()
            threading.Thread(target=self._execute_bg, args=(cmd,), daemon=True).start()

        def _execute_bg(self, cmd: str) -> None:
            assert self.runner is not None
            try:
                # Let the hidden prompt panel finish animating away before screencapture
                time.sleep(0.15)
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
                self.last_status = f"[{state}] {rep.total_ms:.0f} ms | {cmd[:34]}"

                # In dry-run mode, pop open the latest crosshair overlay in Preview
                if dry_run:
                    overlays = [s.overlay_path for s in rep.steps if s.overlay_path]
                    if overlays:
                        import subprocess

                        subprocess.run(["open", overlays[-1]], check=False)
            except Exception as exc:
                self.last_status = f"Error: {type(exc).__name__}: {exc}"
            finally:
                self.busy = False
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "syncUiState:", None, False
                )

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
    p = argparse.ArgumentParser(description="Launch Mantis macOS menu bar app")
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
