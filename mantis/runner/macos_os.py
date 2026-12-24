"""Layer 1 OS Primitives (<20 ms) for Mantis local macOS runner.

Provides:
- Logical-point coordinate conversion (`norm_to_screen_pt`) immune to Retina 2x / multi-monitor offsets
- Screen & frontmost-window capture via native macOS `screencapture` + Quartz window geometry
- Instant OS primitives (`open_app`, `click_at`, `press_hotkey`, `type_text`, `scroll`)
- Clean `MacOSBackend` protocol + `DryRunMacOSBackend` + annotated click overlay renderer so
  every runner workflow is safely inspectable and 100% unit-testable without moving the mouse.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from PIL import Image, ImageDraw

from mantis.data.macos_harvester import check_macos_accessibility_permission
from mantis.runner.safety import normalize_hotkey

# macOS virtual keycodes (US ANSI layout, Carbon/HIToolbox Events.h)
MACOS_KEYCODES: dict[str, int] = {
    "a": 0x00, "s": 0x01, "d": 0x02, "f": 0x03, "h": 0x04, "g": 0x05, "z": 0x06,
    "x": 0x07, "c": 0x08, "v": 0x09, "b": 0x0B, "q": 0x0C, "w": 0x0D, "e": 0x0E,
    "r": 0x0F, "y": 0x10, "t": 0x11, "1": 0x12, "2": 0x13, "3": 0x14, "4": 0x15,
    "6": 0x16, "5": 0x17, "=": 0x18, "9": 0x19, "7": 0x1A, "-": 0x1B, "8": 0x1C,
    "0": 0x1D, "]": 0x1E, "o": 0x1F, "u": 0x20, "[": 0x21, "i": 0x22, "p": 0x23,
    "return": 0x24, "enter": 0x24, "l": 0x25, "j": 0x26, "'": 0x27, "k": 0x28,
    ";": 0x29, "\\": 0x2A, ",": 0x2B, "/": 0x2C, "n": 0x2D, "m": 0x2E, ".": 0x2F,
    "tab": 0x30, "space": 0x31, "`": 0x32, "backspace": 0x33, "escape": 0x35,
    "esc": 0x35, "left": 0x7B, "right": 0x7C, "down": 0x7D, "up": 0x7E,
}


@dataclass(frozen=True)
class ScreenRegion:
    """Logical-point bounds of a captured screen or window."""

    origin_x_pt: float
    origin_y_pt: float
    width_pt: float
    height_pt: float
    scale_factor: float = 1.0
    app_name: str | None = None
    window_id: int | None = None


def norm_to_screen_pt(
    x_norm: float,
    y_norm: float,
    region: ScreenRegion,
) -> tuple[float, float]:
    """Convert normalized `[0, 1]` click coordinates into macOS logical screen points."""
    xn = min(max(float(x_norm), 0.0), 1.0)
    yn = min(max(float(y_norm), 0.0), 1.0)
    x_pt = region.origin_x_pt + xn * region.width_pt
    y_pt = region.origin_y_pt + yn * region.height_pt
    return round(x_pt, 2), round(y_pt, 2)


def save_click_overlay(
    image: Image.Image,
    x_norm: float,
    y_norm: float,
    output_path: str | Path,
    *,
    label: str = "",
    crop_box_px: tuple[int, int, int, int] | None = None,
) -> Path:
    """Save an annotated copy of `image` showing where Mantis aimed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    cx = int(round(min(max(x_norm, 0.0), 1.0) * w))
    cy = int(round(min(max(y_norm, 0.0), 1.0) * h))

    if crop_box_px is not None:
        draw.rectangle(crop_box_px, outline=(0, 180, 255), width=2)

    r_outer = max(10, min(w, h) // 35)
    r_inner = max(3, r_outer // 3)
    draw.ellipse((cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer), outline=(255, 55, 55), width=3)
    draw.ellipse((cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner), fill=(255, 55, 55))
    draw.line((cx - r_outer - 6, cy, cx + r_outer + 6, cy), fill=(255, 55, 55), width=2)
    draw.line((cx, cy - r_outer - 6, cx, cy + r_outer + 6), fill=(255, 55, 55), width=2)

    if label:
        tx = min(max(8, cx + r_outer + 6), max(8, w - 260))
        ty = max(8, cy - r_outer - 18)
        draw.rectangle((tx - 4, ty - 2, min(w - 4, tx + len(label) * 7 + 8), ty + 16), fill=(20, 20, 24))
        draw.text((tx, ty), label, fill=(255, 255, 255))

    canvas.save(out)
    return out


def check_macos_permissions() -> dict[str, Any]:
    """Check macOS Accessibility and Screen Recording permissions cleanly."""
    accessibility = check_macos_accessibility_permission()
    screen_recording = False
    try:
        import Quartz  # type: ignore[import-not-found]

        if hasattr(Quartz, "CGPreflightScreenCaptureAccess"):
            screen_recording = bool(Quartz.CGPreflightScreenCaptureAccess())
        else:
            screen_recording = True
    except Exception:
        screen_recording = False

    return {
        "accessibility": accessibility,
        "screen_recording": screen_recording,
        "ready_for_live_control": bool(accessibility and screen_recording),
    }


def open_macos_privacy_pane(pane: str = "accessibility") -> None:
    """Open the exact macOS System Settings Privacy & Security pane directly."""
    urls = {
        "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        "screen_recording": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
    }
    url = urls.get(pane, urls["accessibility"])
    subprocess.run(["open", url], check=False, capture_output=True)


def request_macos_permissions(*, open_settings: bool = True) -> dict[str, Any]:
    """Trigger native macOS permission prompts so this app appears in System Settings.

    Unlike read-only `check_macos_permissions()`, calling `AXIsProcessTrustedWithOptions`
    with `kAXTrustedCheckOptionPrompt=True` and `CGRequestScreenCaptureAccess()` registers
    the running app in Privacy & Security automatically so the user never has to hunt with `+`.
    """
    accessibility = False
    screen_recording = False

    try:
        import ApplicationServices  # type: ignore[import-not-found]

        if hasattr(ApplicationServices, "AXIsProcessTrustedWithOptions"):
            opts = {ApplicationServices.kAXTrustedCheckOptionPrompt: True}
            accessibility = bool(ApplicationServices.AXIsProcessTrustedWithOptions(opts))
        else:
            accessibility = bool(ApplicationServices.AXIsProcessTrusted())
    except Exception:
        accessibility = False

    try:
        import Quartz  # type: ignore[import-not-found]

        if hasattr(Quartz, "CGRequestScreenCaptureAccess"):
            screen_recording = bool(Quartz.CGRequestScreenCaptureAccess())
        elif hasattr(Quartz, "CGPreflightScreenCaptureAccess"):
            screen_recording = bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        screen_recording = False

    if open_settings:
        if not accessibility:
            open_macos_privacy_pane("accessibility")
        elif not screen_recording:
            open_macos_privacy_pane("screen_recording")

    return {
        "accessibility": accessibility,
        "screen_recording": screen_recording,
        "ready_for_live_control": bool(accessibility and screen_recording),
    }


class MacOSBackend(Protocol):
    """Abstract OS backend so Live and Dry-Run/Mock execution share identical logic."""

    def get_frontmost_app(self) -> str | None: ...
    def capture(self, *, window_only: bool = False) -> tuple[Image.Image, ScreenRegion]: ...
    def open_app(self, app_name: str) -> None: ...
    def click_at(self, x_pt: float, y_pt: float, *, button: str = "left", clicks: int = 1) -> None: ...
    def press_hotkey(self, keys: tuple[str, ...] | list[str]) -> None: ...
    def type_text(self, text: str) -> None: ...
    def scroll(self, dy: int, dx: int = 0) -> None: ...
    def wait(self, seconds: float) -> None: ...


def _cgimage_to_pil_rgb(cg_img: Any) -> Image.Image | None:
    """Convert a Quartz `CGImageRef` directly to a PIL RGB image in memory (zero disk I/O)."""
    if cg_img is None:
        return None
    import Quartz  # type: ignore[import-not-found]

    w = int(Quartz.CGImageGetWidth(cg_img))
    h = int(Quartz.CGImageGetHeight(cg_img))
    if w <= 0 or h <= 0:
        return None
    bpr = int(Quartz.CGImageGetBytesPerRow(cg_img))
    bpp = int(Quartz.CGImageGetBitsPerPixel(cg_img))
    if bpp != 32:
        return None
    provider = Quartz.CGImageGetDataProvider(cg_img)
    if provider is None:
        return None
    data = Quartz.CGDataProviderCopyData(provider)
    if data is None:
        return None

    binfo = int(Quartz.CGImageGetBitmapInfo(cg_img))
    byte_order = binfo & int(Quartz.kCGBitmapByteOrderMask)
    alpha_info = binfo & int(Quartz.kCGBitmapAlphaInfoMask)
    first_alpha = {
        int(Quartz.kCGImageAlphaPremultipliedFirst),
        int(Quartz.kCGImageAlphaFirst),
        int(Quartz.kCGImageAlphaNoneSkipFirst),
    }

    if byte_order == int(Quartz.kCGBitmapByteOrder32Little):
        raw_mode = "BGRX" if alpha_info in first_alpha else "XBGR"
    else:
        raw_mode = "XRGB" if alpha_info in first_alpha else "RGBX"

    return Image.frombuffer("RGB", (w, h), data, "raw", raw_mode, bpr, 1).copy()


class LiveMacOSBackend:
    """Real macOS Layer-1 OS primitives via in-memory Quartz, CGEvent, AppKit, and `open -a`."""

    def __init__(self, *, allow_cli_fallback: bool = True) -> None:
        self.allow_cli_fallback = bool(allow_cli_fallback)
        self.last_capture_backend: str = "none"

    def get_frontmost_app(self) -> str | None:
        try:
            import AppKit  # type: ignore[import-not-found]

            app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            return str(app.localizedName()) if app is not None else None
        except Exception:
            return None

    def get_frontmost_bundle_id(self) -> str | None:
        try:
            import AppKit  # type: ignore[import-not-found]

            app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            if app is None:
                return None
            bid = app.bundleIdentifier()
            return str(bid) if bid else None
        except Exception:
            return None

    def _select_target_display_id(self) -> int:
        """Pick the display containing the frontmost window (falls back to main display)."""
        import Quartz  # type: ignore[import-not-found]

        main_display = int(Quartz.CGMainDisplayID())
        try:
            win = self._get_frontmost_window_region()
            if win is not None and hasattr(Quartz, "CGGetDisplaysWithPoint"):
                cx = win.origin_x_pt + win.width_pt * 0.5
                cy = win.origin_y_pt + win.height_pt * 0.5
                err, displays, count = Quartz.CGGetDisplaysWithPoint((cx, cy), 4, None, None)
                if err == 0 and count and displays:
                    return int(displays[0])
        except Exception:
            pass
        return main_display

    def _capture_full_display_in_memory(self) -> tuple[Image.Image, ScreenRegion] | None:
        import Quartz  # type: ignore[import-not-found]

        target_display = self._select_target_display_id()
        bounds = Quartz.CGDisplayBounds(target_display)
        cg_img = Quartz.CGDisplayCreateImage(target_display)
        rgb = _cgimage_to_pil_rgb(cg_img)
        if rgb is None:
            return None
        width_pt = float(bounds.size.width)
        height_pt = float(bounds.size.height)
        scale = round(rgb.width / max(1.0, width_pt), 2)
        self.last_capture_backend = "quartz_in_memory"
        return rgb, ScreenRegion(
            origin_x_pt=float(bounds.origin.x),
            origin_y_pt=float(bounds.origin.y),
            width_pt=width_pt,
            height_pt=height_pt,
            scale_factor=scale,
            app_name=self.get_frontmost_app(),
            window_id=None,
        )

    def _capture_window_in_memory(self, region: ScreenRegion) -> tuple[Image.Image, ScreenRegion] | None:
        import Quartz  # type: ignore[import-not-found]

        if region.window_id is not None and hasattr(Quartz, "CGWindowListCreateImage"):
            cg_win = Quartz.CGWindowListCreateImage(
                Quartz.CGRectNull,
                Quartz.kCGWindowListOptionIncludingWindow,
                region.window_id,
                Quartz.kCGWindowImageBoundsIgnoreFraming,
            )
            rgb = _cgimage_to_pil_rgb(cg_win)
            if rgb is not None:
                scale = round(rgb.width / max(1.0, region.width_pt), 2)
                self.last_capture_backend = "quartz_in_memory_window"
                return rgb, ScreenRegion(
                    origin_x_pt=region.origin_x_pt,
                    origin_y_pt=region.origin_y_pt,
                    width_pt=region.width_pt,
                    height_pt=region.height_pt,
                    scale_factor=scale,
                    app_name=region.app_name,
                    window_id=region.window_id,
                )

        # Fallback: crop from zero-disk in-memory main display image if window overlaps main display
        full = self._capture_full_display_in_memory()
        if full is not None:
            full_img, full_reg = full
            sx = full_img.width / max(1.0, full_reg.width_pt)
            sy = full_img.height / max(1.0, full_reg.height_pt)
            x1 = int(round((region.origin_x_pt - full_reg.origin_x_pt) * sx))
            y1 = int(round((region.origin_y_pt - full_reg.origin_y_pt) * sy))
            x2 = int(round(x1 + region.width_pt * sx))
            y2 = int(round(y1 + region.height_pt * sy))
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(full_img.width, x2), min(full_img.height, y2)
            if cx2 - cx1 >= 64 and cy2 - cy1 >= 64:
                cropped = full_img.crop((cx1, cy1, cx2, cy2))
                self.last_capture_backend = "quartz_in_memory_crop"
                return cropped, ScreenRegion(
                    origin_x_pt=full_reg.origin_x_pt + cx1 / sx,
                    origin_y_pt=full_reg.origin_y_pt + cy1 / sy,
                    width_pt=(cx2 - cx1) / sx,
                    height_pt=(cy2 - cy1) / sy,
                    scale_factor=round(sx, 2),
                    app_name=region.app_name,
                    window_id=region.window_id,
                )
        return None

    def capture(self, *, window_only: bool = False) -> tuple[Image.Image, ScreenRegion]:
        import Quartz  # type: ignore[import-not-found]

        # 1. Primary path: zero-disk in-memory Quartz capture (<10 ms warm on M4 Air)
        win_region: ScreenRegion | None = None
        if window_only:
            win_region = self._get_frontmost_window_region()
            if win_region is not None:
                in_mem_win = self._capture_window_in_memory(win_region)
                if in_mem_win is not None:
                    return in_mem_win

        in_mem_full = self._capture_full_display_in_memory()
        if in_mem_full is not None:
            return in_mem_full

        if not self.allow_cli_fallback:
            raise RuntimeError("In-memory Quartz capture failed and CLI fallback is disabled.")

        # 2. Safe fallback: native macOS `screencapture` CLI (only if Quartz CGImage is unavailable)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            if window_only and win_region is not None and win_region.window_id is not None:
                subprocess.run(
                    ["screencapture", "-l", str(win_region.window_id), "-x", "-o", str(tmp_path)],
                    check=True,
                    capture_output=True,
                )
                with Image.open(tmp_path) as img:
                    rgb = img.convert("RGB")
                scale = round(rgb.width / max(1.0, win_region.width_pt), 2)
                self.last_capture_backend = "screencapture_cli"
                return rgb, ScreenRegion(
                    origin_x_pt=win_region.origin_x_pt,
                    origin_y_pt=win_region.origin_y_pt,
                    width_pt=win_region.width_pt,
                    height_pt=win_region.height_pt,
                    scale_factor=scale,
                    app_name=win_region.app_name,
                    window_id=win_region.window_id,
                )

            main_display = Quartz.CGMainDisplayID()
            bounds = Quartz.CGDisplayBounds(main_display)
            subprocess.run(
                ["screencapture", "-x", "-m", str(tmp_path)],
                check=True,
                capture_output=True,
            )
            with Image.open(tmp_path) as img:
                rgb = img.convert("RGB")
            width_pt = float(bounds.size.width)
            height_pt = float(bounds.size.height)
            scale = round(rgb.width / max(1.0, width_pt), 2)
            self.last_capture_backend = "screencapture_cli"
            return rgb, ScreenRegion(
                origin_x_pt=float(bounds.origin.x),
                origin_y_pt=float(bounds.origin.y),
                width_pt=width_pt,
                height_pt=height_pt,
                scale_factor=scale,
                app_name=self.get_frontmost_app(),
                window_id=None,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    def _get_frontmost_window_region(self) -> ScreenRegion | None:
        import AppKit  # type: ignore[import-not-found]
        import Quartz  # type: ignore[import-not-found]

        front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return None
        pid = int(front.processIdentifier())
        app_name = str(front.localizedName() or "")
        windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
        for w in windows:
            if int(w.get("kCGWindowOwnerPID", -1)) == pid and int(w.get("kCGWindowLayer", 0)) == 0:
                b = w.get("kCGWindowBounds", {})
                if float(b.get("Width", 0)) >= 120 and float(b.get("Height", 0)) >= 120:
                    return ScreenRegion(
                        origin_x_pt=float(b["X"]),
                        origin_y_pt=float(b["Y"]),
                        width_pt=float(b["Width"]),
                        height_pt=float(b["Height"]),
                        app_name=app_name,
                        window_id=int(w["kCGWindowNumber"]),
                    )
        return None

    def open_app(self, app_name: str) -> None:
        subprocess.run(["open", "-a", app_name], check=True, capture_output=True)

    def click_at(self, x_pt: float, y_pt: float, *, button: str = "left", clicks: int = 1) -> None:
        import Quartz  # type: ignore[import-not-found]

        point = (float(x_pt), float(y_pt))
        if button == "right":
            down_t = Quartz.kCGEventRightMouseDown
            up_t = Quartz.kCGEventRightMouseUp
            btn = Quartz.kCGMouseButtonRight
        else:
            down_t = Quartz.kCGEventLeftMouseDown
            up_t = Quartz.kCGEventLeftMouseUp
            btn = Quartz.kCGMouseButtonLeft

        src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
        move = Quartz.CGEventCreateMouseEvent(src, Quartz.kCGEventMouseMoved, point, btn)
        Quartz.CGEventSetFlags(move, 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, move)
        for click_idx in range(1, max(1, clicks) + 1):
            ev_down = Quartz.CGEventCreateMouseEvent(src, down_t, point, btn)
            ev_up = Quartz.CGEventCreateMouseEvent(src, up_t, point, btn)
            Quartz.CGEventSetFlags(ev_down, 0)
            Quartz.CGEventSetFlags(ev_up, 0)
            Quartz.CGEventSetIntegerValueField(ev_down, Quartz.kCGMouseEventClickState, click_idx)
            Quartz.CGEventSetIntegerValueField(ev_up, Quartz.kCGMouseEventClickState, click_idx)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)

    def press_hotkey(self, keys: tuple[str, ...] | list[str]) -> None:
        import Quartz  # type: ignore[import-not-found]

        norm = normalize_hotkey(keys)
        flags = 0
        key_name = None
        for k in norm:
            if k == "cmd":
                flags |= Quartz.kCGEventFlagMaskCommand
            elif k == "shift":
                flags |= Quartz.kCGEventFlagMaskShift
            elif k == "alt":
                flags |= Quartz.kCGEventFlagMaskAlternate
            elif k == "ctrl":
                flags |= Quartz.kCGEventFlagMaskControl
            else:
                key_name = k
        if key_name is None or key_name not in MACOS_KEYCODES:
            raise ValueError(f"Unsupported macOS hotkey key: {norm}")

        keycode = MACOS_KEYCODES[key_name]
        # Use a private event source + explicit CGEventSetFlags (even 0) so stale physical
        # Right Option / Cmd modifier flags never bleed into synthetic keystrokes.
        src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
        down = Quartz.CGEventCreateKeyboardEvent(src, keycode, True)
        up = Quartz.CGEventCreateKeyboardEvent(src, keycode, False)
        Quartz.CGEventSetFlags(down, flags)
        Quartz.CGEventSetFlags(up, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

    def type_text(self, text: str) -> None:
        import Quartz  # type: ignore[import-not-found]

        if not text:
            return
        # Paste via pbcopy + Cmd+V for instant, layout-independent multi-char typing if long,
        # or clean zero-flag Unicode CGEvent keystrokes for short strings.
        if len(text) > 24 or "\n" in text:
            subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
            self.press_hotkey(["cmd", "v"])
            return

        src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
        for ch in text:
            down = Quartz.CGEventCreateKeyboardEvent(src, 0, True)
            up = Quartz.CGEventCreateKeyboardEvent(src, 0, False)
            Quartz.CGEventSetFlags(down, 0)
            Quartz.CGEventSetFlags(up, 0)
            Quartz.CGEventKeyboardSetUnicodeString(down, len(ch), ch)
            Quartz.CGEventKeyboardSetUnicodeString(up, len(ch), ch)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

    def scroll(self, dy: int, dx: int = 0) -> None:
        import Quartz  # type: ignore[import-not-found]

        ev = Quartz.CGEventCreateScrollWheelEvent(
            None, Quartz.kCGScrollEventUnitLine, 2, int(dy), int(dx)
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def wait(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


@dataclass
class DryRunMacOSBackend:
    """Safe recording backend for `--dry-run`, offline image testing, and unit tests."""

    static_image: Image.Image | None = None
    frontmost_app: str | None = "Google Chrome"
    capture_delegate: MacOSBackend | None = None
    actions: list[dict[str, Any]] = field(default_factory=list)

    def get_frontmost_app(self) -> str | None:
        if self.capture_delegate is not None and self.static_image is None:
            return self.capture_delegate.get_frontmost_app()
        return self.frontmost_app

    def capture(self, *, window_only: bool = False) -> tuple[Image.Image, ScreenRegion]:
        if self.static_image is not None:
            rgb = self.static_image.convert("RGB")
            return rgb, ScreenRegion(
                origin_x_pt=0.0,
                origin_y_pt=0.0,
                width_pt=float(rgb.width),
                height_pt=float(rgb.height),
                scale_factor=1.0,
                app_name=self.frontmost_app,
            )
        if self.capture_delegate is not None:
            return self.capture_delegate.capture(window_only=window_only)
        blank = Image.new("RGB", (640, 384), color=(245, 245, 245))
        return blank, ScreenRegion(0.0, 0.0, 640.0, 384.0, 1.0, self.frontmost_app)

    def open_app(self, app_name: str) -> None:
        self.frontmost_app = app_name
        self.actions.append({"kind": "open_app", "app": app_name})

    def click_at(self, x_pt: float, y_pt: float, *, button: str = "left", clicks: int = 1) -> None:
        self.actions.append(
            {"kind": "click_at", "x_pt": x_pt, "y_pt": y_pt, "button": button, "clicks": clicks}
        )

    def press_hotkey(self, keys: tuple[str, ...] | list[str]) -> None:
        self.actions.append({"kind": "hotkey", "keys": list(normalize_hotkey(keys))})

    def type_text(self, text: str) -> None:
        self.actions.append({"kind": "type_text", "text": text})

    def scroll(self, dy: int, dx: int = 0) -> None:
        self.actions.append({"kind": "scroll", "dy": dy, "dx": dx})

    def wait(self, seconds: float) -> None:
        self.actions.append({"kind": "wait", "seconds": seconds})
