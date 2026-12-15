"""Native macOS Accessibility (AXUIElement) + screenshot harvester for Mantis.

Harvests zero-cost, real macOS desktop UI grounding pairs directly on M4 Air:
- Reads the active window frame in logical points (`CGWindowListCopyWindowInfo`)
- Traverses the live `AXUIElement` tree for interactive controls (buttons, tabs,
  checkboxes, text inputs, menu items, popups, sliders)
- Normalizes coordinates in logical-point space before Retina 2x scaling (eliminates
  systematic Retina coordinate bias and secondary-monitor offset bugs)
- Enforces sensitive-app blocklist (1Password, Keychain, Mail, Messages, etc.) and
  PII text scrubbing before saving any record.

Pure tree-filtering and coordinate-projection helpers are decoupled from PyObjC calls
so they remain 100% unit-testable in headless CI and on Linux/Colab.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from mantis.data.hygiene import (
    HygieneConfig,
    finalize_record_with_image,
    macos_logical_pt_to_norm,
    validate_and_clean_record,
)
from mantis.data.paraphrase import deterministic_paraphrase
from mantis.data.schema import GroundingRecord

SENSITIVE_APP_BLOCKLIST = frozenset(
    {
        "1password",
        "keychain access",
        "passwords",
        "messages",
        "mail",
        "whatsapp",
        "signal",
        "telegram",
        "bitwarden",
        "lastpass",
        "authy",
        "banking",
    }
)

INTERACTIVE_AX_ROLES: dict[str, str] = {
    "AXButton": "button",
    "AXCheckBox": "checkbox",
    "AXRadioButton": "checkbox",
    "AXSwitch": "checkbox",
    "AXPopUpButton": "dropdown",
    "AXComboBox": "dropdown",
    "AXMenuButton": "dropdown",
    "AXMenuItem": "button",
    "AXTextField": "input",
    "AXSearchField": "input",
    "AXTextArea": "input",
    "AXLink": "text",
    "AXTabButton": "button",
    "AXTab": "button",
    "AXDisclosureTriangle": "icon",
    "AXToolbarButton": "icon",
    "AXSlider": "other",
}


@dataclass(frozen=True)
class AXElementNode:
    """Plain-Python snapshot of one macOS Accessibility element (testable without PyObjC)."""

    role: str
    title: str
    description: str
    subrole: str
    frame_pt: tuple[float, float, float, float]  # (x, y, w, h) in logical points
    enabled: bool = True
    focused: bool = False


def is_sensitive_app(app_name: str) -> bool:
    """Return True if an app is on the default privacy/PII blocklist."""
    low = app_name.strip().lower()
    return any(blocked in low for blocked in SENSITIVE_APP_BLOCKLIST)


def ax_nodes_to_grounding_records(
    nodes: Sequence[AXElementNode],
    screenshot: Image.Image,
    *,
    app_name: str,
    capture_origin_pt: tuple[float, float],
    capture_size_pt: tuple[float, float],
    split: str = "train",
    capture_id: str = "capture_000",
    max_width: int | None = 640,
    max_height: int | None = 400,
    hygiene_config: HygieneConfig | None = None,
) -> list[GroundingRecord]:
    """Convert extracted AXElementNodes + captured window screenshot into clean records."""
    if is_sensitive_app(app_name):
        raise ValueError(f"Refusing to harvest sensitive/blocked app: {app_name!r}")

    base_stub = GroundingRecord(
        sample_id="stub",
        source="macos_ax",
        split=split,
        width=screenshot.width,
        height=screenshot.height,
        instruction="stub",
        raw_label="stub",
        bbox_norm=(0.0, 0.0, 1.0, 1.0),
        point_norm=(0.5, 0.5),
    )
    img_template = finalize_record_with_image(
        base_stub, screenshot, max_width=max_width, max_height=max_height
    )

    seen_boxes: set[tuple[int, int, int, int]] = set()
    records: list[GroundingRecord] = []
    app_slug = "_".join(app_name.strip().lower().split()) or "macos_app"

    for idx, node in enumerate(nodes):
        if not node.enabled:
            continue
        el_type = INTERACTIVE_AX_ROLES.get(node.role)
        if el_type is None:
            continue

        raw_label = (node.title or node.description or "").strip()
        if not raw_label:
            continue

        ax_x, ax_y, ax_w, ax_h = node.frame_pt
        bbox_norm = macos_logical_pt_to_norm(
            ax_x,
            ax_y,
            ax_w,
            ax_h,
            capture_origin_pt=capture_origin_pt,
            capture_size_pt=capture_size_pt,
        )
        # Deduplicate overlapping duplicate AX nodes for the same visual button
        box_key = tuple(int(round(v * 200)) for v in bbox_norm)
        if box_key in seen_boxes:
            continue

        sid = f"macos_ax_{app_slug}_{capture_id}_{idx:03d}"
        instruction = deterministic_paraphrase(
            raw_label, element_type=el_type, context=app_name, seed_key=sid
        )
        rec = GroundingRecord(
            sample_id=sid,
            source="macos_ax",
            split=split,
            width=img_template.width,
            height=img_template.height,
            instruction=instruction,
            raw_label=raw_label,
            bbox_norm=bbox_norm,
            point_norm=((bbox_norm[0] + bbox_norm[2]) * 0.5, (bbox_norm[1] + bbox_norm[3]) * 0.5),
            element_type=el_type,
            app_or_domain=app_slug,
            tags=("macos_native", node.role),
            image_sha256=img_template.image_sha256,
            image_dhash=img_template.image_dhash,
            image_bytes=img_template.image_bytes,
        )
        cleaned, _ = validate_and_clean_record(rec, config=hygiene_config)
        if cleaned is not None:
            seen_boxes.add(box_key)
            records.append(cleaned)

    return records


def check_macos_accessibility_permission() -> bool:
    """Return True if this process has macOS Accessibility (AXUIElement) permission."""
    try:
        import ApplicationServices  # type: ignore[import-not-found]

        return bool(ApplicationServices.AXIsProcessTrusted())
    except Exception:
        return False


def _ax_attr(element: Any, attr: str) -> Any:
    import ApplicationServices  # type: ignore[import-not-found]

    err, value = ApplicationServices.AXUIElementCopyAttributeValue(element, attr, None)
    return value if err == 0 else None


def _ax_value_to_pair(ax_val: Any, val_type: int) -> tuple[float, float] | None:
    import ApplicationServices  # type: ignore[import-not-found]

    if ax_val is None:
        return None
    ok, parsed = ApplicationServices.AXValueGetValue(ax_val, val_type, None)
    if not ok or parsed is None:
        return None
    if hasattr(parsed, "x") and hasattr(parsed, "y"):
        return float(parsed.x), float(parsed.y)
    if hasattr(parsed, "width") and hasattr(parsed, "height"):
        return float(parsed.width), float(parsed.height)
    return None


def _walk_ax_tree(
    element: Any,
    out: list[AXElementNode],
    *,
    max_depth: int = 8,
    max_nodes: int = 400,
    depth: int = 0,
) -> None:
    import ApplicationServices  # type: ignore[import-not-found]

    if depth > max_depth or len(out) >= max_nodes or element is None:
        return

    role = str(_ax_attr(element, "AXRole") or "")
    if role in INTERACTIVE_AX_ROLES:
        pos = _ax_value_to_pair(_ax_attr(element, "AXPosition"), ApplicationServices.kAXValueCGPointType)
        size = _ax_value_to_pair(_ax_attr(element, "AXSize"), ApplicationServices.kAXValueCGSizeType)
        if pos is not None and size is not None and size[0] > 0 and size[1] > 0:
            title = str(_ax_attr(element, "AXTitle") or "")
            desc = str(_ax_attr(element, "AXDescription") or _ax_attr(element, "AXPlaceholderValue") or "")
            subrole = str(_ax_attr(element, "AXSubrole") or "")
            enabled_raw = _ax_attr(element, "AXEnabled")
            enabled = True if enabled_raw is None else bool(enabled_raw)
            out.append(
                AXElementNode(
                    role=role,
                    title=title,
                    description=desc,
                    subrole=subrole,
                    frame_pt=(pos[0], pos[1], size[0], size[1]),
                    enabled=enabled,
                )
            )

    children = _ax_attr(element, "AXChildren")
    if children:
        for child in children:
            if len(out) >= max_nodes:
                break
            _walk_ax_tree(child, out, max_depth=max_depth, max_nodes=max_nodes, depth=depth + 1)


def harvest_frontmost_macos_window(
    *,
    capture_id: str = "live_000",
    split: str = "train",
    max_width: int | None = 640,
    max_height: int | None = 400,
    max_depth: int = 8,
) -> list[GroundingRecord]:
    """Capture the frontmost non-sensitive macOS window + its live AXUIElement tree.

    Requires macOS Accessibility + Screen Recording permissions in System Settings.
    """
    if not check_macos_accessibility_permission():
        raise PermissionError(
            "macOS Accessibility permission not granted (AXIsProcessTrusted() == False). "
            "Enable it in System Settings -> Privacy & Security -> Accessibility for your terminal."
        )

    import AppKit  # type: ignore[import-not-found]
    import ApplicationServices  # type: ignore[import-not-found]
    import Quartz  # type: ignore[import-not-found]

    front_app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if front_app is None:
        raise RuntimeError("Could not determine frontmost macOS application")

    app_name = str(front_app.localizedName() or "Unknown")
    pid = int(front_app.processIdentifier())
    if is_sensitive_app(app_name):
        raise ValueError(f"Frontmost app {app_name!r} is on the sensitive PII blocklist")

    # Find the frontmost on-screen window bounds for this PID in logical points
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    target_win = None
    for w in windows:
        if int(w.get("kCGWindowOwnerPID", -1)) == pid and int(w.get("kCGWindowLayer", 0)) == 0:
            bounds = w.get("kCGWindowBounds", {})
            if float(bounds.get("Width", 0)) >= 120 and float(bounds.get("Height", 0)) >= 120:
                target_win = w
                break
    if target_win is None:
        raise RuntimeError(f"No capturable layer-0 window found for {app_name!r} (pid={pid})")

    win_id = int(target_win["kCGWindowNumber"])
    bounds = target_win["kCGWindowBounds"]
    origin_pt = (float(bounds["X"]), float(bounds["Y"]))
    size_pt = (float(bounds["Width"]), float(bounds["Height"]))

    # Walk AX tree of the focused window
    ax_app = ApplicationServices.AXUIElementCreateApplication(pid)
    ax_win = _ax_attr(ax_app, "AXFocusedWindow") or ax_app
    nodes: list[AXElementNode] = []
    _walk_ax_tree(ax_win, nodes, max_depth=max_depth)

    # Capture crisp window screenshot via native macOS `screencapture -l <win_id> -x -o`
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            ["screencapture", "-l", str(win_id), "-x", "-o", str(tmp_path)],
            check=True,
            capture_output=True,
        )
        with Image.open(tmp_path) as img:
            screenshot = img.convert("RGB")
    finally:
        tmp_path.unlink(missing_ok=True)

    return ax_nodes_to_grounding_records(
        nodes,
        screenshot,
        app_name=app_name,
        capture_origin_pt=origin_pt,
        capture_size_pt=size_pt,
        split=split,
        capture_id=capture_id,
        max_width=max_width,
        max_height=max_height,
    )
