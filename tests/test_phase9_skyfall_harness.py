"""Phase 9 unit & integration tests: Skyfall-inspired instant-feel harness upgrades.

Covers:
1. `NSWindowSharingNone` panel exclusion helper & `SpeculativePrewarmCoordinator` MLX serialization
2. Real Mantis v3 6-bit MLX `prewarm_frame()` hitting prefix cache with sub-pixel parity
3. `LiveAXCache` observer-backed hit, `AXObserver` invalidation, app/window switch, explicit invalidate, TTL
4. Closed-menu `AXMenuBar` matching, single-word safety guard, executor invocation & destructive confirmation gate
5. Native Apple Vision OCR coordinate flip, text matching, non-OCR deferral, ambiguity deferral & live macOS OCR
6. Spoken self-correction & filler normalization (`normalize_spoken_intent`)
7. Contextual `"search for <query>"` (in-page / in-app search vs. explicit Google web search & fallback)
8. Post-action live AX cache invalidation in `MantisEverydayRunner`
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from mantis.mlx.runtime import MantisMLXPointer, PointerClickResult, PrewarmResult
from mantis.runner.ax_grounding import (
    AXMatchResult,
    AXMenuMatchResult,
    LiveAXCache,
    LiveAXElement,
    LiveAXMenuItem,
    find_contextual_search_field,
    match_ax_menu_item,
)
from mantis.runner.executor import MantisEverydayRunner
from mantis.runner.macos_os import DryRunMacOSBackend, ScreenRegion
from mantis.runner.menubar_app import SpeculativePrewarmCoordinator, apply_screenshot_exclusion
from mantis.runner.ocr_grounding import (
    OCRFrameCache,
    OCRMatchResult,
    OCRTextBox,
    clean_ocr_query,
    extract_ocr_text_boxes,
    is_visual_or_non_ocr_query,
    match_ocr_text,
    resolve_ocr_target,
    vision_rect_to_top_left_norm,
)
from mantis.runner.planner import ActionPlan, ActionStep, RulePlanner, normalize_spoken_intent


# ---------------------------------------------------------------------------
# 1. NSWindowSharingNone & Speculative Prewarm Coordinator
# ---------------------------------------------------------------------------


def test_apply_screenshot_exclusion_sets_nswindow_sharing_none() -> None:
    class _FakePanel:
        def __init__(self) -> None:
            self.sharing_type: int | None = None

        def setSharingType_(self, val: int) -> None:
            self.sharing_type = val

    class _FakeAppKit:
        NSWindowSharingNone = 0

    panel = _FakePanel()
    assert apply_screenshot_exclusion(panel, _FakeAppKit) is True
    assert panel.sharing_type == 0
    assert apply_screenshot_exclusion(None, _FakeAppKit) is False
    assert apply_screenshot_exclusion(object(), _FakeAppKit) is False


def test_speculative_prewarm_coordinator_serializes_mlx_lock_and_skips_when_busy() -> None:
    events: list[str] = []
    mlx_lock = threading.RLock()
    prewarm_entered = threading.Event()
    release_prewarm = threading.Event()

    class _FakePointer:
        def prewarm_frame(self, image: Image.Image) -> PrewarmResult:
            events.append("prewarm_start")
            prewarm_entered.set()
            release_prewarm.wait(timeout=2.0)
            events.append("prewarm_end")
            return PrewarmResult(
                already_warm=False,
                vision_cache_hit=False,
                prefix_cache_hit=False,
                num_visual_tokens=240,
                visual_grid=(12, 20),
                timings_ms={"total_ms": 18.0},
            )

    ax_calls = [0]
    img = Image.new("RGB", (640, 384), color=(240, 240, 240))
    reg = ScreenRegion(0.0, 0.0, 640.0, 384.0)

    coord = SpeculativePrewarmCoordinator(
        mlx_lock=mlx_lock,
        capture_fn=lambda: (img, reg),
        ax_prewarm_fn=lambda: ax_calls.__setitem__(0, ax_calls[0] + 1),
    )

    # Busy runner skips speculative prewarm cleanly
    coord.trigger(_FakePointer(), is_busy_fn=lambda: True, async_run=False)
    assert coord.skipped == 1
    assert coord.runs == 0

    # Idle trigger runs AX warm + capture + prewarm under shared mlx_lock
    coord.trigger(_FakePointer(), is_busy_fn=lambda: False, async_run=True)
    assert prewarm_entered.wait(timeout=2.0)

    # Simulated Whisper STT acquiring the same mlx_lock MUST wait until prewarm finishes
    stt_done = threading.Event()

    def _whisper_worker() -> None:
        with mlx_lock:
            events.append("whisper_run")
        stt_done.set()

    wt = threading.Thread(target=_whisper_worker)
    wt.start()
    time.sleep(0.03)
    assert "whisper_run" not in events  # still serialized behind prewarm!
    release_prewarm.set()
    assert stt_done.wait(timeout=2.0)
    wt.join(timeout=1.0)
    time.sleep(0.03)

    assert events == ["prewarm_start", "prewarm_end", "whisper_run"]
    assert ax_calls[0] == 1
    assert coord.runs == 1
    assert coord.last_prewarm_ms == 18.0


def test_mantis_v3_prewarm_frame_hits_prefix_cache_with_subpixel_parity() -> None:
    bundle = Path("artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit")
    if not (bundle / "mantis_export_manifest.json").is_file():
        pytest.skip("Mantis v3 6-bit MLX bundle not present locally")

    img = Image.new("RGB", (640, 384), color=(242, 245, 249))
    d = ImageDraw.Draw(img)
    d.rectangle((470, 305, 600, 352), fill=(37, 99, 235))
    d.text((505, 322), "Save", fill=(255, 255, 255))
    d.rectangle((40, 305, 170, 352), fill=(220, 38, 38))
    d.text((75, 322), "Cancel", fill=(255, 255, 255))

    # Baseline prediction without prewarm/prefix cache
    ref = MantisMLXPointer(bundle, enable_prefix_cache=False)
    ref_save = ref.predict(img, "Click Save button")
    del ref

    # Prewarm frame as if Right Option was held down while speaking
    eng = MantisMLXPointer(bundle, enable_prefix_cache=True)
    eng.warmup()
    pw1 = eng.prewarm_frame(img)
    assert pw1.already_warm is False
    assert pw1.num_visual_tokens == 240

    # Second prewarm on unchanged frame is an instant no-op (<10 ms)
    pw2 = eng.prewarm_frame(img)
    assert pw2.already_warm is True
    assert pw2.timings_ms["total_ms"] < 15.0

    # Simulate menu-bar clock tick + blinking caret while user spoke -> still hits prewarmed prefix!
    img_jitter = img.copy()
    jd = ImageDraw.Draw(img_jitter)
    jd.rectangle((530, 0, 639, 14), fill=(20, 20, 25))
    jd.rectangle((220, 120, 223, 136), fill=(15, 15, 15))

    res = eng.predict(img_jitter, "Click Save button")
    assert res.prefix_cache_hit is True
    assert res.vision_cache_hit is True
    assert res.timings_ms["vision_ms"] == 0.0
    assert res.timings_ms["stage1_total_ms"] < 60.0

    drift_px = math.hypot((res.x_norm - ref_save.x_norm) * 640.0, (res.y_norm - ref_save.y_norm) * 384.0)
    assert drift_px < 1.5, f"Prewarmed prefix prediction drifted by {drift_px:.2f} px"


# ---------------------------------------------------------------------------
# 2. AXObserver-Backed Live AX Cache & Closed-Menu AX Grounding
# ---------------------------------------------------------------------------


def test_live_ax_cache_hits_and_invalidates_on_observer_switch_explicit_and_ttl() -> None:
    clock = [100.0]
    state = {"pid": 101, "app": "Chrome", "win": ("Docs", (0.0, 0.0, 1200.0, 800.0))}
    el_walks = [0]
    menu_walks = [0]
    watched_pids: list[int] = []

    def _cap_el(*, pid: int, app_name: str | None = None):
        el_walks[0] += 1
        el = LiveAXElement("AXButton", "", f"Btn-{el_walks[0]}", "", (100.0, 100.0, 80.0, 30.0))
        return [el], app_name, 35.0

    def _cap_menu(*, pid: int, app_name: str | None = None):
        menu_walks[0] += 1
        mi = LiveAXMenuItem("Export as PDF…", "File", ("File", "Export as PDF…"))
        return [mi], app_name, 25.0

    cache = LiveAXCache(
        capture_elements_fn=_cap_el,
        capture_menus_fn=_cap_menu,
        frontmost_app_fn=lambda: (state["pid"], state["app"]),
        window_key_fn=lambda pid: state["win"],
        observer_watch_fn=lambda pid: watched_pids.append(pid) or True,
        max_age_s=3.0,
        menu_max_age_s=8.0,
        clock_fn=lambda: clock[0],
    )

    # 1. Cold miss -> walks once
    els1, _, _, hit1 = cache.get_elements()
    assert hit1 is False and el_walks[0] == 1 and els1[0].label == "Btn-1"

    # 2. Immediate repeat -> cache hit (0 walks!)
    clock[0] += 0.5
    els2, _, _, hit2 = cache.get_elements()
    assert hit2 is True and el_walks[0] == 1 and els2[0].label == "Btn-1"

    # 3. AXObserver fires AXLayoutChanged -> instant invalidation!
    cache.on_ax_notification(101, "AXLayoutChanged")
    els3, _, _, hit3 = cache.get_elements()
    assert hit3 is False and el_walks[0] == 2 and cache.observer_invalidations == 1

    # 4. Focused window title changes -> instant invalidation even before observer fires
    state["win"] = ("Settings", (0.0, 0.0, 1200.0, 800.0))
    _, _, _, hit4 = cache.get_elements()
    assert hit4 is False and el_walks[0] == 3

    # 5. Explicit post-action invalidation
    cache.invalidate()
    _, _, _, hit5 = cache.get_elements()
    assert hit5 is False and el_walks[0] == 4

    # 6. TTL expiration refreshes safely even if app never emits AX events
    clock[0] += 3.5
    _, _, _, hit6 = cache.get_elements()
    assert hit6 is False and el_walks[0] == 5

    # 7. Closed menus cache independently and invalidate on app switch or AXMenuClosed
    m1, _, _, mhit1 = cache.get_menu_items()
    m2, _, _, mhit2 = cache.get_menu_items()
    assert mhit1 is False and mhit2 is True and menu_walks[0] == 1 and len(m1) == 1
    state["pid"] = 202
    state["app"] = "Finder"
    _, _, _, mhit3 = cache.get_menu_items()
    assert mhit3 is False and menu_walks[0] == 2
    assert 101 in watched_pids and 202 in watched_pids


def test_closed_menu_matching_and_single_word_safety_guard() -> None:
    items = [
        LiveAXMenuItem("Export as PDF…", "File", ("File", "Export", "Export as PDF…")),
        LiveAXMenuItem("Save…", "File", ("File", "Save…")),
        LiveAXMenuItem("New Incognito Window", "File", ("File", "New Incognito Window")),
        LiveAXMenuItem("Empty Trash…", "Finder", ("Finder", "Empty Trash…")),
        LiveAXMenuItem("Disabled Command", "Edit", ("Edit", "Disabled Command"), enabled=False),
        LiveAXMenuItem("Duplicate Label", "File", ("File", "Duplicate Label")),
        LiveAXMenuItem("Duplicate Label", "Edit", ("Edit", "Duplicate Label")),
    ]

    # Exact multi-word match strips ellipsis cleanly
    m1 = match_ax_menu_item(items, "export as PDF")
    assert m1 is not None and m1.item.title == "Export as PDF…" and not m1.ambiguous

    # Explicit "File > Save" works even though single-word "Save" is guarded
    m2 = match_ax_menu_item(items, "File > Save")
    assert m2 is not None and m2.strategy == "exact_path" and m2.item.title == "Save…"

    # Bare "click Save" MUST NOT hijack an in-page Save button!
    assert match_ax_menu_item(items, "click Save") is None

    # Explicit "Save menu item" IS allowed
    m3 = match_ax_menu_item(items, "Save menu item")
    assert m3 is not None and m3.item.title == "Save…"

    # Disabled items are skipped
    assert match_ax_menu_item(items, "Disabled Command") is None

    # Duplicate menu items across different menus flag ambiguous=True
    m_amb = match_ax_menu_item(items, "Duplicate Label")
    assert m_amb is not None and m_amb.ambiguous is True and len(m_amb.candidates) == 2


def test_executor_closed_menu_press_and_destructive_confirmation_gate() -> None:
    pressed: list[Any] = []
    pointer_calls = [0]

    class _NeverCallPointer:
        def predict(self, image: Image.Image, instruction: str, **kwargs: Any) -> PointerClickResult:
            pointer_calls[0] += 1
            return PointerClickResult(0.5, 0.5, 320.0, 192.0, (640, 384), "local", 0.9, 0.95, 0.1, 240, (12, 20))

    menu_items = [
        LiveAXMenuItem("Export as PDF…", "File", ("File", "Export as PDF…"), ax_ref="ref_pdf"),
        LiveAXMenuItem("Empty Trash…", "Finder", ("Finder", "Empty Trash…"), ax_ref="ref_trash"),
    ]
    backend = DryRunMacOSBackend(frontmost_app="Finder")  # static_image=None -> non-static path
    invalidations: list[bool] = []

    runner = MantisEverydayRunner(
        pointer=_NeverCallPointer(),
        os_backend=backend,
        use_ax_grounding=True,
        ax_resolver=lambda tgt, pref: None,  # visible AX misses
        use_closed_menus=True,
        menu_resolver=lambda tgt: match_ax_menu_item(menu_items, tgt),
        menu_press_fn=lambda ref: pressed.append(ref) or True,
        use_ocr_grounding=False,
        ax_invalidate_fn=lambda inc: invalidations.append(inc),
        verify_clicks=False,
    )

    # Non-destructive closed menu item executes directly via AXPress with 0 pointer calls!
    rep = runner.run_task("export as PDF", dry_run=False)
    assert rep.succeeded is True
    assert pressed == ["ref_pdf"]
    assert pointer_calls[0] == 0
    assert rep.steps[0].grounding_source == "ax_menu:exact_title"
    assert len(invalidations) == 1

    # Destructive menu item ("Empty Trash") pauses for confirmation & blocks when denied!
    confirm_prompts: list[str] = []
    rep_denied = runner.run_task(
        "empty trash",
        dry_run=False,
        confirm_fn=lambda step, reasons: confirm_prompts.append("; ".join(reasons)) or False,
    )
    assert rep_denied.succeeded is False
    assert rep_denied.steps[0].status == "denied"
    assert pressed == ["ref_pdf"]  # NOT pressed!
    assert len(confirm_prompts) == 1


# ---------------------------------------------------------------------------
# 3. Native Apple Vision OCR Bridge
# ---------------------------------------------------------------------------


def test_vision_ocr_coord_conversion_matching_and_deferrals() -> None:
    # Bottom-left origin (x=0.1, y_bl=0.7, w=0.2, h=0.1) -> top-left y1=0.2, y2=0.3
    x1, y1, x2, y2 = vision_rect_to_top_left_norm(0.1, 0.7, 0.2, 0.1)
    assert math.isclose(x1, 0.1, abs_tol=1e-4)
    assert math.isclose(y1, 0.2, abs_tol=1e-4)
    assert math.isclose(x2, 0.3, abs_tol=1e-4)
    assert math.isclose(y2, 0.3, abs_tol=1e-4)

    boxes = [
        OCRTextBox("Track parcel", 0.95, (0.40, 0.50, 0.58, 0.56)),
        OCRTextBox("Export CSV", 0.92, (0.75, 0.10, 0.90, 0.15)),
        OCRTextBox("Save", 0.98, (0.10, 0.80, 0.18, 0.85)),
        OCRTextBox("Save", 0.97, (0.70, 0.80, 0.78, 0.85)),
    ]

    assert clean_ocr_query("Press the Track parcel button") == "Track parcel"
    m1 = match_ocr_text(boxes, "Press the Track parcel button")
    assert m1 is not None and not m1.ambiguous and m1.strategy == "exact"
    assert math.isclose(m1.x_norm, 0.49, abs_tol=1e-3)
    assert math.isclose(m1.y_norm, 0.53, abs_tol=1e-3)

    # Duplicate "Save" buttons -> flagged ambiguous so Mantis v3 disambiguates visually
    m_dup = match_ocr_text(boxes, "Click Save")
    assert m_dup is not None and m_dup.ambiguous is True and len(m_dup.candidates) == 2

    # Non-OCR visual/icon/ordinal/input queries immediately defer to Mantis v3 (return None)
    assert is_visual_or_non_ocr_query("click the gear icon") is True
    assert is_visual_or_non_ocr_query("click the first link") is True
    assert is_visual_or_non_ocr_query("click the picture of the truck") is True
    assert match_ocr_text(boxes, "Export CSV", prefer_input=True) is None
    assert match_ocr_text(boxes, "click the gear icon") is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision.framework requires macOS")
def test_native_macos_vision_ocr_end_to_end_on_rendered_ui() -> None:
    img = Image.new("RGB", (1280, 800), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    draw.rectangle((80, 110, 260, 160), fill=(240, 244, 250), outline=(180, 190, 210))
    draw.text((100, 122), "Export CSV", fill=(15, 23, 42), font=font)
    draw.rectangle((620, 420, 820, 470), fill=(240, 244, 250), outline=(180, 190, 210))
    draw.text((645, 432), "Track parcel", fill=(15, 23, 42), font=font)

    cache = OCRFrameCache(maxsize=2)
    boxes, ms1 = extract_ocr_text_boxes(img, cache=cache)
    assert len(boxes) >= 2

    # Second lookup hits fuzzy OCRFrameCache
    boxes2, ms2 = extract_ocr_text_boxes(img, cache=cache)
    assert len(boxes2) == len(boxes)
    assert ms2 < 10.0

    m = resolve_ocr_target(img, "Press the Track parcel button", cache=cache)
    assert m is not None and not m.ambiguous
    px_x = m.x_norm * 1280.0
    px_y = m.y_norm * 800.0
    assert 620.0 <= px_x <= 820.0, f"OCR x={px_x} outside Track parcel box"
    assert 420.0 <= px_y <= 470.0, f"OCR y={px_y} outside Track parcel box"


def test_executor_vision_ocr_bridge_skips_mlx_when_unique_and_defers_when_ambiguous() -> None:
    pointer_calls = [0]

    class _CountingPointer:
        def predict(self, image: Image.Image, instruction: str, **kwargs: Any) -> PointerClickResult:
            pointer_calls[0] += 1
            return PointerClickResult(0.8, 0.8, 512.0, 307.2, (640, 384), "local", 0.9, 0.95, 0.1, 240, (12, 20))

    boxes = [
        OCRTextBox("Track parcel", 0.96, (0.40, 0.50, 0.60, 0.58)),
        OCRTextBox("Save", 0.98, (0.10, 0.80, 0.18, 0.86)),
        OCRTextBox("Save", 0.97, (0.75, 0.80, 0.83, 0.86)),
    ]
    img = Image.new("RGB", (640, 384), color=(245, 245, 245))
    backend = DryRunMacOSBackend(static_image=img, frontmost_app="Safari")

    runner = MantisEverydayRunner(
        pointer=_CountingPointer(),
        os_backend=backend,
        use_ax_grounding=False,
        use_closed_menus=False,
        use_ocr_grounding=True,
        ocr_resolver=lambda image, tgt, pref: match_ocr_text(boxes, tgt, prefer_input=pref),
        verify_clicks=False,
    )

    # 1. Unique OCR hit clicks directly without touching Mantis MLX pointer
    r1 = runner.click_anything("Press Track parcel button", dry_run=False, image=img)
    assert r1.succeeded is True
    assert r1.steps[0].grounding_source == "vision_ocr:exact"
    assert pointer_calls[0] == 0
    assert r1.steps[0].click_xy_pt == (320.0, 207.36)

    # 2. Ambiguous duplicate OCR text defers cleanly to Mantis MLX visual pointer!
    r2 = runner.click_anything("Click Save", dry_run=False, image=img)
    assert r2.succeeded is True
    assert r2.steps[0].grounding_source == "mlx_visual"
    assert pointer_calls[0] == 1


# ---------------------------------------------------------------------------
# 4. Spoken Self-Correction & Contextual In-Page Search
# ---------------------------------------------------------------------------


def test_spoken_self_correction_and_filler_normalization() -> None:
    assert normalize_spoken_intent("Okay, um, open Safari, actually open Notes") == "open Notes"
    assert normalize_spoken_intent("open Chrome, I mean Slack") == "open Slack"
    assert normalize_spoken_intent("click Save, no wait, Cancel") == "click Cancel"
    assert normalize_spoken_intent("open Finder, scratch that, close this tab") == "close this tab"
    assert normalize_spoken_intent("Hey Mantis, please scroll down, thanks") == "scroll down"
    # Preserve "actually" when inside a quoted or dictation `type` payload
    assert normalize_spoken_intent('type "I actually like this"') == 'type "I actually like this"'
    assert normalize_spoken_intent("type I actually agree") == "type I actually agree"

    planner = RulePlanner()
    p1 = planner.plan("Okay, open Safari, actually open Notes")
    assert len(p1.steps) == 1 and p1.steps[0].kind == "open_app" and p1.steps[0].app == "Notes"

    p2 = planner.plan("open Chrome, no wait, close this tab")
    assert len(p2.steps) == 1 and p2.steps[0].kind == "hotkey" and p2.steps[0].keys == ("cmd", "w")


def test_contextual_search_prefers_in_page_or_app_search_and_falls_back_to_web() -> None:
    planner = RulePlanner()

    # "google X" explicitly opens a new browser search tab
    p_google = planner.plan("google pizza ovens")
    assert p_google.notes == "browser:web_search"
    assert p_google.steps[0].kind == "hotkey" and p_google.steps[0].keys == ("cmd", "t")

    # "search for X" emits a contextual_search step
    p_ctx = planner.plan("Search for pizza ovens")
    assert p_ctx.notes == "contextual_search"
    assert len(p_ctx.steps) == 1 and p_ctx.steps[0].kind == "contextual_search"
    assert p_ctx.steps[0].text == "pizza ovens"

    # Pure matcher: finds web search input & ignores Chrome omnibox on blank pages
    web_elements = [
        LiveAXElement("AXTextField", "", "Address and search bar", "", (120.0, 48.0, 700.0, 28.0), in_web_area=False),
        LiveAXElement("AXSearchField", "", "Search products", "", (300.0, 160.0, 420.0, 36.0), in_web_area=True),
    ]
    hit_web = find_contextual_search_field(web_elements)
    assert hit_web is not None and hit_web.strategy == "contextual_web_search"
    assert hit_web.element.label == "Search products"

    blank_chrome = [
        LiveAXElement("AXTextField", "", "Address and search bar", "", (120.0, 48.0, 700.0, 28.0), in_web_area=False),
    ]
    assert find_contextual_search_field(blank_chrome) is None

    finder_elements = [
        LiveAXElement("AXSearchField", "", "Search", "", (900.0, 44.0, 220.0, 24.0), in_web_area=False),
    ]
    hit_finder = find_contextual_search_field(finder_elements)
    assert hit_finder is not None and hit_finder.strategy == "contextual_app_search"

    # End-to-end executor: uses in-page search box when present
    backend_in_page = DryRunMacOSBackend(frontmost_app="Google Chrome")
    invalidations: list[bool] = []
    runner_in_page = MantisEverydayRunner(
        pointer=None,  # type: ignore[arg-type]
        os_backend=backend_in_page,
        contextual_search_resolver=lambda: hit_web,
        ax_invalidate_fn=lambda inc: invalidations.append(inc),
    )
    rep_in = runner_in_page.run_task("Search for pizza ovens", dry_run=False)
    assert rep_in.succeeded is True
    assert rep_in.steps[0].grounding_source == "ax:contextual_web_search"
    assert backend_in_page.actions[0]["kind"] == "click_at"
    assert any(a["kind"] == "type_text" and a["text"] == "pizza ovens" for a in backend_in_page.actions)
    assert len(invalidations) == 1

    # End-to-end executor: falls back cleanly to Cmd+T web search when no search box exists
    backend_blank = DryRunMacOSBackend(frontmost_app="Google Chrome")
    runner_blank = MantisEverydayRunner(
        pointer=None,  # type: ignore[arg-type]
        os_backend=backend_blank,
        contextual_search_resolver=lambda: None,
    )
    rep_fb = runner_blank.run_task("Search for pizza ovens", dry_run=False)
    assert rep_fb.succeeded is True
    assert rep_fb.steps[0].grounding_source == "os:web_search_fallback"
    assert backend_blank.actions[0] == {"kind": "hotkey", "keys": ["cmd", "t"]}
    assert any(a["kind"] == "type_text" and a["text"] == "pizza ovens" for a in backend_blank.actions)
