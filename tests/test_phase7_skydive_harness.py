"""Phase 7 unit & integration tests: Skydive harness upgrades for Mantis v2.

Covers:
1. Fuzzy frame signature (menu-bar clock masking + <0.5% blinking-caret tolerance) & LRU caches
2. Real Mantis v2 6-bit MLX LLM prefix KV-cache + GatedDeltaNet parity & immutability
3. Zero-disk in-memory Quartz CGImage RGB conversion
4. Full E2E pipeline timings (`capture_ms`, `ground_ms`, `click_inject_ms`, `verify_ms`, `retry_ms`)
5. Ambiguous Layer 1.5 AX detection + Mantis v2 visual disambiguation
6. Closed-loop post-click verification + 1 automatic fallback retry (AX -> MLX, 1-stage -> 2-stage)
7. Global Esc instant-abort hook + destructive pre-confirmation reticle preview
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from mantis.mlx.runtime import (
    CoarseToFineConfig,
    MantisMLXPointer,
    PointerClickResult,
    _LLMPrefixCache,
    _LLMPrefixCacheEntry,
    _VisionFeatureCache,
    compute_frame_signature,
    compute_local_patch_diff,
    frame_diff_ratio,
)
from mantis.runner.ax_grounding import (
    AXMatchResult,
    LiveAXElement,
    match_ax_element,
    select_ax_candidate_near_point,
)
from mantis.runner.executor import MantisEverydayRunner
from mantis.runner.hotkey_tap import (
    FLAG_ALT,
    FLAG_CMD,
    KEYCODE_ESCAPE,
    KEYCODE_RIGHT_OPTION,
    HoldToTalkStateMachine,
)
from mantis.runner.macos_os import DryRunMacOSBackend, ScreenRegion, _cgimage_to_pil_rgb
from mantis.runner.menubar_app import compute_reticle_geometry, reticle_style_for_mode
from mantis.runner.planner import ActionPlan, ActionStep


# ---------------------------------------------------------------------------
# 1. Fuzzy Frame Signature & Caches
# ---------------------------------------------------------------------------


def test_fuzzy_frame_signature_ignores_menubar_clock_and_caret_but_misses_modal() -> None:
    base = Image.new("RGB", (640, 384), color=(235, 240, 245))
    draw = ImageDraw.Draw(base)
    draw.rectangle((40, 80, 260, 120), fill=(30, 110, 240))  # button
    draw.rectangle((40, 160, 360, 200), fill=(255, 255, 255), outline=(180, 180, 180))  # input

    sig_base = compute_frame_signature(base, menu_bar_mask_fraction=0.045)

    # 1. Top menu-bar clock/battery change (rows 0..16, within 4.5% strip) -> 0.0 diff!
    clock_tick = base.copy()
    ImageDraw.Draw(clock_tick).rectangle((520, 0, 639, 15), fill=(25, 25, 30))
    sig_clock = compute_frame_signature(clock_tick, menu_bar_mask_fraction=0.045)
    assert frame_diff_ratio(sig_base, sig_clock) == 0.0

    # 2. Blinking caret (4x18 px inside input box) + clock tick -> <0.5% diff -> HIT!
    caret_frame = clock_tick.copy()
    ImageDraw.Draw(caret_frame).rectangle((60, 170, 63, 188), fill=(10, 10, 10))
    sig_caret = compute_frame_signature(caret_frame, menu_bar_mask_fraction=0.045)
    caret_diff = frame_diff_ratio(sig_base, sig_caret)
    assert caret_diff < 0.005

    # 3. Modal popup covering >10% of screen -> MISS!
    modal_frame = base.copy()
    ImageDraw.Draw(modal_frame).rectangle((120, 70, 520, 320), fill=(40, 44, 52))
    sig_modal = compute_frame_signature(modal_frame, menu_bar_mask_fraction=0.045)
    assert frame_diff_ratio(sig_base, sig_modal) > 0.15

    # 4. VisionFeatureCache fuzzy match hits on caret_frame, misses on modal_frame
    vcache = _VisionFeatureCache(maxsize=2, max_diff_fraction=0.005)
    vcache.put("f1", "vis_tensor_1", signature=sig_base)
    hit = vcache.match_signature(sig_caret)
    assert hit is not None
    assert hit[0] == "f1" and hit[1] == "vis_tensor_1" and hit[2] < 0.005
    assert vcache.match_signature(sig_modal) is None

    # 5. LLMPrefixCache fuzzy match & LRU eviction
    pcache = _LLMPrefixCache(maxsize=2, max_diff_fraction=0.005)
    e1 = _LLMPrefixCacheEntry("p1", sig_base, (12, 20), (1, 2, 3), "vh1", [], 10)
    e2 = _LLMPrefixCacheEntry("p2", sig_modal, (12, 20), (1, 2, 3), "vh2", [], 10)
    pcache.put(e1)
    pcache.put(e2)
    matched = pcache.match(sig_caret)
    assert matched is not None and matched[0].key == "p1"
    # Adding a 3rd distinct screen evicts p2 (LRU) because p1 was refreshed
    screen3 = Image.new("RGB", (640, 384), color=(15, 20, 25))
    e3 = _LLMPrefixCacheEntry(
        "p3", compute_frame_signature(screen3), (12, 20), (1, 2, 3), "vh3", [], 10
    )
    pcache.put(e3)
    assert pcache.match(sig_caret) is not None
    assert pcache.match(sig_modal) is None

    # 6. Signature + diff stays sub-millisecond (<5ms even under heavy load)
    t0 = time.perf_counter()
    for _ in range(20):
        s = compute_frame_signature(caret_frame)
        frame_diff_ratio(sig_base, s)
    per_call_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
    assert per_call_ms < 5.0


def test_local_patch_diff_detects_targeted_checkbox_toggle() -> None:
    before = Image.new("RGB", (640, 384), color=(245, 245, 245))
    after = before.copy()
    # Small 16x16 checkbox toggle centered at (320, 192) -> norm (0.5, 0.5)
    ImageDraw.Draw(after).rectangle((312, 184, 328, 200), fill=(30, 120, 250))

    # Global diff is tiny (~0.1%), but local patch diff around (0.5, 0.5) clearly detects it!
    local_at_click = compute_local_patch_diff(before, after, 0.5, 0.5, patch_radius_px=48)
    local_far_away = compute_local_patch_diff(before, after, 0.1, 0.1, patch_radius_px=48)
    assert local_at_click > 0.02
    assert local_far_away == 0.0


# ---------------------------------------------------------------------------
# 2. Real Mantis v2 6-bit MLX Prefix KV-Cache Parity & Speed Smoke Test
# ---------------------------------------------------------------------------


def test_mantis_v2_mlx_prefix_kv_cache_parity_and_fuzzy_hit() -> None:
    bundle = Path("artifacts/phase6b/mantis-v2-qwen3.5-0.8b-6bit")
    if not (bundle / "mantis_export_manifest.json").is_file():
        pytest.skip("Mantis v2 6-bit MLX bundle not present locally")

    img = Image.new("RGB", (640, 384), color=(240, 244, 248))
    d = ImageDraw.Draw(img)
    d.rectangle((480, 310, 600, 355), fill=(37, 99, 235))
    d.text((515, 326), "Save", fill=(255, 255, 255))
    d.rectangle((40, 310, 160, 355), fill=(220, 38, 38))
    d.text((70, 326), "Cancel", fill=(255, 255, 255))

    # Reference without prefix cache
    ref = MantisMLXPointer(bundle, enable_prefix_cache=False)
    ref_save = ref.predict(img, "Click Save button")
    ref_cancel = ref.predict(img, "Click Cancel button")
    del ref

    # Prefix-cached runtime
    eng = MantisMLXPointer(bundle, enable_prefix_cache=True)
    eng.warmup()
    res1 = eng.predict(img, "Click Save button")
    assert res1.prefix_cache_hit is False

    # Fuzzy-perturbed screen: top menu-bar clock changed + blinking caret (<0.5% diff)
    fuzzy_img = img.copy()
    fd = ImageDraw.Draw(fuzzy_img)
    fd.rectangle((560, 0, 639, 14), fill=(20, 20, 20))
    fd.rectangle((200, 100, 202, 116), fill=(0, 0, 0))
    res2 = eng.predict(fuzzy_img, "Click Cancel button")
    assert res2.prefix_cache_hit is True
    assert res2.vision_cache_hit is True
    assert res2.timings_ms["vision_ms"] == 0.0
    assert res2.frame_diff_ratio is not None and res2.frame_diff_ratio < 0.005

    # Repeating first query must be bit-identical (proves snapshot is never mutated!)
    res3 = eng.predict(img, "Click Save button")
    assert res3.prefix_cache_hit is True
    assert res3.x_norm == res1.x_norm and res3.y_norm == res1.y_norm

    # Coordinate parity vs uncached reference (<1.5 px on 640x384)
    assert abs(res1.x_px - ref_save.x_px) < 1.5
    assert abs(res1.y_px - ref_save.y_px) < 1.5
    assert abs(res2.x_px - ref_cancel.x_px) < 1.5
    assert abs(res2.y_px - ref_cancel.y_px) < 1.5


# ---------------------------------------------------------------------------
# 3. Zero-Disk In-Memory Quartz CGImage Conversion
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Quartz only")
def test_cgimage_to_pil_rgb_preserves_exact_rgb_channel_order() -> None:
    import Quartz

    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    info = Quartz.kCGImageAlphaPremultipliedFirst | Quartz.kCGBitmapByteOrder32Little
    ctx = Quartz.CGBitmapContextCreate(None, 32, 24, 8, 32 * 4, cs, info)
    Quartz.CGContextSetRGBFillColor(ctx, 1.0, 0.2, 0.4, 1.0)
    Quartz.CGContextFillRect(ctx, Quartz.CGRectMake(0, 0, 32, 24))
    cg = Quartz.CGBitmapContextCreateImage(ctx)

    rgb = _cgimage_to_pil_rgb(cg)
    assert rgb is not None
    assert rgb.size == (32, 24)
    assert rgb.mode == "RGB"
    r, g, b = rgb.getpixel((16, 12))
    assert r >= 250 and 45 <= g <= 55 and 98 <= b <= 106


# ---------------------------------------------------------------------------
# 4. Ambiguous Layer 1.5 AX Detection + Mantis v2 Visual Disambiguation
# ---------------------------------------------------------------------------


def test_ambiguous_ax_triggers_mantis_v2_disambiguation() -> None:
    # Three distinct "Edit" buttons at different rows
    elems = [
        LiveAXElement("AXButton", "", "Edit", "", (100.0, 120.0, 80.0, 32.0), True, False),
        LiveAXElement("AXButton", "", "Edit", "", (100.0, 260.0, 80.0, 32.0), True, False),
        LiveAXElement("AXButton", "", "Edit", "", (100.0, 400.0, 80.0, 32.0), True, False),
        # Overlapping nested wrapper for a unique button (<24pt apart) -> must NOT be ambiguous
        LiveAXElement("AXButton", "", "Settings", "", (500.0, 100.0, 80.0, 32.0), True, False),
        LiveAXElement("AXButton", "", "Settings", "", (504.0, 102.0, 72.0, 28.0), True, False),
    ]

    m_amb = match_ax_element(elems, "Click Edit button")
    assert m_amb is not None
    assert m_amb.ambiguous is True
    assert len(m_amb.candidates) == 3

    m_uniq = match_ax_element(elems, "Click Settings button")
    assert m_uniq is not None
    assert m_uniq.ambiguous is False
    assert len(m_uniq.candidates) == 1

    # Helper selects candidate containing Mantis v2's visual click
    picked = select_ax_candidate_near_point(m_amb.candidates, 145.0, 275.0)
    assert picked is not None and picked.center_pt == (140.0, 276.0)
    assert select_ax_candidate_near_point(m_amb.candidates, 800.0, 500.0) is None

    # End-to-end inside MantisEverydayRunner: Mantis v2 points near the 2nd Edit button -> snaps to AX center!
    class _FixedVisualPointer:
        def __init__(self, x_norm: float, y_norm: float) -> None:
            self.x_norm = x_norm
            self.y_norm = y_norm
            self.calls: list[str] = []

        def predict(self, image: Image.Image, instruction: str, **_kwargs: Any) -> PointerClickResult:
            self.calls.append(instruction)
            return PointerClickResult(
                x_norm=self.x_norm,
                y_norm=self.y_norm,
                x_px=self.x_norm * image.width,
                y_px=self.y_norm * image.height,
                image_size=image.size,
                coord_mode="local",
                peak_prob=0.88,
                window_prob=0.94,
                entropy=0.3,
                num_visual_tokens=240,
                visual_grid=(12, 20),
                timings_ms={"total_ms": 22.0, "llm_prefill_ms": 14.0},
            )

    # Region is 1000x500 -> norm (0.145, 0.55) = pt (145, 275), inside 2nd Edit button (100..180, 260..292)
    pointer = _FixedVisualPointer(0.145, 0.55)
    backend = DryRunMacOSBackend(frontmost_app="Google Chrome")
    # Override capture to return 1000x500 region without static_image shortcut
    img_screen = Image.new("RGB", (1000, 500), (245, 245, 245))
    backend.capture = lambda *, window_only=False: (  # type: ignore[method-assign]
        img_screen,
        ScreenRegion(0.0, 0.0, 1000.0, 500.0, 1.0, "Google Chrome"),
    )

    runner = MantisEverydayRunner(
        pointer=pointer,
        os_backend=backend,
        use_ax_grounding=True,
        ax_resolver=lambda tgt, pref: match_ax_element(elems, tgt, prefer_input=pref),
        verify_clicks=False,
    )
    rep = runner.click_anything("Click Edit button", dry_run=False)
    assert rep.succeeded
    assert len(pointer.calls) == 1
    step = rep.steps[0]
    assert step.grounding_source == "ax_disambiguated:label_match"
    assert step.click_xy_pt == (140.0, 276.0)
    assert {"capture_ms", "ground_ms", "click_inject_ms", "total_ms"}.issubset(step.timings_ms)


# ---------------------------------------------------------------------------
# 5. Closed-Loop Post-Click Verify & 1 Automatic Fallback Retry
# ---------------------------------------------------------------------------


@dataclass
class _ReactiveBackend:
    """Mock live backend where only clicks inside `active_box` mutate the rendered screen."""

    active_box: tuple[float, float, float, float]
    frontmost_app: str = "Google Chrome"
    screen_changed: bool = False
    clicks: list[tuple[float, float]] = field(default_factory=list)

    def get_frontmost_app(self) -> str | None:
        return self.frontmost_app

    def capture(self, *, window_only: bool = False) -> tuple[Image.Image, ScreenRegion]:
        img = Image.new("RGB", (640, 384), color=(240, 240, 240))
        if self.screen_changed:
            # Draw a clear UI state change (dialog/toggle highlight)
            ImageDraw.Draw(img).rectangle((200, 120, 440, 260), fill=(30, 140, 250))
        return img, ScreenRegion(0.0, 0.0, 640.0, 384.0, 1.0, self.frontmost_app)

    def open_app(self, app_name: str) -> None:
        self.frontmost_app = app_name

    def click_at(self, x_pt: float, y_pt: float, *, button: str = "left", clicks: int = 1) -> None:
        self.clicks.append((x_pt, y_pt))
        x1, y1, x2, y2 = self.active_box
        if x1 <= x_pt <= x2 and y1 <= y_pt <= y2:
            self.screen_changed = True

    def press_hotkey(self, keys: tuple[str, ...] | list[str]) -> None:
        pass

    def type_text(self, text: str) -> None:
        pass

    def scroll(self, dy: int, dx: int = 0) -> None:
        pass

    def wait(self, seconds: float) -> None:
        pass


def test_post_click_verify_retries_ax_to_mlx_and_1stage_to_2stage_zoom() -> None:
    # Case A: Stale AX click at (50, 50) misses active_box (300..360, 180..220) -> retries via Mantis v2!
    backend_a = _ReactiveBackend(active_box=(300.0, 180.0, 360.0, 220.0))

    class _FallbackPointer:
        def __init__(self, *, hit_on_1stage: bool) -> None:
            self.hit_on_1stage = hit_on_1stage
            self.modes: list[Any] = []

        def predict(
            self,
            image: Image.Image,
            instruction: str,
            *,
            coord_mode: str = "local",
            local_window_radius: int | None = None,
            coarse_to_fine: CoarseToFineConfig | str | None = None,
        ) -> PointerClickResult:
            self.modes.append(coarse_to_fine)
            used_zoom = coarse_to_fine == "always"
            if used_zoom or self.hit_on_1stage:
                xn, yn = 330.0 / 640.0, 200.0 / 384.0
            else:
                xn, yn = 100.0 / 640.0, 100.0 / 384.0
            return PointerClickResult(
                x_norm=xn,
                y_norm=yn,
                x_px=xn * 640.0,
                y_px=yn * 384.0,
                image_size=image.size,
                coord_mode="local",
                peak_prob=0.85,
                window_prob=0.92,
                entropy=0.4,
                num_visual_tokens=240,
                visual_grid=(12, 20),
                used_coarse_to_fine=used_zoom,
                timings_ms={"total_ms": 20.0},
            )

    stale_el = LiveAXElement("AXButton", "", "Export", "", (30.0, 30.0, 40.0, 40.0), True, False)
    ptr_a = _FallbackPointer(hit_on_1stage=True)
    runner_a = MantisEverydayRunner(
        pointer=ptr_a,
        os_backend=backend_a,
        use_ax_grounding=True,
        ax_resolver=lambda _t, _p: AXMatchResult(stale_el, 50.0, 50.0, 0.95, "label_match"),
        ax_state_fn=lambda: ("AXWindow", "Doc", "", None),
        verify_clicks=True,
        verify_settle_s=0.0,
    )
    rep_a = runner_a.click_anything("Click Export", dry_run=False, coarse_to_fine="off")
    assert rep_a.succeeded
    s_a = rep_a.steps[0]
    assert s_a.retried is True
    assert s_a.retry_source == "fallback:mlx_visual"
    assert s_a.verified is True
    assert len(backend_a.clicks) == 2
    assert backend_a.clicks[0] == (50.0, 50.0)
    assert backend_a.clicks[1] == (330.0, 200.0)

    # Case B: Mantis v2 1-stage misses -> retries ONCE with 2-stage zoom (`coarse_to_fine="always"`) -> verified!
    backend_b = _ReactiveBackend(active_box=(300.0, 180.0, 360.0, 220.0))
    ptr_b = _FallbackPointer(hit_on_1stage=False)
    runner_b = MantisEverydayRunner(
        pointer=ptr_b,
        os_backend=backend_b,
        use_ax_grounding=False,
        ax_state_fn=lambda: ("AXWindow", "Doc", "", None),
        verify_clicks=True,
        verify_settle_s=0.0,
    )
    rep_b = runner_b.click_anything("Click tiny icon", dry_run=False, coarse_to_fine="off")
    assert rep_b.succeeded
    s_b = rep_b.steps[0]
    assert s_b.retried is True
    assert s_b.retry_source == "fallback:mlx_2stage_zoom"
    assert s_b.used_coarse_to_fine is True
    assert s_b.verified is True
    assert ptr_b.modes == ["off", "always"]
    assert len(backend_b.clicks) == 2

    # Case C: Destructive step NEVER auto-retries even if screen does not change!
    backend_c = _ReactiveBackend(active_box=(999.0, 999.0, 1000.0, 1000.0))
    runner_c = MantisEverydayRunner(
        pointer=ptr_b,
        os_backend=backend_c,
        use_ax_grounding=False,
        verify_clicks=True,
        verify_settle_s=0.0,
    )
    rep_c = runner_c.click_anything(
        "Click Pay Now button",
        dry_run=False,
        coarse_to_fine="off",
        confirm_fn=lambda _s, _r: True,
    )
    assert rep_c.succeeded
    assert rep_c.steps[0].retried is False
    assert len(backend_c.clicks) == 1


# ---------------------------------------------------------------------------
# 6. Global Esc Instant-Abort Hook & Destructive Target Reticle Preview
# ---------------------------------------------------------------------------


def test_esc_hotkey_state_machine_and_instant_plan_abort() -> None:
    sm = HoldToTalkStateMachine(trigger_keycode=KEYCODE_RIGHT_OPTION)

    # Idle + bare Esc -> "abort"
    assert sm.on_key_down(KEYCODE_ESCAPE, 0) == "abort"
    # Cmd+Esc -> ignored (not bare Esc)
    assert sm.on_key_down(KEYCODE_ESCAPE, FLAG_CMD) is None
    # While recording voice, Esc cancels recording rather than firing plan abort
    assert sm.on_flags_changed(KEYCODE_RIGHT_OPTION, FLAG_ALT) == "start"
    assert sm.on_key_down(KEYCODE_ESCAPE, 0) == "cancel"
    assert sm.on_flags_changed(KEYCODE_RIGHT_OPTION, 0) is None
    assert sm.state == "idle"

    # Multi-step plan stops immediately when Esc abort_event fires after step 0
    abort_ev = threading.Event()
    backend = DryRunMacOSBackend(static_image=Image.new("RGB", (640, 384), (240, 240, 240)))

    class _AbortingPointer:
        def predict(self, image: Image.Image, instruction: str, **_kwargs: Any) -> PointerClickResult:
            # Simulate user pressing Esc during step 0
            abort_ev.set()
            return PointerClickResult(
                x_norm=0.5,
                y_norm=0.5,
                x_px=320.0,
                y_px=192.0,
                image_size=image.size,
                coord_mode="local",
                peak_prob=0.9,
                window_prob=0.95,
                entropy=0.2,
                num_visual_tokens=240,
                visual_grid=(12, 20),
            )

    runner = MantisEverydayRunner(
        pointer=_AbortingPointer(),
        os_backend=backend,
        use_ax_grounding=False,
        abort_event=abort_ev,
    )
    plan = ActionPlan(
        intent="two clicks",
        steps=(
            ActionStep(kind="click", target="Step 1 button"),
            ActionStep(kind="click", target="Step 2 button"),
        ),
        planner_backend="test",
        planning_ms=0.1,
    )
    rep = runner.execute_plan(plan, dry_run=True)
    assert rep.succeeded is False
    assert len(rep.steps) == 1
    assert rep.steps[0].status == "aborted"
    assert "Esc instant-abort" in rep.steps[0].detail
    assert backend.actions == []  # Did not even inject step 0's click after Esc fired!


def test_destructive_step_renders_preview_reticle_before_confirmation() -> None:
    events: list[str] = []
    predict_calls = 0

    class _CountingPointer:
        def predict(self, image: Image.Image, instruction: str, **_kwargs: Any) -> PointerClickResult:
            nonlocal predict_calls
            predict_calls += 1
            return PointerClickResult(
                x_norm=0.75,
                y_norm=0.80,
                x_px=480.0,
                y_px=307.2,
                image_size=image.size,
                coord_mode="local",
                peak_prob=0.90,
                window_prob=0.95,
                entropy=0.2,
                num_visual_tokens=240,
                visual_grid=(12, 20),
            )

    backend = DryRunMacOSBackend(static_image=Image.new("RGB", (640, 384), (245, 245, 245)))
    runner = MantisEverydayRunner(
        pointer=_CountingPointer(),
        os_backend=backend,
        use_ax_grounding=False,
        on_destructive_preview_callback=lambda x, y, tgt, src: events.append(
            f"preview:{x:.0f},{y:.0f}:{tgt}:{src}"
        ),
        on_destructive_preview_clear_callback=lambda: events.append("clear"),
        on_click_callback=lambda x, y, src: events.append(f"click:{x:.0f},{y:.0f}"),
    )

    def _confirm_approve(step: ActionStep, reasons: tuple[str, ...]) -> bool:
        events.append(f"confirm:{step.target}")
        return True

    rep = runner.click_anything(
        "Click Delete Repository",
        dry_run=False,
        coarse_to_fine="off",
        confirm_fn=_confirm_approve,
    )
    assert rep.succeeded
    # Must show reticle BEFORE confirm, clear AFTER confirm, then click without re-running model!
    assert events == [
        "preview:480,307:Click Delete Repository:mlx_visual",
        "confirm:Click Delete Repository",
        "clear",
        "click:480,307",
    ]
    assert predict_calls == 1

    # Also verify denied confirmation still clears the preview reticle and skips clicking
    events.clear()
    rep_denied = runner.click_anything(
        "Click Send Payment",
        dry_run=False,
        coarse_to_fine="off",
        confirm_fn=lambda s, _r: (events.append(f"confirm:{s.target}") or False),
    )
    assert not rep_denied.succeeded
    assert rep_denied.steps[0].status == "denied"
    assert events == [
        "preview:480,307:Click Send Payment:mlx_visual",
        "confirm:Click Send Payment",
        "clear",
    ]

    # Pure-Python reticle geometry & destructive styling helpers
    geom = compute_reticle_geometry(480.0, 300.0, primary_screen_height=900.0)
    assert geom["panel_x"] == 480.0 - 110.0
    assert geom["panel_y"] == (900.0 - 300.0) - 42.0
    style_dest = reticle_style_for_mode("destructive", target="Delete")
    assert style_dest["show_badge"] is True
    assert "Confirm: Delete" in style_dest["badge_text"]
    assert style_dest["auto_hide_s"] is None
    style_ax = reticle_style_for_mode("strike", source="ax:label_match")
    assert style_ax["show_badge"] is False
    assert style_ax["auto_hide_s"] == 0.45
