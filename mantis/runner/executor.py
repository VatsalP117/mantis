"""End-to-end Mantis Everyday Runner orchestrating OS Primitives + System 1 + System 2.

Connects:
- Layer 1 (`MacOSBackend`): <20 ms OS primitives (`open -a`, hotkeys, clicks, typing)
- Layer 2 (`MantisMLXPointer` / pointer callable): ~235 ms local 4-bit MLX visual clicker
- Layer 3 (`PlannerBackend`): RulePlanner (<1 ms) or optional local MLX LLM planner
- Safety guardrails (`assess_step_safety`): sensitive-app blocklist + confirmation gate
  for destructive/send/submit/payment steps.
"""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence

from PIL import Image

from mantis.mlx.runtime import (
    CoarseToFineConfig,
    CoarseToFineMode,
    PointerClickResult,
    compute_frame_signature,
    compute_local_patch_diff,
    frame_diff_ratio,
)
from mantis.runner.ax_grounding import (
    AXMatchResult,
    AXMenuMatchResult,
    LiveAXElement,
    get_focused_ax_signature,
    get_live_ax_cache,
    invalidate_live_ax_cache,
    perform_ax_menu_press,
    resolve_live_ax_menu_target,
    resolve_live_ax_target,
    resolve_live_contextual_search_field,
    select_ax_candidate_near_point,
)
from mantis.runner.ax_serializer import CODE_TO_ROUTE, serialize_screen_prefix
from mantis.runner.macos_os import (
    DryRunMacOSBackend,
    LiveMacOSBackend,
    MacOSBackend,
    ScreenRegion,
    norm_to_screen_pt,
    save_click_overlay,
)
from mantis.runner.ocr_grounding import (
    OCRMatchResult,
    extract_ocr_visible_text,
    resolve_ocr_target,
)
from mantis.runner.planner import (
    ActionPlan,
    ActionStep,
    PlannerBackend,
    RulePlanner,
    normalize_spoken_intent,
)
from mantis.runner.profile import UserProfile
from mantis.runner.safety import (
    AppPolicyStore,
    AppTrustPolicy,
    assess_step_safety,
    is_destructive_text,
)

if TYPE_CHECKING:
    from mantis.mlx.router_runtime import SemanticRouterBackend

ConfirmFn = Callable[[ActionStep, tuple[str, ...]], bool]
AppPermissionFn = Callable[[str, str | None, str], AppTrustPolicy | None]
ActionTagCallback = Callable[[float, float, str, str, bool], None]
StepProgressCallback = Callable[[dict[str, Any]], None]


class VisualPointerEngine(Protocol):
    def predict(
        self,
        image: Image.Image,
        instruction: str,
        *,
        coord_mode: str = "local",
        local_window_radius: int | None = None,
        coarse_to_fine: CoarseToFineConfig | CoarseToFineMode | None = None,
    ) -> PointerClickResult: ...


@dataclass(frozen=True)
class StepExecutionLog:
    """Execution trace of a single ActionStep."""

    index: int
    kind: str
    status: str  # "ok" | "dry_run" | "blocked" | "denied" | "skipped" | "aborted" | "error"
    duration_ms: float
    detail: str
    click_xy_norm: tuple[float, float] | None = None
    click_xy_pt: tuple[float, float] | None = None
    confidence: float | None = None
    grounding_source: str | None = None  # "ax:<strategy>" | "ax_disambiguated:<strategy>" | "mlx_visual" | "mlx_visual_disambiguated"
    overlay_path: str | None = None
    used_coarse_to_fine: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)
    verified: bool | None = None
    retried: bool = False
    retry_source: str | None = None


@dataclass(frozen=True)
class TaskExecutionReport:
    """Complete execution trace for a Mantis everyday task."""

    intent: str
    dry_run: bool
    planner_backend: str
    planning_ms: float
    total_ms: float
    succeeded: bool
    steps: tuple[StepExecutionLog, ...] = ()
    frontmost_app: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "dry_run": self.dry_run,
            "planner_backend": self.planner_backend,
            "planning_ms": self.planning_ms,
            "total_ms": self.total_ms,
            "succeeded": self.succeeded,
            "frontmost_app": self.frontmost_app,
            "steps": [asdict(s) for s in self.steps],
        }


AXResolverFn = Callable[[str, bool], AXMatchResult | None]
AXMenuResolverFn = Callable[[str], AXMenuMatchResult | None]
AXMenuPressFn = Callable[[Any], bool]
OCRResolverFn = Callable[[Image.Image, str, bool], OCRMatchResult | None]
OCRTextExtractorFn = Callable[[Image.Image], tuple[list[str], float]]
ContextualSearchResolverFn = Callable[[], AXMatchResult | None]
AXElementsSnapshotFn = Callable[[], tuple[list[LiveAXElement], str | None]]
AXInvalidateFn = Callable[[bool], None]
AXStateFn = Callable[[], Any]
CursorPosFn = Callable[[], tuple[float, float] | None]
ClickReticleCallback = Callable[[float, float, str], None]
DestructivePreviewCallback = Callable[[float, float, str, str], None]
DestructivePreviewClearCallback = Callable[[], None]

_QUESTION_START_RE = re.compile(
    r"^(?:"
    r"what(?:'s|\s+is|\s+are|\s+does|\s+did|\s+was|\s+were|\s+do)?|"
    r"which|who(?:'s|\s+is)?|where(?:'s|\s+is)?|when(?:'s|\s+is)?|why|how(?:\s+much|\s+many|\s+long)?|"
    r"is|are|was|were|does|do|did|has|have|"
    r"tell\s+me|read\s+(?:the|this|out|me)|summarize|explain|list\s+(?:the|all)|count|check\s+(?:if|whether)"
    r")\b",
    re.IGNORECASE,
)

_ACTION_START_RE = re.compile(
    r"^(?:click|tap|press|hit|select|open|launch|switch\s+to|type|enter|write|"
    r"search|find|look\s+up|scroll|turn|toggle|enable|disable|close|go\s+to)\b",
    re.IGNORECASE,
)


def is_question_like_intent(intent: str) -> bool:
    """Return True when `intent` asks a screen-reading/status question rather than an action."""
    s = (intent or "").strip()
    if not s:
        return False
    if _ACTION_START_RE.match(s) and not s.endswith("?"):
        return False
    if s.endswith("?"):
        return not bool(_ACTION_START_RE.match(s))
    return bool(_QUESTION_START_RE.match(s))


def is_sparse_static_texts(
    static_texts: Sequence[str],
    *,
    min_items: int = 3,
    min_chars: int = 40,
) -> bool:
    """Return True when live AX `static_texts` is missing or too sparse for reliable Screen Q&A."""
    cleaned = [t.strip() for t in static_texts if t and t.strip()]
    if len(cleaned) < min_items:
        return True
    return sum(len(t) for t in cleaned) < min_chars


def _merge_visible_texts(ax_texts: Sequence[str], ocr_texts: Sequence[str]) -> tuple[str, ...]:
    merged: list[str] = []
    seen: set[str] = set()
    for src in (ax_texts, ocr_texts):
        for t in src:
            c = (t or "").strip()
            if not c:
                continue
            k = c.lower()
            if k not in seen:
                seen.add(k)
                merged.append(c)
    return tuple(merged)


@dataclass
class _GroundedTarget:
    x_pt: float
    y_pt: float
    click_xy_norm: tuple[float, float] | None
    confidence: float | None
    grounding_source: str
    used_coarse_to_fine: bool
    captured_image: Image.Image | None = None
    captured_region: ScreenRegion | None = None
    pred: PointerClickResult | None = None
    capture_ms: float = 0.0
    ground_ms: float = 0.0


def _screen_pt_to_norm(x_pt: float, y_pt: float, region: ScreenRegion) -> tuple[float, float]:
    xn = (float(x_pt) - region.origin_x_pt) / max(1.0, region.width_pt)
    yn = (float(y_pt) - region.origin_y_pt) / max(1.0, region.height_pt)
    return min(max(xn, 0.0), 1.0), min(max(yn, 0.0), 1.0)


def _default_macos_cursor_pos() -> tuple[float, float] | None:
    """Return current macOS logical cursor `(x_pt, y_pt)` via Quartz, or None if unavailable."""
    try:
        import Quartz  # type: ignore[import-not-found]

        ev = Quartz.CGEventCreate(None)
        if ev is None:
            return None
        loc = Quartz.CGEventGetLocation(ev)
        return (float(loc.x), float(loc.y))
    except Exception:
        return None


def _default_focused_ax_role() -> str | None:
    """Return currently focused AX role (e.g. 'AXSecureTextField') or None."""
    try:
        sig = get_focused_ax_signature()
        if sig is None:
            return None
        return str(sig[0]) if sig else None
    except Exception:
        return None


def _format_step_action_tag(
    kind: str,
    *,
    target: str = "",
    text: str = "",
    preview_only: bool = False,
) -> str:
    prefix = "preview " if preview_only else ""
    if kind == "type" and text:
        short = text.strip()[:24]
        return f'{prefix}type "{short}"'
    clean_target = target.strip()
    if clean_target.lower().startswith(f"{kind.lower()} "):
        clean_target = clean_target[len(kind) + 1 :].strip()
    if kind == "fill_field" and clean_target:
        return f'{prefix}fill "{clean_target[:24]}"'
    if clean_target:
        return f'{prefix}{kind} "{clean_target[:26]}"'
    return f"{prefix}{kind}".strip()


class MantisEverydayRunner:
    """Unified 3-layer local macOS computer-use runner (OS + Hybrid AX/MLX + Planner)."""

    def __init__(
        self,
        pointer: VisualPointerEngine,
        *,
        planner: PlannerBackend | None = None,
        router: SemanticRouterBackend | None = None,
        route_threshold: float = 0.80,
        decide_threshold: float = 0.85,
        ax_elements_fn: AXElementsSnapshotFn | None = None,
        profile: UserProfile | None = None,
        os_backend: MacOSBackend | None = None,
        allow_sensitive_apps: bool = False,
        use_ax_grounding: bool = True,
        ax_resolver: AXResolverFn | None = None,
        use_closed_menus: bool = True,
        menu_resolver: AXMenuResolverFn | None = None,
        menu_press_fn: AXMenuPressFn | None = None,
        use_ocr_grounding: bool = True,
        ocr_resolver: OCRResolverFn | None = None,
        use_ocr_qa: bool = True,
        ocr_text_extractor: OCRTextExtractorFn | None = None,
        contextual_search_resolver: ContextualSearchResolverFn | None = None,
        ax_invalidate_fn: AXInvalidateFn | None = None,
        ax_state_fn: AXStateFn | None = None,
        cursor_pos_fn: CursorPosFn | None = None,
        takeover_threshold_pt: float = 45.0,
        abort_event: threading.Event | None = None,
        on_click_callback: ClickReticleCallback | None = None,
        on_action_tag_callback: ActionTagCallback | None = None,
        on_step_progress_callback: StepProgressCallback | None = None,
        on_destructive_preview_callback: DestructivePreviewCallback | None = None,
        on_destructive_preview_clear_callback: DestructivePreviewClearCallback | None = None,
        policy_store: AppPolicyStore | None = None,
        app_permission_fn: AppPermissionFn | None = None,
        focused_role_fn: Callable[[], str | None] | None = None,
        verify_clicks: bool = True,
        verify_settle_s: float = 0.12,
        verify_local_diff_threshold: float = 0.008,
        verify_global_diff_threshold: float = 0.003,
    ) -> None:
        self.pointer = pointer
        self.planner: PlannerBackend = planner or RulePlanner()
        self.router: SemanticRouterBackend | None = router
        self.route_threshold = float(route_threshold)
        self.decide_threshold = float(decide_threshold)
        self._explicit_ax_elements_fn = ax_elements_fn is not None
        self.ax_elements_fn: AXElementsSnapshotFn = ax_elements_fn or (
            lambda: get_live_ax_cache().get_elements()[:2]
        )
        self.profile: UserProfile = profile or UserProfile()
        self.os_backend: MacOSBackend = os_backend or LiveMacOSBackend()
        self.allow_sensitive_apps = allow_sensitive_apps
        self.use_ax_grounding = use_ax_grounding
        self.ax_resolver: AXResolverFn = ax_resolver or (
            lambda target, prefer_input: resolve_live_ax_target(target, prefer_input=prefer_input)
        )
        self.use_closed_menus = bool(use_closed_menus)
        self._explicit_menu_resolver = menu_resolver is not None
        self.menu_resolver: AXMenuResolverFn = menu_resolver or (
            lambda target: resolve_live_ax_menu_target(target)
        )
        self.menu_press_fn: AXMenuPressFn = menu_press_fn or perform_ax_menu_press
        self.use_ocr_grounding = bool(use_ocr_grounding)
        self._explicit_ocr_resolver = ocr_resolver is not None
        self.ocr_resolver: OCRResolverFn = ocr_resolver or (
            lambda img, target, prefer_input: resolve_ocr_target(
                img, target, prefer_input=prefer_input
            )
        )
        self.use_ocr_qa = bool(use_ocr_qa)
        self._explicit_ocr_text_extractor = ocr_text_extractor is not None
        self.ocr_text_extractor: OCRTextExtractorFn = ocr_text_extractor or (
            lambda img: extract_ocr_visible_text(img)
        )
        self._explicit_search_resolver = contextual_search_resolver is not None
        self.contextual_search_resolver: ContextualSearchResolverFn = (
            contextual_search_resolver or resolve_live_contextual_search_field
        )
        self.ax_invalidate_fn: AXInvalidateFn = ax_invalidate_fn or (
            lambda include_menus: invalidate_live_ax_cache(include_menus=include_menus)
        )
        self.ax_state_fn: AXStateFn | None = ax_state_fn
        self.cursor_pos_fn: CursorPosFn | None = cursor_pos_fn
        self.takeover_threshold_pt = float(takeover_threshold_pt)
        self.abort_event: threading.Event | None = abort_event
        self.on_click_callback = on_click_callback
        self.on_action_tag_callback = on_action_tag_callback
        self.on_step_progress_callback = on_step_progress_callback
        self.on_destructive_preview_callback = on_destructive_preview_callback
        self.on_destructive_preview_clear_callback = on_destructive_preview_clear_callback
        self.policy_store: AppPolicyStore | None = policy_store
        self.app_permission_fn: AppPermissionFn | None = app_permission_fn
        self.focused_role_fn: Callable[[], str | None] | None = focused_role_fn
        self.verify_clicks = bool(verify_clicks)
        self.verify_settle_s = max(0.0, float(verify_settle_s))
        self.verify_local_diff_threshold = float(verify_local_diff_threshold)
        self.verify_global_diff_threshold = float(verify_global_diff_threshold)

    def _is_aborted(self, active_abort: threading.Event | None) -> bool:
        return bool(active_abort is not None and active_abort.is_set())

    def _sleep_interruptible(self, seconds: float, active_abort: threading.Event | None) -> bool:
        """Sleep up to `seconds`, waking within 25 ms if `active_abort` fires. Returns True if aborted."""
        if seconds <= 0.0:
            return self._is_aborted(active_abort)
        if active_abort is None:
            time.sleep(seconds)
            return False
        return bool(active_abort.wait(timeout=seconds))

    def click_anything(
        self,
        target: str,
        *,
        dry_run: bool = True,
        window_only: bool = False,
        coarse_to_fine: CoarseToFineConfig | CoarseToFineMode = "auto",
        image: Image.Image | None = None,
        overlay_path: str | Path | None = None,
        confirm_fn: ConfirmFn | None = None,
        abort_event: threading.Event | None = None,
    ) -> TaskExecutionReport:
        """Bucket 1: Instant 1-step visual click (`~235 ms` fresh / `~15-45 ms` cached)."""
        step = ActionStep(kind="click", target=target, coarse_to_fine=coarse_to_fine)
        plan = ActionPlan(
            intent=target,
            steps=(step,),
            planner_backend="direct_click",
            planning_ms=0.0,
            notes="instant_click_anything",
        )
        overlay_dir = Path(overlay_path).parent if overlay_path else None
        report = self.execute_plan(
            plan,
            dry_run=dry_run,
            window_only=window_only,
            static_image=image,
            overlay_dir=overlay_dir,
            explicit_overlay_path=Path(overlay_path) if overlay_path else None,
            confirm_fn=confirm_fn,
            abort_event=abort_event,
        )
        return report

    def _emit_action_visual(
        self,
        x_pt: float,
        y_pt: float,
        source: str,
        *,
        kind: str = "click",
        target: str = "",
        text: str = "",
        preview_only: bool = False,
    ) -> None:
        if self.on_action_tag_callback is not None:
            tag = _format_step_action_tag(kind, target=target, text=text, preview_only=preview_only)
            try:
                self.on_action_tag_callback(x_pt, y_pt, tag, source, preview_only)
                return
            except Exception:
                pass
        if self.on_click_callback is not None:
            try:
                self.on_click_callback(x_pt, y_pt, source)
            except Exception:
                pass

    def _emit_step_progress(
        self,
        *,
        step_idx: int,
        kind: str,
        status: str,
        detail: str,
        app_name: str | None = None,
    ) -> None:
        if self.on_step_progress_callback is None:
            return
        try:
            self.on_step_progress_callback(
                {
                    "step_index": step_idx,
                    "kind": kind,
                    "status": status,
                    "detail": detail,
                    "app_name": app_name,
                }
            )
        except Exception:
            pass

    def _get_focused_role(self, backend: MacOSBackend, *, dry_run: bool) -> str | None:
        if self.focused_role_fn is not None:
            try:
                return self.focused_role_fn()
            except Exception:
                return None
        if not dry_run and isinstance(backend, LiveMacOSBackend):
            return _default_focused_ax_role()
        return None

    def _get_bundle_id(self, backend: MacOSBackend, explicit_bundle_id: str | None) -> str | None:
        if explicit_bundle_id:
            return explicit_bundle_id
        getter = getattr(backend, "get_frontmost_bundle_id", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                return None
        return None

    def _resolve_app_trust_policy(
        self,
        *,
        app_name: str | None,
        bundle_id: str | None,
        intent: str,
        dry_run: bool,
        task_cache: dict[str, AppTrustPolicy],
    ) -> tuple[bool, bool, str | None]:
        """Return `(allowed, preview_only, denial_reason)` for per-app trust policies."""
        if dry_run or self.policy_store is None or not (app_name or bundle_id):
            return True, False, None
        cache_key = (bundle_id or app_name or "").strip().lower()
        if cache_key in task_cache:
            pol = task_cache[cache_key]
            return True, (pol == "show_only"), None

        pol = self.policy_store.get_policy(app_name, bundle_id=bundle_id, default="ask")
        if pol == "ask":
            if self.app_permission_fn is None:
                return True, False, None
            choice = self.app_permission_fn(app_name or bundle_id or "App", bundle_id, intent)
            if choice is None:
                return (
                    False,
                    False,
                    f"User cancelled permission prompt for {app_name or bundle_id}",
                )
            self.policy_store.set_policy(choice, app_name=app_name, bundle_id=bundle_id)
            pol = choice

        task_cache[cache_key] = pol
        return True, (pol == "show_only"), None

    def run_task(
        self,
        intent: str,
        *,
        dry_run: bool = True,
        window_only: bool = False,
        static_image: Image.Image | None = None,
        overlay_dir: str | Path | None = None,
        confirm_fn: ConfirmFn | None = None,
        abort_event: threading.Event | None = None,
        mcp_mode: bool = False,
        allow_mcp_blocked_apps: bool = False,
        bundle_id: str | None = None,
    ) -> TaskExecutionReport:
        """Plan via deterministic fast-path + optional semantic closed-loop router, then execute."""
        if self.router is not None:
            return self.run_closed_loop(
                intent,
                dry_run=dry_run,
                window_only=window_only,
                static_image=static_image,
                overlay_dir=Path(overlay_dir) if overlay_dir else None,
                confirm_fn=confirm_fn,
                abort_event=abort_event,
                mcp_mode=mcp_mode,
                allow_mcp_blocked_apps=allow_mcp_blocked_apps,
                bundle_id=bundle_id,
            )
        plan = self.planner.plan(intent, profile=self.profile)
        return self.execute_plan(
            plan,
            dry_run=dry_run,
            window_only=window_only,
            static_image=static_image,
            overlay_dir=Path(overlay_dir) if overlay_dir else None,
            confirm_fn=confirm_fn,
            abort_event=abort_event,
            mcp_mode=mcp_mode,
            allow_mcp_blocked_apps=allow_mcp_blocked_apps,
            bundle_id=bundle_id,
        )

    def run_closed_loop(
        self,
        intent: str,
        *,
        dry_run: bool = True,
        window_only: bool = False,
        static_image: Image.Image | None = None,
        overlay_dir: Path | None = None,
        confirm_fn: ConfirmFn | None = None,
        abort_event: threading.Event | None = None,
        max_steps: int = 8,
        settle_s: float = 0.16,
        mcp_mode: bool = False,
        allow_mcp_blocked_apps: bool = False,
        bundle_id: str | None = None,
    ) -> TaskExecutionReport:
        """Phase 10 closed-loop execution: fast rules -> observe -> 1-token route/decide -> act -> settle.

        Falls back seamlessly to Closed-Menu AX -> Vision OCR -> Mantis v3 MLX visual pointer
        whenever the AX router returns `none` or an explicit click target is not in the AX tree.
        """
        t_all0 = time.perf_counter()
        normalized = normalize_spoken_intent(intent)
        if not normalized:
            raise ValueError("Intent must be non-empty")

        # Tier 0 fast-path: ONLY truly atomic OS hotkeys / bare app launches (<1 ms, zero model calls).
        # Semantic UI goals (like "search for ...", "turn off ...", "click ...") flow directly
        # through the unified closed-loop AX router + visual fallback instead of regex hijacks.
        rule_plan = self.planner.plan(normalized, profile=self.profile)
        instant_tags = (
            "browser:",
            "os:",
            "quick_action:",
            "private_form_fill",
            "slack_quick_switcher",
            "open_app_only",
        )
        if self.router is None or rule_plan.notes.startswith(instant_tags):
            return self.execute_plan(
                rule_plan,
                dry_run=dry_run,
                window_only=window_only,
                static_image=static_image,
                overlay_dir=overlay_dir,
                confirm_fn=confirm_fn,
                abort_event=abort_event,
                mcp_mode=mcp_mode,
                allow_mcp_blocked_apps=allow_mcp_blocked_apps,
                bundle_id=bundle_id,
            )

        active_abort = abort_event if abort_event is not None else self.abort_event
        if dry_run:
            if isinstance(self.os_backend, DryRunMacOSBackend):
                backend: MacOSBackend = self.os_backend
                if static_image is not None:
                    backend.static_image = static_image
            else:
                backend = DryRunMacOSBackend(
                    static_image=static_image,
                    capture_delegate=self.os_backend if static_image is None else None,
                )
        else:
            backend = self.os_backend

        # Legacy v1 fallback nav-role heuristic (used ONLY when router does not support v2 `f=done`!)
        _NAV_ROLES = frozenset(
            {
                "AXRow",
                "AXCell",
                "AXTab",
                "AXTabButton",
                "AXDisclosureTriangle",
                "AXOutlineRow",
                "AXMenuButton",
                "AXPopUpButton",
            }
        )
        router_supports_done = bool(getattr(self.router, "supports_done", False))
        is_compound = bool(
            re.search(r"\b(?:then|and\s+then|and)\b", normalized, flags=re.IGNORECASE)
        )
        explicit_click_cmd = bool(
            re.match(
                r"^(?:click|tap|press|hit|select)\b",
                normalized,
                flags=re.IGNORECASE,
            )
        )
        is_search_intent = bool(
            re.match(
                r"^(?:search|find|look\s+up)\b",
                normalized,
                flags=re.IGNORECASE,
            )
        )
        is_static_dry_run = (static_image is not None) or (
            isinstance(backend, DryRunMacOSBackend) and backend.static_image is not None
        )

        def _inject_ocr_text(cur_static: tuple[str, ...]) -> tuple[tuple[str, ...], float, bool]:
            """Capture active display (NSWindowSharingNone) and extract Vision OCR lines (~8 ms)."""
            if not self.use_ocr_qa:
                return cur_static, 0.0, False
            try:
                cap_img, _ = backend.capture(window_only=window_only)
                if cap_img is None:
                    return cur_static, 0.0, False
                ocr_lines, ocr_elapsed = self.ocr_text_extractor(cap_img)
                if ocr_lines:
                    return _merge_visible_texts(cur_static, ocr_lines), float(ocr_elapsed), True
                return cur_static, float(ocr_elapsed), False
            except Exception:
                return cur_static, 0.0, False

        logs: list[StepExecutionLog] = []
        done_history: list[str] = []
        last_action_sig: tuple[str, str] | None = None
        seen_screen_actions: set[tuple[str, str, str]] = set()
        prev_screen_hash: str | None = None
        unchanged_screen_steps: int = 0
        last_synthetic_pt: tuple[float, float] | None = None
        last_front_app: str | None = None
        trust_cache: dict[str, AppTrustPolicy] = {}
        live_cursor_fn = self.cursor_pos_fn or (
            None if (dry_run or not isinstance(backend, LiveMacOSBackend)) else _default_macos_cursor_pos
        )
        status_ok = "dry_run" if dry_run else "ok"
        succeeded = True

        for step_idx in range(max(1, int(max_steps))):
            t_step0 = time.perf_counter()
            if self._is_aborted(active_abort):
                logs.append(
                    StepExecutionLog(
                        index=step_idx,
                        kind="router",
                        status="aborted",
                        duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                        detail="Esc instant-abort triggered; stopped closed loop cleanly",
                    )
                )
                succeeded = False
                break

            if step_idx > 0 and last_synthetic_pt is not None and live_cursor_fn is not None:
                cur_pt = live_cursor_fn()
                if cur_pt is not None:
                    moved = math.hypot(
                        cur_pt[0] - last_synthetic_pt[0], cur_pt[1] - last_synthetic_pt[1]
                    )
                    if moved > self.takeover_threshold_pt:
                        logs.append(
                            StepExecutionLog(
                                index=step_idx,
                                kind="router",
                                status="aborted",
                                duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                                detail=f"Human takeover detected (cursor moved {moved:.0f}pt); yielded control",
                            )
                        )
                        succeeded = False
                        break

            # 1. Observe live screen (AX elements + frontmost app)
            # On follow-up steps (step_idx > 0), invalidate live AX cache first so we always observe the NEW UI!
            if step_idx > 0 and not dry_run:
                try:
                    self.ax_invalidate_fn(False)
                except Exception:
                    pass
            elements, ax_app = self.ax_elements_fn()
            front_app = ax_app or backend.get_frontmost_app() or "macOS App"
            last_front_app = front_app
            cur_bundle_id = self._get_bundle_id(backend, bundle_id)
            focused_role = self._get_focused_role(backend, dry_run=dry_run)

            # Enforce sensitive-app, password/security prompt & MCP guardrails before acting
            dummy_step = ActionStep(kind="click", target=normalized)
            app_safety = assess_step_safety(
                dummy_step,
                frontmost_app=front_app,
                bundle_id=cur_bundle_id,
                focused_role=focused_role,
                allow_sensitive_apps=self.allow_sensitive_apps,
                mcp_mode=mcp_mode,
                allow_mcp_blocked_apps=allow_mcp_blocked_apps,
            )
            if not app_safety.allowed:
                logs.append(
                    StepExecutionLog(
                        index=step_idx,
                        kind="router",
                        status="blocked",
                        duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                        detail="; ".join(app_safety.reasons),
                    )
                )
                succeeded = False
                break

            # Per-app trust policy (Allow Once / Always Allow / Just Show Me)
            trust_ok, preview_only, denial_msg = self._resolve_app_trust_policy(
                app_name=front_app,
                bundle_id=cur_bundle_id,
                intent=normalized,
                dry_run=dry_run,
                task_cache=trust_cache,
            )
            if not trust_ok:
                logs.append(
                    StepExecutionLog(
                        index=step_idx,
                        kind="router",
                        status="denied",
                        duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                        detail=denial_msg or "Permission denied by user",
                    )
                )
                succeeded = False
                break
            step_status_ok = "preview" if preview_only else status_ok

            # 2. Single-pass 1-token semantic Route decision (reusing screen prefix cache!)
            live_static = (
                ()
                if self._explicit_ax_elements_fn
                else tuple(get_live_ax_cache().get_cached_static_texts())
            )
            ocr_injected = False
            ocr_ms = 0.0
            # Pre-route Vision OCR injection on question-like intents when AX static_texts is sparse
            # (Chrome web pages, PDFs, images): feeds `Visible text:` before routing & answering!
            if (
                self.use_ocr_qa
                and is_question_like_intent(normalized)
                and is_sparse_static_texts(live_static)
            ):
                live_static, ocr_ms, ocr_injected = _inject_ocr_text(live_static)

            screen = serialize_screen_prefix(
                front_app, elements, query=normalized, static_texts=live_static
            )
            # Screen-hash stagnation guard:
            # - For v1 routers without `done`: stop immediately on unchanged non-compound follow-up.
            # - For v2 routers with `done`: allow 1 observation with updated `history` so the model can
            #   emit `done`, then hard-stop if screen remains unchanged twice in a row.
            if step_idx > 0 and prev_screen_hash is not None and screen.screen_hash == prev_screen_hash:
                unchanged_screen_steps += 1
                if (not router_supports_done and not is_compound) or unchanged_screen_steps >= 2:
                    break
            else:
                unchanged_screen_steps = 0
            prev_screen_hash = screen.screen_hash

            r_dec = self.router.route(
                normalized,
                front_app,
                elements,
                history=done_history,
                screen=screen,
                route_threshold=self.route_threshold,
            )

            # 3. Unified Route Dispatch
            # If the router only abstained on a near-threshold concrete action (e.g. type p=0.78
            # or click p=0.79 < 0.80, or `done` on a follow-up step) and its top choice was NOT
            # genuinely `ask` ('q') or `decline` ('d'), promote that route cleanly!
            effective_route = r_dec.route
            if (
                r_dec.route == "ask"
                and r_dec.abstained
                and r_dec.raw_code not in ("q", "d")
                and r_dec.probs.get("ask", 0.0) < 0.40
                and r_dec.probs.get("decline", 0.0) < 0.40
            ):
                candidate_route = CODE_TO_ROUTE.get(r_dec.raw_code, "click")
                if candidate_route == "done" and (
                    (step_idx > 0 and r_dec.confidence >= 0.55) or r_dec.confidence >= 0.65
                ):
                    effective_route = "done"
                elif (
                    r_dec.confidence >= 0.65
                    or (explicit_click_cmd and candidate_route == "click")
                    or explicit_click_cmd
                ):
                    effective_route = (
                        candidate_route
                        if candidate_route in ("click", "type", "open", "press", "scroll")
                        else "click"
                    )

            if effective_route == "done":
                dur = round((time.perf_counter() - t_step0) * 1000.0, 2)
                detail_done = (
                    f"Already done: {normalized}"
                    if step_idx == 0
                    else f"Goal complete ({step_idx} step{'s' if step_idx != 1 else ''})"
                )
                logs.append(
                    StepExecutionLog(
                        index=step_idx,
                        kind="done",
                        status=step_status_ok,
                        duration_ms=dur,
                        detail=detail_done,
                        confidence=r_dec.confidence,
                        grounding_source="router:done",
                        timings_ms={**r_dec.timings_ms, "total_ms": dur},
                    )
                )
                succeeded = True
                break

            if effective_route == "answer":
                answer_screen = screen
                if (
                    self.use_ocr_qa
                    and not ocr_injected
                    and is_sparse_static_texts(live_static)
                ):
                    merged_static, post_ocr_ms, post_injected = _inject_ocr_text(live_static)
                    ocr_ms = round(ocr_ms + post_ocr_ms, 2)
                    if post_injected:
                        ocr_injected = True
                        answer_screen = serialize_screen_prefix(
                            front_app, elements, query=normalized, static_texts=merged_static
                        )
                ans_text, ans_ms = self.router.answer(
                    normalized, front_app, elements, screen=answer_screen
                )
                dur = round((time.perf_counter() - t_step0) * 1000.0, 2)
                ans_timings = {**r_dec.timings_ms, "answer_ms": ans_ms, "total_ms": dur}
                if ocr_injected or ocr_ms > 0.0:
                    ans_timings["ocr_ms"] = ocr_ms
                logs.append(
                    StepExecutionLog(
                        index=step_idx,
                        kind="answer",
                        status=status_ok,
                        duration_ms=dur,
                        detail=ans_text or "(no answer)",
                        confidence=r_dec.confidence,
                        grounding_source="router:answer+ocr" if ocr_injected else "router:answer",
                        timings_ms=ans_timings,
                    )
                )
                break

            if effective_route == "ask":
                # On a follow-up step, no further unambiguous action means prior step(s) finished the job
                if step_idx > 0 and not is_compound:
                    break
                dur = round((time.perf_counter() - t_step0) * 1000.0, 2)
                why = "low router confidence" if r_dec.abstained else "ambiguous target on screen"
                logs.append(
                    StepExecutionLog(
                        index=step_idx,
                        kind="ask",
                        status="needs_clarification",
                        duration_ms=dur,
                        detail=f"Clarification needed ({why}, p={r_dec.confidence:.2f})",
                        confidence=r_dec.confidence,
                        grounding_source="router:ask",
                        timings_ms={**r_dec.timings_ms, "total_ms": dur},
                    )
                )
                succeeded = False
                break

            if effective_route == "decline" and not explicit_click_cmd:
                if step_idx > 0 and not is_compound:
                    break
                dur = round((time.perf_counter() - t_step0) * 1000.0, 2)
                logs.append(
                    StepExecutionLog(
                        index=step_idx,
                        kind="decline",
                        status="declined",
                        duration_ms=dur,
                        detail=f"Declined: {normalized!r} is not available in {front_app}",
                        confidence=r_dec.confidence,
                        grounding_source="router:decline",
                        timings_ms={**r_dec.timings_ms, "total_ms": dur},
                    )
                )
                succeeded = False
                break

            step_settle_s = settle_s
            if effective_route == "open":
                app_arg, _ = self.router.extract_argument(
                    normalized, "open", front_app, elements, screen=screen
                )
                app_target = app_arg.strip() or front_app
                sig = ("open", app_target.lower())
                if sig == last_action_sig or (screen.screen_hash, sig[0], sig[1]) in seen_screen_actions:
                    break
                last_action_sig = sig
                seen_screen_actions.add((screen.screen_hash, sig[0], sig[1]))
                step = ActionStep(kind="open_app", app=app_target)
                step_log = self._run_one_step(
                    idx=step_idx,
                    step=step,
                    backend=backend,
                    dry_run=dry_run,
                    preview_only=preview_only,
                    window_only=window_only,
                    has_static_image=(static_image is not None),
                    overlay_dir=overlay_dir,
                    explicit_overlay_path=None,
                    active_abort=active_abort,
                    confirm_fn=confirm_fn,
                )
                logs.append(step_log)
                done_history.append(f"opened {app_target}")
                only_open_cmd = normalized.lower() in (
                    f"open {app_target.lower()}",
                    f"launch {app_target.lower()}",
                    f"switch to {app_target.lower()}",
                )
                if (
                    preview_only
                    or step_log.status not in ("ok", "dry_run", "preview")
                    or (not router_supports_done and only_open_cmd)
                ):
                    succeeded = step_log.status in ("ok", "dry_run", "preview")
                    break
                step_settle_s = max(settle_s, 0.45)

            elif effective_route == "press":
                key_arg, _ = self.router.extract_argument(
                    normalized, "press", front_app, elements, screen=screen
                )
                keys = tuple(
                    k.strip().lower()
                    for k in re.split(r"[+\s]+", key_arg.strip())
                    if k.strip()
                ) or ("enter",)
                sig = ("press", "+".join(keys))
                if sig == last_action_sig or (screen.screen_hash, sig[0], sig[1]) in seen_screen_actions:
                    break
                last_action_sig = sig
                seen_screen_actions.add((screen.screen_hash, sig[0], sig[1]))
                step = ActionStep(kind="hotkey", keys=keys)
                safety = assess_step_safety(
                    step, frontmost_app=front_app, allow_sensitive_apps=self.allow_sensitive_apps
                )
                if safety.requires_confirmation:
                    approved = confirm_fn(step, safety.reasons) if confirm_fn is not None else dry_run
                    if not approved:
                        logs.append(
                            StepExecutionLog(
                                index=step_idx,
                                kind="hotkey",
                                status="denied",
                                duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                                detail=f"User declined hotkey: {'+'.join(keys)}",
                            )
                        )
                        succeeded = False
                        break
                step_log = self._run_one_step(
                    idx=step_idx,
                    step=step,
                    backend=backend,
                    dry_run=dry_run,
                    preview_only=preview_only,
                    window_only=window_only,
                    has_static_image=(static_image is not None),
                    overlay_dir=overlay_dir,
                    explicit_overlay_path=None,
                    active_abort=active_abort,
                    confirm_fn=confirm_fn,
                )
                logs.append(step_log)
                done_history.append(f"pressed {'+'.join(keys)}")
                if (
                    preview_only
                    or step_log.status not in ("ok", "dry_run", "preview")
                    or (not router_supports_done and not is_compound)
                ):
                    succeeded = step_log.status in ("ok", "dry_run", "preview")
                    break

            elif effective_route == "scroll":
                dir_arg, _ = self.router.extract_argument(
                    normalized, "scroll", front_app, elements, screen=screen
                )
                dy = 8 if "up" in dir_arg.lower() else -8
                sig = ("scroll", "up" if dy > 0 else "down")
                if (screen.screen_hash, sig[0], sig[1]) in seen_screen_actions:
                    break
                last_action_sig = sig
                seen_screen_actions.add((screen.screen_hash, sig[0], sig[1]))
                step = ActionStep(kind="scroll", scroll_dy=dy)
                step_log = self._run_one_step(
                    idx=step_idx,
                    step=step,
                    backend=backend,
                    dry_run=dry_run,
                    preview_only=preview_only,
                    window_only=window_only,
                    has_static_image=(static_image is not None),
                    overlay_dir=overlay_dir,
                    explicit_overlay_path=None,
                    active_abort=active_abort,
                    confirm_fn=confirm_fn,
                )
                logs.append(step_log)
                done_history.append(f"scrolled {'up' if dy > 0 else 'down'}")
                if (
                    preview_only
                    or step_log.status not in ("ok", "dry_run", "preview")
                    or (not router_supports_done and not is_compound)
                ):
                    succeeded = step_log.status in ("ok", "dry_run", "preview")
                    break

            elif effective_route == "type":
                d_dec = self.router.decide(
                    normalized,
                    front_app,
                    elements,
                    history=done_history,
                    screen=screen,
                    decide_threshold=self.decide_threshold,
                )
                text_arg, _ = self.router.extract_argument(
                    normalized, "type", front_app, elements, screen=screen
                )
                sig = ("type", f"{d_dec.element_id}:{text_arg}")
                if sig == last_action_sig or (screen.screen_hash, sig[0], sig[1]) in seen_screen_actions:
                    break
                last_action_sig = sig
                seen_screen_actions.add((screen.screen_hash, sig[0], sig[1]))

                click_pt: tuple[float, float] | None = None
                ground_src = f"router:decide:{d_dec.element_id}"
                ground_conf = d_dec.confidence
                target_label = d_dec.element.label if d_dec.element is not None else normalized

                if d_dec.element is not None and d_dec.element.frame_pt is not None:
                    ex, ey, ew, eh = d_dec.element.frame_pt
                    click_pt = (round(ex + ew * 0.5, 2), round(ey + eh * 0.5, 2))
                else:
                    # Structural input fallback (mirrors click fallback): fresh AX search box -> Mantis v3 visual pointer!
                    if is_search_intent and self.use_ax_grounding:
                        if not dry_run and not self._explicit_search_resolver:
                            try:
                                self.ax_invalidate_fn(False)
                            except Exception:
                                pass
                        ax_s = self.contextual_search_resolver()
                        if ax_s is not None:
                            click_pt = (ax_s.x_pt, ax_s.y_pt)
                            ground_src = f"ax:{ax_s.strategy}"
                            ground_conf = ax_s.confidence
                            target_label = ax_s.element.label or "Search"
                    if click_pt is None and self.pointer is not None:
                        vis_step = ActionStep(
                            kind="fill_field",
                            target="search bar" if is_search_intent else normalized,
                            prefer_input=True,
                        )
                        grounded = self._ground_target(
                            step=vis_step,
                            backend=backend,
                            window_only=window_only,
                            is_static_dry_run=is_static_dry_run,
                        )
                        click_pt = (grounded.x_pt, grounded.y_pt)
                        ground_src = grounded.grounding_source
                        ground_conf = grounded.confidence or ground_conf
                        target_label = vis_step.target or normalized

                if click_pt is not None:
                    cx, cy = click_pt
                    self._emit_action_visual(
                        cx,
                        cy,
                        ground_src,
                        kind="type",
                        target=target_label,
                        text=text_arg,
                        preview_only=preview_only,
                    )
                    if not preview_only:
                        backend.click_at(cx, cy, button="left", clicks=1)
                        last_synthetic_pt = click_pt
                        if not dry_run:
                            self._sleep_interruptible(0.08, active_abort)
                        backend.press_hotkey(["cmd", "a"])
                if not preview_only:
                    backend.type_text(text_arg)
                    if is_search_intent:
                        backend.press_hotkey(["enter"])
                    if not dry_run:
                        try:
                            self.ax_invalidate_fn(False)
                        except Exception:
                            pass
                dur = round((time.perf_counter() - t_step0) * 1000.0, 2)
                detail_str = (
                    f"{'preview ' if preview_only else ''}type {self.profile.mask_text(text_arg)!r} "
                    f"[{ground_src}]"
                )
                logs.append(
                    StepExecutionLog(
                        index=step_idx,
                        kind="type",
                        status=step_status_ok,
                        duration_ms=dur,
                        detail=detail_str,
                        click_xy_pt=click_pt,
                        confidence=ground_conf,
                        grounding_source=ground_src,
                        timings_ms={**r_dec.timings_ms, "decide_ms": d_dec.timings_ms.get("total_ms", 0.0), "total_ms": dur},
                    )
                )
                self._emit_step_progress(
                    step_idx=step_idx, kind="type", status=step_status_ok, detail=detail_str, app_name=front_app
                )
                done_history.append(f"typed {text_arg!r}")
                if preview_only or (not router_supports_done and not is_compound):
                    break
                if is_search_intent:
                    step_settle_s = max(settle_s, 0.35)

            else:
                # Route == "click" (or explicit click / low-confidence fallthrough into hybrid cascade!)
                d_dec = self.router.decide(
                    normalized,
                    front_app,
                    elements,
                    history=done_history,
                    screen=screen,
                    decide_threshold=self.decide_threshold,
                )
                if d_dec.element is not None and d_dec.element.frame_pt is not None:
                    # State-aware toggle guard: don't toggle a switch that is ALREADY in the desired state!
                    m_state = re.match(
                        r"^(?:turn|switch)\s+(on|off)\b|^(enable|disable)\b",
                        normalized,
                        flags=re.IGNORECASE,
                    )
                    if m_state and d_dec.element.value in ("on", "off"):
                        raw_want = (m_state.group(1) or m_state.group(2) or "").lower()
                        desired = "on" if raw_want in ("on", "enable") else "off"
                        if d_dec.element.value == desired:
                            dur = round((time.perf_counter() - t_step0) * 1000.0, 2)
                            lbl = d_dec.element.label or normalized
                            logs.append(
                                StepExecutionLog(
                                    index=step_idx,
                                    kind="answer",
                                    status=status_ok,
                                    duration_ms=dur,
                                    detail=f"{lbl} is already {desired}.",
                                    confidence=d_dec.confidence,
                                    grounding_source=f"router:state_noop:{d_dec.element_id}",
                                    timings_ms={
                                        **r_dec.timings_ms,
                                        "decide_ms": d_dec.timings_ms.get("total_ms", 0.0),
                                        "total_ms": dur,
                                    },
                                )
                            )
                            done_history.append(f"{lbl} already {desired}")
                            if not is_compound:
                                break
                            continue

                    ex, ey, ew, eh = d_dec.element.frame_pt
                    cx, cy = round(ex + ew * 0.5, 2), round(ey + eh * 0.5, 2)
                    sig = ("click", f"{d_dec.element_id}:{d_dec.element.label}")
                    if sig == last_action_sig or (screen.screen_hash, sig[0], sig[1]) in seen_screen_actions:
                        break
                    last_action_sig = sig
                    seen_screen_actions.add((screen.screen_hash, sig[0], sig[1]))

                    # Destructive confirmation check on both user intent AND chosen AX label!
                    click_step = ActionStep(kind="click", target=d_dec.element.label or normalized)
                    safety = assess_step_safety(
                        click_step,
                        frontmost_app=front_app,
                        allow_sensitive_apps=self.allow_sensitive_apps,
                    )
                    needs_confirm = safety.requires_confirmation or is_destructive_text(normalized)
                    if needs_confirm:
                        if confirm_fn is not None and self.on_destructive_preview_callback is not None:
                            try:
                                self.on_destructive_preview_callback(
                                    cx, cy, d_dec.element.label or normalized, f"router:decide:{d_dec.element_id}"
                                )
                            except Exception:
                                pass
                        try:
                            reasons = safety.reasons or (f"Potentially irreversible click: {d_dec.element.label!r}",)
                            approved = confirm_fn(click_step, reasons) if confirm_fn is not None else dry_run
                        finally:
                            if self.on_destructive_preview_clear_callback is not None:
                                try:
                                    self.on_destructive_preview_clear_callback()
                                except Exception:
                                    pass
                        if not approved:
                            logs.append(
                                StepExecutionLog(
                                    index=step_idx,
                                    kind="click",
                                    status="denied",
                                    duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                                    detail=f"User declined destructive click: {d_dec.element.label!r}",
                                    click_xy_pt=(cx, cy),
                                    confidence=d_dec.confidence,
                                    grounding_source=f"router:decide:{d_dec.element_id}",
                                )
                            )
                            succeeded = False
                            break

                    if not preview_only:
                        backend.click_at(cx, cy, button="left", clicks=1)
                        last_synthetic_pt = (cx, cy)
                    self._emit_action_visual(
                        cx,
                        cy,
                        f"router:decide:{d_dec.element_id}",
                        kind="click",
                        target=d_dec.element.label or normalized,
                        preview_only=preview_only,
                    )
                    if not dry_run and not preview_only:
                        try:
                            self.ax_invalidate_fn(False)
                        except Exception:
                            pass
                    dur = round((time.perf_counter() - t_step0) * 1000.0, 2)
                    detail_str = (
                        f"{'preview ' if preview_only else ''}click {d_dec.element.label or normalized!r} "
                        f"[router:decide:{d_dec.element_id}] @ pt=({cx:.1f}, {cy:.1f})"
                    )
                    logs.append(
                        StepExecutionLog(
                            index=step_idx,
                            kind="click",
                            status=step_status_ok,
                            duration_ms=dur,
                            detail=detail_str,
                            click_xy_pt=(cx, cy),
                            confidence=d_dec.confidence,
                            grounding_source=f"router:decide:{d_dec.element_id}",
                            timings_ms={
                                **r_dec.timings_ms,
                                "decide_ms": d_dec.timings_ms.get("total_ms", 0.0),
                                "total_ms": dur,
                            },
                        )
                    )
                    self._emit_step_progress(
                        step_idx=step_idx, kind="click", status=step_status_ok, detail=detail_str, app_name=front_app
                    )
                    clicked_lbl = d_dec.element.label or normalized
                    done_history.append(f"clicked {clicked_lbl} [{d_dec.element.role_short}]")
                    if router_supports_done:
                        # Router v2: observe -> act -> settle -> re-observe until model predicts `done`!
                        if preview_only:
                            break
                        if d_dec.element.role in _NAV_ROLES:
                            step_settle_s = max(settle_s, 0.35)
                    else:
                        # Backward-compat v1 8-route bundle: stop unless compound or nav-role transition.
                        clicked_lbl_low = clicked_lbl.strip().lower()
                        is_nav_step = (d_dec.element.role in _NAV_ROLES) and not (
                            explicit_click_cmd and clicked_lbl_low and clicked_lbl_low in normalized.lower()
                        )
                        if preview_only or (not is_compound and not is_nav_step):
                            break
                        if is_nav_step:
                            step_settle_s = max(settle_s, 0.35)
                else:
                    # AX Decide returned `none` -> seamless fallback to Closed-Menu -> Vision OCR -> Mantis v3 MLX!
                    sig = ("visual_click", normalized.lower())
                    if sig == last_action_sig or (screen.screen_hash, sig[0], sig[1]) in seen_screen_actions:
                        break
                    last_action_sig = sig
                    seen_screen_actions.add((screen.screen_hash, sig[0], sig[1]))
                    fallback_step = ActionStep(kind="click", target=normalized)
                    safety = assess_step_safety(
                        fallback_step,
                        frontmost_app=front_app,
                        allow_sensitive_apps=self.allow_sensitive_apps,
                    )
                    if safety.requires_confirmation:
                        approved = confirm_fn(fallback_step, safety.reasons) if confirm_fn is not None else dry_run
                        if not approved:
                            logs.append(
                                StepExecutionLog(
                                    index=step_idx,
                                    kind="click",
                                    status="denied",
                                    duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                                    detail=f"User declined visual fallback click: {normalized!r}",
                                )
                            )
                            succeeded = False
                            break
                    step_log = self._run_one_step(
                        idx=step_idx,
                        step=fallback_step,
                        backend=backend,
                        dry_run=dry_run,
                        preview_only=preview_only,
                        window_only=window_only,
                        has_static_image=(static_image is not None),
                        overlay_dir=overlay_dir,
                        explicit_overlay_path=None,
                        is_destructive=safety.requires_confirmation,
                        active_abort=active_abort,
                        confirm_fn=confirm_fn,
                    )
                    logs.append(step_log)
                    self._emit_step_progress(
                        step_idx=step_idx,
                        kind=step_log.kind,
                        status=step_log.status,
                        detail=step_log.detail,
                        app_name=front_app,
                    )
                    if step_log.click_xy_pt is not None:
                        last_synthetic_pt = step_log.click_xy_pt
                    done_history.append(f"visual-clicked {normalized}")
                    if (
                        preview_only
                        or step_log.status not in ("ok", "dry_run", "preview")
                        or (not router_supports_done and not is_compound)
                    ):
                        succeeded = step_log.status in ("ok", "dry_run", "preview")
                        break

            # Wait briefly for UI to settle before next closed-loop observation
            if not dry_run and step_settle_s > 0:
                if self._sleep_interruptible(step_settle_s, active_abort):
                    succeeded = False
                    break

        total_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
        return TaskExecutionReport(
            intent=normalized,
            dry_run=dry_run,
            planner_backend="semantic_closed_loop",
            planning_ms=round(
                sum(s.timings_ms.get("suffix_ms", 0.0) for s in logs), 2
            ),
            total_ms=total_ms,
            succeeded=succeeded,
            steps=tuple(logs),
            frontmost_app=last_front_app,
        )

    def execute_plan(
        self,
        plan: ActionPlan,
        *,
        dry_run: bool = True,
        window_only: bool = False,
        static_image: Image.Image | None = None,
        overlay_dir: Path | None = None,
        explicit_overlay_path: Path | None = None,
        confirm_fn: ConfirmFn | None = None,
        abort_event: threading.Event | None = None,
        mcp_mode: bool = False,
        allow_mcp_blocked_apps: bool = False,
        bundle_id: str | None = None,
    ) -> TaskExecutionReport:
        """Execute an ActionPlan step-by-step with safety guardrails & Skydive abort hooks."""
        t_all0 = time.perf_counter()
        active_abort = abort_event if abort_event is not None else self.abort_event
        backend: MacOSBackend
        if dry_run:
            if isinstance(self.os_backend, DryRunMacOSBackend):
                backend = self.os_backend
                if static_image is not None:
                    backend.static_image = static_image
            else:
                backend = DryRunMacOSBackend(
                    static_image=static_image,
                    capture_delegate=self.os_backend if static_image is None else None,
                )
        else:
            backend = self.os_backend

        logs: list[StepExecutionLog] = []
        succeeded = True
        last_synthetic_pt: tuple[float, float] | None = None
        last_front_app: str | None = None
        trust_cache: dict[str, AppTrustPolicy] = {}
        live_cursor_fn = self.cursor_pos_fn or (
            None if (dry_run or not isinstance(backend, LiveMacOSBackend)) else _default_macos_cursor_pos
        )
        is_static_dry_run = (static_image is not None) or (
            isinstance(backend, DryRunMacOSBackend) and backend.static_image is not None
        )

        for idx, step in enumerate(plan.steps):
            t_step0 = time.perf_counter()

            # 1. Global Esc instant-abort hook
            if self._is_aborted(active_abort):
                logs.append(
                    StepExecutionLog(
                        index=idx,
                        kind=step.kind,
                        status="aborted",
                        duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                        detail="Esc instant-abort triggered; stopped plan cleanly",
                    )
                )
                succeeded = False
                break

            # 2. Skydive-style human takeover killswitch (mouse moved >45 pt since last click)
            if idx > 0 and last_synthetic_pt is not None and live_cursor_fn is not None:
                cur_pt = live_cursor_fn()
                if cur_pt is not None:
                    moved = math.hypot(
                        cur_pt[0] - last_synthetic_pt[0],
                        cur_pt[1] - last_synthetic_pt[1],
                    )
                    if moved > self.takeover_threshold_pt:
                        logs.append(
                            StepExecutionLog(
                                index=idx,
                                kind=step.kind,
                                status="aborted",
                                duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                                detail=f"Human takeover detected (cursor moved {moved:.0f}pt); yielded control",
                            )
                        )
                        succeeded = False
                        break

            front_app = backend.get_frontmost_app()
            last_front_app = front_app or last_front_app
            cur_bundle_id = self._get_bundle_id(backend, bundle_id)
            focused_role = self._get_focused_role(backend, dry_run=dry_run)
            safety = assess_step_safety(
                step,
                frontmost_app=front_app,
                bundle_id=cur_bundle_id,
                focused_role=focused_role,
                allow_sensitive_apps=self.allow_sensitive_apps,
                mcp_mode=mcp_mode,
                allow_mcp_blocked_apps=allow_mcp_blocked_apps,
            )

            if not safety.allowed:
                logs.append(
                    StepExecutionLog(
                        index=idx,
                        kind=step.kind,
                        status="blocked",
                        duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                        detail="; ".join(safety.reasons),
                    )
                )
                succeeded = False
                break

            # Per-app trust policy (Allow Once / Always Allow / Just Show Me)
            trust_ok, preview_only, denial_msg = self._resolve_app_trust_policy(
                app_name=front_app,
                bundle_id=cur_bundle_id,
                intent=plan.intent,
                dry_run=dry_run,
                task_cache=trust_cache,
            )
            if not trust_ok:
                logs.append(
                    StepExecutionLog(
                        index=idx,
                        kind=step.kind,
                        status="denied",
                        duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                        detail=denial_msg or "Permission denied by user",
                    )
                )
                succeeded = False
                break

            pregrounded: _GroundedTarget | None = None
            if safety.requires_confirmation:
                # Skydive destructive preview reticle: ground target BEFORE confirmation so the
                # translucent target ring highlights the exact button (`Send`/`Submit`/`Delete`/`Pay`).
                preview_shown = False
                if (
                    step.kind in ("click", "fill_field")
                    and confirm_fn is not None
                    and self.on_destructive_preview_callback is not None
                    and self.pointer is not None
                ):
                    try:
                        pregrounded = self._ground_target(
                            step=step,
                            backend=backend,
                            window_only=window_only,
                            is_static_dry_run=is_static_dry_run,
                        )
                        self.on_destructive_preview_callback(
                            pregrounded.x_pt,
                            pregrounded.y_pt,
                            step.target or "",
                            pregrounded.grounding_source,
                        )
                        preview_shown = True
                    except Exception:
                        pregrounded = None

                try:
                    # Default-safe: if no confirm_fn is provided in live mode, refuse to proceed
                    approved = confirm_fn(step, safety.reasons) if confirm_fn is not None else dry_run
                finally:
                    if preview_shown and self.on_destructive_preview_clear_callback is not None:
                        try:
                            self.on_destructive_preview_clear_callback()
                        except Exception:
                            pass

                if self._is_aborted(active_abort):
                    logs.append(
                        StepExecutionLog(
                            index=idx,
                            kind=step.kind,
                            status="aborted",
                            duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                            detail="Esc instant-abort triggered during confirmation",
                            click_xy_pt=(pregrounded.x_pt, pregrounded.y_pt) if pregrounded else None,
                            grounding_source=pregrounded.grounding_source if pregrounded else None,
                        )
                    )
                    succeeded = False
                    break

                if not approved:
                    logs.append(
                        StepExecutionLog(
                            index=idx,
                            kind=step.kind,
                            status="denied",
                            duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                            detail=f"User declined confirmation: {'; '.join(safety.reasons)}",
                            click_xy_pt=(pregrounded.x_pt, pregrounded.y_pt) if pregrounded else None,
                            grounding_source=pregrounded.grounding_source if pregrounded else None,
                        )
                    )
                    succeeded = False
                    break

            step_log = self._run_one_step(
                idx=idx,
                step=step,
                backend=backend,
                dry_run=dry_run,
                preview_only=preview_only,
                window_only=window_only,
                has_static_image=(static_image is not None),
                overlay_dir=overlay_dir,
                explicit_overlay_path=explicit_overlay_path if len(plan.steps) == 1 else None,
                is_destructive=safety.requires_confirmation,
                pregrounded=pregrounded,
                active_abort=active_abort,
                confirm_fn=confirm_fn,
            )
            logs.append(step_log)
            self._emit_step_progress(
                step_idx=idx,
                kind=step_log.kind,
                status=step_log.status,
                detail=step_log.detail,
                app_name=front_app,
            )
            if step_log.click_xy_pt is not None and step_log.status in ("ok", "dry_run"):
                last_synthetic_pt = step_log.click_xy_pt
            if step_log.status in ("error", "blocked", "denied", "aborted"):
                succeeded = False
                break

        total_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
        return TaskExecutionReport(
            intent=plan.intent,
            dry_run=dry_run,
            planner_backend=plan.planner_backend,
            planning_ms=plan.planning_ms,
            total_ms=total_ms,
            succeeded=succeeded,
            steps=tuple(logs),
            frontmost_app=last_front_app,
        )

    def _ground_target(
        self,
        *,
        step: ActionStep,
        backend: MacOSBackend,
        window_only: bool,
        is_static_dry_run: bool,
        pre_ax_checked: bool = False,
        pre_ax_match: AXMatchResult | None = None,
        pre_ax_ms: float = 0.0,
    ) -> _GroundedTarget:
        target = step.target or ""
        prefer_input = bool(step.prefer_input or step.kind == "fill_field")
        capture_ms = 0.0
        ground_ms = float(pre_ax_ms)

        # Layer 1.5: Try live macOS Accessibility tree first (~30-60 ms cold, <1 ms observer-cached)
        ax_match: AXMatchResult | None = pre_ax_match
        if not pre_ax_checked and self.use_ax_grounding and not is_static_dry_run:
            t_ax0 = time.perf_counter()
            ax_match = self.ax_resolver(target, prefer_input)
            ground_ms += (time.perf_counter() - t_ax0) * 1000.0

        if ax_match is not None:
            # Ambiguous Layer 1.5 AX match (multiple close candidates) -> disambiguate with Mantis v2!
            if ax_match.ambiguous and len(ax_match.candidates) >= 2 and self.pointer is not None:
                t_c0 = time.perf_counter()
                img, region = backend.capture(window_only=window_only)
                capture_ms += (time.perf_counter() - t_c0) * 1000.0

                t_g0 = time.perf_counter()
                pred = self.pointer.predict(
                    img,
                    target,
                    coarse_to_fine=step.coarse_to_fine,
                )
                ground_ms += (time.perf_counter() - t_g0) * 1000.0
                vx_pt, vy_pt = norm_to_screen_pt(pred.x_norm, pred.y_norm, region)
                picked = select_ax_candidate_near_point(ax_match.candidates, vx_pt, vy_pt)
                if picked is not None:
                    px_pt, py_pt = picked.center_pt
                    return _GroundedTarget(
                        x_pt=px_pt,
                        y_pt=py_pt,
                        click_xy_norm=_screen_pt_to_norm(px_pt, py_pt, region),
                        confidence=pred.window_prob,
                        grounding_source=f"ax_disambiguated:{ax_match.strategy}",
                        used_coarse_to_fine=pred.used_coarse_to_fine,
                        captured_image=img,
                        captured_region=region,
                        pred=pred,
                        capture_ms=capture_ms,
                        ground_ms=ground_ms,
                    )
                return _GroundedTarget(
                    x_pt=vx_pt,
                    y_pt=vy_pt,
                    click_xy_norm=(pred.x_norm, pred.y_norm),
                    confidence=pred.window_prob,
                    grounding_source="mlx_visual_disambiguated",
                    used_coarse_to_fine=pred.used_coarse_to_fine,
                    captured_image=img,
                    captured_region=region,
                    pred=pred,
                    capture_ms=capture_ms,
                    ground_ms=ground_ms,
                )

            return _GroundedTarget(
                x_pt=ax_match.x_pt,
                y_pt=ax_match.y_pt,
                click_xy_norm=None,
                confidence=ax_match.confidence,
                grounding_source=f"ax:{ax_match.strategy}",
                used_coarse_to_fine=False,
                capture_ms=capture_ms,
                ground_ms=ground_ms,
            )

        # Layer 2 capture (shared by Layer 1.75 Vision OCR bridge and Layer 2 Mantis MLX)
        t_c0 = time.perf_counter()
        img, region = backend.capture(window_only=window_only)
        capture_ms += (time.perf_counter() - t_c0) * 1000.0

        # Layer 1.75: Native Apple Vision OCR bridge (~7-15 ms warm) for unambiguous text targets
        should_use_ocr = (
            self.use_ocr_grounding
            and not prefer_input
            and (self._explicit_ocr_resolver or not is_static_dry_run)
        )
        if should_use_ocr:
            t_ocr0 = time.perf_counter()
            ocr_match = self.ocr_resolver(img, target, prefer_input)
            ground_ms += (time.perf_counter() - t_ocr0) * 1000.0
            if ocr_match is not None and not ocr_match.ambiguous:
                ox_pt, oy_pt = norm_to_screen_pt(ocr_match.x_norm, ocr_match.y_norm, region)
                return _GroundedTarget(
                    x_pt=ox_pt,
                    y_pt=oy_pt,
                    click_xy_norm=(ocr_match.x_norm, ocr_match.y_norm),
                    confidence=ocr_match.confidence,
                    grounding_source=f"vision_ocr:{ocr_match.strategy}",
                    used_coarse_to_fine=False,
                    captured_image=img,
                    captured_region=region,
                    pred=None,
                    capture_ms=capture_ms,
                    ground_ms=ground_ms,
                )

        # Layer 2: Mantis v3 6-bit MLX visual pointer (~254 ms fresh / ~15.5 ms cached)
        t_g0 = time.perf_counter()
        pred = self.pointer.predict(
            img,
            target,
            coarse_to_fine=step.coarse_to_fine,
        )
        ground_ms += (time.perf_counter() - t_g0) * 1000.0
        x_pt, y_pt = norm_to_screen_pt(pred.x_norm, pred.y_norm, region)
        return _GroundedTarget(
            x_pt=x_pt,
            y_pt=y_pt,
            click_xy_norm=(pred.x_norm, pred.y_norm),
            confidence=pred.window_prob,
            grounding_source="mlx_visual",
            used_coarse_to_fine=pred.used_coarse_to_fine,
            captured_image=img,
            captured_region=region,
            pred=pred,
            capture_ms=capture_ms,
            ground_ms=ground_ms,
        )

    def _did_ui_change(
        self,
        *,
        before_img: Image.Image,
        after_img: Image.Image,
        click_xy_norm: tuple[float, float],
        before_app: str | None,
        after_app: str | None,
        before_ax_state: Any,
        after_ax_state: Any,
    ) -> bool:
        if before_app != after_app:
            return True
        if before_ax_state is not None and after_ax_state is not None and before_ax_state != after_ax_state:
            return True
        local_diff = compute_local_patch_diff(
            before_img,
            after_img,
            click_xy_norm[0],
            click_xy_norm[1],
            patch_radius_px=48,
        )
        if local_diff >= self.verify_local_diff_threshold:
            return True
        sig_before = compute_frame_signature(before_img, menu_bar_mask_fraction=0.045)
        sig_after = compute_frame_signature(after_img, menu_bar_mask_fraction=0.045)
        global_diff = frame_diff_ratio(sig_before, sig_after)
        return global_diff >= self.verify_global_diff_threshold

    def _run_one_step(
        self,
        *,
        idx: int,
        step: ActionStep,
        backend: MacOSBackend,
        dry_run: bool,
        preview_only: bool = False,
        window_only: bool,
        has_static_image: bool = False,
        overlay_dir: Path | None,
        explicit_overlay_path: Path | None,
        is_destructive: bool = False,
        pregrounded: _GroundedTarget | None = None,
        active_abort: threading.Event | None = None,
        confirm_fn: ConfirmFn | None = None,
    ) -> StepExecutionLog:
        t0 = time.perf_counter()
        status = "preview" if preview_only else ("dry_run" if dry_run else "ok")

        def _after_live_mutation(*, include_menus: bool = False) -> None:
            if not dry_run and not preview_only:
                try:
                    self.ax_invalidate_fn(include_menus)
                except Exception:
                    pass

        try:
            if step.kind == "open_app":
                assert step.app is not None
                if not preview_only:
                    backend.open_app(step.app)
                _after_live_mutation(include_menus=True)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{'preview ' if preview_only else ''}open -a {step.app!r}",
                )

            if step.kind == "hotkey":
                if not preview_only:
                    backend.press_hotkey(step.keys)
                _after_live_mutation(include_menus=False)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{'preview ' if preview_only else ''}hotkey {'+'.join(step.keys)}",
                )

            if step.kind == "type":
                text = step.text or ""
                if not preview_only:
                    backend.type_text(text)
                _after_live_mutation(include_menus=False)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{'preview ' if preview_only else ''}type {self.profile.mask_text(text)!r}",
                )

            if step.kind == "contextual_search":
                query = (step.text or "").strip()
                is_static_dry_run = has_static_image or (
                    isinstance(backend, DryRunMacOSBackend) and backend.static_image is not None
                )
                search_match: AXMatchResult | None = None
                ground_ms = 0.0
                if self.use_ax_grounding and (self._explicit_search_resolver or not is_static_dry_run):
                    t_s0 = time.perf_counter()
                    search_match = self.contextual_search_resolver()
                    ground_ms = (time.perf_counter() - t_s0) * 1000.0

                if search_match is not None:
                    if not preview_only:
                        backend.click_at(search_match.x_pt, search_match.y_pt, button="left", clicks=1)
                    self._emit_action_visual(
                        search_match.x_pt,
                        search_match.y_pt,
                        f"ax:{search_match.strategy}",
                        kind="type",
                        target=search_match.element.label or "search",
                        text=query,
                        preview_only=preview_only,
                    )
                    if not preview_only:
                        if not dry_run:
                            if self._sleep_interruptible(0.08, active_abort):
                                return StepExecutionLog(
                                    index=idx,
                                    kind=step.kind,
                                    status="aborted",
                                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                    detail="Esc instant-abort triggered during contextual search",
                                )
                        backend.press_hotkey(["cmd", "a"])
                        backend.type_text(query)
                        backend.press_hotkey(["enter"])
                    _after_live_mutation(include_menus=False)
                    dur = round((time.perf_counter() - t0) * 1000.0, 2)
                    return StepExecutionLog(
                        index=idx,
                        kind=step.kind,
                        status=status,
                        duration_ms=dur,
                        detail=(
                            f"contextual_search {query!r} in "
                            f"{search_match.element.label or search_match.element.role!r}"
                        ),
                        click_xy_pt=(search_match.x_pt, search_match.y_pt),
                        confidence=search_match.confidence,
                        grounding_source=f"ax:{search_match.strategy}",
                        timings_ms={"ground_ms": round(ground_ms, 2), "total_ms": dur},
                    )

                # Fallback: no search field on current page/app -> open new browser search tab
                backend.press_hotkey(["cmd", "t"])
                if not dry_run:
                    if self._sleep_interruptible(0.22, active_abort):
                        return StepExecutionLog(
                            index=idx,
                            kind=step.kind,
                            status="aborted",
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            detail="Esc instant-abort triggered during web search fallback",
                        )
                backend.type_text(query)
                backend.press_hotkey(["enter"])
                _after_live_mutation(include_menus=False)
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=dur,
                    detail=f"web_search_fallback {query!r}",
                    grounding_source="os:web_search_fallback",
                    timings_ms={"ground_ms": round(ground_ms, 2), "total_ms": dur},
                )

            if step.kind == "scroll":
                if not preview_only:
                    backend.scroll(step.scroll_dy)
                _after_live_mutation(include_menus=False)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{'preview ' if preview_only else ''}scroll dy={step.scroll_dy}",
                )

            if step.kind == "wait":
                if not preview_only:
                    if not dry_run and active_abort is not None and step.seconds > 0:
                        if self._sleep_interruptible(step.seconds, active_abort):
                            return StepExecutionLog(
                                index=idx,
                                kind=step.kind,
                                status="aborted",
                                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                                detail="Esc instant-abort triggered during wait",
                            )
                    else:
                        backend.wait(step.seconds)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"{'preview ' if preview_only else ''}wait {step.seconds:.2f}s",
                )

            if step.kind == "confirm":
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"confirmed: {step.reason or 'proceed'}",
                )

            if step.kind in ("click", "fill_field"):
                target = step.target or ""
                out_overlay = explicit_overlay_path or (
                    overlay_dir / f"step_{idx:02d}_{step.kind}.png" if overlay_dir else None
                )
                is_static_dry_run = has_static_image or (
                    isinstance(backend, DryRunMacOSBackend) and backend.static_image is not None
                )

                # Phase 9: Try closed-menu AXMenuBar press when visible AX misses on simple left clicks
                can_try_closed_menu = (
                    step.kind == "click"
                    and pregrounded is None
                    and not step.prefer_input
                    and step.button == "left"
                    and step.clicks == 1
                    and self.use_closed_menus
                    and (self._explicit_menu_resolver or not is_static_dry_run)
                )
                pre_ax_checked = False
                pre_ax_match: AXMatchResult | None = None
                pre_ax_ms = 0.0
                if can_try_closed_menu:
                    # Only invoke closed menu if no direct visible AX match exists first
                    if self.use_ax_grounding and not is_static_dry_run:
                        t_ax0 = time.perf_counter()
                        pre_ax_match = self.ax_resolver(target, False)
                        pre_ax_ms = (time.perf_counter() - t_ax0) * 1000.0
                        pre_ax_checked = True
                    if pre_ax_match is None:
                        t_m0 = time.perf_counter()
                        menu_match = self.menu_resolver(target)
                        menu_ground_ms = (time.perf_counter() - t_m0) * 1000.0
                        if menu_match is not None and not menu_match.ambiguous:
                            if is_destructive_text(menu_match.item.title) and not is_destructive:
                                approved = (
                                    confirm_fn(
                                        step,
                                        (
                                            f"Destructive menu item detected: "
                                            f"{' > '.join(menu_match.item.path)!r}",
                                        ),
                                    )
                                    if confirm_fn is not None
                                    else dry_run
                                )
                                if not approved:
                                    dur = round((time.perf_counter() - t0) * 1000.0, 2)
                                    return StepExecutionLog(
                                        index=idx,
                                        kind=step.kind,
                                        status="denied",
                                        duration_ms=dur,
                                        detail=(
                                            f"User declined destructive menu item: "
                                            f"{' > '.join(menu_match.item.path)!r}"
                                        ),
                                        confidence=menu_match.confidence,
                                        grounding_source=f"ax_menu:{menu_match.strategy}",
                                        timings_ms={"ground_ms": round(menu_ground_ms, 2), "total_ms": dur},
                                    )
                            pressed_ok = True if dry_run else bool(self.menu_press_fn(menu_match.item.ax_ref))
                            if pressed_ok:
                                _after_live_mutation(include_menus=False)
                                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                                menu_path_str = " > ".join(menu_match.item.path) or menu_match.item.title
                                return StepExecutionLog(
                                    index=idx,
                                    kind=step.kind,
                                    status=status,
                                    duration_ms=dur,
                                    detail=f"menu_press {menu_path_str!r} [ax_menu:{menu_match.strategy}]",
                                    confidence=menu_match.confidence,
                                    grounding_source=f"ax_menu:{menu_match.strategy}",
                                    timings_ms={"ground_ms": round(menu_ground_ms, 2), "total_ms": dur},
                                )

                grounded = pregrounded or self._ground_target(
                    step=step,
                    backend=backend,
                    window_only=window_only,
                    is_static_dry_run=is_static_dry_run,
                    pre_ax_checked=pre_ax_checked,
                    pre_ax_match=pre_ax_match,
                    pre_ax_ms=pre_ax_ms,
                )
                x_pt, y_pt = grounded.x_pt, grounded.y_pt
                click_xy_norm = grounded.click_xy_norm
                confidence = grounded.confidence
                grounding_source = grounded.grounding_source
                used_ctf = grounded.used_coarse_to_fine
                capture_ms = grounded.capture_ms
                ground_ms = grounded.ground_ms
                click_inject_ms = 0.0
                verify_ms = 0.0
                retry_ms = 0.0
                verified: bool | None = None
                retried = False
                retry_source: str | None = None
                pred = grounded.pred
                img = grounded.captured_image
                region = grounded.captured_region

                should_verify = (
                    self.verify_clicks
                    and not dry_run
                    and not preview_only
                    and not is_destructive
                    and not is_static_dry_run
                )
                live_ax_state_fn = self.ax_state_fn or (
                    get_focused_ax_signature if (should_verify and isinstance(backend, LiveMacOSBackend)) else None
                )

                before_img: Image.Image | None = None
                before_region: ScreenRegion | None = None
                before_app: str | None = None
                before_ax_state: Any = None
                if should_verify:
                    t_vb0 = time.perf_counter()
                    if img is not None and region is not None:
                        before_img, before_region = img, region
                    else:
                        before_img, before_region = backend.capture(window_only=window_only)
                    before_app = backend.get_frontmost_app()
                    before_ax_state = live_ax_state_fn() if live_ax_state_fn is not None else None
                    verify_ms += (time.perf_counter() - t_vb0) * 1000.0

                if self._is_aborted(active_abort):
                    return StepExecutionLog(
                        index=idx,
                        kind=step.kind,
                        status="aborted",
                        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        detail="Esc instant-abort triggered before click injection",
                    )

                t_clk0 = time.perf_counter()
                if not preview_only:
                    backend.click_at(x_pt, y_pt, button=step.button, clicks=step.clicks)
                click_inject_ms += (time.perf_counter() - t_clk0) * 1000.0
                _after_live_mutation(include_menus=False)
                self._emit_action_visual(
                    x_pt,
                    y_pt,
                    grounding_source,
                    kind=step.kind,
                    target=target,
                    text=step.text or "",
                    preview_only=preview_only,
                )

                # Closed-loop post-click verification + 1 automatic fallback retry
                if should_verify and before_img is not None and before_region is not None:
                    if self._sleep_interruptible(self.verify_settle_s, active_abort):
                        return StepExecutionLog(
                            index=idx,
                            kind=step.kind,
                            status="aborted",
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            detail="Esc instant-abort triggered during post-click verification",
                            click_xy_pt=(x_pt, y_pt),
                            grounding_source=grounding_source,
                        )

                    t_va0 = time.perf_counter()
                    after_img, after_region = backend.capture(window_only=window_only)
                    after_app = backend.get_frontmost_app()
                    after_ax_state = live_ax_state_fn() if live_ax_state_fn is not None else None
                    click_norm_for_verify = click_xy_norm or _screen_pt_to_norm(x_pt, y_pt, before_region)
                    verified = self._did_ui_change(
                        before_img=before_img,
                        after_img=after_img,
                        click_xy_norm=click_norm_for_verify,
                        before_app=before_app,
                        after_app=after_app,
                        before_ax_state=before_ax_state,
                        after_ax_state=after_ax_state,
                    )
                    verify_ms += (time.perf_counter() - t_va0) * 1000.0

                    if not verified and self.pointer is not None and not self._is_aborted(active_abort):
                        retry_mode: CoarseToFineConfig | CoarseToFineMode | None = None
                        if grounding_source.startswith(("ax", "vision_ocr")):
                            retry_mode = step.coarse_to_fine
                            retry_source = "fallback:mlx_visual"
                        elif not used_ctf:
                            retry_mode = "always"
                            retry_source = "fallback:mlx_2stage_zoom"

                        if retry_source is not None:
                            t_ret0 = time.perf_counter()
                            retried = True
                            retry_pred = self.pointer.predict(
                                after_img,
                                target,
                                coarse_to_fine=retry_mode,
                            )
                            rx_pt, ry_pt = norm_to_screen_pt(
                                retry_pred.x_norm, retry_pred.y_norm, after_region
                            )
                            if not self._is_aborted(active_abort):
                                t_rclk0 = time.perf_counter()
                                backend.click_at(rx_pt, ry_pt, button=step.button, clicks=step.clicks)
                                click_inject_ms += (time.perf_counter() - t_rclk0) * 1000.0
                                x_pt, y_pt = rx_pt, ry_pt
                                click_xy_norm = (retry_pred.x_norm, retry_pred.y_norm)
                                confidence = retry_pred.window_prob
                                used_ctf = retry_pred.used_coarse_to_fine
                                pred = retry_pred
                                img = after_img
                                grounding_source = f"{grounding_source}->{retry_source}"
                                if self.on_click_callback is not None:
                                    try:
                                        self.on_click_callback(x_pt, y_pt, grounding_source)
                                    except Exception:
                                        pass
                                if not self._sleep_interruptible(self.verify_settle_s, active_abort):
                                    after2_img, _ = backend.capture(window_only=window_only)
                                    after2_app = backend.get_frontmost_app()
                                    after2_ax = (
                                        live_ax_state_fn() if live_ax_state_fn is not None else None
                                    )
                                    verified = self._did_ui_change(
                                        before_img=after_img,
                                        after_img=after2_img,
                                        click_xy_norm=click_xy_norm,
                                        before_app=after_app,
                                        after_app=after2_app,
                                        before_ax_state=after_ax_state,
                                        after_ax_state=after2_ax,
                                    )
                            retry_ms = (time.perf_counter() - t_ret0) * 1000.0

                overlay_str: str | None = None
                if out_overlay is not None and img is not None and pred is not None:
                    badge = (
                        f"{target[:28]} | {pred.timings_ms.get('total_ms', 0.0):.0f}ms "
                        f"| p={pred.window_prob:.2f}"
                    )
                    save_click_overlay(
                        img,
                        pred.x_norm,
                        pred.y_norm,
                        out_overlay,
                        label=badge,
                        crop_box_px=pred.crop_box_px,
                    )
                    overlay_str = str(out_overlay)

                detail = (
                    f"{'preview ' if preview_only else ''}click {target!r} [{grounding_source}] "
                    f"@ pt=({x_pt:.1f}, {y_pt:.1f})"
                )
                if retried:
                    detail += f" (retried -> verified={verified})"

                if step.kind == "fill_field":
                    value = self._resolve_fill_value(step)
                    if value is None:
                        dur = round((time.perf_counter() - t0) * 1000.0, 2)
                        return StepExecutionLog(
                            index=idx,
                            kind=step.kind,
                            status="skipped",
                            duration_ms=dur,
                            detail=f"No profile value for key={step.profile_key!r} / target={target!r}",
                            click_xy_norm=click_xy_norm,
                            click_xy_pt=(x_pt, y_pt),
                            confidence=confidence,
                            grounding_source=grounding_source,
                            overlay_path=overlay_str,
                            used_coarse_to_fine=used_ctf,
                            timings_ms={
                                "capture_ms": round(capture_ms, 2),
                                "ground_ms": round(ground_ms, 2),
                                "click_inject_ms": round(click_inject_ms, 2),
                                "verify_ms": round(verify_ms, 2),
                                "retry_ms": round(retry_ms, 2),
                                "total_ms": dur,
                            },
                            verified=verified,
                            retried=retried,
                            retry_source=retry_source,
                        )
                    if not preview_only:
                        backend.press_hotkey(["cmd", "a"])
                        backend.type_text(value)
                    detail = (
                        f"{'preview ' if preview_only else ''}fill_field {target!r} "
                        f"[{grounding_source}] -> {self.profile.mask_text(value)!r}"
                    )

                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                step_timings: dict[str, float] = {
                    "capture_ms": round(capture_ms, 2),
                    "ground_ms": round(ground_ms, 2),
                    "click_inject_ms": round(click_inject_ms, 2),
                    "verify_ms": round(verify_ms, 2),
                    "retry_ms": round(retry_ms, 2),
                    "total_ms": dur,
                }
                if pred is not None and pred.timings_ms:
                    for k in ("resize_ms", "fuzzy_diff_ms", "vision_ms", "llm_prefill_ms", "pointer_head_ms"):
                        if k in pred.timings_ms:
                            step_timings[k] = float(pred.timings_ms[k])
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=dur,
                    detail=detail,
                    click_xy_norm=click_xy_norm,
                    click_xy_pt=(x_pt, y_pt),
                    confidence=confidence,
                    grounding_source=grounding_source,
                    overlay_path=overlay_str,
                    used_coarse_to_fine=used_ctf,
                    timings_ms=step_timings,
                    verified=verified,
                    retried=retried,
                    retry_source=retry_source,
                )

            return StepExecutionLog(
                index=idx,
                kind=step.kind,
                status="error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail=f"Unsupported step kind: {step.kind!r}",
            )
        except Exception as exc:
            return StepExecutionLog(
                index=idx,
                kind=step.kind,
                status="error",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail=f"{type(exc).__name__}: {exc}",
            )

    def _resolve_fill_value(self, step: ActionStep) -> str | None:
        if step.text:
            return step.text
        if step.profile_key:
            val = self.profile.get_by_key(step.profile_key)
            if val:
                return val
        if step.target:
            resolved = self.profile.resolve_field_value(step.target)
            if resolved is not None:
                return resolved[1]
        return None
