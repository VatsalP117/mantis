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
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from PIL import Image

from mantis.mlx.runtime import CoarseToFineConfig, CoarseToFineMode, PointerClickResult
from mantis.runner.ax_grounding import AXMatchResult, resolve_live_ax_target
from mantis.runner.macos_os import (
    DryRunMacOSBackend,
    LiveMacOSBackend,
    MacOSBackend,
    ScreenRegion,
    norm_to_screen_pt,
    save_click_overlay,
)
from mantis.runner.planner import ActionPlan, ActionStep, PlannerBackend, RulePlanner
from mantis.runner.profile import UserProfile
from mantis.runner.safety import assess_step_safety

ConfirmFn = Callable[[ActionStep, tuple[str, ...]], bool]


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
    status: str  # "ok" | "dry_run" | "blocked" | "denied" | "skipped" | "error"
    duration_ms: float
    detail: str
    click_xy_norm: tuple[float, float] | None = None
    click_xy_pt: tuple[float, float] | None = None
    confidence: float | None = None
    grounding_source: str | None = None  # "ax:<strategy>" | "mlx_visual"
    overlay_path: str | None = None
    used_coarse_to_fine: bool = False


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "dry_run": self.dry_run,
            "planner_backend": self.planner_backend,
            "planning_ms": self.planning_ms,
            "total_ms": self.total_ms,
            "succeeded": self.succeeded,
            "steps": [asdict(s) for s in self.steps],
        }


AXResolverFn = Callable[[str, bool], AXMatchResult | None]
CursorPosFn = Callable[[], tuple[float, float] | None]
ClickReticleCallback = Callable[[float, float, str], None]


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


class MantisEverydayRunner:
    """Unified 3-layer local macOS computer-use runner (OS + Hybrid AX/MLX + Planner)."""

    def __init__(
        self,
        pointer: VisualPointerEngine,
        *,
        planner: PlannerBackend | None = None,
        profile: UserProfile | None = None,
        os_backend: MacOSBackend | None = None,
        allow_sensitive_apps: bool = False,
        use_ax_grounding: bool = True,
        ax_resolver: AXResolverFn | None = None,
        cursor_pos_fn: CursorPosFn | None = None,
        takeover_threshold_pt: float = 45.0,
        on_click_callback: ClickReticleCallback | None = None,
    ) -> None:
        self.pointer = pointer
        self.planner: PlannerBackend = planner or RulePlanner()
        self.profile: UserProfile = profile or UserProfile()
        self.os_backend: MacOSBackend = os_backend or LiveMacOSBackend()
        self.allow_sensitive_apps = allow_sensitive_apps
        self.use_ax_grounding = use_ax_grounding
        self.ax_resolver: AXResolverFn = ax_resolver or (
            lambda target, prefer_input: resolve_live_ax_target(target, prefer_input=prefer_input)
        )
        self.cursor_pos_fn: CursorPosFn | None = cursor_pos_fn
        self.takeover_threshold_pt = float(takeover_threshold_pt)
        self.on_click_callback = on_click_callback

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
    ) -> TaskExecutionReport:
        """Bucket 1: Instant 1-step visual click (`~235 ms`)."""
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
        )
        return report

    def run_task(
        self,
        intent: str,
        *,
        dry_run: bool = True,
        window_only: bool = False,
        static_image: Image.Image | None = None,
        overlay_dir: str | Path | None = None,
        confirm_fn: ConfirmFn | None = None,
    ) -> TaskExecutionReport:
        """Plan via System 2 and execute via OS Primitives + System 1."""
        plan = self.planner.plan(intent, profile=self.profile)
        return self.execute_plan(
            plan,
            dry_run=dry_run,
            window_only=window_only,
            static_image=static_image,
            overlay_dir=Path(overlay_dir) if overlay_dir else None,
            confirm_fn=confirm_fn,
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
    ) -> TaskExecutionReport:
        """Execute an ActionPlan step-by-step with safety guardrails enforced on every step."""
        t_all0 = time.perf_counter()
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
        live_cursor_fn = self.cursor_pos_fn or (None if dry_run else _default_macos_cursor_pos)

        for idx, step in enumerate(plan.steps):
            t_step0 = time.perf_counter()

            # Skydive-style human takeover killswitch: if user moved the mouse after a
            # prior synthetic click in a multi-step plan, immediately yield control.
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
            safety = assess_step_safety(
                step,
                frontmost_app=front_app,
                allow_sensitive_apps=self.allow_sensitive_apps,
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

            if safety.requires_confirmation:
                # Default-safe: if no confirm_fn is provided in live mode, refuse to proceed
                approved = confirm_fn(step, safety.reasons) if confirm_fn is not None else dry_run
                if not approved:
                    logs.append(
                        StepExecutionLog(
                            index=idx,
                            kind=step.kind,
                            status="denied",
                            duration_ms=round((time.perf_counter() - t_step0) * 1000.0, 2),
                            detail=f"User declined confirmation: {'; '.join(safety.reasons)}",
                        )
                    )
                    succeeded = False
                    break

            step_log = self._run_one_step(
                idx=idx,
                step=step,
                backend=backend,
                dry_run=dry_run,
                window_only=window_only,
                has_static_image=(static_image is not None),
                overlay_dir=overlay_dir,
                explicit_overlay_path=explicit_overlay_path if len(plan.steps) == 1 else None,
            )
            logs.append(step_log)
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
        )

    def _run_one_step(
        self,
        *,
        idx: int,
        step: ActionStep,
        backend: MacOSBackend,
        dry_run: bool,
        window_only: bool,
        has_static_image: bool = False,
        overlay_dir: Path | None,
        explicit_overlay_path: Path | None,
    ) -> StepExecutionLog:
        t0 = time.perf_counter()
        status = "dry_run" if dry_run else "ok"

        try:
            if step.kind == "open_app":
                assert step.app is not None
                backend.open_app(step.app)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"open -a {step.app!r}",
                )

            if step.kind == "hotkey":
                backend.press_hotkey(step.keys)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"hotkey {'+'.join(step.keys)}",
                )

            if step.kind == "type":
                text = step.text or ""
                backend.type_text(text)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"type {self.profile.mask_text(text)!r}",
                )

            if step.kind == "scroll":
                backend.scroll(step.scroll_dy)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"scroll dy={step.scroll_dy}",
                )

            if step.kind == "wait":
                backend.wait(step.seconds)
                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"wait {step.seconds:.2f}s",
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
                prefer_input = bool(step.prefer_input or step.kind == "fill_field")
                out_overlay = explicit_overlay_path or (
                    overlay_dir / f"step_{idx:02d}_{step.kind}.png" if overlay_dir else None
                )

                # Layer 1.5: Try live macOS Accessibility tree first (~40-60 ms, exact boxes)
                # Skip live AX when running on an offline static screenshot (e.g. CLI --image / tests)
                ax_match: AXMatchResult | None = None
                is_static_dry_run = has_static_image or (
                    isinstance(backend, DryRunMacOSBackend) and backend.static_image is not None
                )
                if self.use_ax_grounding and not is_static_dry_run:
                    ax_match = self.ax_resolver(target, prefer_input)

                overlay_str: str | None = None
                if ax_match is not None:
                    x_pt, y_pt = ax_match.x_pt, ax_match.y_pt
                    click_xy_norm: tuple[float, float] | None = None
                    confidence = ax_match.confidence
                    grounding_source = f"ax:{ax_match.strategy}"
                    used_ctf = False
                    backend.click_at(x_pt, y_pt, button=step.button, clicks=step.clicks)
                    if self.on_click_callback is not None:
                        try:
                            self.on_click_callback(x_pt, y_pt, grounding_source)
                        except Exception:
                            pass
                else:
                    # Layer 2: Fall back seamlessly to Mantis 6-bit MLX visual pointer (~245 ms)
                    img, region = backend.capture(window_only=window_only)
                    pred = self.pointer.predict(
                        img,
                        target,
                        coarse_to_fine=step.coarse_to_fine,
                    )
                    x_pt, y_pt = norm_to_screen_pt(pred.x_norm, pred.y_norm, region)
                    click_xy_norm = (pred.x_norm, pred.y_norm)
                    confidence = pred.window_prob
                    grounding_source = "mlx_visual"
                    used_ctf = pred.used_coarse_to_fine
                    backend.click_at(x_pt, y_pt, button=step.button, clicks=step.clicks)
                    if self.on_click_callback is not None:
                        try:
                            self.on_click_callback(x_pt, y_pt, grounding_source)
                        except Exception:
                            pass

                    if out_overlay is not None:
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

                detail = f"click {target!r} [{grounding_source}] @ pt=({x_pt:.1f}, {y_pt:.1f})"
                if step.kind == "fill_field":
                    value = self._resolve_fill_value(step)
                    if value is None:
                        return StepExecutionLog(
                            index=idx,
                            kind=step.kind,
                            status="skipped",
                            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            detail=f"No profile value for key={step.profile_key!r} / target={target!r}",
                            click_xy_norm=click_xy_norm,
                            click_xy_pt=(x_pt, y_pt),
                            confidence=confidence,
                            grounding_source=grounding_source,
                            overlay_path=overlay_str,
                            used_coarse_to_fine=used_ctf,
                        )
                    backend.press_hotkey(["cmd", "a"])
                    backend.type_text(value)
                    detail = f"fill_field {target!r} [{grounding_source}] -> {self.profile.mask_text(value)!r}"

                return StepExecutionLog(
                    index=idx,
                    kind=step.kind,
                    status=status,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=detail,
                    click_xy_norm=click_xy_norm,
                    click_xy_pt=(x_pt, y_pt),
                    confidence=confidence,
                    grounding_source=grounding_source,
                    overlay_path=overlay_str,
                    used_coarse_to_fine=used_ctf,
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
