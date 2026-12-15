"""Layer 3 — System 2 Local Planner for Mantis Everyday Runner.

Decomposes everyday macOS natural-language intents into structured `ActionPlan` steps:
1. `RulePlanner` (<1 ms, 0 extra RAM): Fast deterministic router handling all 4
   `GOAL.md` task buckets (instant click-anything, app navigation & quick actions,
   private profile form filling, spreadsheet/web micro-actions) without loading a
   second LLM.
2. `MLXLocalPlanner` (optional ~4B local MLX LLM, lazy-loaded on demand): Decomposes
   arbitrary multi-step everyday intents into JSON `ActionStep` lists 100% locally.
   Privacy-by-design: only profile *keys* (e.g. `["full_name", "email"]`) are included
   in the planner prompt—raw PII is substituted strictly locally at execution time.
"""

from __future__ import annotations

import functools
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from mantis.mlx.runtime import CoarseToFineMode
from mantis.runner.profile import UserProfile

StepKind = Literal[
    "open_app",
    "hotkey",
    "click",
    "type",
    "fill_field",
    "scroll",
    "wait",
    "confirm",
]

VALID_STEP_KINDS: frozenset[str] = frozenset(
    {"open_app", "hotkey", "click", "type", "fill_field", "scroll", "wait", "confirm"}
)


@dataclass(frozen=True)
class ActionStep:
    """Single executable step in a Mantis everyday action plan."""

    kind: StepKind
    app: str | None = None
    keys: tuple[str, ...] = ()
    target: str | None = None
    text: str | None = None
    profile_key: str | None = None
    button: Literal["left", "right"] = "left"
    clicks: int = 1
    scroll_dy: int = 0
    seconds: float = 0.0
    coarse_to_fine: CoarseToFineMode = "auto"
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: v for k, v in d.items() if v not in (None, "", (), 0, 0.0) or k == "kind"}


@dataclass(frozen=True)
class ActionPlan:
    """Ordered sequence of steps emitted by System 2 planner."""

    intent: str
    steps: tuple[ActionStep, ...]
    planner_backend: str
    planning_ms: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "planner_backend": self.planner_backend,
            "planning_ms": self.planning_ms,
            "notes": self.notes,
            "steps": [s.to_dict() for s in self.steps],
        }


class PlannerBackend(Protocol):
    def plan(self, intent: str, *, profile: UserProfile | None = None) -> ActionPlan: ...


_APP_ALIASES: dict[str, str] = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "slack": "Slack",
    "finder": "Finder",
    "system settings": "System Settings",
    "settings": "System Settings",
    "system preferences": "System Settings",
    "notes": "Notes",
    "terminal": "Terminal",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "spotify": "Spotify",
    "calendar": "Calendar",
    "preview": "Preview",
}


@functools.lru_cache(maxsize=1)
def _installed_macos_apps() -> dict[str, str]:
    """Map lowercase app names -> exact macOS bundle display names from standard app dirs."""
    apps: dict[str, str] = {"finder": "Finder"}
    search_dirs = (
        Path("/Applications"),
        Path("/System/Applications"),
        Path("/System/Applications/Utilities"),
        Path.home() / "Applications",
    )
    for d in search_dirs:
        if not d.is_dir():
            continue
        try:
            for item in d.iterdir():
                if item.suffix == ".app":
                    stem = item.stem
                    apps.setdefault(stem.lower(), stem)
        except OSError:
            continue
    return apps


def _strip_app_filler(raw: str) -> str:
    cleaned = raw.strip().strip("\"'.,!?;:")
    cleaned = re.sub(r"^(?:the\s+)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+(?:app|application)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _canonical_app_name(raw: str) -> str:
    cleaned = _strip_app_filler(raw)
    low = cleaned.lower()
    if low in _APP_ALIASES:
        return _APP_ALIASES[low]
    installed = _installed_macos_apps()
    if low in installed:
        return installed[low]
    return cleaned


def _is_known_app(raw: str) -> bool:
    cleaned = _strip_app_filler(raw)
    low = cleaned.lower()
    if low in _APP_ALIASES or low in {v.lower() for v in _APP_ALIASES.values()}:
        return True
    return low in _installed_macos_apps()


class RulePlanner:
    """Zero-RAM (<1 ms) deterministic planner covering all 4 GOAL.md task buckets."""

    def plan(self, intent: str, *, profile: UserProfile | None = None) -> ActionPlan:
        t0 = time.perf_counter()
        raw = intent.strip().rstrip(".!?;:")
        if not raw:
            raise ValueError("Intent must be non-empty")

        low = raw.lower()
        steps: list[ActionStep] = []
        notes = "rule_router"

        # Pattern 1: Create new Google Sheet / Doc / Slide via instant browser URL shortcut
        if re.search(r"\b(new|create)\b.*\bgoogle\s+sheet\b", low):
            steps = [
                ActionStep(kind="open_app", app="Google Chrome"),
                ActionStep(kind="wait", seconds=0.35),
                ActionStep(kind="hotkey", keys=("cmd", "t")),
                ActionStep(kind="wait", seconds=0.15),
                ActionStep(kind="type", text="https://sheets.new"),
                ActionStep(kind="hotkey", keys=("enter",)),
            ]
            notes = "quick_action:google_sheet"

        # Pattern 2: Private form filling with local UserProfile
        elif re.search(r"\bfill\b.*\b(form|application|signup|fields?)\b", low):
            prof = profile or UserProfile()
            avail = prof.available_keys()
            default_order = [
                ("full_name", "Full Name input field"),
                ("email", "Email input field"),
                ("phone", "Phone number input field"),
                ("company", "Company input field"),
                ("role", "Job Title or Role input field"),
                ("location", "Location input field"),
                ("linkedin", "LinkedIn URL input field"),
                ("github", "GitHub URL input field"),
                ("website", "Website URL input field"),
            ]
            for key, label in default_order:
                if key in avail:
                    steps.append(
                        ActionStep(kind="fill_field", target=label, profile_key=key)
                    )
            if not steps:
                steps.append(
                    ActionStep(
                        kind="confirm",
                        reason="Local profile (~/.mantis/profile.json) has no populated fields yet.",
                    )
                )
            else:
                steps.append(
                    ActionStep(
                        kind="confirm",
                        reason="Review filled fields before submitting the form.",
                    )
                )
            notes = "private_form_fill"

        # Pattern 3: "open Slack and open <Person>'s latest message"
        elif (
            m := re.match(
                r"^open\s+slack\s+(?:and|then)\s+(?:open|go\s+to|jump\s+to)\s+([a-z0-9 _.-]+?)(?:'s)?\s+(?:latest\s+)?(?:message|dm|chat)s?$",
                raw,
                flags=re.IGNORECASE,
            )
        ):
            person = m.group(1).strip()
            steps = [
                ActionStep(kind="open_app", app="Slack"),
                ActionStep(kind="wait", seconds=0.4),
                ActionStep(kind="hotkey", keys=("cmd", "k")),
                ActionStep(kind="wait", seconds=0.2),
                ActionStep(kind="type", text=person),
                ActionStep(kind="wait", seconds=0.2),
                ActionStep(kind="hotkey", keys=("enter",)),
            ]
            notes = "slack_quick_switcher"

        # Pattern 4: "open System Settings and turn off/on <Setting>"
        elif (
            m := re.match(
                r"^open\s+(?:system\s+)?settings\s+(?:and|then)\s+(?:turn\s+(?:off|on)|toggle)\s+(.+)$",
                raw,
                flags=re.IGNORECASE,
            )
        ):
            setting = m.group(1).strip().rstrip(".")
            steps = [
                ActionStep(kind="open_app", app="System Settings"),
                ActionStep(kind="wait", seconds=0.5),
                ActionStep(kind="click", target=f"{setting} sidebar item"),
                ActionStep(kind="wait", seconds=0.35),
                ActionStep(kind="click", target=f"{setting} toggle switch"),
            ]
            notes = "system_settings_toggle"

        # Pattern 5: General "open <App> and/then <rest>"
        elif (
            m := re.match(
                r"^(?:open|switch\s+to|launch)\s+([a-z0-9 ._-]+?)\s+(?:and|then)\s+(.+)$",
                raw,
                flags=re.IGNORECASE,
            )
        ):
            app_name = _canonical_app_name(m.group(1))
            rest = m.group(2).strip()
            steps.append(ActionStep(kind="open_app", app=app_name))
            steps.append(ActionStep(kind="wait", seconds=0.45))
            steps.extend(self._parse_action_clauses(rest))
            notes = "app_then_actions"

        # Pattern 6: Standalone "open <App>" (matches any alias OR installed macOS .app, or "<X> app")
        elif (
            m := re.match(
                r"^(?:open|launch|switch\s+to)\s+(.+)$",
                raw,
                flags=re.IGNORECASE,
            )
        ) and (
            _is_known_app(m.group(1))
            or bool(re.search(r"\b(?:app|application)$", m.group(1).strip(), flags=re.IGNORECASE))
        ):
            steps = [ActionStep(kind="open_app", app=_canonical_app_name(m.group(1)))]
            notes = "open_app_only"

        # Pattern 7: Multi-clause "X then Y" or single instant click-anything
        else:
            steps = self._parse_action_clauses(raw)
            notes = "click_anything" if len(steps) == 1 else "multi_clause"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ActionPlan(
            intent=raw,
            steps=tuple(steps),
            planner_backend="rule",
            planning_ms=elapsed_ms,
            notes=notes,
        )

    def _parse_action_clauses(self, text: str) -> list[ActionStep]:
        clauses = [c.strip() for c in re.split(r"\s+(?:then|and\s+then)\s+", text, flags=re.IGNORECASE) if c.strip()]
        if len(clauses) == 1 and " and " in clauses[0].lower():
            # Split "star this repo and copy the clone URL" only when both halves look like actions
            parts = [p.strip() for p in re.split(r"\s+and\s+", clauses[0], maxsplit=1, flags=re.IGNORECASE)]
            action_verbs = ("click", "press", "type", "enter", "scroll", "copy", "star", "open", "select", "toggle", "close", "download", "sort")
            if len(parts) == 2 and any(parts[1].lower().startswith(v) for v in action_verbs):
                clauses = parts

        out: list[ActionStep] = []
        for idx, clause in enumerate(clauses):
            if idx > 0:
                out.append(ActionStep(kind="wait", seconds=0.25))

            low = clause.lower()
            if m := re.match(r"^press\s+([a-z0-9+\- ]+)$", low):
                keys = tuple(k.strip() for k in re.split(r"[+\s]+", m.group(1)) if k.strip())
                out.append(ActionStep(kind="hotkey", keys=keys))
            elif m := re.match(r"^type\s+[\"']?(.+?)[\"']?$", clause, flags=re.IGNORECASE):
                out.append(ActionStep(kind="type", text=m.group(1)))
            elif m := re.match(r"^scroll\s+(up|down)(?:\s+(\d+))?$", low):
                amt = int(m.group(2) or 5)
                out.append(ActionStep(kind="scroll", scroll_dy=amt if m.group(1) == "up" else -amt))
            elif m := re.match(r"^double[\s-]?click\s+(.+)$", clause, flags=re.IGNORECASE):
                out.append(ActionStep(kind="click", target=m.group(1).strip(), clicks=2))
            elif m := re.match(r"^right[\s-]?click\s+(.+)$", clause, flags=re.IGNORECASE):
                out.append(ActionStep(kind="click", target=m.group(1).strip(), button="right"))
            else:
                out.append(ActionStep(kind="click", target=clause))
        return out


def parse_llm_plan_json(raw_text: str, intent: str, planning_ms: float) -> ActionPlan:
    """Parse strict JSON action plan emitted by a local MLX System-2 LLM."""
    text = raw_text.strip()
    # Extract fenced JSON block or first JSON array/object
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()

    obj_start = min([i for i in (text.find("["), text.find("{")) if i != -1], default=-1)
    if obj_start == -1:
        raise ValueError(f"No JSON object/array found in planner output: {raw_text[:200]!r}")

    data = json.loads(text[obj_start:])
    raw_steps = data.get("steps", []) if isinstance(data, dict) else data
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("Planner JSON contained empty steps list")

    parsed: list[ActionStep] = []
    for item in raw_steps:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "")).strip().lower()
        if kind not in VALID_STEP_KINDS:
            continue
        keys_raw = item.get("keys") or ()
        keys = tuple(str(k) for k in keys_raw) if isinstance(keys_raw, (list, tuple)) else ()
        parsed.append(
            ActionStep(
                kind=kind,  # type: ignore[arg-type]
                app=str(item["app"]) if item.get("app") else None,
                keys=keys,
                target=str(item["target"]) if item.get("target") else None,
                text=str(item["text"]) if item.get("text") else None,
                profile_key=str(item["profile_key"]) if item.get("profile_key") else None,
                button="right" if item.get("button") == "right" else "left",
                clicks=max(1, int(item.get("clicks", 1))),
                scroll_dy=int(item.get("scroll_dy", 0)),
                seconds=float(item.get("seconds", 0.0)),
                coarse_to_fine=item.get("coarse_to_fine", "auto")
                if item.get("coarse_to_fine") in ("off", "auto", "always")
                else "auto",
                reason=str(item["reason"]) if item.get("reason") else None,
            )
        )

    if not parsed:
        raise ValueError("No valid ActionStep entries parsed from planner JSON")

    return ActionPlan(
        intent=intent,
        steps=tuple(parsed),
        planner_backend="mlx_local",
        planning_ms=round(planning_ms, 2),
        notes="mlx_llm_plan",
    )


SYSTEM2_PLANNER_PROMPT = """You are Mantis System 2, a 100% local macOS desktop action planner.
Convert the user's intent into a concise JSON object: {"steps": [...]}.
Allowed step kinds:
- {"kind": "open_app", "app": "Slack"}
- {"kind": "hotkey", "keys": ["cmd", "k"]}
- {"kind": "click", "target": "Export CSV button"}
- {"kind": "type", "text": "hello"}
- {"kind": "fill_field", "target": "Email input field", "profile_key": "email"}
- {"kind": "scroll", "scroll_dy": -5}
- {"kind": "wait", "seconds": 0.4}
- {"kind": "confirm", "reason": "Confirm before final submit/send/delete"}

Rules:
- Keep plans short (1-10 steps).
- Use OS primitives (open_app, hotkey) when faster than clicking.
- For personal form data, ONLY reference available profile_keys via fill_field; never invent PII.
- Always insert a "confirm" step before sending messages, submitting forms, payments, or deleting.
- Output ONLY valid JSON, no prose."""


class MLXLocalPlanner:
    """Optional local ~4B MLX LLM System-2 planner (lazy-loaded, 0 cloud calls)."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3.5-4B-4bit",
        *,
        max_tokens: int = 384,
        fallback_to_rules: bool = True,
    ) -> None:
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.fallback_to_rules = fallback_to_rules
        self._model: Any = None
        self._processor: Any = None
        self._rule_fallback = RulePlanner()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from mlx_vlm import load

        self._model, self._processor = load(self.model_id)

    def plan(self, intent: str, *, profile: UserProfile | None = None) -> ActionPlan:
        t0 = time.perf_counter()
        avail_keys = (profile or UserProfile()).available_keys()
        user_msg = (
            f"User intent: {intent}\n"
            f"Available local profile keys: {json.dumps(avail_keys)}\n"
            f"Return JSON plan:"
        )
        try:
            self._ensure_loaded()
            from mlx_vlm import generate

            tokenizer = getattr(self._processor, "tokenizer", self._processor)
            messages = [
                {"role": "system", "content": SYSTEM2_PLANNER_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            try:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            result = generate(
                self._model,
                self._processor,
                prompt,
                max_tokens=self.max_tokens,
                temperature=0.0,
                verbose=False,
            )
            text = getattr(result, "text", str(result))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return parse_llm_plan_json(text, intent=intent, planning_ms=elapsed_ms)
        except Exception as exc:
            if not self.fallback_to_rules:
                raise
            plan = self._rule_fallback.plan(intent, profile=profile)
            return ActionPlan(
                intent=plan.intent,
                steps=plan.steps,
                planner_backend="rule_fallback",
                planning_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                notes=f"mlx_planner_fallback ({type(exc).__name__}: {exc})",
            )
