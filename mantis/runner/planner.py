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
    "contextual_search",
    "scroll",
    "wait",
    "confirm",
]

VALID_STEP_KINDS: frozenset[str] = frozenset(
    {
        "open_app",
        "hotkey",
        "click",
        "type",
        "fill_field",
        "contextual_search",
        "scroll",
        "wait",
        "confirm",
    }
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
    prefer_input: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: v for k, v in d.items() if v not in (None, "", (), 0, 0.0, False) or k == "kind"}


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


_POLITE_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:hey|hi|yo)(?:\s+mantis)?[\s,]+|"
    r"mantis[\s,]+|"
    r"(?:um|uh|erm|hmm|okay|ok|so|well|then|just)[\s,]+|"
    r"please\s+|"
    r"(?:can|could|would|will)\s+you\s+"
    r")+",
    re.IGNORECASE,
)

_IMPERATIVE_ACTION_START_RE = re.compile(
    r"^(?:open|launch|switch\s+to|click|tap|press|hit|select|toggle|"
    r"turn\s+(?:(?:it|that|this)\s+)?(?:on|off)|"
    r"enable|disable|close|type|enter|write|scroll|go\s+to|navigate\s+to|search\s+for|"
    r"google|find|show|hide|sort|export|double[\s-]?click|right[\s-]?click)\b",
    re.IGNORECASE,
)

_SELF_CORRECTION_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)(?:no\s+wait|wait\s+no|scratch\s+that|actually|i\s+mean|sorry|make\s+that)(?:[,:\s]+|$)",
    re.IGNORECASE,
)

_LEADING_ACTION_VERB_RE = re.compile(
    r"^(open|launch|switch\s+to|click|tap|press|hit|select|toggle|close|type|enter|write|scroll|go\s+to|navigate\s+to|search\s+for|google|find|double[\s-]?click|right[\s-]?click)\b",
    re.IGNORECASE,
)


def _has_quoted_repair_cue(text: str) -> bool:
    """Return True if a repair keyword appears strictly inside quotes."""
    for m in re.finditer(r"\"[^\"]*\"|'[^']*'", text):
        if _SELF_CORRECTION_SPLIT_RE.search(m.group(0)):
            return True
    return False


def normalize_spoken_intent(intent: str) -> str:
    """Normalize conversational fillers and spoken self-corrections before planning.

    Examples:
    - `"Okay, um, open Safari, actually open Notes"` -> `"open Notes"`
    - `"open Chrome, I mean Slack"` -> `"open Slack"` (inherits leading verb `open`)
    - `"click Save, no wait, Cancel"` -> `"click Cancel"` (inherits leading verb `click`)
    - `"type 'I actually like this'"` -> untouched (preserves quoted / typed payloads)
    """
    raw = _POLITE_PREFIX_RE.sub("", (intent or "").strip()).strip().rstrip(".!;:")
    if not raw:
        return ""

    # Never split inside quoted text or plain `type ...` dictations unless the tail starts a fresh command
    is_type_payload = bool(re.match(r"^(?:type|enter|write)\s+", raw, flags=re.IGNORECASE))
    if not _has_quoted_repair_cue(raw):
        matches = list(_SELF_CORRECTION_SPLIT_RE.finditer(raw))
        if matches:
            last_m = matches[-1]
            head = raw[: last_m.start()].strip(" ,.;:!?")
            tail = raw[last_m.end() :].strip(" ,.;:!?")
            tail = _POLITE_PREFIX_RE.sub("", tail).strip(" ,.;:!?")
            if tail:
                tail_has_verb = bool(_LEADING_ACTION_VERB_RE.match(tail))
                if not is_type_payload or tail_has_verb:
                    if not tail_has_verb and head:
                        # Inherit the leading action verb from the abandoned clause ("open Safari, actually Notes")
                        # Use the very first clause before any earlier correction
                        first_clause = _SELF_CORRECTION_SPLIT_RE.split(raw)[0].strip()
                        vm = _LEADING_ACTION_VERB_RE.match(first_clause)
                        if vm:
                            verb = vm.group(1)
                            tail = f"{verb} {tail}"
                    raw = tail

    raw = re.sub(r"(?:,\s*|\s+)(?:please|thanks|thank\s+you)$", "", raw, flags=re.IGNORECASE).strip()
    raw = raw.rstrip(".!;:")
    if raw.endswith("?") and _IMPERATIVE_ACTION_START_RE.match(raw):
        raw = raw.rstrip("?").strip()
    return raw

# Instant (<20 ms) universal macOS & browser voice shortcuts
_INSTANT_HOTKEY_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...], str], ...] = (
    (re.compile(r"^close\s+(?:this\s+|the\s+|current\s+)?tab$", re.I), ("cmd", "w"), "browser:close_tab"),
    (re.compile(r"^(?:open\s+)?(?:a\s+)?new\s+tab$", re.I), ("cmd", "t"), "browser:new_tab"),
    (re.compile(r"^reopen\s+(?:the\s+|last\s+)?(?:closed\s+)?tab$", re.I), ("cmd", "shift", "t"), "browser:reopen_tab"),
    (re.compile(r"^(?:go\s+to\s+|switch\s+to\s+)?next\s+tab$", re.I), ("ctrl", "tab"), "browser:next_tab"),
    (re.compile(r"^(?:go\s+to\s+|switch\s+to\s+)?(?:previous|prev|last)\s+tab$", re.I), ("ctrl", "shift", "tab"), "browser:prev_tab"),
    (re.compile(r"^(?:refresh|reload)(?:\s+(?:this\s+|the\s+)?(?:page|tab))?$", re.I), ("cmd", "r"), "browser:refresh"),
    (re.compile(r"^(?:go\s+)?back$", re.I), ("cmd", "["), "browser:back"),
    (re.compile(r"^(?:go\s+)?forward$", re.I), ("cmd", "]"), "browser:forward"),
    (re.compile(r"^zoom\s+in$", re.I), ("cmd", "="), "os:zoom_in"),
    (re.compile(r"^zoom\s+out$", re.I), ("cmd", "-"), "os:zoom_out"),
    (re.compile(r"^reset\s+zoom$", re.I), ("cmd", "0"), "os:zoom_reset"),
    (re.compile(r"^(?:open\s+)?(?:a\s+)?new\s+window$", re.I), ("cmd", "n"), "os:new_window"),
    (re.compile(r"^close\s+(?:this\s+|the\s+)?window$", re.I), ("cmd", "shift", "w"), "os:close_window"),
    (re.compile(r"^minimize(?:\s+(?:this\s+|the\s+)?window)?$", re.I), ("cmd", "m"), "os:minimize"),
    (re.compile(r"^hide\s+(?:this\s+|the\s+)?(?:app|window)$", re.I), ("cmd", "h"), "os:hide_app"),
    (re.compile(r"^(?:switch|previous|last)\s+app$", re.I), ("cmd", "tab"), "os:switch_app"),
    (re.compile(r"^(?:open\s+)?spotlight$", re.I), ("cmd", "space"), "os:spotlight"),
    (re.compile(r"^(?:take\s+(?:a\s+)?)?screenshot$", re.I), ("cmd", "shift", "4"), "os:screenshot"),
    (re.compile(r"^copy(?:\s+(?:that|this|selection))?$", re.I), ("cmd", "c"), "os:copy"),
    (re.compile(r"^paste(?:\s+(?:that|this|here))?$", re.I), ("cmd", "v"), "os:paste"),
    (re.compile(r"^cut(?:\s+(?:that|this))?$", re.I), ("cmd", "x"), "os:cut"),
    (re.compile(r"^undo(?:\s+that)?$", re.I), ("cmd", "z"), "os:undo"),
    (re.compile(r"^redo(?:\s+that)?$", re.I), ("cmd", "shift", "z"), "os:redo"),
    (re.compile(r"^select\s+all$", re.I), ("cmd", "a"), "os:select_all"),
    (re.compile(r"^save(?:\s+(?:this|file|page|document))?$", re.I), ("cmd", "s"), "os:save"),
    (re.compile(r"^scroll\s+to\s+(?:the\s+)?top$", re.I), ("cmd", "up"), "os:scroll_top"),
    (re.compile(r"^scroll\s+to\s+(?:the\s+)?bottom$", re.I), ("cmd", "down"), "os:scroll_bottom"),
    (re.compile(r"^(?:press|hit)\s+(?:enter|return)$", re.I), ("enter",), "os:enter"),
    (re.compile(r"^(?:press\s+)?(?:escape|esc)$", re.I), ("escape",), "os:escape"),
)


class RulePlanner:
    """Zero-RAM (<1 ms) deterministic planner covering all 4 GOAL.md task buckets + voice shortcuts."""

    def plan(self, intent: str, *, profile: UserProfile | None = None) -> ActionPlan:
        t0 = time.perf_counter()
        raw = normalize_spoken_intent(intent)
        if not raw:
            raise ValueError("Intent must be non-empty")

        low = raw.lower()
        steps: list[ActionStep] = []
        notes = "rule_router"

        # Pattern 0: Instant universal macOS & browser hotkeys (<20 ms)
        matched_hotkey = None
        for pat, keys, tag in _INSTANT_HOTKEY_PATTERNS:
            if pat.match(raw):
                matched_hotkey = (keys, tag)
                break

        if matched_hotkey is not None:
            keys, tag = matched_hotkey
            steps = [ActionStep(kind="hotkey", keys=keys)]
            notes = tag

        # Pattern 0b: Quit current app (safety-gated with confirm!)
        elif re.match(r"^quit\s+(?:this\s+|the\s+)?app$", low):
            steps = [
                ActionStep(kind="confirm", reason="Confirm quitting the frontmost application."),
                ActionStep(kind="hotkey", keys=("cmd", "q")),
            ]
            notes = "os:quit_app"

        # Pattern 0c: "go to <domain.com>" / "open <domain.com>"
        elif (
            m := re.match(
                r"^(?:go\s+to|navigate\s+to|open)\s+([a-z0-9.-]+\.(?:com|org|net|io|dev|ai|edu|gov|co|app)(?:/\S*)?)$",
                raw,
                flags=re.IGNORECASE,
            )
        ):
            url = m.group(1).strip()
            if not url.startswith(("http://", "https://")):
                url = f"https://{url}"
            steps = [
                ActionStep(kind="hotkey", keys=("cmd", "l")),
                ActionStep(kind="wait", seconds=0.1),
                ActionStep(kind="type", text=url),
                ActionStep(kind="hotkey", keys=("enter",)),
            ]
            notes = "browser:go_to_url"

        # Pattern 0d1: Explicit web search ("google <query>" / "search google for <query>")
        elif (
            m := re.match(
                r"^(?:google|search\s+google\s+for)\s+(.+)$",
                raw,
                flags=re.IGNORECASE,
            )
        ):
            query = m.group(1).strip()
            steps = [
                ActionStep(kind="hotkey", keys=("cmd", "t")),
                ActionStep(kind="wait", seconds=0.15),
                ActionStep(kind="type", text=query),
                ActionStep(kind="hotkey", keys=("enter",)),
            ]
            notes = "browser:web_search"

        # Pattern 0d2: Contextual "search for <query>" (uses active page/app search box first,
        # falling back cleanly to a new browser search tab when no search field is present)
        elif (
            m := re.match(
                r"^search\s+for\s+(.+)$",
                raw,
                flags=re.IGNORECASE,
            )
        ):
            query = m.group(1).strip()
            steps = [ActionStep(kind="contextual_search", text=query)]
            notes = "contextual_search"

        # Pattern 0e: "find on page <text>" / "find <text>"
        elif (
            m := re.match(
                r"^find(?:\s+on\s+page)?\s+(.+)$",
                raw,
                flags=re.IGNORECASE,
            )
        ):
            steps = [
                ActionStep(kind="hotkey", keys=("cmd", "f")),
                ActionStep(kind="wait", seconds=0.1),
                ActionStep(kind="type", text=m.group(1).strip()),
            ]
            notes = "os:find_in_page"

        # Pattern 1: Create new Google Sheet / Doc / Slide via instant browser URL shortcut
        elif re.search(r"\b(new|create)\b.*\bgoogle\s+sheet\b", low):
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

            clause_clean = clause.strip().rstrip(".!?;:")
            low = clause_clean.lower()

            # Check if this sub-clause is a universal macOS/browser hotkey (e.g. "open Chrome and close this tab")
            matched_sub = next((keys for pat, keys, _ in _INSTANT_HOTKEY_PATTERNS if pat.match(clause_clean)), None)
            if matched_sub is not None:
                out.append(ActionStep(kind="hotkey", keys=matched_sub))
            elif m := re.match(
                r"^(?:type|enter|write)\s+[\"']?(.+?)[\"']?\s+(?:in|into|on)\s+(?:the\s+)?(.+)$",
                clause_clean,
                flags=re.IGNORECASE,
            ):
                text_val = m.group(1).strip()
                target_el = m.group(2).strip()
                out.append(ActionStep(kind="click", target=target_el, prefer_input=True))
                out.append(ActionStep(kind="wait", seconds=0.12))
                if any(k in target_el.lower() for k in ("search", "address", "url", "omnibox")):
                    out.append(ActionStep(kind="hotkey", keys=("cmd", "a")))
                out.append(ActionStep(kind="type", text=text_val))
            elif m := re.match(r"^press\s+([a-z0-9+\- ]+)$", low):
                keys = tuple(k.strip() for k in re.split(r"[+\s]+", m.group(1)) if k.strip())
                out.append(ActionStep(kind="hotkey", keys=keys))
            elif m := re.match(r"^type\s+[\"']?(.+?)[\"']?$", clause_clean, flags=re.IGNORECASE):
                out.append(ActionStep(kind="type", text=m.group(1)))
            elif m := re.match(r"^scroll\s+(up|down)(?:\s+(\d+))?$", low):
                amt = int(m.group(2) or 8)
                out.append(ActionStep(kind="scroll", scroll_dy=amt if m.group(1) == "up" else -amt))
            elif m := re.match(r"^double[\s-]?click\s+(.+)$", clause_clean, flags=re.IGNORECASE):
                out.append(ActionStep(kind="click", target=m.group(1).strip(), clicks=2))
            elif m := re.match(r"^right[\s-]?click\s+(.+)$", clause_clean, flags=re.IGNORECASE):
                out.append(ActionStep(kind="click", target=m.group(1).strip(), button="right"))
            else:
                out.append(ActionStep(kind="click", target=clause_clean))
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
