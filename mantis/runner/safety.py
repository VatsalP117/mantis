"""Safety guardrails for Mantis local macOS execution.

Enforces `GOAL.md` Section 3 v1 guardrails:
1. Never act automatically inside sensitive apps (1Password, Keychain, Mail, Messages,
   banking, password managers) unless explicitly overridden.
2. Always pause for explicit user confirmation before destructive or irreversible
   actions (sending messages/emails, payments/checkouts, final form submit, deleting
   or erasing files/records, publishing/posting).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from mantis.data.macos_harvester import SENSITIVE_APP_BLOCKLIST, is_sensitive_app

DESTRUCTIVE_KEYWORDS_RE = re.compile(
    r"\b("
    r"send|submit|pay|payment|purchase|buy\s+now|checkout|place\s+order|"
    r"confirm\s+order|delete|remove|erase|trash|empty\s+trash|destroy|"
    r"transfer|wire|publish|post\s+now|sign\s+and\s+send|approve\s+payment|"
    r"permanently|format\s+disk|factory\s+reset"
    r")\b",
    re.IGNORECASE,
)

DESTRUCTIVE_HOTKEYS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("cmd", "backspace"),
        ("cmd", "shift", "backspace"),
        ("cmd", "return"),  # common "Send" shortcut in Mail/Slack/web forms
        ("cmd", "enter"),
    }
)


@dataclass(frozen=True)
class SafetyAssessment:
    """Result of evaluating one ActionStep against Mantis safety guardrails."""

    allowed: bool
    requires_confirmation: bool
    reasons: tuple[str, ...] = ()


def normalize_hotkey(keys: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    aliases = {
        "command": "cmd",
        "meta": "cmd",
        "super": "cmd",
        "control": "ctrl",
        "option": "alt",
        "opt": "alt",
        "del": "backspace",
        "delete": "backspace",
    }
    cleaned = [aliases.get(k.strip().lower(), k.strip().lower()) for k in keys if k.strip()]
    modifiers = sorted([k for k in cleaned if k in {"cmd", "ctrl", "alt", "shift"}])
    others = [k for k in cleaned if k not in {"cmd", "ctrl", "alt", "shift"}]
    return tuple(modifiers + others)


def is_destructive_text(text: str | None) -> bool:
    if not text:
        return False
    return bool(DESTRUCTIVE_KEYWORDS_RE.search(text))


def assess_step_safety(
    step: Any,
    *,
    frontmost_app: str | None = None,
    allow_sensitive_apps: bool = False,
) -> SafetyAssessment:
    """Assess whether an ActionStep is allowed and whether it requires confirmation."""
    reasons: list[str] = []
    requires_confirmation = False

    # 1. Check sensitive app blocklist (target app or currently frontmost app)
    target_app = getattr(step, "app", None)
    for app_label, app_name in (("target app", target_app), ("frontmost app", frontmost_app)):
        if app_name and is_sensitive_app(app_name):
            if not allow_sensitive_apps:
                return SafetyAssessment(
                    allowed=False,
                    requires_confirmation=True,
                    reasons=(
                        f"Blocked: {app_label} '{app_name}' is on Mantis sensitive-app blocklist "
                        f"({', '.join(sorted(SENSITIVE_APP_BLOCKLIST)[:5])}, ...).",
                    ),
                )
            requires_confirmation = True
            reasons.append(f"Sensitive {app_label} '{app_name}' (override active).")

    kind = getattr(step, "kind", "")

    # 2. Explicit confirm step
    if kind == "confirm":
        requires_confirmation = True
        reasons.append(getattr(step, "reason", None) or "Explicit confirmation checkpoint.")

    # 3. Destructive target text (click / fill_field / type)
    for field_name in ("target", "reason"):
        val = getattr(step, field_name, None)
        if is_destructive_text(val):
            requires_confirmation = True
            reasons.append(f"Potentially irreversible action detected in {field_name}: {val!r}")

    # 4. Destructive hotkeys (e.g. Cmd+Backspace delete, Cmd+Enter send)
    keys = getattr(step, "keys", None)
    if kind == "hotkey" and keys:
        norm = normalize_hotkey(keys)
        if norm in DESTRUCTIVE_HOTKEYS:
            requires_confirmation = True
            reasons.append(f"Destructive/send hotkey detected: {'+'.join(norm)}")

    return SafetyAssessment(
        allowed=True,
        requires_confirmation=requires_confirmation,
        reasons=tuple(reasons),
    )
