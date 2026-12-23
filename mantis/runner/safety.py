"""Safety guardrails & per-app trust policies for Mantis local macOS execution.

Enforces `GOAL.md` Section 3 + Phase 11 Skyfall-grade trust guardrails:
1. Never act automatically inside sensitive apps (1Password, Keychain, Mail, Messages,
   banking, password managers) unless explicitly overridden.
2. Always automatically pause/block whenever a macOS system password/permission prompt
   (`SecurityAgent`, `LocalAuthenticationUIAgent`, etc.) or focused `AXSecureTextField`
   is active — even if an app has `always_allow`.
3. Always pause for explicit user confirmation before destructive or irreversible
   actions (sending messages/emails, payments/checkouts, final form submit, deleting
   or erasing files/records, publishing/posting).
4. Persist per-app trust policies (`ask`, `always_allow`, `show_only`, plus session-only
   in-memory `allow_once`) to `~/.mantis/app_policies.json`.
5. Enforce a stricter hard-blocklist (terminals, System Settings, Disk Utility) for
   external agent calls over the local MCP bridge.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mantis.data.macos_harvester import SENSITIVE_APP_BLOCKLIST, is_sensitive_app

AppTrustPolicy = Literal["ask", "allow_once", "always_allow", "show_only"]
VALID_TRUST_POLICIES: frozenset[str] = frozenset({"ask", "allow_once", "always_allow", "show_only"})
PERSISTENT_TRUST_POLICIES: frozenset[str] = frozenset({"ask", "always_allow", "show_only"})

DEFAULT_APP_POLICIES_PATH = Path.home() / ".mantis" / "app_policies.json"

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

# macOS system security, Touch ID, keychain, and TCC permission prompt processes
SYSTEM_SECURITY_PROMPT_APPS: frozenset[str] = frozenset(
    {
        "securityagent",
        "com.apple.securityagent",
        "localauthenticationuiagent",
        "com.apple.localauthenticationuiagent",
        "com.apple.localauthenticationremoteservice",
        "coreservicesuiagent",
        "com.apple.coreservicesuiagent",
        "universalaccessauthwarn",
        "com.apple.universalaccessauthwarn",
        "usernotificationcenter",
        "com.apple.usernotificationcenter",
        "authhost",
        "sudo",
    }
)

# Additional hard-blocked apps when driven via external MCP agents (unless overridden)
MCP_HARD_BLOCKED_APPS: frozenset[str] = frozenset(
    {
        "terminal",
        "com.apple.terminal",
        "iterm",
        "iterm2",
        "com.googlecode.iterm2",
        "warp",
        "dev.warp.warp-stable",
        "alacritty",
        "kitty",
        "ghostty",
        "system settings",
        "system preferences",
        "com.apple.systempreferences",
        "disk utility",
        "com.apple.diskutility",
        "activity monitor",
    }
)


@dataclass(frozen=True)
class SafetyAssessment:
    """Result of evaluating one ActionStep against Mantis safety guardrails."""

    allowed: bool
    requires_confirmation: bool
    reasons: tuple[str, ...] = ()
    security_prompt_active: bool = False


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


def normalize_app_key(app_name: str | None = None, bundle_id: str | None = None) -> str:
    """Canonical lowercase key preferring bundle ID when available, else app name."""
    raw = (bundle_id or "").strip() or (app_name or "").strip()
    return raw.lower()


def is_system_security_prompt(
    app_name: str | None = None,
    *,
    bundle_id: str | None = None,
    focused_role: str | None = None,
) -> bool:
    """Return True if a macOS password/TouchID/TCC dialog or AXSecureTextField is active."""
    if focused_role and focused_role.strip() == "AXSecureTextField":
        return True
    for candidate in (app_name, bundle_id):
        if not candidate:
            continue
        low = candidate.strip().lower()
        if low in SYSTEM_SECURITY_PROMPT_APPS:
            return True
        if any(tok in low for tok in ("securityagent", "localauthentication", "universalaccessauth")):
            return True
    return False


def is_mcp_blocked_app(app_name: str | None = None, *, bundle_id: str | None = None) -> bool:
    """Return True if app is hard-blocked for autonomous MCP agent calls."""
    if is_system_security_prompt(app_name, bundle_id=bundle_id):
        return True
    for candidate in (app_name, bundle_id):
        if not candidate:
            continue
        if is_sensitive_app(candidate):
            return True
        low = candidate.strip().lower()
        if low in MCP_HARD_BLOCKED_APPS:
            return True
    return False


class AppPolicyStore:
    """Thread-safe per-app trust policy store (`~/.mantis/app_policies.json`).

    - `always_allow`, `show_only`, and `ask` persist to disk (mode `0o600`).
    - `allow_once` lives strictly in memory for the current session/task and is never saved.
    """

    def __init__(self, path: str | Path = DEFAULT_APP_POLICIES_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._persistent: dict[str, AppTrustPolicy] = {}
        self._session_allow_once: set[str] = set()
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self._persistent = {}
            if not self.path.is_file():
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                return
            policies = raw.get("policies", raw) if isinstance(raw, dict) else {}
            if isinstance(policies, dict):
                for k, v in policies.items():
                    key = str(k).strip().lower()
                    val = str(v).strip().lower()
                    if key and val in PERSISTENT_TRUST_POLICIES:
                        self._persistent[key] = val  # type: ignore[assignment]

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "policies": dict(sorted(self._persistent.items()))}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except Exception:
            pass
        tmp.replace(self.path)

    def get_policy(
        self,
        app_name: str | None = None,
        *,
        bundle_id: str | None = None,
        default: AppTrustPolicy = "ask",
    ) -> AppTrustPolicy:
        """Resolve effective trust policy (checking bundle_id first, then app_name)."""
        keys = [k for k in (normalize_app_key(bundle_id=bundle_id), normalize_app_key(app_name=app_name)) if k]
        if not keys:
            return default
        with self._lock:
            for k in keys:
                if k in self._persistent:
                    return self._persistent[k]
            for k in keys:
                if k in self._session_allow_once:
                    return "allow_once"
        return default

    def set_policy(
        self,
        policy: AppTrustPolicy,
        *,
        app_name: str | None = None,
        bundle_id: str | None = None,
    ) -> str:
        """Persist `always_allow`/`show_only`/`ask`, or record session-only `allow_once`."""
        if policy not in VALID_TRUST_POLICIES:
            raise ValueError(f"Unsupported trust policy: {policy!r}")
        key = normalize_app_key(app_name=app_name, bundle_id=bundle_id)
        if not key:
            raise ValueError("Either app_name or bundle_id must be provided")
        with self._lock:
            if policy == "allow_once":
                self._session_allow_once.add(key)
                # Never overwrite a persisted always_allow/show_only with allow_once on disk
                return key
            self._session_allow_once.discard(key)
            if policy == "ask":
                self._persistent.pop(key, None)
            else:
                self._persistent[key] = policy
            self._save_locked()
            return key

    def consume_allow_once(
        self,
        app_name: str | None = None,
        *,
        bundle_id: str | None = None,
    ) -> None:
        """Optionally clear a single-task `allow_once` grant once a task completes."""
        keys = [k for k in (normalize_app_key(bundle_id=bundle_id), normalize_app_key(app_name=app_name)) if k]
        with self._lock:
            for k in keys:
                self._session_allow_once.discard(k)

    def clear_session(self) -> None:
        with self._lock:
            self._session_allow_once.clear()

    def reset_all(self) -> None:
        with self._lock:
            self._persistent.clear()
            self._session_allow_once.clear()
            self._save_locked()

    def list_policies(self) -> dict[str, AppTrustPolicy]:
        with self._lock:
            out: dict[str, AppTrustPolicy] = dict(self._persistent)
            for k in sorted(self._session_allow_once):
                out.setdefault(k, "allow_once")
            return out


def assess_step_safety(
    step: Any,
    *,
    frontmost_app: str | None = None,
    bundle_id: str | None = None,
    focused_role: str | None = None,
    allow_sensitive_apps: bool = False,
    mcp_mode: bool = False,
    allow_mcp_blocked_apps: bool = False,
) -> SafetyAssessment:
    """Assess whether an ActionStep is allowed and whether it requires confirmation."""
    reasons: list[str] = []
    requires_confirmation = False

    # 0. System password / Touch ID / TCC permission dialogs & AXSecureTextField are ALWAYS blocked
    if is_system_security_prompt(frontmost_app, bundle_id=bundle_id, focused_role=focused_role):
        why = (
            "Blocked: active password field (AXSecureTextField) detected — Mantis paused automatically."
            if focused_role == "AXSecureTextField"
            else f"Blocked: macOS security/password prompt '{frontmost_app or bundle_id}' is active — Mantis paused automatically."
        )
        return SafetyAssessment(
            allowed=False,
            requires_confirmation=True,
            reasons=(why,),
            security_prompt_active=True,
        )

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

    # 1b. Extra MCP agent guardrails (terminals, System Settings, Disk Utility)
    if mcp_mode and not allow_mcp_blocked_apps:
        for app_label, app_name, bid in (
            ("target app", target_app, None),
            ("frontmost app", frontmost_app, bundle_id),
        ):
            if (app_name or bid) and is_mcp_blocked_app(app_name, bundle_id=bid):
                return SafetyAssessment(
                    allowed=False,
                    requires_confirmation=True,
                    reasons=(
                        f"Blocked (MCP policy): {app_label} '{app_name or bid}' is restricted for external MCP agents.",
                    ),
                )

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
