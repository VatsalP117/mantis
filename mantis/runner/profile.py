"""100% local private user profile store for zero-cloud macOS form filling.

Stores personal details locally (default `~/.mantis/profile.json`, chmod 0600) so
Mantis can fill job applications, signups, and web forms locally without sending
PII to any cloud API.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_PROFILE_PATH = Path.home() / ".mantis" / "profile.json"

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "full_name": ("full name", "your name", "name", "applicant name", "contact name"),
    "first_name": ("first name", "given name", "fname"),
    "last_name": ("last name", "surname", "family name", "lname"),
    "email": ("email", "e-mail", "work email", "email address", "contact email"),
    "phone": ("phone", "mobile", "telephone", "phone number", "cell"),
    "company": ("company", "organization", "employer", "current company", "org"),
    "role": ("role", "title", "job title", "position", "current title"),
    "location": ("location", "address", "current location", "city, state"),
    "city": ("city", "town"),
    "country": ("country", "nation", "region"),
    "linkedin": ("linkedin", "linkedin url", "linkedin profile"),
    "github": ("github", "github url", "github profile"),
    "website": ("website", "portfolio", "personal site", "homepage", "url"),
}


@dataclass
class UserProfile:
    """Private local user profile for everyday form filling."""

    full_name: str = ""
    first_name: str = ""
    last_name: str = ""
    email: str = ""
    phone: str = ""
    company: str = ""
    role: str = ""
    location: str = ""
    city: str = ""
    country: str = ""
    linkedin: str = ""
    github: str = ""
    website: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.full_name and not (self.first_name or self.last_name):
            parts = self.full_name.strip().split(None, 1)
            if parts:
                self.first_name = parts[0]
                if len(parts) > 1:
                    self.last_name = parts[1]
        elif (self.first_name or self.last_name) and not self.full_name:
            self.full_name = f"{self.first_name} {self.last_name}".strip()

    def available_keys(self) -> list[str]:
        """Return only non-empty field keys (safe to share with local planner prompt)."""
        keys: list[str] = []
        for k in _FIELD_ALIASES:
            if getattr(self, k, ""):
                keys.append(k)
        for k, v in self.extra.items():
            if v:
                keys.append(k)
        return keys

    def get_by_key(self, key: str) -> str | None:
        norm = key.strip().lower().replace("-", "_").replace(" ", "_")
        if norm in _FIELD_ALIASES:
            val = getattr(self, norm, "")
            return val if val else None
        for k, v in self.extra.items():
            if k.strip().lower().replace("-", "_").replace(" ", "_") == norm and v:
                return v
        return None

    def resolve_field_value(self, field_hint: str) -> tuple[str, str] | None:
        """Resolve a UI label or key (e.g. 'Work Email') to `(profile_key, value)`."""
        direct = self.get_by_key(field_hint)
        if direct is not None:
            return field_hint.strip().lower().replace(" ", "_"), direct

        cleaned = re.sub(r"[^a-z0-9\s]", " ", field_hint.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return None

        # Check specific keys first (first_name/last_name before generic name)
        priority_order = (
            "first_name",
            "last_name",
            "email",
            "phone",
            "linkedin",
            "github",
            "website",
            "company",
            "role",
            "city",
            "country",
            "location",
            "full_name",
        )
        for key in priority_order:
            val = getattr(self, key, "")
            if not val:
                continue
            for alias in _FIELD_ALIASES[key]:
                if alias in cleaned:
                    return key, val

        for k, v in self.extra.items():
            if v and k.lower() in cleaned:
                return k, v
        return None

    def mask_text(self, text: str) -> str:
        """Redact non-empty profile values from log strings."""
        masked = text
        for key in self.available_keys():
            val = self.get_by_key(key)
            if val and len(val) >= 3:
                masked = masked.replace(val, f"<PROFILE:{key}>")
        return masked

    def save(self, path: str | Path = DEFAULT_PROFILE_PATH) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(out, 0o600)
        except OSError:
            pass
        return out

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PROFILE_PATH) -> "UserProfile":
        p = Path(path)
        if not p.is_file():
            return cls()
        raw: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        known = {k: str(raw.get(k, "") or "") for k in _FIELD_ALIASES}
        extra_raw = raw.get("extra", {})
        extra = {str(k): str(v) for k, v in extra_raw.items()} if isinstance(extra_raw, dict) else {}
        return cls(**known, extra=extra)
