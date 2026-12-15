"""Deterministic + optional local MLX LLM intent paraphrasing for GUI elements.

Raw Accessibility (AXUIElement / OS-Atlas) and DOM labels are often terse tokens
like "Export CSV", "btn_mute", or "Wi-Fi". Training Mantis on varied natural
instructions ("Click Export CSV", "Mute audio", "Toggle Wi-Fi") prevents brittle
exact-label overfitting while staying 100% local (zero cloud API calls).
"""

from __future__ import annotations

import hashlib
import re
from typing import Callable

_SNAKE_OR_CAMEL_RE = re.compile(r"[_-]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
_PREFIX_NOISE_RE = re.compile(r"^(?:btn|ax|chk|txt|lbl|ico|icon|input|field)[\s_-]+", re.IGNORECASE)

_TEMPLATES_BY_TYPE: dict[str, tuple[str, ...]] = {
    "button": (
        "Click the {label} button",
        "Press {label}",
        "Select {label}",
        "Click {label}",
    ),
    "icon": (
        "Click the {label} icon",
        "Select the {label} button",
        "Tap {label}",
        "Trigger {label}",
    ),
    "input": (
        "Click the {label} field",
        "Focus the {label} input",
        "Select the {label} text box",
        "Type into {label}",
    ),
    "checkbox": (
        "Toggle the {label} checkbox",
        "Check {label}",
        "Click the {label} checkbox",
        "Select {label}",
    ),
    "dropdown": (
        "Open the {label} dropdown",
        "Select {label}",
        "Click the {label} menu",
        "Choose an option in {label}",
    ),
    "cell": (
        "Click {label}",
        "Select {label}",
        "Open {label}",
    ),
    "text": (
        "Click {label}",
        "Open {label}",
        "Select {label}",
    ),
    "other": (
        "Click {label}",
        "Select {label}",
        "Interact with {label}",
    ),
}

_ACTION_STARTERS = (
    "click ",
    "press ",
    "select ",
    "open ",
    "toggle ",
    "turn ",
    "close ",
    "mute ",
    "unmute ",
    "check ",
    "uncheck ",
    "focus ",
    "type ",
    "enter ",
    "fill ",
    "sort ",
    "download ",
    "export ",
    "copy ",
    "star ",
    "search ",
    "switch ",
    "go to ",
    "navigate ",
    "tap ",
    "choose ",
    "expand ",
    "collapse ",
    "dismiss ",
)


def clean_raw_label(label: str) -> str:
    """Turn technical AX/DOM identifiers like `btn_exportCSV` into readable text."""
    s = label.strip()
    s = _PREFIX_NOISE_RE.sub("", s)
    s = _CAMEL_SPLIT_RE.sub(" ", s)
    s = _SNAKE_OR_CAMEL_RE.sub(" ", s)
    return " ".join(s.split())


def deterministic_paraphrase(
    raw_label: str,
    *,
    element_type: str = "other",
    context: str | None = None,
    seed_key: str = "",
) -> str:
    """Convert a raw UI label into a natural, deterministic user click intent."""
    cleaned = clean_raw_label(raw_label)
    if not cleaned:
        return ""

    low = cleaned.lower()
    # If it already reads like an imperative instruction, preserve it cleanly
    if any(low.startswith(prefix) for prefix in _ACTION_STARTERS):
        return cleaned[0].upper() + cleaned[1:]

    templates = _TEMPLATES_BY_TYPE.get(element_type, _TEMPLATES_BY_TYPE["other"])
    digest = hashlib.sha256(f"{seed_key}|{element_type}|{cleaned}".encode("utf-8")).digest()
    idx = digest[0] % len(templates)
    phrase = templates[idx].format(label=cleaned)

    if context:
        ctx = context.strip()
        if ctx and ctx.lower() not in phrase.lower():
            phrase = f"{phrase} ({ctx})"
    return phrase


def build_mlx_paraphraser(
    model_id: str = "mlx-community/Qwen3.5-0.8B-4bit",
    *,
    max_tokens: int = 24,
) -> Callable[[str, str, str | None], str]:
    """Build an optional local MLX LLM intent paraphraser (lazy-loads MLX on call).

    Returns a callable `(raw_label, element_type, context) -> natural_instruction`.
    Falls back cleanly to `deterministic_paraphrase` if generation is empty.
    """
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(model_id)
    config = model.config

    def _paraphrase(raw_label: str, element_type: str = "other", context: str | None = None) -> str:
        ctx_part = f" in {context}" if context else ""
        prompt = (
            f"Rewrite this UI element label as a short natural 3-8 word macOS user click command. "
            f"Reply with ONLY the command.\n"
            f"Element type: {element_type}{ctx_part}\nLabel: {raw_label}"
        )
        formatted = apply_chat_template(processor, config, prompt, num_images=0)
        out = generate(model, processor, formatted, max_tokens=max_tokens, temperature=0.2, verbose=False)
        text = str(getattr(out, "text", out)).strip().splitlines()[0].strip(" \"'")
        if len(text) < 3 or len(text) > 120:
            return deterministic_paraphrase(raw_label, element_type=element_type, context=context)
        return text

    return _paraphrase
