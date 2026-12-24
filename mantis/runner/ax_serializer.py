"""Phase 10 / 12 — Compact AX Tree Serializer & Shared 1-Token Prompt Schema.

Provides a single deterministic representation shared identically by:
1. Router v1/v2 training/eval data generation (`Screen2AX-Tree`, `UiPad`, synthetic macOS screens)
2. PyTorch Colab training (`Qwen3_5ForCausalLM` 0.8B / 2B)
3. Local M4 Air 4-bit MLX runtime (`MantisMLXRouter`) with shared screen-prefix KV caching.

All decision targets are guaranteed to be single tokens in Qwen3.5's tokenizer (`0.8B` & `2B`):
- 9 route codes (v2): `c` (click), `p` (press), `t` (type), `s` (scroll), `o` (open),
  `a` (answer), `d` (decline), `q` (ask), `f` (done)
  (v1 bundles automatically use the 8-route subset without `f` for full backward compatibility.)
- 51 element IDs: `A`–`Z` (26) + `a`–`z` without `n` (25), plus `none` (1 token)
- 2 verify labels: `yes`, `no`
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from mantis.runner.ax_grounding import INPUT_ROLES, INTERACTIVE_ROLES, TOGGLE_ROLES, LiveAXElement

ROUTER_SCHEMA_V1: str = "v1"
ROUTER_SCHEMA_V2: str = "v2"
ROUTE_CODES_V1: tuple[str, ...] = ("c", "p", "t", "s", "o", "a", "d", "q")
ROUTE_CODES_V2: tuple[str, ...] = ("c", "p", "t", "s", "o", "a", "d", "q", "f")
ROUTE_CODES: tuple[str, ...] = ROUTE_CODES_V2

CODE_TO_ROUTE: dict[str, str] = {
    "c": "click",
    "p": "press",
    "t": "type",
    "s": "scroll",
    "o": "open",
    "a": "answer",
    "d": "decline",
    "q": "ask",
    "f": "done",
}
ROUTE_TO_CODE: dict[str, str] = {v: k for k, v in CODE_TO_ROUTE.items()}

ELEMENT_IDS: tuple[str, ...] = tuple(
    [chr(x) for x in range(ord("A"), ord("Z") + 1)]
    + [chr(x) for x in range(ord("a"), ord("z") + 1) if chr(x) != "n"]
)
NONE_ELEMENT_ID: str = "none"
MAX_ROUTER_ELEMENTS: int = len(ELEMENT_IDS)  # 51
VERIFY_LABELS: tuple[str, ...] = ("yes", "no")

ROUTER_SYSTEM_PROMPT = (
    "You are Mantis Router, a fast local macOS desktop assistant operating on the live accessibility tree."
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_ROLE_SHORT_MAP: dict[str, str] = {
    "AXButton": "button",
    "AXSearchField": "search",
    "AXTextField": "input",
    "AXTextArea": "textarea",
    "AXCheckBox": "checkbox",
    "AXSwitch": "switch",
    "AXRadioButton": "radio",
    "AXLink": "link",
    "AXTab": "tab",
    "AXTabButton": "tab",
    "AXPopUpButton": "dropdown",
    "AXComboBox": "dropdown",
    "AXMenuButton": "menu",
    "AXMenuItem": "menuitem",
    "AXToolbarButton": "button",
    "AXDisclosureTriangle": "toggle",
    "AXRow": "row",
    "AXCell": "cell",
    "AXSlider": "slider",
    "AXStaticText": "text",
    "AXImage": "image",
}

_EXTENDED_INTERACTIVE_ROLES: frozenset[str] = INTERACTIVE_ROLES | frozenset({"AXSlider"})


@dataclass(frozen=True)
class SerializedAXElement:
    """One compact AX element assigned a 1-token ID (`A`–`Z`, `a`–`z` excl. `n`)."""

    element_id: str
    role_short: str
    role: str
    label: str
    extra_text: str = ""
    value: str = ""
    enabled: bool = True
    frame_pt: tuple[float, float, float, float] | None = None
    row_context: str = ""
    source_element: LiveAXElement | None = None

    def format_line(self) -> str:
        role_tag = self.role_short
        val_clean = _clean_val_for_role(self.role, self.value)
        if val_clean:
            role_tag = f"{role_tag}:{val_clean}"
        if not self.enabled:
            role_tag = f"{role_tag}:disabled"
        parts = [f"{self.element_id} [{role_tag}]"]
        if self.label:
            parts.append(self.label[:72])
        elif self.extra_text:
            parts.append(self.extra_text[:72])
        else:
            parts.append("(unlabeled)")
        if self.extra_text and self.label and self.extra_text.lower() != self.label.lower():
            # Keep short placeholder / hint only when informative
            hint = self.extra_text[:40]
            if hint.lower() not in self.label.lower():
                parts.append(f"({hint})")
        if self.row_context and self.row_context.lower() not in self.label.lower():
            parts.append(f"in {self.row_context[:36]}")
        return " ".join(parts)


@dataclass(frozen=True)
class SerializedScreen:
    """Deterministic screen prefix + element table shared across Router/Decide/Verify."""

    app_name: str
    elements: tuple[SerializedAXElement, ...]
    prefix_text: str
    screen_hash: str
    total_elements_before_cap: int = 0
    static_summary: str = ""

    @property
    def id_to_element(self) -> dict[str, SerializedAXElement]:
        return {el.element_id: el for el in self.elements}

    @property
    def active_element_ids(self) -> tuple[str, ...]:
        return tuple(el.element_id for el in self.elements)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _clean_placeholder_str(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if s in ("", "None", "null", "NULL", "nil"):
        return ""
    return re.sub(r"\s+", " ", s)


def _clean_val_for_role(role: str, value: str) -> str:
    v = _clean_placeholder_str(value)
    if not v:
        return ""
    if role in TOGGLE_ROLES:
        low = v.lower()
        if low in ("1", "true", "on", "yes", "checked"):
            return "on"
        if low in ("0", "false", "off", "no", "unchecked"):
            return "off"
    if role in INPUT_ROLES:
        return f"val={v[:24]}"
    return ""


def short_role_name(role: str, subrole: str = "") -> str:
    if subrole == "AXTabButton":
        return "tab"
    if subrole == "AXSwitch":
        return "switch"
    if role in _ROLE_SHORT_MAP:
        return _ROLE_SHORT_MAP[role]
    cleaned = (role or "element").replace("AX", "").lower()
    return cleaned or "element"


def _parse_frame_from_json_node(node: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    """Parse `(x, y, w, h)` from either UiPad `visible_bbox`/`bbox` or Screen2AX `position`/`size`."""
    for key in ("visible_bbox", "bbox"):
        raw = node.get(key)
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            try:
                x, y, w, h = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
                if w >= 4.0 and h >= 4.0:
                    return (x, y, w, h)
            except (TypeError, ValueError):
                pass
    pos = node.get("position")
    size = node.get("size")
    if isinstance(pos, str) and isinstance(size, str) and ";" in pos and ";" in size:
        try:
            px, py = (float(p) for p in pos.split(";", 1))
            sw, sh = (float(s) for s in size.split(";", 1))
            if sw >= 4.0 and sh >= 4.0:
                return (px, py, sw, sh)
        except (TypeError, ValueError):
            pass
    return None


def _collect_descendant_text(node: Mapping[str, Any], *, max_depth: int = 3) -> str:
    """Pull compact text from child `AXStaticText` / `AXHeading` inside rows, cells, or buttons."""
    if max_depth <= 0:
        return ""
    found: list[str] = []
    for child in node.get("children") or ():
        if not isinstance(child, Mapping):
            continue
        c_role = _clean_placeholder_str(child.get("role"))
        for k in ("name", "title", "value", "description"):
            txt = _clean_placeholder_str(child.get(k))
            if txt and c_role in ("AXStaticText", "AXHeading", "AXCell", "AXTextField"):
                if txt not in found:
                    found.append(txt)
                break
        if len(found) >= 2:
            break
        nested = _collect_descendant_text(child, max_depth=max_depth - 1)
        if nested and nested not in found:
            found.append(nested)
        if len(found) >= 2:
            break
    return " · ".join(found)[:120]


def parse_macos_ax_json_tree(
    tree: Mapping[str, Any],
    *,
    default_app_name: str = "",
    max_nodes: int = 2500,
) -> tuple[str, list[LiveAXElement], dict[int, str], dict[int, str], list[str]]:
    """Parse a `Screen2AX-Tree` or `UiPad` JSON accessibility tree into `LiveAXElement`s.

    Returns:
        `(app_name, elements, values_map, row_contexts, static_texts)`
        where `values_map` and `row_contexts` are keyed by index in `elements`.
    """
    app_name = _clean_placeholder_str(default_app_name)
    root_name = _clean_placeholder_str(tree.get("name"))
    root_desc = _clean_placeholder_str(tree.get("description"))
    if not app_name:
        app_name = root_name or root_desc or "macOS App"

    elements: list[LiveAXElement] = []
    values_map: dict[int, str] = {}
    row_contexts: dict[int, str] = {}
    static_texts: list[str] = []
    seen_keys: set[tuple[str, str, int, int]] = set()
    visited = 0

    def _walk(node: Mapping[str, Any], in_web: bool, row_ctx: str, depth: int) -> None:
        nonlocal visited
        if visited >= max_nodes or depth > 30:
            return
        visited += 1

        role = _clean_placeholder_str(node.get("role"))
        subrole = _clean_placeholder_str(node.get("subrole"))
        name = _clean_placeholder_str(node.get("name") or node.get("title"))
        desc = _clean_placeholder_str(node.get("description"))
        val = _clean_placeholder_str(node.get("value"))
        role_desc = _clean_placeholder_str(node.get("role_description"))

        now_web = in_web or (role == "AXWebArea")
        next_row_ctx = row_ctx

        if role == "AXStaticText":
            txt = val or name or desc
            if txt and len(txt) <= 120 and txt not in static_texts and len(static_texts) < 40:
                static_texts.append(txt)

        if role in ("AXRow", "AXCell"):
            row_label = name or desc or _collect_descendant_text(node, max_depth=2)
            if row_label:
                next_row_ctx = row_label[:64]

        if role in _EXTENDED_INTERACTIVE_ROLES:
            frame = _parse_frame_from_json_node(node)
            if frame is None:
                # Some JSON trees omit bbox on valid elements; provide synthetic non-zero box
                frame = (0.0, float(len(elements) * 20), 40.0, 20.0)
            label = name or desc
            if not label and role in ("AXButton", "AXLink", "AXRow", "AXTab", "AXRadioButton", "AXCheckBox", "AXSwitch"):
                label = _collect_descendant_text(node, max_depth=2)
            if not label and role in INPUT_ROLES and val:
                label = val[:64]
            extra = desc if (desc and desc != label) else (role_desc if role_desc not in ("button", "text", "group") else "")

            # Skip empty structural AXRow/AXCell wrappers that have no label at all
            if label or role in INPUT_ROLES or role in TOGGLE_ROLES or role == "AXButton":
                dedup_key = (role, label.lower()[:48], int(frame[0] // 8), int(frame[1] // 8))
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    idx = len(elements)
                    enabled_raw = node.get("enabled")
                    enabled = True if enabled_raw is None else bool(enabled_raw)
                    elements.append(
                        LiveAXElement(
                            role=role,
                            subrole=subrole,
                            label=label[:120],
                            extra_text=extra[:120],
                            frame_pt=frame,
                            in_web_area=now_web,
                            is_heading_link=False,
                            enabled=enabled,
                        )
                    )
                    if val:
                        values_map[idx] = val[:64]
                    if row_ctx and role not in ("AXRow", "AXCell"):
                        row_contexts[idx] = row_ctx

        for ch in node.get("children") or ():
            if isinstance(ch, Mapping):
                _walk(ch, now_web, next_row_ctx, depth + 1)

    _walk(tree, False, "", 0)
    return app_name, elements, values_map, row_contexts, static_texts


def rank_and_cap_elements(
    elements: Sequence[LiveAXElement],
    query: str = "",
    *,
    max_elements: int = MAX_ROUTER_ELEMENTS,
) -> list[int]:
    """Return ordered indices into `elements` capped at `max_elements` (`<= 51`).

    When a screen has `<= 51` elements, preserves natural reading order (top-to-bottom,
    left-to-right). On larger screens, keeps text inputs in reach and promotes controls
    whose labels/roles overlap the query tokens.
    """
    n = len(elements)
    if n == 0:
        return []

    def _reading_key(i: int) -> tuple[float, float, int]:
        fx, fy, _, _ = elements[i].frame_pt
        return (round(fy / 14.0), fx, i)

    if n <= max_elements:
        return sorted(range(n), key=_reading_key)

    q_tokens = set(_tokenize(query))
    q_stems = {t[:4] for t in q_tokens if len(t) >= 4}
    has_web_content = any(el.in_web_area for el in elements)

    scored: list[tuple[float, int]] = []
    for i, el in enumerate(elements):
        score = 0.0
        lbl_tokens = set(_tokenize(f"{el.label} {el.extra_text} {el.row_context}"))
        if q_tokens and lbl_tokens:
            exact_hits = len(q_tokens & lbl_tokens)
            stem_hits = len(q_stems & {t[:4] for t in lbl_tokens if len(t) >= 4})
            score += 4.0 * exact_hits + 1.5 * stem_hits
        # On browsers/Electron apps with web content, prioritize actual page elements over toolbar/bookmarks
        if has_web_content:
            if el.in_web_area:
                score += 3.0
                if el.is_heading_link:
                    score += 2.0
                elif el.role == "AXLink":
                    score += 1.2
            elif el.role not in INPUT_ROLES and el.role not in ("AXTab", "AXTabButton"):
                score -= 0.8
        if el.role in INPUT_ROLES:
            score += 2.2
        elif el.role in TOGGLE_ROLES:
            score += 2.0
        elif el.role in ("AXButton", "AXSearchField", "AXTab", "AXTabButton"):
            score += 1.0
        if el.label:
            score += 0.6
        elif el.role not in INPUT_ROLES and el.role not in TOGGLE_ROLES:
            score -= 1.5
        if not el.enabled:
            score -= 0.8
        scored.append((score, i))

    scored.sort(key=lambda item: (-item[0], _reading_key(item[1])))
    top_indices = [idx for _, idx in scored[:max_elements]]
    # Present the selected subset in clean visual reading order
    top_indices.sort(key=_reading_key)
    return top_indices


def serialize_screen_prefix(
    app_name: str,
    elements: Sequence[LiveAXElement],
    *,
    query: str = "",
    values_map: Mapping[int, str] | None = None,
    row_contexts: Mapping[int, str] | None = None,
    static_texts: Sequence[str] = (),
    max_elements: int = MAX_ROUTER_ELEMENTS,
    max_static_texts: int = 24,
    max_static_text_chars: int = 96,
    max_static_summary_chars: int = 1200,
) -> SerializedScreen:
    """Serialize live or dataset AX elements into the shared screen prompt prefix."""
    clean_app = _clean_placeholder_str(app_name) or "macOS App"
    selected_indices = rank_and_cap_elements(elements, query=query, max_elements=max_elements)

    serialized: list[SerializedAXElement] = []
    lines: list[str] = []
    for slot_idx, orig_idx in enumerate(selected_indices):
        el = elements[orig_idx]
        eid = ELEMENT_IDS[slot_idx]
        raw_val = (
            values_map.get(orig_idx, "")
            if values_map is not None
            else getattr(el, "value", "")
        )
        raw_row = (
            row_contexts.get(orig_idx, "")
            if row_contexts is not None
            else getattr(el, "row_context", "")
        )
        sel = SerializedAXElement(
            element_id=eid,
            role_short=short_role_name(el.role, el.subrole),
            role=el.role,
            label=_clean_placeholder_str(el.label),
            extra_text=_clean_placeholder_str(el.extra_text),
            value=_clean_placeholder_str(raw_val),
            enabled=el.enabled,
            frame_pt=el.frame_pt,
            row_context=_clean_placeholder_str(raw_row),
            source_element=el,
        )
        serialized.append(sel)
        lines.append(sel.format_line())

    screen_body = "\n".join(lines) if lines else "(no interactive elements)"
    summary = ""
    if static_texts:
        clean_st: list[str] = []
        seen_st: set[str] = set()
        total_len = 0
        for raw_t in static_texts:
            ct = _clean_placeholder_str(raw_t)[:max_static_text_chars]
            if not ct:
                continue
            key = ct.lower()
            if key in seen_st:
                continue
            if clean_st and total_len + len(ct) + 3 > max_static_summary_chars:
                break
            seen_st.add(key)
            clean_st.append(ct)
            total_len += len(ct) + 3
            if len(clean_st) >= max_static_texts:
                break
        if clean_st:
            summary = " | ".join(clean_st)

    user_prefix = f"App: {clean_app}\nScreen:\n{screen_body}"
    if summary:
        user_prefix += f"\nVisible text: {summary}"

    prefix_text = (
        f"<|im_start|>system\n{ROUTER_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_prefix}"
    )
    screen_hash = hashlib.blake2b(prefix_text.encode("utf-8"), digest_size=12).hexdigest()
    return SerializedScreen(
        app_name=clean_app,
        elements=tuple(serialized),
        prefix_text=prefix_text,
        screen_hash=screen_hash,
        total_elements_before_cap=len(elements),
        static_summary=summary,
    )


def _format_history_block(history: Sequence[str]) -> str:
    if not history:
        return ""
    recent = [h.strip() for h in history[-5:] if h and h.strip()]
    if not recent:
        return ""
    return "\nDone so far: " + " ; ".join(recent)


def build_router_suffix(
    request: str,
    *,
    history: Sequence[str] = (),
    include_done: bool = True,
) -> str:
    hist = _format_history_block(history)
    if include_done:
        task_line = (
            "Task: Route to one code (c=click, p=press, t=type, s=scroll, o=open, "
            "a=answer, d=decline, q=ask, f=done).\n"
        )
    else:
        task_line = (
            "Task: Route to one code (c=click, p=press, t=type, s=scroll, o=open, "
            "a=answer, d=decline, q=ask).\n"
        )
    return (
        f"{hist}\nRequest: {request.strip()}\n"
        f"{task_line}"
        "Answer:<|im_end|>\n<|im_start|>assistant\n"
    )


def build_decide_suffix(request: str, *, history: Sequence[str] = ()) -> str:
    hist = _format_history_block(history)
    return (
        f"{hist}\nRequest: {request.strip()}\n"
        "Task: Pick one element ID (A-Z, a-z, or none).\n"
        "Answer:<|im_end|>\n<|im_start|>assistant\n"
    )


def build_verify_suffix(request: str, action_desc: str) -> str:
    return (
        f"\nRequest: {request.strip()}\n"
        f"Proposed: {action_desc.strip()}\n"
        "Task: Does this satisfy the request? (yes or no)\n"
        "Answer:<|im_end|>\n<|im_start|>assistant\n"
    )


def build_answer_suffix(request: str) -> str:
    return (
        f"\nRequest: {request.strip()}\n"
        "Task: Answer concisely based on the screen.\n"
        "Answer:<|im_end|>\n<|im_start|>assistant\n"
    )


def build_argument_suffix(request: str, route: str) -> str:
    return (
        f"\nRequest: {request.strip()}\n"
        f"Route: {route.strip()}\n"
        "Task: Output only the concise argument.\n"
        "Answer:<|im_end|>\n<|im_start|>assistant\n"
    )
