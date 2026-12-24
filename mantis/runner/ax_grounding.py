"""Layer 1.5 Hybrid Accessibility Grounding (macOS AXUIElement + Chrome/Electron AX tree).

Resolves labeled UI elements, web search boxes, browser tabs, and ordinal web results
(e.g. "click on the first link", "type John in the searchbar", "switch to YouTube Music tab")
directly from the live macOS Accessibility tree in ~30–70 ms with exact logical-point
bounding boxes—falling back cleanly to Mantis's 6-bit MLX visual pointer whenever an
element is unlabeled, icon-only, canvas-rendered, or below confidence threshold.

All ranking, ordinal parsing, and fuzzy matching functions are pure Python (no PyObjC)
so they are 100% unit-testable in headless CI.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Sequence

# Apps that lazily build their DOM AX tree only after AXEnhancedUserInterface = True
ENHANCED_AX_APP_KEYWORDS = (
    "chrome",
    "chromium",
    "brave",
    "arc",
    "edge",
    "electron",
    "slack",
    "code",
    "cursor",
    "notion",
    "obsidian",
    "discord",
    "spotify",
    "antigravity",
    "figma",
)

INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "AXButton",
        "AXLink",
        "AXTextField",
        "AXSearchField",
        "AXComboBox",
        "AXTextArea",
        "AXTab",
        "AXTabButton",
        "AXRadioButton",
        "AXCheckBox",
        "AXSwitch",
        "AXPopUpButton",
        "AXMenuButton",
        "AXMenuItem",
        "AXDisclosureTriangle",
        "AXToolbarButton",
        "AXRow",
        "AXCell",
    }
)

INPUT_ROLES: frozenset[str] = frozenset(
    {"AXTextField", "AXSearchField", "AXComboBox", "AXTextArea"}
)

BUTTON_ROLES: frozenset[str] = frozenset(
    {"AXButton", "AXPopUpButton", "AXMenuButton", "AXMenuItem", "AXToolbarButton", "AXRadioButton"}
)

TOGGLE_ROLES: frozenset[str] = frozenset({"AXCheckBox", "AXSwitch", "AXRadioButton"})

# Boilerplate skip/nav links that should not count as "first link" / "first result"
_BOILERPLATE_LINK_PATTERNS = (
    "skip to main content",
    "skip to content",
    "accessibility help",
    "accessibility feedback",
    "go to google home",
    "sign in",
    "log in",
    "privacy",
    "terms",
    "about",
    "advertising",
    "business",
    "how search works",
)

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1, "1st": 1, "one": 1, "top": 1,
    "second": 2, "2nd": 2, "two": 2,
    "third": 3, "3rd": 3, "three": 3,
    "fourth": 4, "4th": 4, "four": 4,
    "fifth": 5, "5th": 5, "five": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
    "last": -1,
}

_ORDINAL_TARGET_RE = re.compile(
    r"^(?:click|open|select|press|go\s+to|switch\s+to)?\s*(?:on\s+)?(?:the\s+)?"
    r"(first|1st|top|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th|ninth|9th|tenth|10th|last)"
    r"\s+(?:[a-z0-9-]+\s+){0,2}(link|result|tab|button|input|field|box|checkbox|item)s?$",
    re.IGNORECASE,
)

_LEADING_VERB_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+)?(?:click|tap|press|select|open|hit|focus|switch\s+to|go\s+to|toggle|turn\s+(?:on|off)|enable|disable)\s+(?:on\s+)?(?:the\s+)?",
    re.IGNORECASE,
)

_TOGGLE_VERB_START_RE = re.compile(
    r"^(?:toggle|turn\s+(?:on|off)|switch\s+(?:on|off)|enable|disable)\b",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class LiveAXElement:
    """Plain-Python snapshot of one visible interactive macOS Accessibility element."""

    role: str
    subrole: str
    label: str
    extra_text: str
    frame_pt: tuple[float, float, float, float]  # (x, y, w, h) in logical points
    in_web_area: bool = False
    is_heading_link: bool = False
    enabled: bool = True
    value: str = ""
    row_context: str = ""

    @property
    def center_pt(self) -> tuple[float, float]:
        x, y, w, h = self.frame_pt
        return (round(x + w * 0.5, 2), round(y + h * 0.5, 2))


@dataclass(frozen=True)
class AXMatchResult:
    """High-confidence match resolved directly from the live macOS AX tree."""

    element: LiveAXElement
    x_pt: float
    y_pt: float
    confidence: float
    strategy: str  # "ordinal_link" | "ordinal_tab" | "search_input" | "address_bar" | "tab_name" | "label_match"
    elapsed_ms: float = 0.0
    candidates: tuple[LiveAXElement, ...] = ()
    ambiguous: bool = False


@dataclass(frozen=True)
class LiveAXMenuItem:
    """Plain-Python snapshot of one actionable closed-menu `AXMenuBar` leaf item."""

    title: str
    menu_title: str
    path: tuple[str, ...]
    enabled: bool = True
    shortcut: str = ""
    ax_ref: Any = None


@dataclass(frozen=True)
class AXMenuMatchResult:
    """High-confidence match resolved directly from the frontmost app's closed menu bar."""

    item: LiveAXMenuItem
    confidence: float
    strategy: str  # "exact_path" | "exact_title" | "tight_title"
    elapsed_ms: float = 0.0
    ambiguous: bool = False
    candidates: tuple[LiveAXMenuItem, ...] = ()


# Single-word menu labels that frequently collide with in-page web/app buttons;
# only match these via closed menus when the user explicitly names the menu or says "menu".
_AMBIGUOUS_SINGLE_WORD_MENU_LABELS: frozenset[str] = frozenset(
    {
        "save",
        "close",
        "cancel",
        "submit",
        "send",
        "delete",
        "remove",
        "ok",
        "open",
        "edit",
        "view",
        "help",
        "file",
        "window",
        "back",
        "forward",
        "next",
        "previous",
        "search",
        "find",
        "copy",
        "paste",
        "cut",
        "undo",
        "redo",
        "share",
        "refresh",
        "reload",
        "new",
        "add",
        "more",
        "done",
        "home",
    }
)

_MENU_SUFFIX_RE = re.compile(
    r"\s+(?:menu\s+item|menu\s+option|from\s+(?:the\s+)?menu|in\s+(?:the\s+)?menu|menu)$",
    re.IGNORECASE,
)


def _norm_menu_text(text: str) -> str:
    cleaned = (text or "").replace("\u2026", "").replace("...", "")
    return " ".join(_tokenize(cleaned))


def match_ax_menu_item(
    items: Sequence[LiveAXMenuItem],
    target: str,
    *,
    min_score: float = 0.88,
) -> AXMenuMatchResult | None:
    """Match a natural-language command against closed macOS `AXMenuBar` leaf items.

    Requires high precision (`>= min_score`) and guards against hijacking common
    single-word on-page buttons like "Save" or "Delete" unless the user names the menu.
    """
    raw = (target or "").strip().rstrip(".!?;:")
    if not raw or not items:
        return None

    explicit_menu_hint = bool(_MENU_SUFFIX_RE.search(raw)) or (">" in raw)
    cleaned = _LEADING_VERB_RE.sub("", raw).strip()
    cleaned = _MENU_SUFFIX_RE.sub("", cleaned).strip()
    q_norm = _norm_menu_text(cleaned)
    q_tokens = q_norm.split()
    if not q_tokens or len(q_norm) < 3:
        return None

    if len(q_tokens) == 1 and q_norm in _AMBIGUOUS_SINGLE_WORD_MENU_LABELS and not explicit_menu_hint:
        return None

    enabled_items = [it for it in items if it.enabled and it.title.strip()]
    if not enabled_items:
        return None

    scored: list[tuple[LiveAXMenuItem, float, str]] = []
    q_set = set(q_tokens)
    for it in enabled_items:
        title_norm = _norm_menu_text(it.title)
        if not title_norm:
            continue
        path_norm = _norm_menu_text(" ".join(it.path)) if it.path else _norm_menu_text(
            f"{it.menu_title} {it.title}"
        )

        score = 0.0
        strategy = ""
        if path_norm and q_norm == path_norm:
            score = 0.99
            strategy = "exact_path"
        elif q_norm == title_norm:
            score = 0.98
            strategy = "exact_title"
        elif len(q_tokens) >= 2 and q_norm in title_norm:
            ratio = len(q_norm) / max(len(title_norm), 1)
            if ratio >= 0.72:
                score = 0.86 + 0.10 * ratio
                strategy = "tight_title"
        elif len(q_tokens) >= 2 and path_norm and q_norm in path_norm:
            ratio = len(q_norm) / max(len(path_norm), 1)
            if ratio >= 0.72:
                score = 0.86 + 0.10 * ratio
                strategy = "tight_path"
        elif len(q_tokens) >= 2:
            t_tokens = set(title_norm.split())
            if t_tokens and q_set == t_tokens:
                score = 0.95
                strategy = "exact_title"

        if score >= min_score:
            scored.append((it, score, strategy))

    if not scored:
        return None

    scored.sort(key=lambda pair: (pair[1], -len(pair[0].title)), reverse=True)
    top_item, top_score, top_strategy = scored[0]

    # Flag ambiguity if another distinct menu item scores nearly as high
    distinct: list[LiveAXMenuItem] = [top_item]
    seen_paths = {top_item.path or (top_item.menu_title, top_item.title)}
    for it, sc, _ in scored[1:]:
        if (top_score - sc) > 0.05:
            break
        key = it.path or (it.menu_title, it.title)
        if key not in seen_paths:
            seen_paths.add(key)
            distinct.append(it)
    ambiguous = len(distinct) >= 2

    return AXMenuMatchResult(
        item=top_item,
        confidence=round(min(0.99, top_score), 3),
        strategy=top_strategy,
        ambiguous=ambiguous,
        candidates=tuple(distinct),
    )


def find_contextual_search_field(elements: Sequence[LiveAXElement]) -> AXMatchResult | None:
    """Locate an in-page or native in-app search field (excluding browser address/URL bars).

    Used by contextual `"search for <query>"` so searching inside a web app (e.g. a store,
    docs site, GitHub) or native app (Finder, Notes, Settings) types into its search box
    instead of blindly opening a new Google tab.
    """
    visible = [e for e in elements if e.enabled and _is_valid_visible_frame(e.frame_pt)]
    if not visible:
        return None
    inputs = [e for e in visible if e.role in INPUT_ROLES]
    if not inputs:
        return None

    def _is_browser_address_bar(el: LiveAXElement) -> bool:
        if el.in_web_area:
            return False
        low_lbl = f"{el.label} {el.extra_text}".lower()
        return any(k in low_lbl for k in ("address", "url", "omnibox", "location"))

    # 1. Highest priority: explicit search box inside a web page (`AXWebArea`)
    web_search_keywords = ("search", "find", "filter", "ask google", "ask anything", "query")
    web_search = [
        e
        for e in inputs
        if e.in_web_area
        and (
            e.role == "AXSearchField"
            or any(kw in e.label.lower() for kw in web_search_keywords)
            or any(kw in e.extra_text.lower() for kw in ("search", "find", "filter"))
        )
    ]
    if web_search:
        web_search.sort(key=lambda e: (e.frame_pt[1], -e.frame_pt[2]))
        chosen = web_search[0]
        cx, cy = chosen.center_pt
        return AXMatchResult(chosen, cx, cy, 0.96, "contextual_web_search")

    # 2. Native macOS app search field (Finder, Notes, System Settings, Slack, etc.)
    native_search = [
        e
        for e in inputs
        if not _is_browser_address_bar(e)
        and (
            e.role == "AXSearchField"
            or "search" in e.label.lower()
            or "search" in e.extra_text.lower()
        )
    ]
    if native_search:
        native_search.sort(key=lambda e: (e.frame_pt[1], -e.frame_pt[2]))
        chosen = native_search[0]
        cx, cy = chosen.center_pt
        return AXMatchResult(chosen, cx, cy, 0.94, "contextual_app_search")

    return None


def _distinct_ambiguous_candidates(
    ranked: Sequence[tuple[LiveAXElement, float]],
    *,
    min_score: float,
    ambiguity_margin: float = 0.06,
    min_separation_pt: float = 24.0,
    max_candidates: int = 5,
) -> tuple[tuple[LiveAXElement, ...], bool]:
    """Extract spatially distinct close-scoring candidates for Mantis v2 disambiguation."""
    if not ranked:
        return (), False
    top_el, top_score = ranked[0]
    distinct: list[LiveAXElement] = [top_el]
    for el, score in ranked[1:]:
        if score < min_score or (top_score - score) > ambiguity_margin:
            break
        cx, cy = el.center_pt
        if all(
            math.hypot(cx - prev.center_pt[0], cy - prev.center_pt[1]) >= min_separation_pt
            for prev in distinct
        ):
            distinct.append(el)
            if len(distinct) >= max_candidates:
                break
    return tuple(distinct), len(distinct) >= 2


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _is_tab_element(el: LiveAXElement) -> bool:
    return el.subrole == "AXTabButton" or el.role in ("AXTab", "AXTabButton")


def _is_boilerplate_link(el: LiveAXElement) -> bool:
    low = el.label.strip().lower()
    if not low:
        return True
    return any(low == bp or low.startswith(bp) for bp in _BOILERPLATE_LINK_PATTERNS)


def _is_valid_visible_frame(
    frame_pt: tuple[float, float, float, float],
    window_box: tuple[float, float, float, float] | None = None,
) -> bool:
    x, y, w, h = frame_pt
    if w < 6.0 or h < 6.0:
        return False
    if window_box is not None:
        wx, wy, ww, wh = window_box
        cx = x + w * 0.5
        cy = y + h * 0.5
        # Chrome's AXFocusedWindow can report the viewport top (e.g. y=155) while its
        # tabs/omnibox sit at y=34..120 above it, so allow chrome top down to 0 while
        # still clipping off-screen scrolled elements below the window bottom.
        top_bound = min(wy - 4.0, 0.0)
        if not (wx - 4.0 <= cx <= wx + ww + 4.0 and top_bound <= cy <= wy + wh + 4.0):
            return False
    return True


def _pick_ordinal(items: list[LiveAXElement], ordinal: int) -> LiveAXElement | None:
    if not items:
        return None
    if ordinal == -1:
        return items[-1]
    idx = ordinal - 1
    if 0 <= idx < len(items):
        return items[idx]
    return None


def match_ax_element(
    elements: Sequence[LiveAXElement],
    target: str,
    *,
    prefer_input: bool = False,
    min_score: float = 0.72,
) -> AXMatchResult | None:
    """Resolve a natural-language target against visible `LiveAXElement`s.

    Returns `None` when no high-confidence AX match exists so callers cleanly fall
    back to Mantis's visual MLX pointer.
    """
    raw = target.strip().rstrip(".!?;:")
    if not raw or not elements:
        return None

    visible = [e for e in elements if e.enabled and _is_valid_visible_frame(e.frame_pt)]
    if not visible:
        return None

    # 1. Ordinal requests: "click on the first link", "second result", "3rd tab", etc.
    if m := _ORDINAL_TARGET_RE.match(raw):
        ord_word = m.group(1).lower()
        cat = m.group(2).lower()
        ordinal = _ORDINAL_WORDS[ord_word]

        if cat in ("link", "result"):
            web_links = [
                e for e in visible if e.role == "AXLink" and e.in_web_area and not _is_boilerplate_link(e)
            ]
            # Prefer real heading-wrapped search/article links when present (e.g. Google SERP)
            heading_links = [e for e in web_links if e.is_heading_link]
            pool = heading_links if heading_links else web_links
            if not pool:
                pool = [e for e in visible if e.role == "AXLink" and not _is_boilerplate_link(e)]
            pool.sort(key=lambda e: (round(e.frame_pt[1] / 12.0), e.frame_pt[0]))
            chosen = _pick_ordinal(pool, ordinal)
            if chosen is not None:
                cx, cy = chosen.center_pt
                return AXMatchResult(
                    element=chosen,
                    x_pt=cx,
                    y_pt=cy,
                    confidence=0.96 if chosen.is_heading_link else 0.88,
                    strategy="ordinal_link",
                )
            return None

        if cat == "tab":
            tabs = [e for e in visible if _is_tab_element(e)]
            tabs.sort(key=lambda e: (e.frame_pt[0], e.frame_pt[1]))
            chosen = _pick_ordinal(tabs, ordinal)
            if chosen is not None:
                cx, cy = chosen.center_pt
                return AXMatchResult(chosen, cx, cy, 0.95, "ordinal_tab")
            return None

        if cat in ("input", "field", "box"):
            inputs = [e for e in visible if e.role in INPUT_ROLES]
            web_inputs = [e for e in inputs if e.in_web_area]
            pool = web_inputs if web_inputs else inputs
            pool.sort(key=lambda e: (e.frame_pt[1], e.frame_pt[0]))
            chosen = _pick_ordinal(pool, ordinal)
            if chosen is not None:
                cx, cy = chosen.center_pt
                return AXMatchResult(chosen, cx, cy, 0.92, "ordinal_input")
            return None

        if cat == "button":
            btns = [e for e in visible if e.role in BUTTON_ROLES and e.label]
            btns.sort(key=lambda e: (round(e.frame_pt[1] / 16.0), e.frame_pt[0]))
            chosen = _pick_ordinal(btns, ordinal)
            if chosen is not None:
                cx, cy = chosen.center_pt
                return AXMatchResult(chosen, cx, cy, 0.85, "ordinal_button")
            return None

        if cat == "checkbox":
            cbs = [e for e in visible if e.role in TOGGLE_ROLES]
            cbs.sort(key=lambda e: (e.frame_pt[1], e.frame_pt[0]))
            chosen = _pick_ordinal(cbs, ordinal)
            if chosen is not None:
                cx, cy = chosen.center_pt
                return AXMatchResult(chosen, cx, cy, 0.90, "ordinal_checkbox")
            return None

    cleaned = _LEADING_VERB_RE.sub("", raw).strip()
    low = cleaned.lower()

    # 2. Explicit address / URL bar vs in-page search box
    if re.search(r"\b(address\s*bar|url\s*bar|omnibox|location\s*bar)\b", low):
        addr_candidates = [
            e
            for e in visible
            if e.role in INPUT_ROLES
            and (
                "address" in e.label.lower()
                or "url" in e.label.lower()
                or (not e.in_web_area and e.frame_pt[2] >= 200)
            )
        ]
        if addr_candidates:
            addr_candidates.sort(key=lambda e: (e.in_web_area, -e.frame_pt[2]))
            chosen = addr_candidates[0]
            cx, cy = chosen.center_pt
            return AXMatchResult(chosen, cx, cy, 0.96, "address_bar")

    if re.fullmatch(r"(?:the\s+)?search(?:\s*(?:bar|box|field|input))?", low):
        inputs = [e for e in visible if e.role in INPUT_ROLES]
        # Prefer an in-page search box (e.g. Google's AXTextArea 'Search') over Chrome's address bar
        web_search = [
            e
            for e in inputs
            if e.in_web_area
            and ("search" in e.label.lower() or "search" in e.extra_text.lower() or e.role == "AXSearchField")
        ]
        if not web_search:
            web_search = [e for e in inputs if e.in_web_area]
        if web_search:
            web_search.sort(key=lambda e: (e.frame_pt[1], -e.frame_pt[2]))
            chosen = web_search[0]
            cx, cy = chosen.center_pt
            return AXMatchResult(chosen, cx, cy, 0.95, "search_input")
        # Fallback to native app search field or Chrome's "Address and search bar"
        chrome_search = [
            e for e in inputs if "search" in e.label.lower() or e.role == "AXSearchField"
        ]
        if chrome_search:
            chosen = chrome_search[0]
            cx, cy = chosen.center_pt
            return AXMatchResult(chosen, cx, cy, 0.90, "search_input")

    # 3. Tab switching by title: "YouTube Music tab", "Reddit tab"
    if m_tab := re.match(r"^(.+?)\s+tab$", low):
        tab_query = m_tab.group(1).strip()
        if tab_query not in ("new", "this", "the", "current", "next", "previous", "last", "closed"):
            tabs = [e for e in visible if _is_tab_element(e) and e.label]
            ranked_tabs = _ranked_label_matches(tabs, tab_query, role_hint="tab")
            if ranked_tabs and ranked_tabs[0][1] >= 0.65:
                el, score = ranked_tabs[0]
                cands, ambiguous = _distinct_ambiguous_candidates(ranked_tabs, min_score=0.65)
                cx, cy = el.center_pt
                return AXMatchResult(
                    el,
                    cx,
                    cy,
                    round(min(0.98, score), 3),
                    "tab_name",
                    candidates=cands,
                    ambiguous=ambiguous,
                )

    # 4. General fuzzy label + role-aware matching across all visible interactive elements
    role_hint: str | None = "toggle" if _TOGGLE_VERB_START_RE.match(raw) else None
    query_for_match = low
    for suffix, hint in (
        ("button", "button"),
        ("link", "link"),
        ("toggle switch", "toggle"),
        ("toggle", "toggle"),
        ("switch", "toggle"),
        ("checkbox", "toggle"),
        ("input field", "input"),
        ("text field", "input"),
        ("text box", "input"),
        ("search bar", "input"),
        ("search box", "input"),
        ("field", "input"),
        ("input", "input"),
        ("tab", "tab"),
        ("sidebar item", "sidebar"),
    ):
        if query_for_match.endswith(f" {suffix}"):
            role_hint = hint
            query_for_match = query_for_match[: -(len(suffix) + 1)].strip()
            break

    if prefer_input and role_hint is None:
        role_hint = "input"

    ranked = _ranked_label_matches(visible, query_for_match, role_hint=role_hint)
    if not ranked:
        return None
    el, score = ranked[0]
    if score < min_score:
        return None
    cands, ambiguous = _distinct_ambiguous_candidates(ranked, min_score=min_score)
    cx, cy = el.center_pt
    return AXMatchResult(
        el,
        cx,
        cy,
        round(min(0.99, score), 3),
        "label_match",
        candidates=cands,
        ambiguous=ambiguous,
    )


def _role_matches_hint(el: LiveAXElement, hint: str | None) -> bool:
    if hint is None:
        return False
    if hint == "input":
        return el.role in INPUT_ROLES
    if hint == "button":
        return el.role in BUTTON_ROLES
    if hint == "link":
        return el.role == "AXLink"
    if hint == "toggle":
        return el.role in TOGGLE_ROLES
    if hint == "tab":
        return _is_tab_element(el)
    if hint == "sidebar":
        return el.role in ("AXRow", "AXStaticText", "AXButton", "AXCell")
    return False


def _ranked_label_matches(
    elements: Sequence[LiveAXElement],
    query: str,
    *,
    role_hint: str | None = None,
) -> list[tuple[LiveAXElement, float]]:
    q_norm = " ".join(_tokenize(query))
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return []

    scored: list[tuple[LiveAXElement, float]] = []

    for el in elements:
        cand_raw = el.label or el.extra_text
        if not cand_raw:
            continue
        c_norm = " ".join(_tokenize(cand_raw))
        c_tokens = set(_tokenize(cand_raw))
        if not c_tokens:
            continue

        score = 0.0
        if c_norm == q_norm:
            score = 0.98
        elif q_norm in c_norm:
            # Prefer tight matches over long paragraphs containing the word
            ratio = len(q_norm) / max(len(c_norm), 1)
            score = 0.78 + 0.16 * min(1.0, ratio * 2.0)
        elif c_norm in q_norm and len(c_norm) >= 3:
            ratio = len(c_norm) / max(len(q_norm), 1)
            score = 0.70 + 0.16 * ratio
        else:
            inter = len(q_tokens & c_tokens)
            if inter == 0:
                continue
            recall = inter / len(q_tokens)
            precision = inter / len(c_tokens)
            score = 0.65 * recall + 0.25 * precision

        if _role_matches_hint(el, role_hint):
            score += 0.08
        elif role_hint == "input" and el.role not in INPUT_ROLES:
            score -= 0.18
        elif role_hint == "toggle" and el.role not in TOGGLE_ROLES:
            score -= 0.15

        # Slight preference for in-page elements on matching web labels
        if el.in_web_area and role_hint != "tab":
            score += 0.02

        scored.append((el, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def _best_label_match(
    elements: Sequence[LiveAXElement],
    query: str,
    *,
    role_hint: str | None = None,
) -> tuple[LiveAXElement, float] | None:
    ranked = _ranked_label_matches(elements, query, role_hint=role_hint)
    return ranked[0] if ranked else None


def select_ax_candidate_near_point(
    candidates: Sequence[LiveAXElement],
    x_pt: float,
    y_pt: float,
    *,
    max_snap_distance_pt: float = 120.0,
) -> LiveAXElement | None:
    """Disambiguate multiple AX candidates using Mantis v2's visual click `(x_pt, y_pt)`.

    Prefers a candidate whose bounding box directly contains `(x_pt, y_pt)`; otherwise
    picks the closest candidate center within `max_snap_distance_pt`, returning `None`
    if Mantis v2 points far away from all AX candidates.
    """
    if not candidates:
        return None
    # 1. Direct bounding-box containment (smallest area wins if nested)
    containing: list[tuple[float, LiveAXElement]] = []
    for el in candidates:
        ex, ey, ew, eh = el.frame_pt
        if ex - 4.0 <= x_pt <= ex + ew + 4.0 and ey - 4.0 <= y_pt <= ey + eh + 4.0:
            containing.append((ew * eh, el))
    if containing:
        containing.sort(key=lambda item: item[0])
        return containing[0][1]

    # 2. Nearest center within snap radius
    best_el: LiveAXElement | None = None
    best_dist = float("inf")
    for el in candidates:
        cx, cy = el.center_pt
        d = math.hypot(cx - x_pt, cy - y_pt)
        if d < best_dist:
            best_dist = d
            best_el = el
    if best_el is not None and best_dist <= max_snap_distance_pt:
        return best_el
    return None


# ---------------------------------------------------------------------------
# Live macOS AXUIElement extraction (PyObjC — decoupled from pure matcher)
# ---------------------------------------------------------------------------


def _ax_attr(element: Any, attr: str) -> Any:
    import ApplicationServices  # type: ignore[import-not-found]

    err, value = ApplicationServices.AXUIElementCopyAttributeValue(element, attr, None)
    return value if err == 0 else None


def _ax_frame_pt(element: Any) -> tuple[float, float, float, float] | None:
    import ApplicationServices  # type: ignore[import-not-found]

    pos_raw = _ax_attr(element, "AXPosition")
    size_raw = _ax_attr(element, "AXSize")
    if pos_raw is None or size_raw is None:
        return None
    ok1, pos = ApplicationServices.AXValueGetValue(
        pos_raw, ApplicationServices.kAXValueCGPointType, None
    )
    ok2, size = ApplicationServices.AXValueGetValue(
        size_raw, ApplicationServices.kAXValueCGSizeType, None
    )
    if not (ok1 and ok2 and pos is not None and size is not None):
        return None
    return (float(pos.x), float(pos.y), float(size.width), float(size.height))


def _extract_element_text(element: Any, role: str) -> tuple[str, str, bool]:
    """Return `(primary_label, extra_text, has_child_heading)` for one AX node."""
    title = str(_ax_attr(element, "AXTitle") or "").strip()
    desc = str(_ax_attr(element, "AXDescription") or "").strip()
    placeholder = str(_ax_attr(element, "AXPlaceholderValue") or "").strip()
    primary = title or desc or placeholder
    extra = " ".join(x for x in (desc, placeholder) if x and x != primary).strip()
    has_child_heading = False

    if role == "AXLink" or (not primary and role in ("AXButton", "AXRow", "AXTab", "AXRadioButton")):
        kids = _ax_attr(element, "AXChildren") or []
        for k in kids[:5]:
            kr = str(_ax_attr(k, "AXRole") or "")
            if kr == "AXHeading":
                has_child_heading = True
                if not primary:
                    primary = str(_ax_attr(k, "AXTitle") or "").strip()
                if not primary:
                    for hk in (_ax_attr(k, "AXChildren") or [])[:3]:
                        primary = str(
                            _ax_attr(hk, "AXValue") or _ax_attr(hk, "AXTitle") or ""
                        ).strip()
                        if primary:
                            break
            elif not primary and kr == "AXStaticText":
                primary = str(_ax_attr(k, "AXValue") or _ax_attr(k, "AXTitle") or "").strip()

    return primary[:160], extra[:160], has_child_heading


def _extract_ax_value_str(element: Any, role: str) -> str:
    """Extract normalized `AXValue` string for toggles (`1`/`0` -> `on`/`off`) and text inputs."""
    if role not in TOGGLE_ROLES and role not in INPUT_ROLES:
        return ""
    raw = _ax_attr(element, "AXValue")
    if raw is None:
        return ""
    if role in TOGGLE_ROLES:
        if isinstance(raw, bool):
            return "on" if raw else "off"
        if isinstance(raw, (int, float)):
            return "on" if int(raw) != 0 else "off"
        s = str(raw).strip().lower()
        if s in ("1", "true", "on", "yes", "checked"):
            return "on"
        if s in ("0", "false", "off", "no", "unchecked"):
            return "off"
        return s[:24]
    return str(raw).strip()[:64]


def enrich_and_deduplicate_live_elements(
    elements: Sequence[LiveAXElement],
    static_texts: Sequence[tuple[str, tuple[float, float, float, float]]] = (),
) -> list[LiveAXElement]:
    """Attach same-row static labels to unlabeled controls and deduplicate noisy window chrome.

    Solves two universal macOS AX issues across SwiftUI (System Settings) and Chromium/Electron:
    1. SwiftUI puts switch labels in a sibling `AXStaticText` next to an unlabeled `AXCheckBox`
       on the same horizontal row (`|cy_text - cy_ctrl| <= 18pt`). Linking them turns an
       unlabeled switch into e.g. `Bluetooth [checkbox:on]`.
    2. Chromium exposes duplicated toolbar/bookmark buttons (4x 'New tab', 8x 'Close', 2x every
       bookmark) that otherwise crowd out actual web page content (`AXWebArea`).
    """
    enriched: list[LiveAXElement] = []
    seen_spatial: set[tuple[str, str, int, int, bool]] = set()
    non_web_chrome_counts: dict[tuple[str, str], int] = {}

    for el in elements:
        label = el.label.strip()
        row_ctx = el.row_context.strip()

        # Link unlabeled controls (or numeric-only toggle labels like "0"/"1") to nearest same-row static text
        needs_label = (not label) or (el.role in TOGGLE_ROLES and label in ("0", "1", "on", "off"))
        if static_texts and (needs_label or not row_ctx):
            ex, ey, ew, eh = el.frame_pt
            ecx = ex + ew * 0.5
            ecy = ey + eh * 0.5
            best_text = ""
            best_score = float("inf")
            for txt, (tx, ty, tw, th) in static_texts:
                clean_t = txt.strip()
                if not clean_t or len(clean_t) > 90:
                    continue
                tcy = ty + th * 0.5
                dy = abs(tcy - ecy)
                if dy > max(18.0, eh * 0.85):
                    continue
                # Prefer text directly to the left of (or overlapping) the control on the same row
                t_right = tx + tw
                if t_right <= ecx + 16.0:
                    dx = max(0.0, ex - t_right)
                    if dx > 520.0:
                        continue
                    score = dy * 4.0 + dx
                else:
                    # Allow close right-side labels (e.g. checkbox before label) if within 48pt
                    dx = max(0.0, tx - (ex + ew))
                    if dx > 48.0:
                        continue
                    score = dy * 4.0 + dx + 25.0
                if score < best_score:
                    best_score = score
                    best_text = clean_t

            if best_text:
                if needs_label:
                    label = best_text
                elif not row_ctx and best_text.lower() != label.lower():
                    row_ctx = best_text

        # Spatial dedup (exact same role + label + position, plus SwiftUI AXRow/AXCell duplicate wrapper)
        fx, fy, _, _ = el.frame_pt
        norm_role_group = "AXRowOrCell" if el.role in ("AXRow", "AXCell") else el.role
        s_key = (norm_role_group, label.lower()[:48], int(round(fx / 8.0)), int(round(fy / 8.0)), el.in_web_area)
        if s_key in seen_spatial:
            continue
        seen_spatial.add(s_key)

        # Collapse repeated non-web window chrome/bookmark duplicates while preserving real web buttons & tabs
        if (
            not el.in_web_area
            and label
            and not _is_tab_element(el)
            and el.role in ("AXButton", "AXPopUpButton", "AXMenuButton", "AXTextField", "AXComboBox")
        ):
            c_key = (el.role, label.lower()[:48])
            cnt = non_web_chrome_counts.get(c_key, 0)
            if cnt >= 1:
                continue
            non_web_chrome_counts[c_key] = cnt + 1

        if label != el.label or row_ctx != el.row_context:
            enriched.append(
                LiveAXElement(
                    role=el.role,
                    subrole=el.subrole,
                    label=label[:160],
                    extra_text=el.extra_text,
                    frame_pt=el.frame_pt,
                    in_web_area=el.in_web_area,
                    is_heading_link=el.is_heading_link,
                    enabled=el.enabled,
                    value=el.value,
                    row_context=row_ctx[:80],
                )
            )
        else:
            enriched.append(el)

    return enriched


def capture_live_ax_elements(
    *,
    pid: int | None = None,
    app_name: str | None = None,
    max_nodes: int = 2400,
    max_depth: int = 28,
    time_budget_ms: float = 950.0,
    return_static_texts: bool = False,
) -> tuple[Any, ...]:
    """Extract visible interactive AX elements from the frontmost (or specified) macOS app.

    Reads `AXValue` on toggles/inputs, collects sibling `AXStaticText` for row-label linking
    and screen Q&A context, and deduplicates noisy repeated window chrome.
    """
    t0 = time.perf_counter()
    try:
        import AppKit  # type: ignore[import-not-found]
        import ApplicationServices  # type: ignore[import-not-found]

        if not bool(ApplicationServices.AXIsProcessTrusted()):
            return ([], app_name, 0.0, []) if return_static_texts else ([], app_name, 0.0)

        if pid is None:
            front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            if front is None:
                return ([], app_name, 0.0, []) if return_static_texts else ([], app_name, 0.0)
            pid = int(front.processIdentifier())
            app_name = str(front.localizedName() or app_name or "")

        ax_app = ApplicationServices.AXUIElementCreateApplication(pid)

        # Enable Chromium/Electron live DOM accessibility tree on demand
        low_app = (app_name or "").lower()
        if any(kw in low_app for kw in ENHANCED_AX_APP_KEYWORDS):
            ApplicationServices.AXUIElementSetAttributeValue(
                ax_app, "AXEnhancedUserInterface", True
            )

        win = _ax_attr(ax_app, "AXFocusedWindow")
        if win is None:
            wins = _ax_attr(ax_app, "AXWindows")
            win = wins[0] if wins else ax_app

        win_box = _ax_frame_pt(win)
        budget_s = time_budget_ms / 1000.0
        queue: deque[tuple[Any, int, bool, bool]] = deque([(win, 0, False, False)])
        visited = 0
        raw_elements: list[LiveAXElement] = []
        static_entries: list[tuple[str, tuple[float, float, float, float]]] = []
        static_texts_flat: list[str] = []

        while queue and visited < max_nodes and (time.perf_counter() - t0) < budget_s:
            el, depth, in_web, in_heading = queue.popleft()
            visited += 1
            role = str(_ax_attr(el, "AXRole") or "")
            if not role:
                continue

            now_web = in_web or (role == "AXWebArea")
            now_heading = in_heading or (role == "AXHeading")

            if role == "AXStaticText":
                frame = _ax_frame_pt(el)
                if frame is not None and _is_valid_visible_frame(frame, window_box=win_box):
                    txt = str(_ax_attr(el, "AXValue") or _ax_attr(el, "AXTitle") or "").strip()
                    if txt and len(txt) <= 120:
                        static_entries.append((txt, frame))
                        if txt not in static_texts_flat and len(static_texts_flat) < 40:
                            static_texts_flat.append(txt)
                continue

            if role in INTERACTIVE_ROLES:
                frame = _ax_frame_pt(el)
                if frame is not None and _is_valid_visible_frame(frame, window_box=win_box):
                    subrole = str(_ax_attr(el, "AXSubrole") or "")
                    enabled_raw = _ax_attr(el, "AXEnabled")
                    enabled = True if enabled_raw is None else bool(enabled_raw)
                    label, extra, child_hdg = _extract_element_text(el, role)
                    val_str = _extract_ax_value_str(el, role)
                    raw_elements.append(
                        LiveAXElement(
                            role=role,
                            subrole=subrole,
                            label=label,
                            extra_text=extra,
                            frame_pt=frame,
                            in_web_area=now_web,
                            is_heading_link=(role == "AXLink" and (now_heading or child_hdg)),
                            enabled=enabled,
                            value=val_str,
                        )
                    )

            if depth < max_depth:
                kids = _ax_attr(el, "AXChildren")
                if kids:
                    for k in kids:
                        queue.append((k, depth + 1, now_web, now_heading))

        elements = enrich_and_deduplicate_live_elements(raw_elements, static_entries)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if return_static_texts:
            return elements, app_name, elapsed_ms, static_texts_flat
        return elements, app_name, elapsed_ms
    except Exception:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if return_static_texts:
            return [], app_name, elapsed_ms, []
        return [], app_name, elapsed_ms


def get_focused_ax_signature() -> tuple[str, str, str, tuple[float, float, float, float] | None] | None:
    """Lightweight (<1 ms) snapshot of the currently focused macOS AX element for post-click verify."""
    try:
        import ApplicationServices  # type: ignore[import-not-found]

        if not bool(ApplicationServices.AXIsProcessTrusted()):
            return None
        sys_wide = ApplicationServices.AXUIElementCreateSystemWide()
        focused = _ax_attr(sys_wide, "AXFocusedUIElement")
        if focused is None:
            return None
        role = str(_ax_attr(focused, "AXRole") or "")
        title = str(_ax_attr(focused, "AXTitle") or _ax_attr(focused, "AXDescription") or "")[:80]
        val = str(_ax_attr(focused, "AXValue") or "")[:80]
        frame = _ax_frame_pt(focused)
        return (role, title, val, frame)
    except Exception:
        return None


def capture_live_ax_menu_items(
    *,
    pid: int | None = None,
    app_name: str | None = None,
    max_depth: int = 3,
    time_budget_ms: float = 120.0,
) -> tuple[list[LiveAXMenuItem], str | None, float]:
    """Walk the frontmost app's closed `AXMenuBar` and return actionable leaf menu items."""
    t0 = time.perf_counter()
    try:
        import AppKit  # type: ignore[import-not-found]
        import ApplicationServices  # type: ignore[import-not-found]

        if not bool(ApplicationServices.AXIsProcessTrusted()):
            return [], app_name, 0.0

        if pid is None:
            front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            if front is None:
                return [], app_name, 0.0
            pid = int(front.processIdentifier())
            app_name = str(front.localizedName() or app_name or "")

        ax_app = ApplicationServices.AXUIElementCreateApplication(pid)
        menu_bar = _ax_attr(ax_app, "AXMenuBar")
        if menu_bar is None:
            return [], app_name, round((time.perf_counter() - t0) * 1000.0, 2)

        top_menus = _ax_attr(menu_bar, "AXChildren") or []
        budget_s = time_budget_ms / 1000.0
        items: list[LiveAXMenuItem] = []

        def _walk_menu(menu_el: Any, path_prefix: tuple[str, ...], depth: int) -> None:
            if depth > max_depth or (time.perf_counter() - t0) >= budget_s:
                return
            children = _ax_attr(menu_el, "AXChildren") or []
            for child in children:
                if (time.perf_counter() - t0) >= budget_s:
                    return
                role = str(_ax_attr(child, "AXRole") or "")
                if role == "AXMenu":
                    _walk_menu(child, path_prefix, depth)
                    continue
                if role != "AXMenuItem":
                    continue
                title = str(_ax_attr(child, "AXTitle") or "").strip()
                if not title:
                    continue
                enabled_raw = _ax_attr(child, "AXEnabled")
                enabled = True if enabled_raw is None else bool(enabled_raw)
                sub_kids = _ax_attr(child, "AXChildren") or []
                sub_menus = [k for k in sub_kids if str(_ax_attr(k, "AXRole") or "") == "AXMenu"]
                if sub_menus:
                    if enabled and depth < max_depth:
                        for sm in sub_menus:
                            _walk_menu(sm, (*path_prefix, title), depth + 1)
                    continue
                shortcut = str(_ax_attr(child, "AXMenuItemCmdChar") or "").strip()
                items.append(
                    LiveAXMenuItem(
                        title=title[:120],
                        menu_title=path_prefix[0] if path_prefix else "",
                        path=(*path_prefix, title[:120]),
                        enabled=enabled,
                        shortcut=shortcut,
                        ax_ref=child,
                    )
                )

        # Skip index 0 (the macOS Apple menu) so we only index the frontmost app's menus
        for top in top_menus[1:]:
            if (time.perf_counter() - t0) >= budget_s:
                break
            top_title = str(_ax_attr(top, "AXTitle") or "").strip()
            if not top_title:
                continue
            for sub in _ax_attr(top, "AXChildren") or []:
                _walk_menu(sub, (top_title,), 1)

        return items, app_name, round((time.perf_counter() - t0) * 1000.0, 2)
    except Exception:
        return [], app_name, round((time.perf_counter() - t0) * 1000.0, 2)


def perform_ax_menu_press(ax_ref: Any) -> bool:
    """Invoke a closed macOS menu item directly via `AXPress` without opening the menu."""
    if ax_ref is None:
        return False
    try:
        import ApplicationServices  # type: ignore[import-not-found]

        err = ApplicationServices.AXUIElementPerformAction(ax_ref, "AXPress")
        return int(err) == 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Phase 9: AXObserver-backed live AX + Menu cache (30-70 ms -> <1 ms)
# ---------------------------------------------------------------------------

_AX_OBSERVER_NOTIFICATIONS: tuple[str, ...] = (
    "AXFocusedWindowChanged",
    "AXWindowCreated",
    "AXUIElementDestroyed",
    "AXValueChanged",
    "AXLayoutChanged",
    "AXTitleChanged",
    "AXSelectedChildrenChanged",
    "AXMenuClosed",
)


def _get_frontmost_app_identity() -> tuple[int | None, str | None]:
    try:
        import AppKit  # type: ignore[import-not-found]

        front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return None, None
        return int(front.processIdentifier()), str(front.localizedName() or "")
    except Exception:
        return None, None


def _get_focused_window_key(pid: int) -> tuple[str, tuple[float, float, float, float] | None] | None:
    """Fast (<0.5 ms) identity of the focused window to detect window switches even before observer fires."""
    try:
        import ApplicationServices  # type: ignore[import-not-found]

        if not bool(ApplicationServices.AXIsProcessTrusted()):
            return None
        ax_app = ApplicationServices.AXUIElementCreateApplication(pid)
        win = _ax_attr(ax_app, "AXFocusedWindow")
        if win is None:
            return None
        title = str(_ax_attr(win, "AXTitle") or "")[:120]
        frame = _ax_frame_pt(win)
        return (title, frame)
    except Exception:
        return None


class _MacOSAXObserverWorker:
    """Dedicated CFRunLoop thread running a native `AXObserver` on the active app PID."""

    def __init__(self, on_change: Callable[[int, str], None]) -> None:
        self._on_change = on_change
        self._lock = threading.Lock()
        self._desired_pid: int | None = None
        self._attached_pid: int | None = None
        self._active: bool = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._observer: Any = None
        self._callback_ref: Any = None
        self._runloop_source: Any = None
        self._ax_app_ref: Any = None

    @property
    def active_pid(self) -> int | None:
        with self._lock:
            return self._attached_pid if self._active else None

    def ensure_watching(self, pid: int) -> bool:
        with self._lock:
            self._desired_pid = int(pid)
            if self._thread is None or not self._thread.is_alive():
                self._stop_event.clear()
                self._thread = threading.Thread(
                    target=self._run_loop, name="mantis-ax-observer", daemon=True
                )
                self._thread.start()
            return self._active and self._attached_pid == pid

    def stop(self) -> None:
        self._stop_event.set()

    def _detach_locked(self, rl: Any) -> None:
        try:
            import CoreFoundation  # type: ignore[import-not-found]

            if self._runloop_source is not None and rl is not None:
                CoreFoundation.CFRunLoopRemoveSource(
                    rl, self._runloop_source, CoreFoundation.kCFRunLoopDefaultMode
                )
        except Exception:
            pass
        self._observer = None
        self._callback_ref = None
        self._runloop_source = None
        self._ax_app_ref = None
        self._attached_pid = None
        self._active = False

    def _attach_pid(self, pid: int, rl: Any) -> bool:
        try:
            import ApplicationServices  # type: ignore[import-not-found]
            import CoreFoundation  # type: ignore[import-not-found]
            import objc  # type: ignore[import-not-found]

            if not bool(ApplicationServices.AXIsProcessTrusted()):
                return False

            @objc.callbackFor(ApplicationServices.AXObserverCreate)
            def _cb(_obs: Any, _elem: Any, notification: Any, _refcon: Any) -> None:
                try:
                    self._on_change(pid, str(notification or ""))
                except Exception:
                    pass

            err, obs = ApplicationServices.AXObserverCreate(int(pid), _cb, None)
            if int(err) != 0 or obs is None:
                return False

            ax_app = ApplicationServices.AXUIElementCreateApplication(int(pid))
            added_any = False
            for notif in _AX_OBSERVER_NOTIFICATIONS:
                e = ApplicationServices.AXObserverAddNotification(obs, ax_app, notif, None)
                if int(e) == 0:
                    added_any = True
            if not added_any:
                return False

            src = ApplicationServices.AXObserverGetRunLoopSource(obs)
            if src is None:
                return False

            CoreFoundation.CFRunLoopAddSource(rl, src, CoreFoundation.kCFRunLoopDefaultMode)
            # Keep strong Python references while attached to CFRunLoop
            self._observer = obs
            self._callback_ref = _cb
            self._runloop_source = src
            self._ax_app_ref = ax_app
            self._attached_pid = int(pid)
            self._active = True
            return True
        except Exception:
            return False

    def _run_loop(self) -> None:
        try:
            import CoreFoundation  # type: ignore[import-not-found]

            rl = CoreFoundation.CFRunLoopGetCurrent()
            while not self._stop_event.is_set():
                with self._lock:
                    target_pid = self._desired_pid
                    cur_pid = self._attached_pid
                if target_pid != cur_pid:
                    with self._lock:
                        self._detach_locked(rl)
                        if target_pid is not None:
                            self._attach_pid(target_pid, rl)
                CoreFoundation.CFRunLoopRunInMode(
                    CoreFoundation.kCFRunLoopDefaultMode, 0.08, False
                )
            with self._lock:
                self._detach_locked(rl)
        except Exception:
            with self._lock:
                self._active = False


class LiveAXCache:
    """Observer-backed cache for macOS AX element trees and closed `AXMenuBar` items.

    Slashes repeated live AX walks on unchanged screens from `30–70 ms` down to `<1 ms`
    while immediately invalidating on `AXObserver` UI mutations, app/window switches,
    explicit post-action invalidation, or TTL expiration.
    """

    def __init__(
        self,
        *,
        capture_elements_fn: Callable[..., tuple[list[LiveAXElement], str | None, float]] | None = None,
        capture_menus_fn: Callable[..., tuple[list[LiveAXMenuItem], str | None, float]] | None = None,
        frontmost_app_fn: Callable[[], tuple[int | None, str | None]] | None = None,
        window_key_fn: Callable[[int], Any] | None = None,
        observer_watch_fn: Callable[[int], bool] | None = None,
        max_age_s: float = 3.0,
        menu_max_age_s: float = 8.0,
        enable_observer: bool = True,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capture_elements_fn = capture_elements_fn or capture_live_ax_elements
        self._capture_menus_fn = capture_menus_fn or capture_live_ax_menu_items
        self._frontmost_app_fn = frontmost_app_fn or _get_frontmost_app_identity
        self._window_key_fn = window_key_fn or _get_focused_window_key
        self._max_age_s = float(max_age_s)
        self._menu_max_age_s = float(menu_max_age_s)
        self._enable_observer = bool(enable_observer)
        self._clock = clock_fn

        self._lock = threading.RLock()
        self._observer_worker: _MacOSAXObserverWorker | None = (
            _MacOSAXObserverWorker(self.on_ax_notification)
            if (self._enable_observer and observer_watch_fn is None)
            else None
        )
        self._observer_watch_fn = observer_watch_fn

        # Cached element state
        self._el_pid: int | None = None
        self._el_app_name: str | None = None
        self._el_window_key: Any = None
        self._elements: list[LiveAXElement] = []
        self._static_texts: list[str] = []
        self._el_captured_at: float = 0.0
        self._el_dirty: bool = True

        # Cached closed-menu state (per PID)
        self._menu_pid: int | None = None
        self._menu_app_name: str | None = None
        self._menu_items: list[LiveAXMenuItem] = []
        self._menu_captured_at: float = 0.0
        self._menu_dirty: bool = True

        # Diagnostics
        self.element_hits: int = 0
        self.element_misses: int = 0
        self.menu_hits: int = 0
        self.menu_misses: int = 0
        self.observer_invalidations: int = 0

    def on_ax_notification(self, pid: int, notification: str) -> None:
        """Fast (<0.01 ms) invalidation hook fired by native `AXObserver`."""
        with self._lock:
            if self._el_pid == pid:
                self._el_dirty = True
                self.observer_invalidations += 1
            if notification in ("AXMenuClosed", "AXFocusedWindowChanged") and self._menu_pid == pid:
                self._menu_dirty = True

    def invalidate(self, *, include_menus: bool = False) -> None:
        """Explicitly mark cached AX snapshot dirty (called right after Mantis acts)."""
        with self._lock:
            self._el_dirty = True
            if include_menus:
                self._menu_dirty = True

    def _watch_pid(self, pid: int) -> None:
        if not self._enable_observer:
            return
        if self._observer_watch_fn is not None:
            try:
                self._observer_watch_fn(pid)
            except Exception:
                pass
        elif self._observer_worker is not None:
            self._observer_worker.ensure_watching(pid)

    def get_elements(
        self,
        *,
        pid: int | None = None,
        app_name: str | None = None,
        force_refresh: bool = False,
    ) -> tuple[list[LiveAXElement], str | None, float, bool]:
        """Return `(elements, app_name, elapsed_ms, cache_hit)` for the active/specified app."""
        t0 = time.perf_counter()
        resolved_pid, resolved_name = (
            (pid, app_name) if pid is not None else self._frontmost_app_fn()
        )
        if resolved_pid is None:
            return [], resolved_name, 0.0, False

        self._watch_pid(resolved_pid)
        win_key = self._window_key_fn(resolved_pid)
        now = self._clock()

        with self._lock:
            if (
                not force_refresh
                and not self._el_dirty
                and self._el_pid == resolved_pid
                and self._el_window_key == win_key
                and (now - self._el_captured_at) <= self._max_age_s
            ):
                self.element_hits += 1
                return (
                    list(self._elements),
                    self._el_app_name or resolved_name,
                    round((time.perf_counter() - t0) * 1000.0, 3),
                    True,
                )

        static_texts: list[str] = []
        if self._capture_elements_fn is capture_live_ax_elements:
            elements, out_name, _walk_ms, static_texts = capture_live_ax_elements(
                pid=resolved_pid, app_name=resolved_name, return_static_texts=True
            )
        else:
            elements, out_name, _walk_ms = self._capture_elements_fn(
                pid=resolved_pid, app_name=resolved_name
            )
        captured_now = self._clock()
        with self._lock:
            self._el_pid = resolved_pid
            self._el_app_name = out_name or resolved_name
            self._el_window_key = win_key
            self._elements = list(elements)
            self._static_texts = list(static_texts)
            self._el_captured_at = captured_now
            self._el_dirty = False
            self.element_misses += 1
        return (
            elements,
            out_name or resolved_name,
            round((time.perf_counter() - t0) * 1000.0, 3),
            False,
        )

    def get_cached_static_texts(self) -> list[str]:
        with self._lock:
            return list(self._static_texts)

    def get_menu_items(
        self,
        *,
        pid: int | None = None,
        app_name: str | None = None,
        force_refresh: bool = False,
    ) -> tuple[list[LiveAXMenuItem], str | None, float, bool]:
        """Return `(menu_items, app_name, elapsed_ms, cache_hit)` for the active/specified app."""
        t0 = time.perf_counter()
        resolved_pid, resolved_name = (
            (pid, app_name) if pid is not None else self._frontmost_app_fn()
        )
        if resolved_pid is None:
            return [], resolved_name, 0.0, False

        self._watch_pid(resolved_pid)
        now = self._clock()
        with self._lock:
            if (
                not force_refresh
                and not self._menu_dirty
                and self._menu_pid == resolved_pid
                and (now - self._menu_captured_at) <= self._menu_max_age_s
            ):
                self.menu_hits += 1
                return (
                    list(self._menu_items),
                    self._menu_app_name or resolved_name,
                    round((time.perf_counter() - t0) * 1000.0, 3),
                    True,
                )

        items, out_name, _walk_ms = self._capture_menus_fn(
            pid=resolved_pid, app_name=resolved_name
        )
        captured_now = self._clock()
        with self._lock:
            self._menu_pid = resolved_pid
            self._menu_app_name = out_name or resolved_name
            self._menu_items = list(items)
            self._menu_captured_at = captured_now
            self._menu_dirty = False
            self.menu_misses += 1
        return (
            items,
            out_name or resolved_name,
            round((time.perf_counter() - t0) * 1000.0, 3),
            False,
        )

    def prewarm_frontmost(self, *, include_menus: bool = False) -> dict[str, Any]:
        """Warm frontmost app AX tree (and optionally closed menus) speculatively while speaking."""
        t0 = time.perf_counter()
        els, app_name, el_ms, el_hit = self.get_elements()
        menu_ms = 0.0
        menu_hit = False
        menu_count = 0
        if include_menus:
            menus, _, menu_ms, menu_hit = self.get_menu_items()
            menu_count = len(menus)
        return {
            "app_name": app_name,
            "num_elements": len(els),
            "elements_ms": el_ms,
            "elements_cache_hit": el_hit,
            "num_menus": menu_count,
            "menus_ms": menu_ms,
            "menus_cache_hit": menu_hit,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


_DEFAULT_LIVE_AX_CACHE: LiveAXCache | None = None
_DEFAULT_AX_CACHE_LOCK = threading.Lock()


def get_live_ax_cache() -> LiveAXCache:
    """Return the process-wide `AXObserver`-backed `LiveAXCache` singleton."""
    global _DEFAULT_LIVE_AX_CACHE
    with _DEFAULT_AX_CACHE_LOCK:
        if _DEFAULT_LIVE_AX_CACHE is None:
            _DEFAULT_LIVE_AX_CACHE = LiveAXCache()
        return _DEFAULT_LIVE_AX_CACHE


def invalidate_live_ax_cache(*, include_menus: bool = False) -> None:
    """Invalidate the process-wide live AX cache (no-op if not initialized yet)."""
    with _DEFAULT_AX_CACHE_LOCK:
        if _DEFAULT_LIVE_AX_CACHE is not None:
            _DEFAULT_LIVE_AX_CACHE.invalidate(include_menus=include_menus)


def resolve_live_ax_target(
    target: str,
    *,
    prefer_input: bool = False,
    min_score: float = 0.72,
    pid: int | None = None,
    app_name: str | None = None,
    use_cache: bool = True,
) -> AXMatchResult | None:
    """One-call helper: capture/fetch frontmost app AX tree and resolve `target` if confident."""
    t0 = time.perf_counter()
    if use_cache:
        elements, _, _, _ = get_live_ax_cache().get_elements(pid=pid, app_name=app_name)
    else:
        elements, _, _ = capture_live_ax_elements(pid=pid, app_name=app_name)
    match = match_ax_element(elements, target, prefer_input=prefer_input, min_score=min_score)
    if match is None:
        return None
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return AXMatchResult(
        element=match.element,
        x_pt=match.x_pt,
        y_pt=match.y_pt,
        confidence=match.confidence,
        strategy=match.strategy,
        elapsed_ms=elapsed_ms,
        candidates=match.candidates,
        ambiguous=match.ambiguous,
    )


def resolve_live_ax_menu_target(
    target: str,
    *,
    min_score: float = 0.88,
    pid: int | None = None,
    app_name: str | None = None,
    use_cache: bool = True,
) -> AXMenuMatchResult | None:
    """Resolve `target` against the frontmost app's closed `AXMenuBar` leaf items."""
    t0 = time.perf_counter()
    if use_cache:
        items, _, _, _ = get_live_ax_cache().get_menu_items(pid=pid, app_name=app_name)
    else:
        items, _, _ = capture_live_ax_menu_items(pid=pid, app_name=app_name)
    match = match_ax_menu_item(items, target, min_score=min_score)
    if match is None:
        return None
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return AXMenuMatchResult(
        item=match.item,
        confidence=match.confidence,
        strategy=match.strategy,
        elapsed_ms=elapsed_ms,
        ambiguous=match.ambiguous,
        candidates=match.candidates,
    )


def resolve_live_contextual_search_field(
    *,
    pid: int | None = None,
    app_name: str | None = None,
    use_cache: bool = True,
) -> AXMatchResult | None:
    """Resolve an in-page or native in-app search input for contextual `"search for X"`."""
    t0 = time.perf_counter()
    if use_cache:
        elements, _, _, _ = get_live_ax_cache().get_elements(pid=pid, app_name=app_name)
    else:
        elements, _, _ = capture_live_ax_elements(pid=pid, app_name=app_name)
    match = find_contextual_search_field(elements)
    if match is None:
        return None
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return AXMatchResult(
        element=match.element,
        x_pt=match.x_pt,
        y_pt=match.y_pt,
        confidence=match.confidence,
        strategy=match.strategy,
        elapsed_ms=elapsed_ms,
    )
