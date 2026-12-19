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
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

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
    r"\s+(?:search\s+)?(link|result|tab|button|input|field|box|checkbox|item)s?$",
    re.IGNORECASE,
)

_LEADING_VERB_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+)?(?:click|tap|press|select|open|hit|focus|switch\s+to|go\s+to|toggle)\s+(?:on\s+)?(?:the\s+)?",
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
    role_hint: str | None = None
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


def capture_live_ax_elements(
    *,
    pid: int | None = None,
    app_name: str | None = None,
    max_nodes: int = 2400,
    max_depth: int = 28,
    time_budget_ms: float = 220.0,
) -> tuple[list[LiveAXElement], str | None, float]:
    """Extract visible interactive AX elements from the frontmost (or specified) macOS app.

    Returns:
        `(elements, resolved_app_name, elapsed_ms)`
    """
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
        elements: list[LiveAXElement] = []

        while queue and visited < max_nodes and (time.perf_counter() - t0) < budget_s:
            el, depth, in_web, in_heading = queue.popleft()
            visited += 1
            role = str(_ax_attr(el, "AXRole") or "")
            if not role:
                continue

            now_web = in_web or (role == "AXWebArea")
            now_heading = in_heading or (role == "AXHeading")

            if role in INTERACTIVE_ROLES:
                frame = _ax_frame_pt(el)
                if frame is not None and _is_valid_visible_frame(frame, window_box=win_box):
                    subrole = str(_ax_attr(el, "AXSubrole") or "")
                    enabled_raw = _ax_attr(el, "AXEnabled")
                    enabled = True if enabled_raw is None else bool(enabled_raw)
                    label, extra, child_hdg = _extract_element_text(el, role)
                    elements.append(
                        LiveAXElement(
                            role=role,
                            subrole=subrole,
                            label=label,
                            extra_text=extra,
                            frame_pt=frame,
                            in_web_area=now_web,
                            is_heading_link=(role == "AXLink" and (now_heading or child_hdg)),
                            enabled=enabled,
                        )
                    )

            if depth < max_depth and role != "AXStaticText":
                kids = _ax_attr(el, "AXChildren")
                if kids:
                    for k in kids:
                        queue.append((k, depth + 1, now_web, now_heading))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return elements, app_name, elapsed_ms
    except Exception:
        return [], app_name, round((time.perf_counter() - t0) * 1000.0, 2)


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


def resolve_live_ax_target(
    target: str,
    *,
    prefer_input: bool = False,
    min_score: float = 0.72,
    pid: int | None = None,
    app_name: str | None = None,
) -> AXMatchResult | None:
    """One-call helper: capture frontmost app AX tree and resolve `target` if confident."""
    t0 = time.perf_counter()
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
