"""Phase 10 — Permissive Training & Held-Out Eval Dataset Builder for Mantis Semantic AX Router.

Sources (100% Apache-2.0 / MIT):
1. `macpaw-research/Screen2AX-Tree` (Apache-2.0): 1,127 real macOS AX JSON trees
   (column-projected to read only `accessibility` JSON — skips downloading 600 MB of PNGs).
2. `macpaw-research/UiPad` (MIT): 352 macOS screens across 63 apps + official
   `ui_questions_train.tsv` and strictly held-out `ui_questions_test.tsv`.
3. `OpenAssistant/oasst1` (Apache-2.0): ~1,200 concise English Q&A replay rows.
4. Synthetic macOS Everyday scenarios (Calculator, web shop in-page search, Finder,
   Mail, System Settings, Chrome tabs, forms) covering semantic synonyms & multi-step states.

Leakage Guarantee:
Every `(app_name, screen_id)` referenced in `macpaw-research/UiPad/ui_questions_test.tsv`
is strictly excluded from `train.jsonl` and `val.jsonl`, and used ONLY to build the frozen
`eval_uipad_test.jsonl` benchmark (`Router`, `Decide` incl. `none`, `Verify`, and `Answer`).
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from mantis.runner.ax_grounding import INPUT_ROLES, TOGGLE_ROLES, LiveAXElement
from mantis.runner.ax_serializer import (
    CODE_TO_ROUTE,
    MAX_ROUTER_ELEMENTS,
    NONE_ELEMENT_ID,
    ROUTE_TO_CODE,
    SerializedScreen,
    build_answer_suffix,
    build_argument_suffix,
    build_decide_suffix,
    build_router_suffix,
    build_verify_suffix,
    parse_macos_ax_json_tree,
    serialize_screen_prefix,
)


@dataclass(frozen=True)
class RouterTrainingRow:
    """One supervised example for Mantis Semantic AX Router training or evaluation."""

    task: str  # "router" | "decide" | "verify" | "answer" | "argument"
    prefix: str
    suffix: str
    target: str
    source: str
    screen_id: str
    app_name: str
    route: str = ""
    active_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Semantic intent phrasings mapped dynamically to real labels on macOS AX screens so the
# router learns true intent understanding beyond brittle regex matching.
_SEMANTIC_INTENT_MAP: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("forward",), ("pass this message on to someone", "send this message along", "forward this")),
    (("reply",), ("write back to them", "respond to this message", "answer this email")),
    (("archive",), ("file this message away", "move this out of inbox", "archive it")),
    (("delete", "trash", "remove"), ("get rid of this", "throw this away", "remove this item")),
    (("search", "find", "filter"), ("look something up here", "find an item on this page", "search inside this app")),
    (("settings", "preferences"), ("open app preferences", "change settings here", "configure preferences")),
    (("close", "cancel", "dismiss"), ("dismiss this", "back out of this", "close this panel")),
    (("save", "apply", "done", "ok"), ("keep these changes", "save what I edited", "confirm changes")),
    (("export", "download"), ("save a copy of this", "export this file", "download a copy")),
    (("share",), ("send a link to someone", "share this item")),
    (("back", "previous"), ("go to the previous view", "step back here")),
    (("next", "continue"), ("move to the next step", "keep going forward")),
    (("refresh", "reload"), ("update this view", "reload the content")),
    (("new", "add", "create", "+"), ("create a new item", "add another one", "start a new entry")),
    (("copy",), ("copy this item", "duplicate to clipboard")),
    (("edit", "rename"), ("modify this item", "make edits here")),
    (("play", "resume"), ("start playback", "resume playing")),
    (("pause", "stop"), ("pause playback", "stop playing this")),
    (("mute", "silence"), ("turn off sound", "silence audio")),
    (("help", "info", "about"), ("get help with this", "show info about this")),
    (("sign in", "log in", "login"), ("log into my account", "sign in here")),
    (("sign out", "log out", "logout"), ("log out of my account", "sign me out")),
    (("bluetooth",), ("manage bluetooth settings", "open bluetooth options")),
    (("wi-fi", "wifi", "network"), ("check wireless settings", "open wifi options")),
    (("downloads",), ("show my downloaded files", "go to the downloads folder")),
    (("documents",), ("open my documents folder", "show my documents")),
    (("desktop",), ("show my desktop files", "go to desktop")),
)

_OPEN_APP_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("open Calculator", "Calculator"),
    ("launch Safari", "Safari"),
    ("switch to Finder", "Finder"),
    ("open Notes", "Notes"),
    ("open my notes app", "Notes"),
    ("open System Settings", "System Settings"),
    ("launch Slack", "Slack"),
    ("switch to Chrome", "Google Chrome"),
    ("open Terminal", "Terminal"),
    ("open Calendar", "Calendar"),
    ("show my calendar", "Calendar"),
    ("open Spotify", "Spotify"),
)

_PRESS_KEY_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("copy this", "cmd+c"),
    ("paste that here", "cmd+v"),
    ("undo that", "cmd+z"),
    ("redo last action", "cmd+shift+z"),
    ("select everything", "cmd+a"),
    ("hit enter", "enter"),
    ("press escape", "escape"),
    ("close this tab", "cmd+w"),
    ("open a new tab", "cmd+t"),
    ("zoom in", "cmd+="),
    ("zoom out", "cmd+-"),
    ("find on this page", "cmd+f"),
)

_SCROLL_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("scroll down", "down"),
    ("scroll down a bit", "down"),
    ("go down the page", "down"),
    ("move down to see more", "down"),
    ("scroll up", "up"),
    ("go back up", "up"),
    ("scroll to the top", "top"),
    ("scroll to the bottom", "bottom"),
)

_CLICK_TEMPLATES: tuple[str, ...] = (
    "click {label}",
    "press {label}",
    "select {label}",
    "tap the {label} button",
    "open {label}",
    "hit {label}",
    "{label}",
)

_TYPE_QUERIES: tuple[str, ...] = (
    "pizza ovens",
    "quarterly report",
    "budget 2026",
    "flight receipts",
    "meeting notes",
    "dark mode",
    "invoice 0412",
    "espresso machine",
)

_DECLINE_FALLBACK_TARGETS: tuple[tuple[str, str], ...] = (
    ("click Empty Trash", "Empty Trash"),
    ("click Export as PDF", "Export as PDF"),
    ("turn off Airplane Mode", "Airplane Mode"),
    ("click Compose Message", "Compose Message"),
    ("click Checkout Cart", "Checkout Cart"),
    ("click Connect Bluetooth Headphones", "Connect Bluetooth Headphones"),
    ("click Merge Pull Request", "Merge Pull Request"),
    ("click Share Screen", "Share Screen"),
    ("click Add to Playlist", "Add to Playlist"),
    ("click Format Disk", "Format Disk"),
)


def _norm_label(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (s or "").lower()))


def _find_semantic_phrases(label: str) -> list[str]:
    low = _norm_label(label)
    if not low:
        return []
    tokens = set(low.split())
    out: list[str] = []
    for triggers, phrases in _SEMANTIC_INTENT_MAP:
        for trig in triggers:
            if trig == low or (len(trig) >= 4 and trig in tokens):
                out.extend(phrases)
                break
    return out


def generate_examples_for_screen(
    screen: SerializedScreen,
    *,
    screen_id: str,
    source: str,
    other_labels: Sequence[str],
    rng: random.Random,
    max_clicks_per_screen: int = 4,
    include_templates: bool = True,
) -> list[RouterTrainingRow]:
    """Generate balanced Router / Decide / Verify / Argument / Q&A rows from one AX screen."""
    rows: list[RouterTrainingRow] = []
    els = [e for e in screen.elements if e.enabled and e.label]
    if not els:
        return rows

    active_ids = screen.active_element_ids
    label_counts = Counter(_norm_label(e.label) for e in els if _norm_label(e.label))
    unique_els = [e for e in els if label_counts[_norm_label(e.label)] == 1 and len(_norm_label(e.label)) >= 2]
    dup_labels = [lbl for lbl, cnt in label_counts.items() if cnt >= 2 and len(lbl) >= 2]

    # 1. Click + Decide + Verify (direct + semantic synonyms)
    rng.shuffle(unique_els)
    chosen_clicks = unique_els[:max_clicks_per_screen]
    for el in chosen_clicks:
        sem_phrases = _find_semantic_phrases(el.label)
        if sem_phrases and rng.random() < 0.45:
            req = rng.choice(sem_phrases)
        elif el.role in TOGGLE_ROLES:
            verb = rng.choice(("toggle", "turn on", "turn off", "check", "click"))
            req = f"{verb} {el.label}"
        else:
            req = rng.choice(_CLICK_TEMPLATES).format(label=el.label)

        rows.append(
            RouterTrainingRow(
                task="router",
                prefix=screen.prefix_text,
                suffix=build_router_suffix(req),
                target="c",
                source=source,
                screen_id=screen_id,
                app_name=screen.app_name,
                route="click",
                active_ids=active_ids,
            )
        )
        rows.append(
            RouterTrainingRow(
                task="decide",
                prefix=screen.prefix_text,
                suffix=build_decide_suffix(req),
                target=el.element_id,
                source=source,
                screen_id=screen_id,
                app_name=screen.app_name,
                route="click",
                active_ids=active_ids,
            )
        )
        # Positive verify row
        if rng.random() < 0.5:
            rows.append(
                RouterTrainingRow(
                    task="verify",
                    prefix=screen.prefix_text,
                    suffix=build_verify_suffix(req, f"click {el.element_id} [{el.role_short}] {el.label}"),
                    target="yes",
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="verify_yes",
                    active_ids=active_ids,
                )
            )
        # Negative verify row (wrong element on the same screen)
        wrong_pool = [w for w in unique_els if w.element_id != el.element_id]
        if wrong_pool and rng.random() < 0.5:
            wrong = rng.choice(wrong_pool)
            rows.append(
                RouterTrainingRow(
                    task="verify",
                    prefix=screen.prefix_text,
                    suffix=build_verify_suffix(req, f"click {wrong.element_id} [{wrong.role_short}] {wrong.label}"),
                    target="no",
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="verify_no",
                    active_ids=active_ids,
                )
            )

    # 2. Type / contextual search rows whenever screen has an input or search box
    input_els = [e for e in els if e.role in INPUT_ROLES]
    if input_els:
        inp = rng.choice(input_els)
        q_txt = rng.choice(_TYPE_QUERIES)
        if inp.role == "AXSearchField" or "search" in inp.label.lower():
            t_req = rng.choice((f"search for {q_txt}", f"type {q_txt} in {inp.label}", f"find {q_txt} here"))
        else:
            t_req = f"type {q_txt} in {inp.label}"
        rows.append(
            RouterTrainingRow(
                task="router",
                prefix=screen.prefix_text,
                suffix=build_router_suffix(t_req),
                target="t",
                source=source,
                screen_id=screen_id,
                app_name=screen.app_name,
                route="type",
                active_ids=active_ids,
            )
        )
        rows.append(
            RouterTrainingRow(
                task="decide",
                prefix=screen.prefix_text,
                suffix=build_decide_suffix(t_req),
                target=inp.element_id,
                source=source,
                screen_id=screen_id,
                app_name=screen.app_name,
                route="type",
                active_ids=active_ids,
            )
        )
        rows.append(
            RouterTrainingRow(
                task="argument",
                prefix=screen.prefix_text,
                suffix=build_argument_suffix(t_req, "type"),
                target=q_txt,
                source=source,
                screen_id=screen_id,
                app_name=screen.app_name,
                route="type",
                active_ids=active_ids,
            )
        )

    # 3. Decline (`d`) + Decide (`none`) for elements guaranteed absent from this screen
    present_norms = set(label_counts.keys())
    present_tokens = set()
    for lbl in present_norms:
        present_tokens.update(lbl.split())
    absent_candidates = [
        lbl
        for lbl in other_labels
        if _norm_label(lbl)
        and _norm_label(lbl) not in present_norms
        and not (set(_norm_label(lbl).split()) <= present_tokens)
    ]
    if absent_candidates:
        miss_lbl = rng.choice(absent_candidates)
        miss_req = rng.choice((f"click {miss_lbl}", f"press {miss_lbl}", f"toggle {miss_lbl}"))
    else:
        miss_req, miss_lbl = rng.choice(_DECLINE_FALLBACK_TARGETS)
        if _norm_label(miss_lbl) in present_norms:
            miss_req = "click Nonexistent Quantum Flux Capacitor"

    rows.append(
        RouterTrainingRow(
            task="router",
            prefix=screen.prefix_text,
            suffix=build_router_suffix(miss_req),
            target="d",
            source=source,
            screen_id=screen_id,
            app_name=screen.app_name,
            route="decline",
            active_ids=active_ids,
        )
    )
    rows.append(
        RouterTrainingRow(
            task="decide",
            prefix=screen.prefix_text,
            suffix=build_decide_suffix(miss_req),
            target=NONE_ELEMENT_ID,
            source=source,
            screen_id=screen_id,
            app_name=screen.app_name,
            route="decline",
            active_ids=active_ids,
        )
    )

    # 4. Ask (`q`) for duplicate labels on the same screen without row disambiguation
    if dup_labels:
        dlbl = rng.choice(dup_labels)
        dup_els = [e for e in els if _norm_label(e.label) == dlbl]
        raw_lbl = dup_els[0].label
        ask_req = f"click {raw_lbl}"
        rows.append(
            RouterTrainingRow(
                task="router",
                prefix=screen.prefix_text,
                suffix=build_router_suffix(ask_req),
                target="q",
                source=source,
                screen_id=screen_id,
                app_name=screen.app_name,
                route="ask",
                active_ids=active_ids,
            )
        )
        # If one duplicate has a distinct row context, also teach disambiguated click!
        ctx_els = [e for e in dup_els if e.row_context]
        if ctx_els and len({e.row_context.lower() for e in ctx_els}) >= 2:
            target_ctx = rng.choice(ctx_els)
            disambig_req = f"click {raw_lbl} in {target_ctx.row_context}"
            rows.append(
                RouterTrainingRow(
                    task="router",
                    prefix=screen.prefix_text,
                    suffix=build_router_suffix(disambig_req),
                    target="c",
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="click",
                    active_ids=active_ids,
                )
            )
            rows.append(
                RouterTrainingRow(
                    task="decide",
                    prefix=screen.prefix_text,
                    suffix=build_decide_suffix(disambig_req),
                    target=target_ctx.element_id,
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="click",
                    active_ids=active_ids,
                )
            )

    # 5. Open (`o`), Press (`p`), Scroll (`s`), and AX-grounded Screen Q&A (`a`) templates
    if include_templates:
        if rng.random() < 0.35:
            o_req, o_arg = rng.choice(_OPEN_APP_TEMPLATES)
            if o_arg.lower() != screen.app_name.lower():
                rows.append(
                    RouterTrainingRow(
                        task="router",
                        prefix=screen.prefix_text,
                        suffix=build_router_suffix(o_req),
                        target="o",
                        source=source,
                        screen_id=screen_id,
                        app_name=screen.app_name,
                        route="open",
                        active_ids=active_ids,
                    )
                )
                rows.append(
                    RouterTrainingRow(
                        task="argument",
                        prefix=screen.prefix_text,
                        suffix=build_argument_suffix(o_req, "open"),
                        target=o_arg,
                        source=source,
                        screen_id=screen_id,
                        app_name=screen.app_name,
                        route="open",
                        active_ids=active_ids,
                    )
                )
        if rng.random() < 0.30:
            p_req, p_arg = rng.choice(_PRESS_KEY_TEMPLATES)
            rows.append(
                RouterTrainingRow(
                    task="router",
                    prefix=screen.prefix_text,
                    suffix=build_router_suffix(p_req),
                    target="p",
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="press",
                    active_ids=active_ids,
                )
            )
            rows.append(
                RouterTrainingRow(
                    task="argument",
                    prefix=screen.prefix_text,
                    suffix=build_argument_suffix(p_req, "press"),
                    target=p_arg,
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="press",
                    active_ids=active_ids,
                )
            )
        if rng.random() < 0.30:
            s_req, s_arg = rng.choice(_SCROLL_TEMPLATES)
            rows.append(
                RouterTrainingRow(
                    task="router",
                    prefix=screen.prefix_text,
                    suffix=build_router_suffix(s_req),
                    target="s",
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="scroll",
                    active_ids=active_ids,
                )
            )
            rows.append(
                RouterTrainingRow(
                    task="argument",
                    prefix=screen.prefix_text,
                    suffix=build_argument_suffix(s_req, "scroll"),
                    target=s_arg,
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="scroll",
                    active_ids=active_ids,
                )
            )
        if rng.random() < 0.35:
            q_kind = rng.choice(("app_name", "has_element", "count_buttons"))
            if q_kind == "app_name":
                qa_q = "What app is currently open?"
                qa_a = screen.app_name
            elif q_kind == "has_element" and unique_els:
                target_e = rng.choice(unique_els)
                qa_q = f'Is there a "{target_e.label}" {target_e.role_short} on the screen?'
                qa_a = "Yes"
            else:
                n_btns = sum(1 for e in screen.elements if e.role == "AXButton")
                qa_q = "How many buttons are listed on the screen?"
                qa_a = str(n_btns)
            rows.append(
                RouterTrainingRow(
                    task="router",
                    prefix=screen.prefix_text,
                    suffix=build_router_suffix(qa_q),
                    target="a",
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="answer",
                    active_ids=active_ids,
                )
            )
            rows.append(
                RouterTrainingRow(
                    task="answer",
                    prefix=screen.prefix_text,
                    suffix=build_answer_suffix(qa_q),
                    target=qa_a,
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="answer",
                    active_ids=active_ids,
                )
            )

    return rows


def build_synthetic_everyday_rows(seed: int = 42) -> list[RouterTrainingRow]:
    """Curated everyday macOS scenarios (Mail, Shop search, Finder, Calculator, Settings, multi-step)."""
    rng = random.Random(seed)
    rows: list[RouterTrainingRow] = []

    scenarios: list[tuple[str, str, list[LiveAXElement], dict[int, str], dict[int, str], list[tuple[str, str, str | None, str | None]]]] = [
        (
            "mail_inbox",
            "Mail",
            [
                LiveAXElement("AXButton", "", "Archive", "", (100, 44, 60, 28)),
                LiveAXElement("AXButton", "", "Delete", "", (170, 44, 60, 28)),
                LiveAXElement("AXButton", "", "Reply", "", (240, 44, 60, 28)),
                LiveAXElement("AXButton", "", "Forward", "", (310, 44, 60, 28)),
                LiveAXElement("AXSearchField", "", "Search Mail", "", (600, 44, 220, 26)),
                LiveAXElement("AXButton", "", "Compose", "", (40, 44, 50, 28)),
            ],
            {},
            {},
            [
                ("Pass this message on to someone", "c", "Forward", None),
                ("Send this email to Harsh", "c", "Forward", None),
                ("Archive this email", "c", "Archive", None),
                ("Write back to the sender", "c", "Reply", None),
                ("Start a new email", "c", "Compose", None),
                ("Search for flight receipts", "t", "Search Mail", "flight receipts"),
                ("Turn off Bluetooth", "d", None, None),
                ("What app is open?", "a", None, "Mail"),
            ],
        ),
        (
            "hearth_shop",
            "Google Chrome",
            [
                LiveAXElement("AXTabButton", "AXTabButton", "Hearth & Co. Kitchen shop", "", (80, 12, 200, 28)),
                LiveAXElement("AXTextField", "", "Address and search bar", "", (160, 52, 620, 28)),
                LiveAXElement("AXSearchField", "", "Search products", "Search Hearth & Co.", (300, 140, 420, 36), in_web_area=True),
                LiveAXElement("AXButton", "", "Cart", "", (1120, 140, 70, 36), in_web_area=True),
                LiveAXElement("AXLink", "", "Pizza Ovens", "", (220, 220, 120, 28), in_web_area=True),
                LiveAXElement("AXButton", "", "Add to Cart", "", (320, 520, 110, 34), in_web_area=True),
                LiveAXElement("AXButton", "", "Add to Cart", "", (720, 520, 110, 34), in_web_area=True),
            ],
            {},
            {5: "Wood-Fired Oven", 6: "Gas Tabletop Oven"},
            [
                ("Search for pizza ovens", "t", "Search products", "pizza ovens"),
                ("Look up cast iron skillets", "t", "Search products", "cast iron skillets"),
                ("Open my shopping cart", "c", "Cart", None),
                ("Click Add to Cart", "q", None, None),
                ("Click Add to Cart for Wood-Fired Oven", "c", "Add to Cart::Wood-Fired Oven", None),
                ("Click Add to Cart for Gas Tabletop Oven", "c", "Add to Cart::Gas Tabletop Oven", None),
                ("Click Track parcel", "d", None, None),
            ],
        ),
        (
            "finder_downloads",
            "Finder",
            [
                LiveAXElement("AXRow", "", "Recents", "", (20, 120, 160, 26)),
                LiveAXElement("AXRow", "", "Desktop", "", (20, 150, 160, 26)),
                LiveAXElement("AXRow", "", "Documents", "", (20, 180, 160, 26)),
                LiveAXElement("AXRow", "", "Downloads", "", (20, 210, 160, 26)),
                LiveAXElement("AXSearchField", "", "Search", "", (760, 44, 220, 24)),
                LiveAXElement("AXRow", "", "Invoice 0412.pdf", "", (220, 160, 400, 26)),
                LiveAXElement("AXRow", "", "Budget.numbers", "", (220, 190, 400, 26)),
            ],
            {},
            {},
            [
                ("Open Downloads", "c", "Downloads", None),
                ("Show my downloaded files", "c", "Downloads", None),
                ("Go to Desktop folder", "c", "Desktop", None),
                ("Select the invoice PDF", "c", "Invoice 0412.pdf", None),
                ("Search for kitchen plan", "t", "Search", "kitchen plan"),
                ("Is Budget.numbers in this folder?", "a", None, "Yes"),
            ],
        ),
        (
            "settings_bluetooth",
            "System Settings",
            [
                LiveAXElement("AXSearchField", "", "Search", "", (20, 56, 200, 26)),
                LiveAXElement("AXRow", "", "Wi-Fi", "", (20, 110, 200, 28)),
                LiveAXElement("AXRow", "", "Bluetooth", "", (20, 144, 200, 28)),
                LiveAXElement("AXRow", "", "Appearance", "", (20, 178, 200, 28)),
                LiveAXElement("AXSwitch", "", "Bluetooth", "", (560, 110, 42, 24)),
            ],
            {4: "1"},
            {},
            [
                ("Turn off Bluetooth", "c", "AXSwitch::Bluetooth", None),
                ("Go to Appearance settings", "c", "Appearance", None),
                ("Open Wi-Fi panel", "c", "Wi-Fi", None),
                ("Is Bluetooth currently on?", "a", None, "Yes"),
            ],
        ),
    ]

    for sid, app_name, elements, val_map, row_map, cases in scenarios:
        screen = serialize_screen_prefix(
            app_name,
            elements,
            values_map=val_map,
            row_contexts=row_map,
        )
        active_ids = screen.active_element_ids

        def _find_id(spec: str | None) -> str:
            if spec is None:
                return NONE_ELEMENT_ID
            if "::" in spec:
                a, b = spec.split("::", 1)
                for e in screen.elements:
                    if e.role == a and e.label == b:
                        return e.element_id
                    if e.label == a and e.row_context == b:
                        return e.element_id
            for e in screen.elements:
                if e.label == spec:
                    return e.element_id
            return NONE_ELEMENT_ID

        for req, r_code, tgt_spec, arg_or_ans in cases:
            # Repeat high-value everyday scenarios 3x so they stay crisp across batches
            for _ in range(3):
                rows.append(
                    RouterTrainingRow(
                        task="router",
                        prefix=screen.prefix_text,
                        suffix=build_router_suffix(req),
                        target=r_code,
                        source="synthetic_everyday",
                        screen_id=sid,
                        app_name=app_name,
                        route=CODE_TO_ROUTE[r_code],
                        active_ids=active_ids,
                    )
                )
                if r_code in ("c", "t", "d"):
                    eid = _find_id(tgt_spec)
                    rows.append(
                        RouterTrainingRow(
                            task="decide",
                            prefix=screen.prefix_text,
                            suffix=build_decide_suffix(req),
                            target=eid,
                            source="synthetic_everyday",
                            screen_id=sid,
                            app_name=app_name,
                            route=CODE_TO_ROUTE[r_code],
                            active_ids=active_ids,
                        )
                    )
                    if eid != NONE_ELEMENT_ID:
                        el = screen.id_to_element[eid]
                        rows.append(
                            RouterTrainingRow(
                                task="verify",
                                prefix=screen.prefix_text,
                                suffix=build_verify_suffix(
                                    req, f"{CODE_TO_ROUTE[r_code]} {eid} [{el.role_short}] {el.label}"
                                ),
                                target="yes",
                                source="synthetic_everyday",
                                screen_id=sid,
                                app_name=app_name,
                                route="verify_yes",
                                active_ids=active_ids,
                            )
                        )
                if r_code == "a" and arg_or_ans:
                    rows.append(
                        RouterTrainingRow(
                            task="answer",
                            prefix=screen.prefix_text,
                            suffix=build_answer_suffix(req),
                            target=arg_or_ans,
                            source="synthetic_everyday",
                            screen_id=sid,
                            app_name=app_name,
                            route="answer",
                            active_ids=active_ids,
                        )
                    )
                if r_code == "t" and arg_or_ans:
                    rows.append(
                        RouterTrainingRow(
                            task="argument",
                            prefix=screen.prefix_text,
                            suffix=build_argument_suffix(req, "type"),
                            target=arg_or_ans,
                            source="synthetic_everyday",
                            screen_id=sid,
                            app_name=app_name,
                            route="type",
                            active_ids=active_ids,
                        )
                    )
    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------------------
# Hugging Face Loaders (Screen2AX-Tree, UiPad, oasst1)
# ---------------------------------------------------------------------------


def _fetch_url_text(url: str, *, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "mantis-phase10/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _load_uipad_trees_and_questions(
    *,
    max_workers: int = 12,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    """Download UiPad train/test TSVs and all AX JSON trees (skips PNG images!)."""
    from huggingface_hub import HfApi

    train_tsv = _fetch_url_text(
        "https://huggingface.co/datasets/macpaw-research/UiPad/raw/main/ui_questions_train.tsv"
    )
    test_tsv = _fetch_url_text(
        "https://huggingface.co/datasets/macpaw-research/UiPad/raw/main/ui_questions_test.tsv"
    )
    train_qs = list(csv.DictReader(io.StringIO(train_tsv), delimiter="\t"))
    test_qs = list(csv.DictReader(io.StringIO(test_tsv), delimiter="\t"))

    api = HfApi()
    all_files = api.list_repo_files("macpaw-research/UiPad", repo_type="dataset")
    json_files = [f for f in all_files if f.startswith("app_data/") and f.endswith(".json")]

    trees: dict[tuple[str, str], dict[str, Any]] = {}

    def _download_one(rel_path: str) -> tuple[tuple[str, str], dict[str, Any]] | None:
        parts = rel_path.split("/")
        if len(parts) < 4:
            return None
        app_folder, screen_id = parts[1], parts[2]
        url = f"https://huggingface.co/datasets/macpaw-research/UiPad/resolve/main/{urllib.request.quote(rel_path)}"
        try:
            data = json.loads(_fetch_url_text(url, timeout=20))
            return (app_folder.lower(), screen_id), data
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_one, p) for p in json_files]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                trees[res[0]] = res[1]

    return trees, train_qs, test_qs


def _load_screen2ax_trees(*, max_screens: int = 1200) -> list[tuple[str, dict[str, Any]]]:
    """Read ONLY the `accessibility` JSON column from `macpaw-research/Screen2AX-Tree`."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = api.list_repo_files("macpaw-research/Screen2AX-Tree", repo_type="dataset")
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    trees: list[tuple[str, dict[str, Any]]] = []
    idx = 0
    for pf in parquet_files:
        local_p = hf_hub_download("macpaw-research/Screen2AX-Tree", pf, repo_type="dataset")
        table = pq.read_table(local_p, columns=["accessibility"])
        for raw_str in table.column("accessibility").to_pylist():
            if not raw_str:
                continue
            try:
                parsed = json.loads(raw_str)
            except Exception:
                continue
            trees.append((f"screen2ax_{idx:04d}", parsed))
            idx += 1
            if len(trees) >= max_screens:
                return trees
    return trees


def _load_oasst1_replay(*, max_rows: int = 1000, seed: int = 42) -> list[RouterTrainingRow]:
    """Load concise English prompt/answer replay pairs from `OpenAssistant/oasst1` (Apache-2.0)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    try:
        local_p = hf_hub_download(
            "OpenAssistant/oasst1",
            "data/train-00000-of-00001-b42a775f407cee45.parquet",
            repo_type="dataset",
        )
        table = pq.read_table(
            local_p, columns=["message_id", "parent_id", "text", "role", "lang"]
        )
        rows_py = table.to_pylist()
    except Exception:
        return []

    prompts: dict[str, str] = {}
    pairs: list[tuple[str, str]] = []
    for r in rows_py:
        if r.get("lang") != "en":
            continue
        if r.get("role") == "prompter" and not r.get("parent_id"):
            txt = (r.get("text") or "").strip()
            if 10 <= len(txt) <= 180 and "\n" not in txt:
                prompts[r["message_id"]] = txt
    seen_p: set[str] = set()
    for r in rows_py:
        if r.get("lang") != "en" or r.get("role") != "assistant":
            continue
        pid = r.get("parent_id")
        if pid in prompts and pid not in seen_p:
            ans = re.sub(r"\s+", " ", (r.get("text") or "").strip())
            if 8 <= len(ans) <= 220:
                seen_p.add(pid)
                pairs.append((prompts[pid], ans))

    rng = random.Random(seed)
    rng.shuffle(pairs)
    empty_screen = serialize_screen_prefix("macOS", [])
    out: list[RouterTrainingRow] = []
    for i, (q, a) in enumerate(pairs[:max_rows]):
        out.append(
            RouterTrainingRow(
                task="answer",
                prefix=empty_screen.prefix_text,
                suffix=build_answer_suffix(q),
                target=a,
                source="oasst1_replay",
                screen_id=f"oasst1_{i:04d}",
                app_name="macOS",
                route="answer",
                active_ids=(),
            )
        )
    return out


def build_phase10_router_corpus(
    output_dir: str | Path,
    *,
    seed: int = 42,
    max_screen2ax: int = 1200,
    max_oasst1: int = 1000,
    max_clicks_per_screen: int = 5,
) -> dict[str, Any]:
    """Build & save leak-free `train.jsonl`, `val.jsonl`, and frozen `eval_uipad_test.jsonl`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. Load UiPad trees + official train/test TSVs
    uipad_trees, uipad_train_qs, uipad_test_qs = _load_uipad_trees_and_questions()
    test_screen_keys: set[tuple[str, str]] = {
        ((q.get("App name") or "").strip().lower(), (q.get("Screen id") or "").strip())
        for q in uipad_test_qs
        if q.get("App name") and q.get("Screen id")
    }

    # 2. Load Screen2AX-Tree JSONs
    s2ax_trees = _load_screen2ax_trees(max_screens=max_screen2ax)

    # Build serialized screens separately for train/val vs strictly held-out UiPad test!
    train_screens: list[tuple[str, str, SerializedScreen]] = []
    uipad_test_screens: dict[tuple[str, str], SerializedScreen] = {}
    uipad_train_screens_by_key: dict[tuple[str, str], SerializedScreen] = {}

    all_labels_pool: list[str] = []

    for (app_low, sid), tree in sorted(uipad_trees.items()):
        app_name, els, vmap, rmap, stxts = parse_macos_ax_json_tree(tree, default_app_name=app_low)
        if not els:
            continue
        ser = serialize_screen_prefix(
            app_name, els, values_map=vmap, row_contexts=rmap, static_texts=stxts
        )
        for e in ser.elements:
            if e.label and len(e.label) <= 40:
                all_labels_pool.append(e.label)
        if (app_low, sid) in test_screen_keys:
            uipad_test_screens[(app_low, sid)] = ser
        else:
            uipad_train_screens_by_key[(app_low, sid)] = ser
            train_screens.append((f"uipad_{app_low}_{sid}", "uipad_train", ser))

    for sid, tree in s2ax_trees:
        app_name, els, vmap, rmap, stxts = parse_macos_ax_json_tree(tree)
        if not els:
            continue
        ser = serialize_screen_prefix(
            app_name, els, values_map=vmap, row_contexts=rmap, static_texts=stxts
        )
        for e in ser.elements:
            if e.label and len(e.label) <= 40:
                all_labels_pool.append(e.label)
        train_screens.append((sid, "screen2ax_tree", ser))

    # Deduplicate label pool for cross-screen negative (`decline` / `none`) sampling
    unique_label_pool = sorted(set(all_labels_pool))
    rng.shuffle(unique_label_pool)

    # Split train_screens into 94% train / 6% val (by screen, zero screen overlap!)
    rng.shuffle(train_screens)
    n_val = max(20, int(round(len(train_screens) * 0.06)))
    val_screen_list = train_screens[:n_val]
    train_screen_list = train_screens[n_val:]

    train_rows: list[RouterTrainingRow] = []
    val_rows: list[RouterTrainingRow] = []
    test_rows: list[RouterTrainingRow] = []

    for sid, src, ser in train_screen_list:
        train_rows.extend(
            generate_examples_for_screen(
                ser,
                screen_id=sid,
                source=src,
                other_labels=unique_label_pool[:500],
                rng=rng,
                max_clicks_per_screen=max_clicks_per_screen,
            )
        )

    for sid, src, ser in val_screen_list:
        val_rows.extend(
            generate_examples_for_screen(
                ser,
                screen_id=sid,
                source=src,
                other_labels=unique_label_pool[:500],
                rng=rng,
                max_clicks_per_screen=3,
            )
        )

    # Add UiPad train Q&A rows (strictly excluding test screens)
    for q in uipad_train_qs:
        key = ((q.get("App name") or "").strip().lower(), (q.get("Screen id") or "").strip())
        if key in test_screen_keys or key not in uipad_train_screens_by_key:
            continue
        q_text = (q.get("Question") or "").strip()
        a_text = (q.get("Answer") or "").strip()
        a_type = (q.get("Answer Type") or "").strip().lower()
        if not q_text or not a_text or a_type == "coordinate":
            continue
        ser = uipad_train_screens_by_key[key]
        sid = f"uipad_qa_{key[0]}_{key[1]}"
        train_rows.append(
            RouterTrainingRow(
                task="router",
                prefix=ser.prefix_text,
                suffix=build_router_suffix(q_text),
                target="a",
                source="uipad_qa_train",
                screen_id=sid,
                app_name=ser.app_name,
                route="answer",
                active_ids=ser.active_element_ids,
            )
        )
        train_rows.append(
            RouterTrainingRow(
                task="answer",
                prefix=ser.prefix_text,
                suffix=build_answer_suffix(q_text),
                target=a_text,
                source="uipad_qa_train",
                screen_id=sid,
                app_name=ser.app_name,
                route="answer",
                active_ids=ser.active_element_ids,
            )
        )

    # Add synthetic everyday macOS rows + oasst1 general chat replay to train
    train_rows.extend(build_synthetic_everyday_rows(seed=seed))
    train_rows.extend(_load_oasst1_replay(max_rows=max_oasst1, seed=seed))
    rng.shuffle(train_rows)

    # Build strictly held-out UiPad test benchmark (`eval_uipad_test.jsonl`)
    eval_rng = random.Random(seed + 999)
    for (app_low, sid), ser in sorted(uipad_test_screens.items()):
        test_rows.extend(
            generate_examples_for_screen(
                ser,
                screen_id=f"uipad_test_{app_low}_{sid}",
                source="uipad_test",
                other_labels=unique_label_pool[:500],
                rng=eval_rng,
                max_clicks_per_screen=3,
                include_templates=True,
            )
        )
    for q in uipad_test_qs:
        key = ((q.get("App name") or "").strip().lower(), (q.get("Screen id") or "").strip())
        if key not in uipad_test_screens:
            continue
        q_text = (q.get("Question") or "").strip()
        a_text = (q.get("Answer") or "").strip()
        a_type = (q.get("Answer Type") or "").strip().lower()
        if not q_text or not a_text or a_type == "coordinate":
            continue
        ser = uipad_test_screens[key]
        sid = f"uipad_test_qa_{key[0]}_{key[1]}"
        test_rows.append(
            RouterTrainingRow(
                task="router",
                prefix=ser.prefix_text,
                suffix=build_router_suffix(q_text),
                target="a",
                source="uipad_qa_test",
                screen_id=sid,
                app_name=ser.app_name,
                route="answer",
                active_ids=ser.active_element_ids,
            )
        )
        test_rows.append(
            RouterTrainingRow(
                task="answer",
                prefix=ser.prefix_text,
                suffix=build_answer_suffix(q_text),
                target=a_text,
                source="uipad_qa_test",
                screen_id=sid,
                app_name=ser.app_name,
                route="answer",
                active_ids=ser.active_element_ids,
            )
        )

    def _write_jsonl(path: Path, items: Sequence[RouterTrainingRow]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "val.jsonl", val_rows)
    _write_jsonl(out_dir / "eval_uipad_test.jsonl", test_rows)

    def _summarize(items: Sequence[RouterTrainingRow]) -> dict[str, Any]:
        return {
            "total": len(items),
            "by_task": dict(Counter(r.task for r in items)),
            "by_route": dict(Counter(r.route for r in items if r.task == "router")),
            "by_source": dict(Counter(r.source for r in items)),
        }

    manifest = {
        "seed": seed,
        "screens": {
            "screen2ax_loaded": len(s2ax_trees),
            "uipad_train_screens": len(uipad_train_screens_by_key),
            "uipad_test_screens_heldout": len(uipad_test_screens),
            "train_screen_count": len(train_screen_list),
            "val_screen_count": len(val_screen_list),
        },
        "splits": {
            "train": _summarize(train_rows),
            "val": _summarize(val_rows),
            "eval_uipad_test": _summarize(test_rows),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
