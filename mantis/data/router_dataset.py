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
    ("can you open Calculator for me?", "Calculator"),
    ("launch Safari", "Safari"),
    ("could you launch Safari please?", "Safari"),
    ("switch to Finder", "Finder"),
    ("take me to Finder", "Finder"),
    ("open Notes", "Notes"),
    ("open my notes app", "Notes"),
    ("can you pull up Notes?", "Notes"),
    ("open System Settings", "System Settings"),
    ("hey launch System Settings", "System Settings"),
    ("can you open Settings please?", "System Settings"),
    ("launch Slack", "Slack"),
    ("can you open Slack for me?", "Slack"),
    ("switch to Chrome", "Google Chrome"),
    ("could you switch over to Chrome please?", "Google Chrome"),
    ("open Terminal", "Terminal"),
    ("bring up Terminal", "Terminal"),
    ("open Calendar", "Calendar"),
    ("show my calendar", "Calendar"),
    ("open Spotify", "Spotify"),
    ("can you open Spotify now?", "Spotify"),
    ("switch to Mail", "Mail"),
    ("open VS Code", "Visual Studio Code"),
    ("launch Preview", "Preview"),
)

_PRESS_KEY_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("copy this", "cmd+c"),
    ("can you copy this for me?", "cmd+c"),
    ("paste that here", "cmd+v"),
    ("please paste what I copied", "cmd+v"),
    ("undo that", "cmd+z"),
    ("can you undo that last action?", "cmd+z"),
    ("redo last action", "cmd+shift+z"),
    ("select everything", "cmd+a"),
    ("select all text here", "cmd+a"),
    ("hit enter", "enter"),
    ("go ahead and press enter", "enter"),
    ("press escape", "escape"),
    ("hit escape to close this", "escape"),
    ("close this tab", "cmd+w"),
    ("could you close this tab for me?", "cmd+w"),
    ("open a new tab", "cmd+t"),
    ("can you open a new tab please?", "cmd+t"),
    ("refresh this page", "cmd+r"),
    ("reload the page", "cmd+r"),
    ("save this file", "cmd+s"),
    ("zoom in", "cmd+="),
    ("zoom out", "cmd+-"),
    ("find on this page", "cmd+f"),
)

_SCROLL_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("scroll down", "down"),
    ("scroll down a bit", "down"),
    ("can you scroll down a little bit here?", "down"),
    ("go down the page", "down"),
    ("could you move down to see more?", "down"),
    ("keep scrolling down", "down"),
    ("scroll up", "up"),
    ("go back up", "up"),
    ("please scroll up a little", "up"),
    ("can you scroll up here?", "up"),
    ("scroll to the top", "top"),
    ("take me back up to the top", "top"),
    ("scroll to the bottom", "bottom"),
    ("go all the way to the bottom", "bottom"),
)

_CLICK_TEMPLATES: tuple[str, ...] = (
    "click {label}",
    "press {label}",
    "select {label}",
    "tap the {label} button",
    "open {label}",
    "hit {label}",
    "{label}",
    "can you click {label}?",
    "could you hit {label} for me?",
    "please tap {label}",
    "go ahead and click {label}",
    "click on {label} here",
    "can you open {label}?",
    "please select {label}",
)

_TOGGLE_ON_TEMPLATES: tuple[str, ...] = (
    "turn on {label}",
    "can you turn {label} on?",
    "can you turn the {label} on now?",
    "turn my {label} on",
    "enable {label}",
    "could you enable {label} please?",
    "switch {label} on",
)

_TOGGLE_OFF_TEMPLATES: tuple[str, ...] = (
    "turn off {label}",
    "can you turn {label} off?",
    "can you turn the {label} off now?",
    "turn my {label} off",
    "disable {label}",
    "could you turn off {label} please?",
    "switch {label} off",
)

_TOGGLE_GENERIC_TEMPLATES: tuple[str, ...] = (
    "toggle {label}",
    "flip {label}",
    "click {label}",
    "can you toggle {label}?",
)

_TYPE_QUERIES: tuple[str, ...] = (
    "mobiles",
    "mouse",
    "laptop",
    "headphones",
    "airpods",
    "iphone 16",
    "pizza ovens",
    "wireless keyboard",
    "running shoes",
    "usb c hub",
    "macbook charger",
    "quarterly report",
    "budget 2026",
    "flight receipts",
    "meeting notes",
    "dark mode",
    "invoice 0412",
    "espresso machine",
    "standing desk",
    "cast iron skillet",
    "mechanical keyboard",
    "bluetooth speaker",
    "winter jacket",
    "tax documents",
    "docker compose",
    "noise cancelling headphones",
    "macbook air case",
    "travel adapter",
)

_SEARCH_SPOKEN_TEMPLATES: tuple[str, ...] = (
    "search for {q}",
    "search for {q} here",
    "can you search for {q} here?",
    "can you search for {q} here in {app}?",
    "could you search for {q} on this page?",
    "please look up {q} here",
    "find {q} here in {app}",
    "search {q} in the search bar",
    "can you look up {q} for me?",
    "search for {q} in {inp}",
    "look up {q} right here",
    "hey search for {q} here please",
)

_INPUT_SPOKEN_TEMPLATES: tuple[str, ...] = (
    "type {q} in {inp}",
    "can you type {q} into {inp}?",
    "put {q} in {inp} please",
    "enter {q} in {inp}",
    "type {q} here",
    "could you enter {q} into {inp}?",
    "write {q} in the {inp} field",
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


def _format_click_history(el: Any, rng: random.Random) -> str:
    """Alternate concise `clicked X` and role-tagged `clicked X [role]` so model handles both."""
    if rng.random() < 0.65:
        return f"clicked {el.label} [{el.role_short}]"
    return f"clicked {el.label}"


def _clean_toggle_state(el: Any) -> str:
    v = (getattr(el, "value", "") or "").strip().lower()
    if v in ("1", "true", "on", "yes", "checked"):
        return "on"
    if v in ("0", "false", "off", "no", "unchecked"):
        return "off"
    return ""


def generate_examples_for_screen(
    screen: SerializedScreen,
    *,
    screen_id: str,
    source: str,
    other_labels: Sequence[str],
    rng: random.Random,
    max_clicks_per_screen: int = 4,
    include_templates: bool = True,
    include_done: bool = True,
) -> list[RouterTrainingRow]:
    """Generate balanced Router / Decide / Verify / Argument / Q&A / Done rows from one AX screen."""
    rows: list[RouterTrainingRow] = []
    els = [e for e in screen.elements if e.enabled and e.label]
    if not els:
        return rows

    active_ids = screen.active_element_ids
    label_counts = Counter(_norm_label(e.label) for e in els if _norm_label(e.label))
    unique_els = [e for e in els if label_counts[_norm_label(e.label)] == 1 and len(_norm_label(e.label)) >= 2]
    dup_labels = [lbl for lbl, cnt in label_counts.items() if cnt >= 2 and len(lbl) >= 2]

    # 1. Click + Decide + Verify (direct + conversational + semantic synonyms + state-aware toggles)
    rng.shuffle(unique_els)
    chosen_clicks = unique_els[:max_clicks_per_screen]
    for el in chosen_clicks:
        sem_phrases = _find_semantic_phrases(el.label)
        t_state = _clean_toggle_state(el) if el.role in TOGGLE_ROLES else ""

        if el.role in TOGGLE_ROLES and t_state in ("on", "off"):
            # Active action switches to opposite state; requesting the CURRENT state -> `done`!
            if t_state == "on":
                req = rng.choice(_TOGGLE_OFF_TEMPLATES).format(label=el.label)
                already_req = rng.choice(_TOGGLE_ON_TEMPLATES).format(label=el.label)
                qa_ans = "Yes"
            else:
                req = rng.choice(_TOGGLE_ON_TEMPLATES).format(label=el.label)
                already_req = rng.choice(_TOGGLE_OFF_TEMPLATES).format(label=el.label)
                qa_ans = "No"
            if include_done and rng.random() < 0.65:
                rows.append(
                    RouterTrainingRow(
                        task="router",
                        prefix=screen.prefix_text,
                        suffix=build_router_suffix(already_req, include_done=include_done),
                        target="f",
                        source=source,
                        screen_id=screen_id,
                        app_name=screen.app_name,
                        route="done",
                        active_ids=active_ids,
                    )
                )
            if rng.random() < 0.45:
                st_q = rng.choice(
                    (
                        f"Is {el.label} currently on?",
                        f"Can you tell me if {el.label} is turned on?",
                        f"Is {el.label} enabled right now?",
                    )
                )
                rows.append(
                    RouterTrainingRow(
                        task="router",
                        prefix=screen.prefix_text,
                        suffix=build_router_suffix(st_q, include_done=include_done),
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
                        suffix=build_answer_suffix(st_q),
                        target=qa_ans,
                        source=source,
                        screen_id=screen_id,
                        app_name=screen.app_name,
                        route="answer",
                        active_ids=active_ids,
                    )
                )
        elif sem_phrases and rng.random() < 0.45:
            req = rng.choice(sem_phrases)
        elif el.role in TOGGLE_ROLES:
            req = rng.choice(
                _TOGGLE_ON_TEMPLATES + _TOGGLE_OFF_TEMPLATES + _TOGGLE_GENERIC_TEMPLATES
            ).format(label=el.label)
        else:
            req = rng.choice(_CLICK_TEMPLATES).format(label=el.label)

        rows.append(
            RouterTrainingRow(
                task="router",
                prefix=screen.prefix_text,
                suffix=build_router_suffix(req, include_done=include_done),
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

    # 1b. Post-action `done` + contrastive 2-step `history` transitions on real screens!
    # Crucially balances `Done so far:` between "still need step 2 -> click" and "all done -> f"
    # so the model cannot cheat by treating any non-empty history as `done`.
    if include_done and chosen_clicks:
        # Single-step completed -> `done`
        done_el = chosen_clicks[0]
        done_req = rng.choice(_CLICK_TEMPLATES).format(label=done_el.label)
        rows.append(
            RouterTrainingRow(
                task="router",
                prefix=screen.prefix_text,
                suffix=build_router_suffix(
                    done_req,
                    history=[_format_click_history(done_el, rng)],
                    include_done=include_done,
                ),
                target="f",
                source=source,
                screen_id=screen_id,
                app_name=screen.app_name,
                route="done",
                active_ids=active_ids,
            )
        )
        # Compound 2-step chain: Step 1 (continue -> click B) + Step 2 (done -> f)
        if len(unique_els) >= 2 and rng.random() < 0.70:
            el1, el2 = unique_els[0], unique_els[1]
            comp_req = rng.choice(
                (
                    f"click {el1.label} and then click {el2.label}",
                    f"can you click {el1.label} then {el2.label}?",
                    f"select {el1.label} and click {el2.label}",
                )
            )
            h1 = _format_click_history(el1, rng)
            h2 = _format_click_history(el2, rng)
            # Step 1: NOT done yet -> click el2
            rows.append(
                RouterTrainingRow(
                    task="router",
                    prefix=screen.prefix_text,
                    suffix=build_router_suffix(comp_req, history=[h1], include_done=include_done),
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
                    suffix=build_decide_suffix(comp_req, history=[h1]),
                    target=el2.element_id,
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="click",
                    active_ids=active_ids,
                )
            )
            # Step 2: both done -> `done` (`f`)
            rows.append(
                RouterTrainingRow(
                    task="router",
                    prefix=screen.prefix_text,
                    suffix=build_router_suffix(comp_req, history=[h1, h2], include_done=include_done),
                    target="f",
                    source=source,
                    screen_id=screen_id,
                    app_name=screen.app_name,
                    route="done",
                    active_ids=active_ids,
                )
            )

    # 2. Type / contextual search rows whenever screen has an input or search box
    # Emit BOTH clean and conversational spoken phrasings so `extract_argument` strips wrappers cleanly!
    input_els = [e for e in els if e.role in INPUT_ROLES]
    if input_els:
        n_type_variants = 2 if include_templates else 1
        for v_idx in range(n_type_variants):
            inp = rng.choice(input_els)
            q_txt = rng.choice(_TYPE_QUERIES)
            is_search_box = inp.role == "AXSearchField" or "search" in inp.label.lower()
            if is_search_box:
                t_req = rng.choice(_SEARCH_SPOKEN_TEMPLATES).format(
                    q=q_txt, app=screen.app_name, inp=inp.label or "search bar"
                )
            else:
                t_req = rng.choice(_INPUT_SPOKEN_TEMPLATES).format(
                    q=q_txt, inp=inp.label or "input"
                )
            rows.append(
                RouterTrainingRow(
                    task="router",
                    prefix=screen.prefix_text,
                    suffix=build_router_suffix(t_req, include_done=include_done),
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
            if include_done and v_idx == 0 and rng.random() < 0.65:
                rows.append(
                    RouterTrainingRow(
                        task="router",
                        prefix=screen.prefix_text,
                        suffix=build_router_suffix(
                            t_req,
                            history=[f"typed {q_txt!r}"],
                            include_done=include_done,
                        ),
                        target="f",
                        source=source,
                        screen_id=screen_id,
                        app_name=screen.app_name,
                        route="done",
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
        miss_req = rng.choice(
            (
                f"click {miss_lbl}",
                f"press {miss_lbl}",
                f"toggle {miss_lbl}",
                f"can you click {miss_lbl}?",
                f"turn off {miss_lbl}",
            )
        )
    else:
        miss_req, miss_lbl = rng.choice(_DECLINE_FALLBACK_TARGETS)
        if _norm_label(miss_lbl) in present_norms:
            miss_req = "click Nonexistent Quantum Flux Capacitor"

    rows.append(
        RouterTrainingRow(
            task="router",
            prefix=screen.prefix_text,
            suffix=build_router_suffix(miss_req, include_done=include_done),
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
        ask_req = rng.choice((f"click {raw_lbl}", f"can you click {raw_lbl}?"))
        rows.append(
            RouterTrainingRow(
                task="router",
                prefix=screen.prefix_text,
                suffix=build_router_suffix(ask_req, include_done=include_done),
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
                    suffix=build_router_suffix(disambig_req, include_done=include_done),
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
                        suffix=build_router_suffix(o_req, include_done=include_done),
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
                    suffix=build_router_suffix(p_req, include_done=include_done),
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
                    suffix=build_router_suffix(s_req, include_done=include_done),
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
                qa_q = rng.choice(("What app is currently open?", "Which app am I looking at?"))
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
                    suffix=build_router_suffix(qa_q, include_done=include_done),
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


def build_synthetic_everyday_rows(
    seed: int = 42,
    *,
    include_done: bool = True,
) -> list[RouterTrainingRow]:
    """Curated everyday macOS scenarios covering conversational speech, clean args, & disambiguation."""
    rng = random.Random(seed)
    rows: list[RouterTrainingRow] = []

    scenarios: list[
        tuple[
            str,
            str,
            list[LiveAXElement],
            dict[int, str],
            dict[int, str],
            list[str],
            list[tuple[str, str, str | None, str | None]],
        ]
    ] = [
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
            ["Inbox (12 unread)", "From: Harsh Patel · Subject: Q4 Launch Checklist"],
            [
                ("Pass this message on to someone", "c", "Forward", None),
                ("Can you send this email along to Harsh?", "c", "Forward", None),
                ("Archive this email", "c", "Archive", None),
                ("Write back to the sender", "c", "Reply", None),
                ("Start a new email", "c", "Compose", None),
                ("Search for flight receipts", "t", "Search Mail", "flight receipts"),
                ("Can you search for invoice 0412 here in Mail?", "t", "Search Mail", "invoice 0412"),
                ("Turn off Bluetooth", "d", None, None),
                ("What app is open?", "a", None, "Mail"),
            ],
        ),
        (
            "amazon_shop",
            "Google Chrome",
            [
                LiveAXElement("AXTabButton", "AXTabButton", "Amazon.in: Online Shopping", "", (80, 12, 220, 28)),
                LiveAXElement("AXTextField", "", "Address and search bar", "", (160, 52, 620, 28)),
                LiveAXElement("AXSearchField", "", "Search Amazon.in", "Search Amazon.in", (280, 112, 520, 36), in_web_area=True),
                LiveAXElement("AXButton", "", "Go", "", (804, 112, 44, 36), in_web_area=True),
                LiveAXElement("AXLink", "", "Returns & Orders", "", (980, 112, 110, 36), in_web_area=True),
                LiveAXElement("AXButton", "", "Cart", "", (1120, 112, 70, 36), in_web_area=True),
                LiveAXElement("AXLink", "", "Today's Deals", "", (180, 160, 110, 26), in_web_area=True),
            ],
            {},
            {},
            [],
            [
                ("Can you search for mobiles here in Amazon?", "t", "Search Amazon.in", "mobiles"),
                ("Search for mobiles here in Amazon", "t", "Search Amazon.in", "mobiles"),
                ("Search for mouse here", "t", "Search Amazon.in", "mouse"),
                ("Could you search for wireless headphones on this page?", "t", "Search Amazon.in", "wireless headphones"),
                ("Hey look up MacBook Air charger here please", "t", "Search Amazon.in", "MacBook Air charger"),
                ("Search for usb c hub in Amazon", "t", "Search Amazon.in", "usb c hub"),
                ("Open my cart please", "c", "Cart", None),
                ("Show my orders", "c", "Returns & Orders", None),
                ("Turn off Airplane Mode", "d", None, None),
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
            ["Wood-Fired Oven · $499.00", "Gas Tabletop Oven · $349.00"],
            [
                ("Search for pizza ovens", "t", "Search products", "pizza ovens"),
                ("Can you search for cast iron skillets here?", "t", "Search products", "cast iron skillets"),
                ("Look up cast iron skillets", "t", "Search products", "cast iron skillets"),
                ("Open my shopping cart", "c", "Cart", None),
                ("Click Add to Cart", "q", None, None),
                ("Can you click Add to Cart?", "q", None, None),
                ("Click Add to Cart for Wood-Fired Oven", "c", "Add to Cart::Wood-Fired Oven", None),
                ("Click Add to Cart for Gas Tabletop Oven", "c", "Add to Cart::Gas Tabletop Oven", None),
                ("Click Track parcel", "d", None, None),
                ("How much is the Wood-Fired Oven?", "a", None, "$499.00"),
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
            [],
            [
                ("Open Downloads", "c", "Downloads", None),
                ("Show my downloaded files", "c", "Downloads", None),
                ("Can you go to my Desktop folder?", "c", "Desktop", None),
                ("Select the invoice PDF", "c", "Invoice 0412.pdf", None),
                ("Search for kitchen plan here", "t", "Search", "kitchen plan"),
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
            ["Bluetooth", "Now discoverable as Vatsal's MacBook Air"],
            [
                ("Turn off Bluetooth", "c", "AXSwitch::Bluetooth", None),
                ("Can you turn the Bluetooth off now?", "c", "AXSwitch::Bluetooth", None),
                ("Turn my Bluetooth off please", "c", "AXSwitch::Bluetooth", None),
                ("Go to Appearance settings", "c", "Appearance", None),
                ("Open Wi-Fi panel", "c", "Wi-Fi", None),
                ("Is Bluetooth currently on?", "a", None, "Yes"),
                ("Hey is Bluetooth turned on right now?", "a", None, "Yes"),
            ],
        ),
    ]

    for sid, app_name, elements, val_map, row_map, stxts, cases in scenarios:
        screen = serialize_screen_prefix(
            app_name,
            elements,
            values_map=val_map,
            row_contexts=row_map,
            static_texts=stxts,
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
                        suffix=build_router_suffix(req, include_done=include_done),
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


def build_multistep_trajectory_rows(
    seed: int = 42,
    *,
    include_done: bool = True,
    repeat: int = 4,
) -> list[RouterTrainingRow]:
    """Generate realistic 2–3 step closed-loop trajectories with `Done so far:` history & `done` (`f`).

    Covers:
    - System Settings pane navigation -> toggle switch -> `done` (Bluetooth, Wi-Fi, AirDrop, Do Not Disturb, Appearance)
    - Already-in-desired-state immediate `done`
    - Cross-app open -> navigate -> toggle -> `done`
    - Chrome/Amazon in-page search -> results loaded (`done`) & search -> click result -> `done`
    - Modal / Export / Preferences / Finder / Mail / Slack 2-3 step flows -> `done`.
    """
    if not include_done:
        return []
    rng = random.Random(seed)
    rows: list[RouterTrainingRow] = []

    def _find_el(scr: SerializedScreen, spec: str | None) -> str:
        if spec is None:
            return NONE_ELEMENT_ID
        if "::" in spec:
            a, b = spec.split("::", 1)
            for e in scr.elements:
                if e.role == a and e.label == b:
                    return e.element_id
                if e.label == a and e.row_context == b:
                    return e.element_id
        for e in scr.elements:
            if e.label == spec:
                return e.element_id
        return NONE_ELEMENT_ID

    def _emit_step(
        scr: SerializedScreen,
        *,
        sid: str,
        req: str,
        history: Sequence[str],
        r_code: str,
        tgt_spec: str | None = None,
        arg: str | None = None,
    ) -> None:
        rows.append(
            RouterTrainingRow(
                task="router",
                prefix=scr.prefix_text,
                suffix=build_router_suffix(req, history=history, include_done=True),
                target=r_code,
                source="synthetic_multistep",
                screen_id=sid,
                app_name=scr.app_name,
                route=CODE_TO_ROUTE[r_code],
                active_ids=scr.active_element_ids,
            )
        )
        if r_code in ("c", "t"):
            eid = _find_el(scr, tgt_spec)
            rows.append(
                RouterTrainingRow(
                    task="decide",
                    prefix=scr.prefix_text,
                    suffix=build_decide_suffix(req, history=history),
                    target=eid,
                    source="synthetic_multistep",
                    screen_id=sid,
                    app_name=scr.app_name,
                    route=CODE_TO_ROUTE[r_code],
                    active_ids=scr.active_element_ids,
                )
            )
        if r_code in ("t", "o", "p", "s") and arg:
            rows.append(
                RouterTrainingRow(
                    task="argument",
                    prefix=scr.prefix_text,
                    suffix=build_argument_suffix(req, CODE_TO_ROUTE[r_code]),
                    target=arg,
                    source="synthetic_multistep",
                    screen_id=sid,
                    app_name=scr.app_name,
                    route=CODE_TO_ROUTE[r_code],
                    active_ids=scr.active_element_ids,
                )
            )

    # 1. System Settings sidebar -> toggle switch -> done (multiple toggles & phrasings)
    sidebar_base = [
        LiveAXElement("AXSearchField", "", "Search", "", (20, 56, 200, 26)),
        LiveAXElement("AXRow", "", "Wi-Fi", "", (20, 108, 200, 28)),
        LiveAXElement("AXRow", "", "Bluetooth", "", (20, 140, 200, 28)),
        LiveAXElement("AXRow", "", "Network", "", (20, 172, 200, 28)),
        LiveAXElement("AXRow", "", "Notifications", "", (20, 204, 200, 28)),
        LiveAXElement("AXRow", "", "Sound", "", (20, 236, 200, 28)),
        LiveAXElement("AXRow", "", "Focus", "", (20, 268, 200, 28)),
        LiveAXElement("AXRow", "", "General", "", (20, 300, 200, 28)),
        LiveAXElement("AXRow", "", "Appearance", "", (20, 332, 200, 28)),
    ]
    scr_general = serialize_screen_prefix(
        "System Settings",
        sidebar_base + [LiveAXElement("AXButton", "", "About", "", (320, 110, 220, 30))],
        static_texts=["General", "Software Update", "AirDrop & Handoff"],
    )
    scr_chrome_start = serialize_screen_prefix(
        "Google Chrome",
        [
            LiveAXElement("AXTextField", "", "Address and search bar", "", (160, 52, 620, 28)),
            LiveAXElement("AXButton", "", "Back", "", (20, 52, 28, 28)),
            LiveAXElement("AXButton", "", "Reload", "", (84, 52, 28, 28)),
        ],
        static_texts=["New Tab"],
    )

    toggle_specs = [
        (
            "Bluetooth",
            "AXSwitch",
            "Bluetooth",
            "1",
            "0",
            (
                "Can you turn my Bluetooth off?",
                "Turn off Bluetooth",
                "Can you turn the Bluetooth off now?",
                "Disable Bluetooth please",
            ),
            ("Open System Settings and turn off Bluetooth", "Can you open Settings and disable Bluetooth?"),
        ),
        (
            "Wi-Fi",
            "AXSwitch",
            "Wi-Fi",
            "1",
            "0",
            ("Turn off Wi-Fi", "Can you turn my Wi-Fi off please?", "Disable Wi-Fi now"),
            ("Open System Settings and turn off Wi-Fi",),
        ),
        (
            "Focus",
            "AXCheckBox",
            "Do Not Disturb",
            "0",
            "1",
            ("Turn on Do Not Disturb", "Can you enable Do Not Disturb?"),
            ("Open System Settings and turn on Do Not Disturb",),
        ),
    ]

    for pane_row, sw_role, sw_label, before_val, after_val, in_app_reqs, cross_app_reqs in toggle_specs:
        scr_pane_before = serialize_screen_prefix(
            "System Settings",
            sidebar_base + [LiveAXElement(sw_role, "AXSwitch" if sw_role == "AXSwitch" else "", sw_label, "", (560, 110, 44, 24))],
            values_map={len(sidebar_base): before_val},
            static_texts=[pane_row, f"{sw_label} settings"],
        )
        scr_pane_after = serialize_screen_prefix(
            "System Settings",
            sidebar_base + [LiveAXElement(sw_role, "AXSwitch" if sw_role == "AXSwitch" else "", sw_label, "", (560, 110, 44, 24))],
            values_map={len(sidebar_base): after_val},
            static_texts=[pane_row, f"{sw_label} settings"],
        )
        sw_short = "switch" if sw_role == "AXSwitch" else "checkbox"
        for _ in range(repeat):
            for req in in_app_reqs:
                h_row_a = f"clicked {pane_row}"
                h_row_b = f"clicked {pane_row} [row]"
                h_row = rng.choice((h_row_a, h_row_b))
                h_sw = rng.choice((f"clicked {sw_label}", f"clicked {sw_label} [{sw_short}]"))
                # Step 0: General pane -> click sidebar row
                _emit_step(scr_general, sid=f"traj_{pane_row.lower()}_s0", req=req, history=[], r_code="c", tgt_spec=f"AXRow::{pane_row}")
                # Step 1: Target pane (before toggle) -> click switch (NOT done yet!)
                _emit_step(scr_pane_before, sid=f"traj_{pane_row.lower()}_s1", req=req, history=[h_row], r_code="c", tgt_spec=f"{sw_role}::{sw_label}")
                # Step 2: Target pane (after toggle) -> `done`!
                _emit_step(scr_pane_after, sid=f"traj_{pane_row.lower()}_s2", req=req, history=[h_row, h_sw], r_code="f")
                # Immediate step-0 `done` when switch is ALREADY in desired state!
                _emit_step(scr_pane_after, sid=f"traj_{pane_row.lower()}_already", req=req, history=[], r_code="f")

            for creq in cross_app_reqs:
                h_open = "opened System Settings"
                h_row = f"clicked {pane_row} [row]"
                h_sw = f"clicked {sw_label} [{sw_short}]"
                _emit_step(scr_chrome_start, sid=f"traj_cross_{pane_row.lower()}_s0", req=creq, history=[], r_code="o", arg="System Settings")
                _emit_step(scr_general, sid=f"traj_cross_{pane_row.lower()}_s1", req=creq, history=[h_open], r_code="c", tgt_spec=f"AXRow::{pane_row}")
                _emit_step(scr_pane_before, sid=f"traj_cross_{pane_row.lower()}_s2", req=creq, history=[h_open, h_row], r_code="c", tgt_spec=f"{sw_role}::{sw_label}")
                _emit_step(scr_pane_after, sid=f"traj_cross_{pane_row.lower()}_s3", req=creq, history=[h_open, h_row, h_sw], r_code="f")

    # 2. System Settings Appearance -> Dark Mode (2-step + done)
    scr_appearance_light = serialize_screen_prefix(
        "System Settings",
        sidebar_base
        + [
            LiveAXElement("AXRadioButton", "", "Light", "", (360, 120, 70, 50), value="1"),
            LiveAXElement("AXRadioButton", "", "Dark", "", (450, 120, 70, 50), value="0"),
            LiveAXElement("AXRadioButton", "", "Auto", "", (540, 120, 70, 50), value="0"),
        ],
        static_texts=["Appearance"],
    )
    scr_appearance_dark = serialize_screen_prefix(
        "System Settings",
        sidebar_base
        + [
            LiveAXElement("AXRadioButton", "", "Light", "", (360, 120, 70, 50), value="0"),
            LiveAXElement("AXRadioButton", "", "Dark", "", (450, 120, 70, 50), value="1"),
            LiveAXElement("AXRadioButton", "", "Auto", "", (540, 120, 70, 50), value="0"),
        ],
        static_texts=["Appearance"],
    )
    for _ in range(repeat):
        for req in ("Switch to Dark Mode", "Can you enable Dark Mode here?"):
            _emit_step(scr_general, sid="traj_dark_s0", req=req, history=[], r_code="c", tgt_spec="AXRow::Appearance")
            _emit_step(scr_appearance_light, sid="traj_dark_s1", req=req, history=["clicked Appearance [row]"], r_code="c", tgt_spec="AXRadioButton::Dark")
            _emit_step(scr_appearance_dark, sid="traj_dark_s2", req=req, history=["clicked Appearance [row]", "clicked Dark [radio]"], r_code="f")

    # 3. Chrome / Amazon search -> results (`done`) and search -> click first product -> `done`
    scr_amz_home = serialize_screen_prefix(
        "Google Chrome",
        [
            LiveAXElement("AXTabButton", "AXTabButton", "Amazon.in", "", (80, 12, 160, 28)),
            LiveAXElement("AXTextField", "", "Address and search bar", "", (160, 52, 620, 28)),
            LiveAXElement("AXSearchField", "", "Search Amazon.in", "", (280, 112, 520, 36), in_web_area=True),
            LiveAXElement("AXButton", "", "Cart", "", (1120, 112, 70, 36), in_web_area=True),
        ],
    )
    scr_amz_results = serialize_screen_prefix(
        "Google Chrome",
        [
            LiveAXElement("AXTabButton", "AXTabButton", "Amazon.in : mobiles", "", (80, 12, 200, 28)),
            LiveAXElement("AXSearchField", "", "Search Amazon.in", "", (280, 112, 520, 36), in_web_area=True, value="mobiles"),
            LiveAXElement("AXLink", "", "Apple iPhone 16 (128 GB) - Black", "", (320, 260, 420, 28), in_web_area=True, is_heading_link=True),
            LiveAXElement("AXLink", "", "Samsung Galaxy S25 5G", "", (320, 420, 420, 28), in_web_area=True, is_heading_link=True),
            LiveAXElement("AXButton", "", "Add to Cart", "", (320, 320, 120, 32), in_web_area=True, row_context="Apple iPhone 16"),
        ],
        static_texts=["1-16 of over 4,000 results for mobiles", "₹79,900"],
    )
    scr_amz_pdp = serialize_screen_prefix(
        "Google Chrome",
        [
            LiveAXElement("AXTabButton", "AXTabButton", "Apple iPhone 16 (128 GB) - Black", "", (80, 12, 260, 28)),
            LiveAXElement("AXButton", "", "Add to Cart", "", (920, 320, 180, 36), in_web_area=True),
            LiveAXElement("AXButton", "", "Buy Now", "", (920, 368, 180, 36), in_web_area=True),
        ],
        static_texts=["Apple iPhone 16 (128 GB) - Black", "₹79,900", "In stock"],
    )
    for _ in range(repeat):
        for sreq in ("Can you search for mobiles here in Amazon?", "Search for mobiles here"):
            _emit_step(scr_amz_home, sid="traj_amz_s0", req=sreq, history=[], r_code="t", tgt_spec="Search Amazon.in", arg="mobiles")
            _emit_step(scr_amz_results, sid="traj_amz_s1", req=sreq, history=["typed 'mobiles'"], r_code="f")
        for creq in ("Search for mobiles here and open Apple iPhone 16", "Search for mobiles and click the first result"):
            _emit_step(scr_amz_home, sid="traj_amz2_s0", req=creq, history=[], r_code="t", tgt_spec="Search Amazon.in", arg="mobiles")
            _emit_step(scr_amz_results, sid="traj_amz2_s1", req=creq, history=["typed 'mobiles'"], r_code="c", tgt_spec="Apple iPhone 16 (128 GB) - Black")
            _emit_step(scr_amz_pdp, sid="traj_amz2_s2", req=creq, history=["typed 'mobiles'", "clicked Apple iPhone 16 (128 GB) - Black [link]"], r_code="f")

    # 4. Modal / Export Save dialog flow & Finder 2-step & Slack 2-step
    scr_doc = serialize_screen_prefix(
        "Preview",
        [
            LiveAXElement("AXButton", "", "Export", "", (100, 44, 70, 28)),
            LiveAXElement("AXButton", "", "Share", "", (180, 44, 70, 28)),
            LiveAXElement("AXButton", "", "Markup", "", (260, 44, 70, 28)),
        ],
        static_texts=["Q4_Report.pdf", "Page 1 of 6"],
    )
    scr_save_modal = serialize_screen_prefix(
        "Preview",
        [
            LiveAXElement("AXTextField", "", "Export As", "", (320, 180, 260, 24), value="Q4_Report.pdf"),
            LiveAXElement("AXPopUpButton", "", "Format", "", (320, 220, 180, 24)),
            LiveAXElement("AXButton", "", "Cancel", "", (420, 300, 80, 28)),
            LiveAXElement("AXButton", "", "Save", "", (510, 300, 80, 28)),
        ],
        static_texts=["Export Document"],
    )
    scr_finder_recents = serialize_screen_prefix(
        "Finder",
        [
            LiveAXElement("AXRow", "", "Recents", "", (20, 120, 160, 26)),
            LiveAXElement("AXRow", "", "Desktop", "", (20, 150, 160, 26)),
            LiveAXElement("AXRow", "", "Downloads", "", (20, 180, 160, 26)),
            LiveAXElement("AXRow", "", "Notes.txt", "", (220, 160, 300, 26)),
        ],
    )
    scr_finder_dl = serialize_screen_prefix(
        "Finder",
        [
            LiveAXElement("AXRow", "", "Recents", "", (20, 120, 160, 26)),
            LiveAXElement("AXRow", "", "Desktop", "", (20, 150, 160, 26)),
            LiveAXElement("AXRow", "", "Downloads", "", (20, 180, 160, 26)),
            LiveAXElement("AXRow", "", "Invoice 0412.pdf", "", (220, 160, 300, 26)),
        ],
    )
    scr_slack = serialize_screen_prefix(
        "Slack",
        [
            LiveAXElement("AXRow", "", "#general", "", (20, 140, 180, 26)),
            LiveAXElement("AXRow", "", "#engineering", "", (20, 170, 180, 26)),
            LiveAXElement("AXTextArea", "", "Message #general", "", (240, 680, 600, 44)),
        ],
    )
    scr_slack_eng = serialize_screen_prefix(
        "Slack",
        [
            LiveAXElement("AXRow", "", "#general", "", (20, 140, 180, 26)),
            LiveAXElement("AXRow", "", "#engineering", "", (20, 170, 180, 26)),
            LiveAXElement("AXTextArea", "", "Message #engineering", "", (240, 680, 600, 44)),
        ],
        static_texts=["#engineering", "CI pipeline passed"],
    )
    for _ in range(repeat):
        req_exp = "Click Export and then click Save"
        _emit_step(scr_doc, sid="traj_modal_s0", req=req_exp, history=[], r_code="c", tgt_spec="Export")
        _emit_step(scr_save_modal, sid="traj_modal_s1", req=req_exp, history=["clicked Export [button]"], r_code="c", tgt_spec="Save")
        _emit_step(scr_doc, sid="traj_modal_s2", req=req_exp, history=["clicked Export [button]", "clicked Save [button]"], r_code="f")

        req_dl = "Go to Downloads and select Invoice 0412.pdf"
        _emit_step(scr_finder_recents, sid="traj_finder_s0", req=req_dl, history=[], r_code="c", tgt_spec="Downloads")
        _emit_step(scr_finder_dl, sid="traj_finder_s1", req=req_dl, history=["clicked Downloads [row]"], r_code="c", tgt_spec="Invoice 0412.pdf")
        _emit_step(scr_finder_dl, sid="traj_finder_s2", req=req_dl, history=["clicked Downloads [row]", "clicked Invoice 0412.pdf [row]"], r_code="f")

        req_sl = "Open Slack and go to #engineering"
        _emit_step(scr_chrome_start, sid="traj_slack_s0", req=req_sl, history=[], r_code="o", arg="Slack")
        _emit_step(scr_slack, sid="traj_slack_s1", req=req_sl, history=["opened Slack"], r_code="c", tgt_spec="#engineering")
        _emit_step(scr_slack_eng, sid="traj_slack_s2", req=req_sl, history=["opened Slack", "clicked #engineering [row]"], r_code="f")

    rng.shuffle(rows)
    return rows


def build_ocr_and_state_qa_rows(
    seed: int = 42,
    *,
    include_done: bool = True,
    repeat: int = 3,
) -> list[RouterTrainingRow]:
    """Generate `Visible text:` OCR-style Screen Q&A & switch-state Q&A rows (Chrome, PDFs, images, settings)."""
    rng = random.Random(seed)
    rows: list[RouterTrainingRow] = []

    qa_screens: list[tuple[str, str, list[LiveAXElement], list[str], list[tuple[str, str]]]] = [
        (
            "ocr_amazon_product",
            "Google Chrome",
            [],  # Sparse/empty AX tree just like real Chrome web pages!
            [
                "Apple MacBook Air 13-inch (M4, 16GB RAM, 256GB SSD)",
                "4.8 out of 5 stars · 1,245 ratings",
                "Price: $999.00 · List Price: $1,099.00 (Save $100)",
                "In Stock · FREE delivery Tomorrow, Dec 25",
                "Ships from and sold by Amazon.com",
            ],
            [
                ("What is the price of this MacBook Air?", "$999.00"),
                ("How much does this cost?", "$999.00"),
                ("Is this item in stock?", "Yes, it is in stock."),
                ("When will it be delivered?", "Tomorrow, Dec 25"),
                ("What is the star rating?", "4.8 out of 5 stars"),
            ],
        ),
        (
            "ocr_flipkart_mobile",
            "Google Chrome",
            [LiveAXElement("AXButton", "", "Back", "", (16, 48, 28, 28))],
            [
                "Google Pixel 9 Pro (Obsidian, 256 GB)",
                "₹89,999 · ₹1,09,999 · 18% off",
                "Only 2 left in stock",
                "Delivery by Saturday, Dec 27 · Free Delivery",
            ],
            [
                ("What's the price shown here?", "₹89,999"),
                ("What discount is shown?", "18% off"),
                ("How many are left in stock?", "Only 2 left in stock."),
            ],
        ),
        (
            "ocr_error_banner",
            "Google Chrome",
            [],
            [
                "Cloud Console · Deployments",
                "Deployment failed · Error 502 Bad Gateway",
                "Upstream service api-prod-east timed out after 30s",
                "Build #4821 · Commit a9c4f2b · Retrying in 15s",
            ],
            [
                ("What does this error say?", "Error 502 Bad Gateway: Upstream service api-prod-east timed out after 30s."),
                ("What is the error code?", "502 Bad Gateway"),
                ("Which build failed?", "Build #4821"),
                ("Why did the deployment fail?", "Upstream service api-prod-east timed out after 30s."),
            ],
        ),
        (
            "ocr_pdf_invoice",
            "Preview",
            [],  # PDF viewer exposes 0 interactive AX elements!
            [
                "INVOICE #INV-2026-0842",
                "Acme Cloud Infrastructure Inc.",
                "Bill To: Vatsal Patel",
                "Subtotal: $1,350.00 · Tax: $70.50",
                "Total Due: $1,420.50",
                "Due Date: Jan 15, 2027 · Status: Unpaid",
            ],
            [
                ("What is the total amount due?", "$1,420.50"),
                ("What is the invoice number?", "INV-2026-0842"),
                ("When is this invoice due?", "Jan 15, 2027"),
                ("Has this invoice been paid?", "No, its status is Unpaid."),
            ],
        ),
        (
            "ocr_flight_boarding",
            "Preview",
            [],
            [
                "BOARDING PASS · Flight AI 183",
                "DEL (New Delhi) -> SFO (San Francisco)",
                "Departure: 02:45 AM · Gate: B14 · Seat: 14A",
                "Boarding Group 2 · Status: On Time",
            ],
            [
                ("What gate is my flight at?", "Gate B14"),
                ("What is my seat number?", "14A"),
                ("Is the flight on time?", "Yes, it is On Time."),
                ("What time does the flight depart?", "02:45 AM"),
            ],
        ),
        (
            "ocr_ci_terminal",
            "Terminal",
            [],
            [
                "FAILED tests/test_auth.py::test_token_refresh",
                "AssertionError: expected status 200, got 401 Unauthorized",
                "1 failed, 94 passed in 12.4s",
            ],
            [
                ("Which test failed?", "tests/test_auth.py::test_token_refresh"),
                ("What was the failure reason?", "AssertionError: expected status 200, got 401 Unauthorized."),
                ("How many tests passed?", "94"),
            ],
        ),
        (
            "state_settings_toggles",
            "System Settings",
            [
                LiveAXElement("AXSwitch", "AXSwitch", "Wi-Fi", "", (560, 100, 44, 24), value="on"),
                LiveAXElement("AXSwitch", "AXSwitch", "Bluetooth", "", (560, 140, 44, 24), value="off"),
                LiveAXElement("AXCheckBox", "", "Auto-Update", "", (560, 180, 24, 24), value="on"),
                LiveAXElement("AXSwitch", "AXSwitch", "AirDrop", "", (560, 220, 44, 24), value="off"),
            ],
            ["Network & Connectivity", "Connected to Home-5GHz"],
            [
                ("Is Wi-Fi currently on?", "Yes"),
                ("Is Bluetooth turned on right now?", "No"),
                ("Can you tell me if AirDrop is enabled?", "No"),
                ("Is Auto-Update enabled?", "Yes"),
                ("Which Wi-Fi network am I connected to?", "Home-5GHz"),
            ],
        ),
    ]

    for sid, app_name, els, stxts, qa_pairs in qa_screens:
        ser = serialize_screen_prefix(app_name, els, static_texts=stxts)
        for _ in range(repeat):
            for q_text, a_text in qa_pairs:
                rows.append(
                    RouterTrainingRow(
                        task="router",
                        prefix=ser.prefix_text,
                        suffix=build_router_suffix(q_text, include_done=include_done),
                        target="a",
                        source="synthetic_ocr_qa",
                        screen_id=sid,
                        app_name=app_name,
                        route="answer",
                        active_ids=ser.active_element_ids,
                    )
                )
                rows.append(
                    RouterTrainingRow(
                        task="answer",
                        prefix=ser.prefix_text,
                        suffix=build_answer_suffix(q_text),
                        target=a_text,
                        source="synthetic_ocr_qa",
                        screen_id=sid,
                        app_name=app_name,
                        route="answer",
                        active_ids=ser.active_element_ids,
                    )
                )

    rng.shuffle(rows)
    return rows


def _extract_uipad_screen_key(screen_id: str) -> str | None:
    """Normalize any UiPad `screen_id` (`uipad_*`, `uipad_qa_*`, `uipad_test_*`) to `<app>_<sid>`."""
    for pref in ("uipad_test_qa_", "uipad_test_", "uipad_qa_", "uipad_"):
        if screen_id.startswith(pref):
            return screen_id[len(pref) :].lower()
    return None


def verify_no_uipad_leak(
    train_rows: Sequence[RouterTrainingRow],
    val_rows: Sequence[RouterTrainingRow],
    test_rows: Sequence[RouterTrainingRow],
    *,
    test_screen_keys: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Assert strict zero-overlap between held-out UiPad test screens and train/val splits."""
    test_keys: set[str] = set()
    test_prefixes: set[str] = set()
    for r in test_rows:
        k = _extract_uipad_screen_key(r.screen_id)
        if k:
            test_keys.add(k)
        test_prefixes.add(r.prefix)
    if test_screen_keys:
        for app_low, sid in test_screen_keys:
            test_keys.add(f"{app_low.lower()}_{sid.lower()}")

    leaked_keys: set[str] = set()
    leaked_prefixes = 0
    for split_rows in (train_rows, val_rows):
        for r in split_rows:
            k = _extract_uipad_screen_key(r.screen_id)
            if k and k in test_keys:
                leaked_keys.add(k)
            if r.source.startswith("uipad") and r.prefix in test_prefixes:
                leaked_prefixes += 1

    if leaked_keys or leaked_prefixes > 0:
        raise AssertionError(
            f"UiPad test split leak detected! leaked_keys={sorted(leaked_keys)[:5]}, "
            f"leaked_prefixes={leaked_prefixes}"
        )
    return {
        "passed": True,
        "heldout_uipad_test_keys": len(test_keys),
        "overlap_screens": 0,
        "overlap_prefixes": 0,
    }


# ---------------------------------------------------------------------------
# Hugging Face Loaders (Screen2AX-Tree, UiPad, oasst1)
# ---------------------------------------------------------------------------


def _fetch_url_text(url: str, *, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "mantis-phase12/2.0"})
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


def build_router_v2_corpus(
    output_dir: str | Path,
    *,
    seed: int = 42,
    max_screen2ax: int = 1200,
    max_oasst1: int = 1000,
    max_clicks_per_screen: int = 5,
    uipad_qa_upsample: int = 3,
    include_done: bool = True,
) -> dict[str, Any]:
    """Build & save leak-free Router v2 `train.jsonl`, `val.jsonl`, and frozen `eval_uipad_test.jsonl`."""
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
    val_screen_ids = {sid for sid, _, _ in val_screen_list}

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
                include_done=include_done,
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
                include_done=include_done,
            )
        )

    # Add UiPad train Q&A rows (strictly excluding test screens AND val screens; upsampled for stronger QA!)
    qa_repeat = max(1, int(uipad_qa_upsample))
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
        raw_sid = f"uipad_{key[0]}_{key[1]}"
        sid = f"uipad_qa_{key[0]}_{key[1]}"
        target_bucket = val_rows if raw_sid in val_screen_ids else train_rows
        reps = 1 if raw_sid in val_screen_ids else qa_repeat
        for _ in range(reps):
            target_bucket.append(
                RouterTrainingRow(
                    task="router",
                    prefix=ser.prefix_text,
                    suffix=build_router_suffix(q_text, include_done=include_done),
                    target="a",
                    source="uipad_qa_train",
                    screen_id=sid,
                    app_name=ser.app_name,
                    route="answer",
                    active_ids=ser.active_element_ids,
                )
            )
            target_bucket.append(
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

    # Add Router v2 synthetic everyday, multi-step history+done trajectories, OCR/state Q&A, and oasst1 replay
    train_rows.extend(build_synthetic_everyday_rows(seed=seed, include_done=include_done))
    train_rows.extend(build_multistep_trajectory_rows(seed=seed + 1, include_done=include_done))
    train_rows.extend(build_ocr_and_state_qa_rows(seed=seed + 2, include_done=include_done))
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
                include_done=include_done,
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
                suffix=build_router_suffix(q_text, include_done=include_done),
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

    # Mandatory zero-leak verification before persisting files
    leak_audit = verify_no_uipad_leak(
        train_rows, val_rows, test_rows, test_screen_keys=test_screen_keys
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
        "schema_version": "v2" if include_done else "v1",
        "supports_done": bool(include_done),
        "seed": seed,
        "leak_check": leak_audit,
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


def build_phase10_router_corpus(
    output_dir: str | Path,
    *,
    seed: int = 42,
    max_screen2ax: int = 1200,
    max_oasst1: int = 1000,
    max_clicks_per_screen: int = 5,
    include_done: bool = True,
) -> dict[str, Any]:
    """Backward-compatible entrypoint delegating to `build_router_v2_corpus`."""
    return build_router_v2_corpus(
        output_dir,
        seed=seed,
        max_screen2ax=max_screen2ax,
        max_oasst1=max_oasst1,
        max_clicks_per_screen=max_clicks_per_screen,
        include_done=include_done,
    )
