"""Real headless Chromium (Playwright) procedural macOS/web UI grounding generator.

Renders realistic, zero-PII everyday apps aligned with GOAL.md's 4 task buckets:
1. `chrome_form`     — Job applications, signups, checkouts (inputs, selects, radios, checkboxes, Submit)
2. `sheets`          — Dense spreadsheet/table grids with row checkboxes, sort arrows, Export CSV pills
3. `slack`           — Channel/DM sidebar, icon-only toolbar (mute, huddle, search), composer
4. `system_settings` — macOS-style Preferences sidebar + Bluetooth/Wi-Fi/Appearance toggles & sliders
5. `finder_modal`    — File list / repo toolbar (Star, Clone URL) + optional overlapping modal popup

Ground truth quality guarantees:
- 100% pixel-accurate DOM hitboxes via `getBoundingClientRect()`
- True z-order occlusion verification via `document.elementsFromPoint(cx, cy)` so
  elements hidden underneath a modal or cookie banner are NEVER labeled as targets
- Strictly disjoint seed namespaces:
    * Training seeds:          0 .. 999_999
    * Everyday macOS 100 eval: 9_000_000 .. 9_999_999 (frozen held-out benchmark!)
"""

from __future__ import annotations

import html
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from mantis.data.hygiene import HygieneConfig, finalize_record_with_image, validate_and_clean_record, xyxy_px_to_norm
from mantis.data.paraphrase import deterministic_paraphrase
from mantis.data.schema import GroundingRecord, decode_pil_image

TRAIN_SEED_RANGE = (0, 999_999)
EVAL_SEED_RANGE = (9_000_000, 9_999_999)

ARCHETYPES = ("chrome_form", "sheets", "slack", "system_settings", "finder_modal")

# Disjoint palettes, desktop wallpapers & copy between train and held-out eval
_TRAIN_ACCENTS = ("#2563eb", "#0f766e", "#7c3aed", "#d97706", "#0284c7")
_EVAL_ACCENTS = ("#e11d48", "#15803d", "#4f46e5", "#c2410c", "#0369a1")

_TRAIN_WALLPAPERS = (
    "linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%)",
    "linear-gradient(120deg, #1f2937 0%, #374151 55%, #111827 100%)",
    "linear-gradient(150deg, #312e81 0%, #1e1b4b 100%)",
    "linear-gradient(135deg, #cbd5e1 0%, #94a3b8 100%)",
    "linear-gradient(135deg, #064e3b 0%, #0f766e 100%)",
)
_EVAL_WALLPAPERS = (
    "linear-gradient(45deg, #4c1d95 0%, #be185d 100%)",
    "linear-gradient(210deg, #fef3c7 0%, #fca5a5 100%)",
    "linear-gradient(160deg, #0c4a6e 0%, #0284c7 60%, #38bdf8 100%)",
    "linear-gradient(20deg, #18181b 0%, #3f3f46 100%)",
)

_TRAIN_NAMES = ("Harsh", "Aarav", "Priya", "Rohan", "Maya", "Dev", "Elena", "Sam")
_EVAL_NAMES = ("Kiran", "Neha", "Vikram", "Ananya", "Noah", "Tara", "Leo", "Zara")

_TRAIN_CHANNELS = ("#engineering", "#backend", "#releases", "#incidents", "#design", "#random")
_EVAL_CHANNELS = ("#product-ops", "#infra-alerts", "#launch-q4", "#frontend", "#security", "#general")

_TRAIN_ITEMS = ("Q3_Budget.csv", "Roadmap_v2.pdf", "Metrics_Aug.xlsx", "Invoice_402.pdf", "Sprint_Notes.md", "Customers.csv")
_EVAL_ITEMS = ("FY26_Forecast.csv", "Design_Spec.pdf", "Usage_Oct.xlsx", "Receipt_819.pdf", "Postmortem.md", "Vendors.csv")


@dataclass(frozen=True)
class SynthTargetSpec:
    """Metadata attached via data-* attributes to each interactive DOM target."""

    archetype: str
    dark_mode: bool
    has_modal: bool


def discover_chromium_executable() -> str | None:
    """Locate an installed Chromium binary in Playwright's macOS cache if version-pinned binary is absent."""
    cache_root = Path.home() / "Library" / "Caches" / "ms-playwright"
    if not cache_root.exists():
        return None
    candidates = [
        # Prefer headless_shell for fast headless captures, fallback to full Chromium
        *sorted(cache_root.glob("chromium_headless_shell-*/chrome-headless-shell-mac-arm64/chrome-headless-shell"), reverse=True),
        *sorted(cache_root.glob("chromium-*/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"), reverse=True),
        *sorted(cache_root.glob("chromium-*/chrome-mac/Chromium.app/Contents/MacOS/Chromium"), reverse=True),
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _base_css(
    dark_mode: bool,
    accent: str,
    font_family: str,
    *,
    wallpaper: str,
    pad_top: int,
    pad_right: int,
    pad_bottom: int,
    pad_left: int,
    sidebar_w: int,
    sidebar_right: bool,
    titlebar_h: int,
    window_radius: int,
) -> str:
    bg = "#14171f" if dark_mode else "#eef1f6"
    surface = "#1c212c" if dark_mode else "#ffffff"
    sidebar = "#171b24" if dark_mode else "#f6f8fb"
    border = "#2e3545" if dark_mode else "#d5dce6"
    text = "#edf1f7" if dark_mode else "#171c26"
    muted = "#9aa4b8" if dark_mode else "#5b6578"
    flex_dir = "row-reverse" if sidebar_right else "row"
    sb_border = "border-left" if sidebar_right else "border-right"
    return f"""
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: {font_family}; }}
    body {{
      width: 100vw; height: 100vh; overflow: hidden;
      background: {wallpaper}; color: {text}; font-size: 13px;
      padding: {pad_top}px {pad_right}px {pad_bottom}px {pad_left}px;
    }}
    .window {{
      display: flex; flex-direction: column; width: 100%; height: 100%;
      background: {surface}; border: 1px solid {border};
      border-radius: {window_radius}px; overflow: hidden;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.28);
    }}
    .titlebar {{
      height: {titlebar_h}px; display: flex; align-items: center; justify-content: space-between;
      padding: 0 12px; background: {sidebar}; border-bottom: 1px solid {border}; gap: 10px;
    }}
    .dots {{ display: flex; gap: 7px; align-items: center; }}
    .dot {{ width: 12px; height: 12px; border-radius: 50%; border: none; cursor: pointer; }}
    .dot.red {{ background: #ff5f56; }}
    .dot.yellow {{ background: #ffbd2e; }}
    .dot.green {{ background: #27c93f; }}
    .body {{ flex: 1; display: flex; flex-direction: {flex_dir}; overflow: hidden; position: relative; }}
    .sidebar {{ width: {sidebar_w}px; background: {sidebar}; {sb_border}: 1px solid {border}; padding: 10px; display: flex; flex-direction: column; gap: 4px; }}
    .main {{ flex: 1; padding: 14px 18px; overflow: hidden; display: flex; flex-direction: column; gap: 12px; }}
    .btn {{
      padding: 6px 12px; border-radius: 6px; border: 1px solid {border};
      background: {surface}; color: {text}; font-size: 12px; font-weight: 500; cursor: pointer;
    }}
    .btn.primary {{ background: {accent}; color: #fff; border-color: {accent}; }}
    .icon-btn {{
      width: 28px; height: 28px; border-radius: 6px; border: 1px solid {border};
      background: {surface}; color: {text}; display: inline-flex; align-items: center; justify-content: center;
      font-size: 13px; cursor: pointer;
    }}
    .input, select {{
      height: 30px; padding: 4px 8px; border-radius: 6px; border: 1px solid {border};
      background: {bg}; color: {text}; font-size: 12px; width: 100%;
    }}
    .nav-item {{
      padding: 6px 10px; border-radius: 6px; border: none; background: transparent;
      color: {text}; text-align: left; font-size: 12px; cursor: pointer; display: flex; justify-content: space-between;
    }}
    .nav-item.active {{ background: {accent}; color: #fff; }}
    .muted {{ color: {muted}; font-size: 11px; }}
    .modal-backdrop {{
      position: absolute; inset: 0; background: rgba(10, 12, 18, 0.55);
      display: flex; align-items: center; justify-content: center; z-index: 50;
    }}
    .modal-card {{
      width: 340px; padding: 18px; border-radius: 10px; background: {surface};
      border: 1px solid {border}; box-shadow: 0 18px 40px rgba(0,0,0,0.35);
      display: flex; flex-direction: column; gap: 12px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ border: 1px solid {border}; padding: 5px 8px; text-align: left; }}
    th {{ background: {sidebar}; font-weight: 600; }}
    .switch {{
      width: 36px; height: 20px; border-radius: 999px; border: 1px solid {border};
      background: {border}; position: relative; cursor: pointer;
    }}
    .switch.on {{ background: {accent}; border-color: {accent}; }}
    .switch::after {{
      content: ""; position: absolute; top: 2px; left: 2px; width: 14px; height: 14px;
      border-radius: 50%; background: #fff;
    }}
    .switch.on::after {{ left: 18px; }}
    """


def _render_archetype_html(
    archetype: str,
    rng: random.Random,
    *,
    is_eval: bool,
) -> tuple[str, SynthTargetSpec]:
    dark_mode = rng.random() < (0.45 if is_eval else 0.35)
    accent = rng.choice(_EVAL_ACCENTS if is_eval else _TRAIN_ACCENTS)
    wallpaper = rng.choice(_EVAL_WALLPAPERS if is_eval else _TRAIN_WALLPAPERS)
    fonts = (
        "-apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif",
        "'Helvetica Neue', Arial, sans-serif",
        "system-ui, -apple-system, sans-serif",
    )
    font = rng.choice(fonts)

    # Randomize floating macOS window placement, sidebar width/side, and chrome geometry
    # so training never memorizes fixed pixel coordinates and eval layouts stay distinct.
    if is_eval:
        pad_top = rng.randint(14, 42)
        pad_bottom = rng.randint(16, 48)
        pad_left = rng.randint(24, 90)
        pad_right = rng.randint(12, 64)
        sidebar_w = rng.randint(175, 245)
        sidebar_right = rng.random() < 0.35
        window_radius = 12
    else:
        floating = rng.random() < 0.70
        pad_top = rng.randint(8, 36) if floating else 0
        pad_bottom = rng.randint(8, 36) if floating else 0
        pad_left = rng.randint(8, 76) if floating else 0
        pad_right = rng.randint(8, 76) if floating else 0
        sidebar_w = rng.randint(165, 250)
        sidebar_right = rng.random() < 0.25
        window_radius = 10 if floating else 0

    titlebar_h = rng.randint(34, 44)
    css = _base_css(
        dark_mode,
        accent,
        font,
        wallpaper=wallpaper,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        pad_left=pad_left,
        sidebar_w=sidebar_w,
        sidebar_right=sidebar_right,
        titlebar_h=titlebar_h,
        window_radius=window_radius,
    )
    names = _EVAL_NAMES if is_eval else _TRAIN_NAMES
    channels = _EVAL_CHANNELS if is_eval else _TRAIN_CHANNELS
    items = _EVAL_ITEMS if is_eval else _TRAIN_ITEMS
    has_modal = archetype == "finder_modal" and (rng.random() < 0.55)

    title_dots = """
      <div class="dots">
        <button class="dot red" data-mantis="1" data-type="icon" data-label="close window" data-tags="icon_only,micro_target"></button>
        <button class="dot yellow" data-mantis="1" data-type="icon" data-label="minimize window" data-tags="icon_only,micro_target"></button>
        <button class="dot green" data-mantis="1" data-type="icon" data-label="maximize window" data-tags="icon_only,micro_target"></button>
      </div>
    """

    if archetype == "chrome_form":
        form_title = rng.choice(("Candidate Application", "Workspace Onboarding", "Vendor Registration", "Billing Profile"))
        roles = ("Backend Engineer", "ML Systems Engineer", "Staff SWE", "Product Designer")
        body_html = f"""
        <div class="window">
          <div class="titlebar">
            {title_dots}
            <input class="input" style="max-width:340px" value="https://portal.example.test/{form_title.lower().replace(' ', '-')}"
              data-mantis="1" data-type="input" data-label="browser address bar" data-tags="form_field" />
            <div style="display:flex;gap:6px">
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="reload page" data-tags="icon_only">↻</button>
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="toggle dark mode" data-tags="icon_only">◐</button>
            </div>
          </div>
          <div class="body">
            <div class="main" style="max-width:680px;margin:0 auto;width:100%">
              <h2 style="font-size:17px">{html.escape(form_title)}</h2>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
                <div><div class="muted">Full Name</div><input class="input" placeholder="Enter full name" data-mantis="1" data-type="input" data-label="Full Name" data-tags="form_field" /></div>
                <div><div class="muted">Work Email</div><input class="input" placeholder="name@company.com" data-mantis="1" data-type="input" data-label="Work Email" data-tags="form_field" /></div>
                <div><div class="muted">Phone Number</div><input class="input" placeholder="+1 555 0100" data-mantis="1" data-type="input" data-label="Phone Number" data-tags="form_field" /></div>
                <div><div class="muted">Target Role</div>
                  <select data-mantis="1" data-type="dropdown" data-label="Target Role" data-tags="form_field">
                    {"".join(f"<option>{r}</option>" for r in roles)}
                  </select>
                </div>
                <div><div class="muted">Location / City</div><input class="input" placeholder="San Francisco, CA" data-mantis="1" data-type="input" data-label="Location" data-tags="form_field" /></div>
                <div><div class="muted">GitHub Profile URL</div><input class="input" placeholder="https://github.com/..." data-mantis="1" data-type="input" data-label="GitHub Profile" data-tags="form_field" /></div>
              </div>
              <div style="display:flex;flex-direction:column;gap:8px;margin-top:4px">
                <label style="display:flex;align-items:center;gap:8px">
                  <input type="checkbox" data-mantis="1" data-type="checkbox" data-label="Authorized to work" data-tags="form_field,micro_target" />
                  <span>Authorized to work without sponsorship</span>
                </label>
                <label style="display:flex;align-items:center;gap:8px">
                  <input type="checkbox" data-mantis="1" data-type="checkbox" data-label="Accept terms and privacy policy" data-tags="form_field,micro_target" />
                  <span>Accept terms and privacy policy</span>
                </label>
                <div style="display:flex;gap:14px;align-items:center">
                  <span class="muted">Work preference:</span>
                  <label style="display:flex;align-items:center;gap:5px"><input type="radio" name="wp" data-mantis="1" data-type="checkbox" data-label="Remote work preference" data-tags="form_field,micro_target" />Remote</label>
                  <label style="display:flex;align-items:center;gap:5px"><input type="radio" name="wp" data-mantis="1" data-type="checkbox" data-label="Hybrid work preference" data-tags="form_field,micro_target" />Hybrid</label>
                </div>
              </div>
              <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:auto">
                <button class="btn" data-mantis="1" data-type="button" data-label="Save Draft" data-tags="form_field">Save Draft</button>
                <button class="btn primary" data-mantis="1" data-type="button" data-label="Submit Application" data-tags="form_field">Submit Application</button>
              </div>
            </div>
          </div>
        </div>
        """

    elif archetype == "sheets":
        row_count = rng.randint(6, 9)
        rows_html = []
        for r in range(1, row_count + 1):
            owner = rng.choice(names)
            val = rng.randint(120, 9800)
            status = rng.choice(("Active", "Pending", "Shipped", "Review"))
            rows_html.append(
                f"""<tr>
                  <td style="width:32px;text-align:center"><input type="checkbox" data-mantis="1" data-type="checkbox" data-label="row {r} checkbox" data-tags="dense_grid,micro_target,disambiguation" /></td>
                  <td>Row {r} — {html.escape(owner)}</td>
                  <td data-mantis="1" data-type="cell" data-label="cell B{r}" data-tags="dense_grid">${val:,}</td>
                  <td>{status}</td>
                  <td style="width:110px"><button class="btn" style="padding:2px 8px;font-size:11px" data-mantis="1" data-type="button" data-label="Export CSV on row {r}" data-tags="dense_grid,disambiguation">Export CSV</button></td>
                </tr>"""
            )
        body_html = f"""
        <div class="window">
          <div class="titlebar">
            {title_dots}
            <div style="display:flex;gap:6px;align-items:center">
              <button class="btn" data-mantis="1" data-type="button" data-label="New Empty Sheet" data-tags="dense_grid">+ New Sheet</button>
              <button class="btn" data-mantis="1" data-type="button" data-label="Sort Column B A to Z" data-tags="dense_grid">Sort B A→Z</button>
              <button class="btn primary" data-mantis="1" data-type="button" data-label="Download CSV" data-tags="dense_grid">Download CSV</button>
            </div>
            <div style="display:flex;gap:6px">
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="filter rows" data-tags="icon_only">⧩</button>
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="share spreadsheet" data-tags="icon_only">↗</button>
            </div>
          </div>
          <div class="body">
            <div class="main">
              <div style="display:flex;gap:8px;align-items:center">
                <span class="muted" style="font-weight:700">fx</span>
                <input class="input" value="=SUM(B1:B{row_count})" data-mantis="1" data-type="input" data-label="formula bar" data-tags="dense_grid" />
              </div>
              <table>
                <thead>
                  <tr>
                    <th style="width:32px"></th>
                    <th data-mantis="1" data-type="cell" data-label="Column A header" data-tags="dense_grid">Owner (A)</th>
                    <th data-mantis="1" data-type="cell" data-label="Column B header" data-tags="dense_grid">Amount (B) ▾</th>
                    <th>Status (C)</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>{"".join(rows_html)}</tbody>
              </table>
            </div>
          </div>
        </div>
        """

    elif archetype == "slack":
        active_ch = rng.randrange(len(channels))
        ch_html = "".join(
            f"""<button class="nav-item {'active' if i == active_ch else ''}" data-mantis="1" data-type="text" data-label="channel {html.escape(ch)}" data-tags="navigation"><span>{html.escape(ch)}</span></button>"""
            for i, ch in enumerate(channels)
        )
        dm_people = rng.sample(names, k=4)
        dm_html = "".join(
            f"""<button class="nav-item" data-mantis="1" data-type="text" data-label="{html.escape(p)}'s latest message" data-tags="navigation"><span>● {html.escape(p)}</span><span class="muted">2m</span></button>"""
            for p in dm_people
        )
        body_html = f"""
        <div class="window">
          <div class="titlebar">
            {title_dots}
            <input class="input" style="max-width:340px" placeholder="Search workspace..." data-mantis="1" data-type="input" data-label="workspace search" data-tags="navigation" />
            <div style="display:flex;gap:6px">
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="mute Slack notifications" data-tags="icon_only">🔕</button>
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="start huddle" data-tags="icon_only">🎧</button>
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="open threads" data-tags="icon_only">💬</button>
            </div>
          </div>
          <div class="body">
            <div class="sidebar">
              <div class="muted" style="padding:4px 6px">CHANNELS</div>
              {ch_html}
              <div class="muted" style="padding:8px 6px 4px">DIRECT MESSAGES</div>
              {dm_html}
            </div>
            <div class="main">
              <div style="display:flex;justify-content:space-between;align-items:center">
                <strong>{html.escape(channels[active_ch])}</strong>
                <button class="btn" data-mantis="1" data-type="button" data-label="Add Bookmark" data-tags="navigation">+ Bookmark</button>
              </div>
              <div style="flex:1;display:flex;flex-direction:column;gap:10px;padding-top:6px">
                <div><strong>{html.escape(dm_people[0])}</strong> <span class="muted">11:42 AM</span><p>Deployment pipeline passed all canary checks.</p></div>
                <div><strong>{html.escape(dm_people[1])}</strong> <span class="muted">11:45 AM</span><p>Can you export the latency table before standup?</p></div>
              </div>
              <div style="display:flex;gap:8px">
                <input class="input" placeholder="Message {html.escape(channels[active_ch])}" data-mantis="1" data-type="input" data-label="message composer" data-tags="form_field" />
                <button class="btn primary" data-mantis="1" data-type="button" data-label="Send Message" data-tags="navigation">Send</button>
              </div>
            </div>
          </div>
        </div>
        """

    elif archetype == "system_settings":
        sections = ("Wi-Fi", "Bluetooth", "Network", "Appearance", "Sound", "Notifications", "Privacy & Security")
        active_sec = rng.randrange(len(sections))
        nav_html = "".join(
            f"""<button class="nav-item {'active' if i == active_sec else ''}" data-mantis="1" data-type="text" data-label="{sec} settings" data-tags="navigation">{sec}</button>"""
            for i, sec in enumerate(sections)
        )
        toggles = (
            ("Wi-Fi", True),
            ("Bluetooth", True),
            ("Dark Mode Appearance", dark_mode),
            ("Do Not Disturb", False),
            ("Play Sound Effects", True),
        )
        toggle_rows = "".join(
            f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid rgba(128,128,128,0.2)">
              <span>{lbl}</span>
              <button class="switch {'on' if on else ''}" data-mantis="1" data-type="checkbox" data-label="toggle {lbl}" data-tags="settings,micro_target"></button>
            </div>"""
            for lbl, on in toggles
        )
        body_html = f"""
        <div class="window">
          <div class="titlebar">
            {title_dots}
            <strong>System Settings</strong>
            <input class="input" style="max-width:210px" placeholder="Search settings" data-mantis="1" data-type="input" data-label="Search settings" data-tags="settings" />
          </div>
          <div class="body">
            <div class="sidebar">{nav_html}</div>
            <div class="main">
              <h3 style="font-size:15px">{sections[active_sec]}</h3>
              {toggle_rows}
              <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px">
                <span>Output Volume</span>
                <input type="range" min="0" max="100" value="65" style="width:180px" data-mantis="1" data-type="other" data-label="Output Volume slider" data-tags="settings" />
              </div>
            </div>
          </div>
        </div>
        """

    else:  # finder_modal
        file_rows = "".join(
            f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:6px 8px;border-bottom:1px solid rgba(128,128,128,0.18)">
              <button class="nav-item" style="padding:2px 4px" data-mantis="1" data-type="text" data-label="file {html.escape(fname)}" data-tags="navigation">{html.escape(fname)}</button>
              <button class="btn" style="padding:2px 8px;font-size:11px" data-mantis="1" data-type="button" data-label="Copy link for {html.escape(fname)}" data-tags="disambiguation">Copy URL</button>
            </div>"""
            for fname in items
        )
        modal_html = ""
        if has_modal:
            modal_html = """
            <div class="modal-backdrop">
              <div class="modal-card">
                <div style="display:flex;justify-content:space-between;align-items:center">
                  <strong>Quick Action Notice</strong>
                  <button class="icon-btn" data-mantis="1" data-type="icon" data-label="close this popup" data-tags="modal_overlay,icon_only">✕</button>
                </div>
                <p class="muted">Confirm before syncing repository artifacts to local disk.</p>
                <div style="display:flex;justify-content:flex-end;gap:8px">
                  <button class="btn" data-mantis="1" data-type="button" data-label="Dismiss popup" data-tags="modal_overlay">Cancel</button>
                  <button class="btn primary" data-mantis="1" data-type="button" data-label="Continue sync" data-tags="modal_overlay">Continue</button>
                </div>
              </div>
            </div>
            """
        body_html = f"""
        <div class="window">
          <div class="titlebar">
            {title_dots}
            <div style="display:flex;gap:6px">
              <button class="btn" data-mantis="1" data-type="button" data-label="Star this repository" data-tags="navigation">★ Star</button>
              <button class="btn primary" data-mantis="1" data-type="button" data-label="Copy clone URL" data-tags="navigation">Clone URL</button>
            </div>
            <div style="display:flex;gap:6px">
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="new folder" data-tags="icon_only">📁</button>
              <button class="icon-btn" data-mantis="1" data-type="icon" data-label="toggle grid view" data-tags="icon_only">⊞</button>
            </div>
          </div>
          <div class="body">
            <div class="main">
              <div style="display:flex;justify-content:space-between;align-items:center">
                <strong>Documents / Workspace</strong>
                <input class="input" style="max-width:220px" placeholder="Filter files..." data-mantis="1" data-type="input" data-label="Filter files" data-tags="navigation" />
              </div>
              <div style="flex:1;overflow:hidden">{file_rows}</div>
            </div>
            {modal_html}
          </div>
        </div>
        """

    full_html = f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body_html}</body></html>"
    return full_html, SynthTargetSpec(archetype=archetype, dark_mode=dark_mode, has_modal=has_modal)


_EXTRACT_VISIBLE_TARGETS_JS = """
() => {
  const nodes = Array.from(document.querySelectorAll('[data-mantis="1"]'));
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const results = [];
  for (const el of nodes) {
    const rect = el.getBoundingClientRect();
    if (rect.width < 4 || rect.height < 4) continue;
    if (rect.right <= 0 || rect.bottom <= 0 || rect.left >= vw || rect.top >= vh) continue;
    const cx = Math.min(vw - 1, Math.max(0, rect.left + rect.width / 2));
    const cy = Math.min(vh - 1, Math.max(0, rect.top + rect.height / 2));
    // Verify z-order visibility: top-most element at center must be `el` or inside `el`
    const topEl = document.elementFromPoint(cx, cy);
    if (!topEl || (topEl !== el && !el.contains(topEl) && !topEl.contains(el))) continue;
    results.push({
      label: el.getAttribute('data-label') || el.textContent.trim(),
      element_type: el.getAttribute('data-type') || 'other',
      tags: (el.getAttribute('data-tags') || '').split(',').filter(Boolean),
      x1: rect.left,
      y1: rect.top,
      x2: rect.right,
      y2: rect.bottom,
    });
  }
  return results;
}
"""


def generate_playwright_records(
    *,
    num_records: int,
    split: str = "train",
    seed_start: int | None = None,
    viewport_width: int = 960,
    viewport_height: int = 600,
    device_scale_factor: int = 2,
    max_width: int | None = 640,
    max_height: int | None = 400,
    archetypes: Sequence[str] = ARCHETYPES,
    max_targets_per_screen: int = 5,
    source_name: str = "playwright_synth",
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
    zoom_crop_ratio: float = 0.0,
) -> list[GroundingRecord]:
    """Generate pixel-accurate, occlusion-verified synthetic UI grounding records via Chromium."""
    is_eval = split.startswith("eval")
    if seed_start is None:
        seed_start = EVAL_SEED_RANGE[0] if is_eval else TRAIN_SEED_RANGE[0]
    if is_eval and not (EVAL_SEED_RANGE[0] <= seed_start <= EVAL_SEED_RANGE[1]):
        raise ValueError(f"Eval seeds must stay inside {EVAL_SEED_RANGE} to preserve train/eval firewall")
    if not is_eval and (EVAL_SEED_RANGE[0] <= seed_start <= EVAL_SEED_RANGE[1]):
        raise ValueError(f"Train seeds cannot use reserved eval seed range {EVAL_SEED_RANGE}")

    from playwright.sync_api import sync_playwright

    exec_path = discover_chromium_executable()
    records: list[GroundingRecord] = []
    screen_idx = 0

    with sync_playwright() as p:
        launch_kwargs: dict[str, object] = {"headless": True}
        if exec_path is not None:
            launch_kwargs["executable_path"] = exec_path
        browser = p.chromium.launch(**launch_kwargs)
        try:
            context = browser.new_context(
                viewport={"width": viewport_width, "height": viewport_height},
                device_scale_factor=device_scale_factor,
            )
            page = context.new_page()

            while len(records) < num_records:
                seed = seed_start + screen_idx
                rng = random.Random(seed)
                archetype = archetypes[screen_idx % len(archetypes)]
                page_html, spec = _render_archetype_html(archetype, rng, is_eval=is_eval)

                page.set_content(page_html, wait_until="load")
                raw_targets = page.evaluate(_EXTRACT_VISIBLE_TARGETS_JS)
                if not raw_targets:
                    screen_idx += 1
                    continue

                shot_bytes = page.screenshot(type="png")
                img = decode_pil_image(shot_bytes)

                # Compute resized image + hashes once for all targets on this screen
                stub = GroundingRecord(
                    sample_id="stub",
                    source=source_name,
                    split=split,
                    width=img.width,
                    height=img.height,
                    instruction="stub",
                    raw_label="stub",
                    bbox_norm=(0.0, 0.0, 1.0, 1.0),
                    point_norm=(0.5, 0.5),
                )
                img_template = finalize_record_with_image(
                    stub,
                    img,
                    max_width=max_width,
                    max_height=max_height,
                    image_store_dir=image_store_dir,
                    image_path_base=image_path_base,
                )

                rng.shuffle(raw_targets)
                picked = raw_targets[: min(max_targets_per_screen, num_records - len(records))]
                for t_idx, target in enumerate(picked):
                    if len(records) >= num_records:
                        break
                    # DOM rects are in CSS pixels (viewport_width x viewport_height), invariant to DPR=2!
                    bbox_norm = xyxy_px_to_norm(
                        float(target["x1"]),
                        float(target["y1"]),
                        float(target["x2"]),
                        float(target["y2"]),
                        viewport_width,
                        viewport_height,
                    )
                    el_type = str(target["element_type"])
                    raw_label = str(target["label"])
                    sid = f"{source_name}_{split}_{seed}_{t_idx:02d}"
                    instruction = deterministic_paraphrase(
                        raw_label, element_type=el_type, seed_key=sid
                    )
                    tags = list(target.get("tags") or [])
                    if spec.dark_mode:
                        tags.append("dark_mode")
                    if spec.has_modal:
                        tags.append("modal_present")

                    rec = GroundingRecord(
                        sample_id=sid,
                        source=source_name,
                        split=split,
                        width=img_template.width,
                        height=img_template.height,
                        instruction=instruction,
                        raw_label=raw_label,
                        bbox_norm=bbox_norm,
                        point_norm=(
                            (bbox_norm[0] + bbox_norm[2]) * 0.5,
                            (bbox_norm[1] + bbox_norm[3]) * 0.5,
                        ),
                        element_type=el_type,
                        app_or_domain=archetype,
                        tags=tuple(dict.fromkeys(tags)),
                        image_sha256=img_template.image_sha256,
                        image_dhash=img_template.image_dhash,
                        image_path=img_template.image_path,
                        image_bytes=img_template.image_bytes,
                    )
                    cleaned, _ = validate_and_clean_record(
                        rec, config=HygieneConfig(scrub_pii=not is_eval)
                    )
                    if cleaned is not None:
                        records.append(cleaned)
                        if not is_eval and zoom_crop_ratio > 0.0 and len(records) < num_records and rng.random() < zoom_crop_ratio:
                            from mantis.data.zoom_crop import generate_zoom_crop_sample

                            z = generate_zoom_crop_sample(img, cleaned, rng=rng)
                            if z is not None:
                                z_img, z_rec = z
                                records.append(
                                    finalize_record_with_image(
                                        z_rec,
                                        z_img,
                                        max_width=None,
                                        max_height=None,
                                        image_store_dir=image_store_dir,
                                        image_path_base=image_path_base,
                                    )
                                )

                screen_idx += 1
        finally:
            browser.close()

    return records
