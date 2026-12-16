"""Phase 6A tests: Hybrid Layer 1.5 AXUIElement + Layer 2 Mantis MLX visual grounding."""

from __future__ import annotations

from PIL import Image

from mantis.mlx.runtime import CoarseToFineConfig, PointerClickResult
from mantis.runner.ax_grounding import AXMatchResult, LiveAXElement, match_ax_element
from mantis.runner.executor import MantisEverydayRunner
from mantis.runner.macos_os import DryRunMacOSBackend


def _sample_chrome_serp_elements() -> list[LiveAXElement]:
    """Realistic snapshot mirroring a live macOS Google Chrome Google Search window."""
    return [
        # Browser chrome tabs
        LiveAXElement("AXRadioButton", "AXTabButton", "Reddit", "", (120.0, 34.0, 180.0, 40.0), False, False),
        LiveAXElement("AXRadioButton", "AXTabButton", "YouTube Music", "", (310.0, 34.0, 180.0, 40.0), False, False),
        LiveAXElement("AXRadioButton", "AXTabButton", "Google Search", "", (500.0, 34.0, 180.0, 40.0), False, False),
        # Browser toolbar
        LiveAXElement("AXButton", "", "Back", "", (12.0, 82.0, 28.0, 28.0), False, False),
        LiveAXElement("AXButton", "", "Reload", "", (80.0, 82.0, 28.0, 28.0), False, False),
        LiveAXElement("AXTextField", "", "Address and search bar", "", (158.0, 85.0, 1061.0, 24.0), False, False),
        # In-page Google SERP elements
        LiveAXElement("AXTextArea", "", "Search", "", (186.0, 182.0, 702.0, 50.0), True, False),
        LiveAXElement("AXLink", "", "Skip to main content", "", (11.0, 213.0, 110.0, 44.0), True, False),
        LiveAXElement("AXLink", "", "Accessibility help", "", (11.0, 213.0, 110.0, 44.0), True, False),
        LiveAXElement("AXLink", "", "Go to Google Home", "", (19.0, 192.0, 26.0, 29.0), True, False),
        LiveAXElement("AXLink", "", "Images", "", (289.0, 243.0, 70.0, 48.0), True, False),
        LiveAXElement("AXLink", "", "Videos", "", (359.0, 243.0, 67.0, 48.0), True, False),
        # Actual search result heading links
        LiveAXElement("AXLink", "", "Devices - everyday | Habit tracker", "", (185.0, 321.0, 330.0, 71.0), True, True),
        LiveAXElement("AXLink", "", "Everyday - App Store Apple", "", (185.0, 610.0, 251.0, 43.0), True, True),
        # Off-screen zero-height link (must be ignored)
        LiveAXElement("AXLink", "", "Page 2", "", (403.0, 956.0, 21.0, 0.0), True, False),
    ]


def test_ax_ordinal_links_pick_real_search_results_skipping_boilerplate() -> None:
    elems = _sample_chrome_serp_elements()

    m1 = match_ax_element(elems, "Click on the first link.")
    assert m1 is not None
    assert m1.strategy == "ordinal_link"
    assert m1.element.label == "Devices - everyday | Habit tracker"
    assert m1.x_pt == 350.0 and m1.y_pt == 356.5

    m2 = match_ax_element(elems, "open the second result")
    assert m2 is not None
    assert m2.element.label == "Everyday - App Store Apple"

    m_last = match_ax_element(elems, "click the last link")
    assert m_last is not None
    assert m_last.element.label == "Everyday - App Store Apple"


def test_ax_searchbar_vs_address_bar_disambiguation() -> None:
    elems = _sample_chrome_serp_elements()

    m_search = match_ax_element(elems, "searchbar", prefer_input=True)
    assert m_search is not None
    assert m_search.strategy == "search_input"
    assert m_search.element.role == "AXTextArea"
    assert m_search.x_pt == 537.0 and m_search.y_pt == 207.0

    m_addr = match_ax_element(elems, "address bar", prefer_input=True)
    assert m_addr is not None
    assert m_addr.strategy == "address_bar"
    assert m_addr.element.label == "Address and search bar"


def test_ax_tab_switching_and_label_matching_and_visual_fallback() -> None:
    elems = _sample_chrome_serp_elements()

    m_tab = match_ax_element(elems, "switch to YouTube Music tab")
    assert m_tab is not None
    assert m_tab.strategy == "tab_name"
    assert m_tab.element.label == "YouTube Music"

    m_ord_tab = match_ax_element(elems, "second tab")
    assert m_ord_tab is not None
    assert m_ord_tab.strategy == "ordinal_tab"
    assert m_ord_tab.element.label == "YouTube Music"

    m_reload = match_ax_element(elems, "Click Reload")
    assert m_reload is not None
    assert m_reload.element.label == "Reload"

    # Unlabeled/absent element must return None to trigger Mantis MLX visual fallback
    assert match_ax_element(elems, "Click Export CSV") is None


class _CountingVisualPointer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def predict(
        self,
        image: Image.Image,
        instruction: str,
        *,
        coord_mode: str = "local",
        local_window_radius: int | None = None,
        coarse_to_fine: CoarseToFineConfig | str | None = None,
    ) -> PointerClickResult:
        self.calls.append(instruction)
        return PointerClickResult(
            x_norm=0.5,
            y_norm=0.5,
            x_px=320.0,
            y_px=192.0,
            image_size=image.size,
            coord_mode="local",
            peak_prob=0.80,
            window_prob=0.92,
            entropy=0.70,
            num_visual_tokens=240,
            visual_grid=(12, 20),
            timings_ms={"total_ms": 240.0},
        )


def test_hybrid_runner_uses_ax_first_and_falls_back_to_visual_pointer() -> None:
    elems = _sample_chrome_serp_elements()
    pointer = _CountingVisualPointer()
    backend = DryRunMacOSBackend(frontmost_app="Google Chrome")

    runner = MantisEverydayRunner(
        pointer=pointer,
        os_backend=backend,
        use_ax_grounding=True,
        ax_resolver=lambda target, pref_in: match_ax_element(elems, target, prefer_input=pref_in),
    )

    # 1. "Can you type John in the search?" -> AX hits Google searchbox (0 visual calls!) + Cmd+A + types John
    rep1 = runner.run_task("Can you type John in the search?", dry_run=True)
    assert rep1.succeeded
    assert pointer.calls == []
    assert rep1.steps[0].grounding_source == "ax:search_input"
    assert rep1.steps[0].click_xy_pt == (537.0, 207.0)
    assert any(a == {"kind": "hotkey", "keys": ["cmd", "a"]} for a in backend.actions)
    assert any(a == {"kind": "type_text", "text": "John"} for a in backend.actions)

    # 2. "Click on the first link." -> AX hits #1 search result heading link (0 visual calls!)
    rep2 = runner.run_task("Click on the first link.", dry_run=True)
    assert rep2.succeeded
    assert pointer.calls == []
    assert rep2.steps[0].grounding_source == "ax:ordinal_link"
    assert rep2.steps[0].click_xy_pt == (350.0, 356.5)

    # 3. "Click Export CSV" -> AX returns None -> falls back seamlessly to Mantis MLX visual pointer!
    rep3 = runner.run_task("Click Export CSV", dry_run=True)
    assert rep3.succeeded
    assert pointer.calls == ["Click Export CSV"]
    assert rep3.steps[0].grounding_source == "mlx_visual"
