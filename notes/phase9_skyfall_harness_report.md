# Phase 9 — Skyfall-Inspired Instant-Feel Harness Report (0 Colab Credits)

- **Branch:** `phase-9/speculative-prefill-and-ax-upgrades` (100% local M4 Air MLX + macOS runner work · **`0.00 CUs`** spent)
- **Model Verified:** `artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit` (`0.816 GB` active weights · `1.306 GB` peak MLX — zero memory regression)
- **Raw Verification Data:** [phase9_skyfall_harness_mlx.json](../benchmarks/results/phase9_skyfall_harness_mlx.json)
- **Unit & Integration Tests:** **`83 passed, 1 skipped in 16.84s`** (`.venv/bin/pytest -q`, including 11 new Phase 9 tests in [test_phase9_skyfall_harness.py](../tests/test_phase9_skyfall_harness.py))

---

## 1. Executive Summary (Phase 8 → Phase 9 on Real M4 Air MLX `6-bit`)

Applying the highest-leverage zero-credit architectural lessons from Skyfall ([skyfall_learnings_and_roadmap.md](skyfall_learnings_and_roadmap.md)) directly onto Mantis v3 cut post-speech visual click latency by **`3.82×`**, slashed repeated AX tree walks by **`1,883×`**, eliminated the `50 ms` pill-hide sleep via `NSWindowSharingNone`, added closed-menu `AXMenuBar` invocation + zero-dependency native Apple Vision OCR (`8.3 ms`), and added spoken self-correction + contextual in-page search — all while keeping **`0.000 px`** coordinate drift and **`1.306 GB`** peak MLX RAM across macOS 14–27+:

| Metric (M4 Air, `mantis-v3-qwen3.5-0.8b-6bit`) | Phase 8 Baseline | **Phase 9 Skyfall Harness** | Delta / Speedup |
| :--- | :---: | :---: | :---: |
| **Post-Release Voice → Visual Click E2E p50** *(Whisper + Quartz + Mantis on `2940×1912` Retina)* | `399.35 ms` *(incl. `50 ms` pill sleep)* | **`104.50 ms`** *(`63.3 ms` STT + `41.2 ms` cap+Mantis)* | **`3.82×` faster (`-294.9 ms`)** |
| **Live Retina Quartz + Mantis Pointer p50** *(cold vs. speculatively prewarmed)* | `286.05 ms` | **`41.20 ms`** *(`min 35.99 ms`, zero resize on hit)* | **`6.94×` faster** |
| **Mantis v3 Pointer (`1280×800`) Fresh vs. Prewarmed p50** | `262.58 ms` | **`19.52 ms`** *(`p95 21.41 ms`, `0.000 px` drift)* | **`13.5×` faster** |
| **Prewarm No-Op Check (already warm screen)** | — | **`2.38 ms`** *(`min 1.37 ms`)* | Adaptive-stride signature skips `LANCZOS` |
| **Live `AXObserver` Tree Walk (`Antigravity`, 83 elements)** | `188.26 ms` *(cold walk every click)* | **`0.10 ms`** *(`p95 0.17 ms`)* | **`1,883×` faster** |
| **Closed `AXMenuBar` Lookup (`Antigravity`, 85 leaf items)** | Not supported | **`9.23 ms` cold / `0.00 ms` cached** | Direct `AXPress` without opening menus |
| **Native Apple `Vision.framework` OCR (`1280×800` / cached)** | Not supported | **`8.29 ms` warm / `0.45 ms` cached** (`4/4` = `100%`) | `28.45 ms` on full `2940×1912` Retina |
| **Peak MLX Memory (`weights_active` / `peak_mlx`)** | `0.816 GB` / `1.306 GB` | **`0.816 GB` / `1.306 GB`** | **`+0.000 GB`** |

*Note on voice OS / AX / closed-menu commands:* When a voice command resolves via `RulePlanner`, the `AXObserver`-cached tree (`0.10 ms`), or a cached closed menu (`0.00 ms`), total post-release latency is simply **Whisper STT (`63.3 ms`) + `<1 ms` execution ≈ `64 ms`**.

---

## 2. Pillar-by-Pillar Breakdown & Engineering Details

### Pillar 1: Speculative Pre-Warm While Speaking, Zero-Resize Cache Hit & `NSWindowSharingNone`
- **`MantisMLXPointer.prewarm_frame(image)` (`mantis/mlx/runtime.py`):**
  - Encodes the image and static prompt prefix (`[system + <|vision_start|> + 240 visual tokens + <|vision_end|> + static_prefix]`) via `encode_prefix_only()` and populates `_LLMPrefixCache` **while the user is still holding `Right ⌥`** (`~245.9 ms` runs on GPU while `sounddevice` records audio on CPU).
  - Serialized cleanly via a shared `threading.RLock` (`mlx_lock`) passed into both `MantisMLXPointer` and `menubar_app.py`'s Whisper `transcribe()` call so fast key taps never race Metal GPU buffers.
  - **Key benchmark-driven optimization:** Initial M4 profiling exposed a **`~19.3 ms` Pillow `LANCZOS` resize** running *before* checking `_prefix_cache` on `2940×1912` Retina captures. Switching `compute_frame_signature()` to an adaptive-stride thumbnail (~160 px wide, `1.4 ms` directly on raw Retina pixels) and running the fuzzy prefix check *before* `resize_image_for_mantis()` cut `prewarm_noop_ms` from `15.71 ms → 2.38 ms` and live prewarmed Quartz+Mantis E2E from `60.80 ms → 41.20 ms` — with **`0.000 px` mean / `0.000 px` max coordinate drift** vs. fresh uncached inference!
- **`NSWindowSharingNone` & `SpeculativePrewarmCoordinator` (`mantis/runner/menubar_app.py`):**
  - `apply_screenshot_exclusion()` sets `NSWindowSharingNone` (`0`) on `_voice_pill`, `_reticle_panel`, and `_text_pill` so macOS Quartz automatically excludes Mantis's UI from screenshots — eliminating the old `hideVoicePill_` + `time.sleep(0.05)` (`50 ms`) delay and keeping speculative captures clean while the `"Listening..."` pill is visible.
  - Triggered on both `handleVoiceStart_` (`Right ⌥`) and `toggleTextPill_` (`Cmd+Shift+M`), warming both the live AX cache and Mantis KV-prefix before the command completes.

### Pillar 2: `AXObserver`-Backed Live Cache & Closed-Menu `AXMenuBar` Execution (`mantis/runner/ax_grounding.py`, `executor.py`)
- **`LiveAXCache` + `_MacOSAXObserverWorker`:**
  - Dedicated lightweight `CFRunLoop` daemon thread attaches a native `AXObserver` (`@objc.callbackFor(ApplicationServices.AXObserverCreate)`) to the frontmost app's PID across 8 UI mutation notifications (`AXFocusedWindowChanged`, `AXWindowCreated`, `AXUIElementDestroyed`, `AXValueChanged`, `AXLayoutChanged`, `AXTitleChanged`, `AXSelectedChildrenChanged`, `AXMenuClosed`), holding strong Python references to prevent PyObjC GC of the callback closure.
  - Combines observer invalidation with a `<0.5 ms` focused-window title/frame check, explicit post-action invalidation in `MantisEverydayRunner` after every live mutation, and bounded safety TTLs (`3.0 s` elements / `8.0 s` menus).
  - Real Electron app (`Antigravity`, 83 elements): **`188.26 ms` cold → `0.10 ms` cached (`1,883×` speedup)**.
- **Closed-Menu `AXMenuBar` Grounding & `AXPress`:**
  - Walks the frontmost app's `AXMenuBar` (skipping the Apple menu) up to 3 levels deep and matches actionable leaf menu items without opening menus (e.g., `"export as PDF"` → `"File > Export > Export as PDF…"`).
  - Includes a single-word safety guard (`_AMBIGUOUS_SINGLE_WORD_MENU_LABELS`) so bare `"click Save"` never hijacks an in-page Save button unless the user names the menu (`"File > Save"` or `"Save menu item"`), skips disabled/ambiguous items, and enforces `is_destructive_text()` confirmation gating (e.g., `"Empty Trash…"` pauses for confirmation).

### Pillar 3: Zero-Dependency Native Apple `Vision.framework` OCR Bridge (`mantis/runner/ocr_grounding.py`, `executor.py`)
- Loads `/System/Library/Frameworks/Vision.framework` dynamically via `Foundation.NSBundle` + `objc.lookUpClass("VNImageRequestHandler" / "VNRecognizeTextRequest")` directly on an in-memory Quartz `CGImage` — **zero extra pip dependencies**.
- Sits cleanly as **Layer 1.75** between AX miss and Mantis v3 MLX (sharing the already-captured Quartz screenshot):
  - Converts Vision's bottom-left rect cleanly to top-left normalized `[0, 1]` coordinates (`vision_rect_to_top_left_norm`).
  - Immediately defers icon, shape, ordinal, spatial, and input-field (`prefer_input=True`) queries straight to Mantis v3 MLX.
  - Flags spatially distinct duplicate text matches (`ambiguous=True`) so Mantis v3 disambiguates visually, and triggers the existing Phase 7 closed-loop `fallback:mlx_visual` retry if a live OCR click doesn't change the UI.
  - Includes `OCRFrameCache` (fuzzy `FrameSignature` LRU): **`8.29 ms` warm / `0.45 ms` cached** on `1280×800` (`4/4` = `100%` click accuracy), **`28.45 ms`** on `2940×1912` Retina.

### Pillar 4: Spoken Self-Correction & Contextual In-Page Search (`mantis/runner/planner.py`, `executor.py`)
- **`normalize_spoken_intent()`:** Strips conversational fillers (`"okay, um, ..."`, trailing `"please / thanks"`) and resolves spoken self-corrections (`"open Safari, actually open Notes"` → `"open Notes"`, `"open Chrome, I mean Slack"` → `"open Slack"` with verb inheritance, `"click Save, no wait, Cancel"` → `"click Cancel"`), while preserving quoted / dictation `type` payloads intact (`type "I actually like this"`).
- **Contextual `"search for <query>"` (`ActionStep(kind="contextual_search")`):**
  - Explicit `"google <query>"` / `"search google for <query>"` still opens a new browser search tab (`browser:web_search`).
  - Generic `"search for pizza ovens"` checks `find_contextual_search_field()` first — clicking and typing into an in-page web search box (`AXWebArea`) or native app `AXSearchField` (Finder, Notes, Settings) while ignoring browser address/omnibox bars, and falling back cleanly to `Cmd+T` web search on pages with no search field.

---

## 3. Verification Commands Run

```bash
# Full unit & integration test suite (Phases 1-9, including real Mantis v3 MLX prewarm + macOS Vision OCR)
.venv/bin/pytest -q
# -> 83 passed, 1 skipped in 16.84s

# Real M4 Air Phase 9 benchmark suite
.venv/bin/python scripts/phase9_benchmark_skyfall_harness.py \
  --bundle artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit \
  --out benchmarks/results/phase9_skyfall_harness_mlx.json \
  --runs 10
```
