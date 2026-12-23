# Skyfall Learnings & Post-Phase 8 Roadmap for Mantis

> **Context:** In Dec 2026, Kamil Pyć open-sourced **[Skyfall](https://github.com/PycKamil/skyfall)** (`Swift 6` + nightly `LiteRT-LM` / Apple Core AI + fine-tuned [`gemma-4-E2B-skyfall-coreai`](https://huggingface.co/KamilPyc/gemma-4-E2B-skyfall-coreai)), a 100% local macOS computer-use agent running text routing on the Apple Neural Engine (ANE). This doc separates the real architectural wins from the viral tweet hype, maps the highest-impact upgrades straight onto **Mantis v3** (zero rewrite, universal Apple Silicon macOS 15/26/27+ support), and sets an honest phased roadmap for **Phases 9–12**.

---

## 1. Reality Check: Mantis v3 Today vs. Skyfall

Looking past the demo video into Skyfall's actual codebase (`Cascade.swift`, `bench/results/RESULTS.md`, and HF model card) reveals a surprising split: **Mantis v3 is already ~4.5× faster and ~2.5× lighter than Skyfall on visual click grounding**, while Skyfall wins on **semantic AX-tree routing, closed-loop execution, speculative pre-work while speaking, and native Swift UX**.

| Dimension | **Mantis v3 (Today, M4 Air MLX `6-bit`)** | **Skyfall (Repo + HF Card, M4 Pro)** | Takeaway |
| :--- | :--- | :--- | :--- |
| **Visual click (icon / non-AX)** | **`254 ms` fresh / `15.5 ms` cached** (`36.4 ms` live E2E), `95.0%` Everyday 100 ([phase8_mantis_v3_report.md](phase8_mantis_v3_report.md)) | **`1,154 ms` p50** (`381 ms` exact-hash cached) — vision still runs on **GPU**, autoregressive `0–1000` coords | **Keep Mantis v3 untouched** — huge existing moat |
| **Footprint** | **`0.82 GB` weights / `1.31 GB` peak MLX** (+ `0.15 GB` Whisper) | **`3.0–3.2 GB`** Gemma 4 E2B Core AI (+ `~0.5 GB` Parakeet) | Mantis stays inside `<1.5–2.0 GB` all-day budget |
| **OS / User Reach** | **All Apple Silicon Macs (macOS 14–27+)** via stable MLX | **Requires macOS 27+ (Sept 2026)** + nightly `LiteRT-LM` dev builds | MLX keeps Mantis usable by everyone today |
| **Semantic AX routing & reasoning** | Regex `RulePlanner` + fuzzy string `ax_grounding.py` (optional blind `4B` JSON planner) | Fine-tuned 2B **1-token logprob** AX Router (`8` routes) + Element Picker (`A..z / none`) + Verify (`98–100%` UiPad test, `~220–290 ms`) | **Biggest real capability gap in Mantis** |
| **Multi-step loop** | Open-loop (plans all steps upfront, post-click pixel-diff retry) | **Closed-loop** (`observe → act → settle → re-plan` after every step) | **High-impact upgrade for real tasks** |
| **Perceived voice speed** | Captures screen & prefills *after* releasing `Right ⌥` (+ `50 ms` pill-hide sleep) | Walks AX + prefills prompts *while speaking*; speculates at speech pause; `NSWindowSharingNone` | **Instant `0-CU` win for Mantis (`~80 ms` E2E)** |
| **Zero-ML macOS tricks** | Live AX walk (`30–70 ms`), `AXEnhancedUserInterface`, Quartz capture (`<10 ms`) | `AXObserver` cache (`37 ms → 0 ms`), **closed-menu AX**, **Apple Vision OCR**, spoken self-corrections | **High-leverage, zero-credit wins** |
| **UX & Trust** | Invisible menu bar + bottom pill + click/destructive reticle + `Esc`/mouse abort | SwiftUI pill + floating answer/step card, labeled cursor tag (`type "pizza ovens"`), per-app allow policies, `--mcp` bridge | Most of this translates cleanly to AppKit/PyObjC |

---

## 2. Highest-Impact Learnings Ranked by ROI

### Impact #1 — Speculative Capture + KV-Prefix Prefill While Speaking (`0 CUs`)
- **What Skyfall does:** Starts reading the screen and warming model prefixes the instant the user starts speaking.
- **Why this is *even stronger* in Mantis:** Phase 7 ([phase7_skydive_harness_report.md](phase7_skydive_harness_report.md)) already built fuzzy-frame + Qwen3.5 KV-prefix caching in `mantis/mlx/runtime.py`, dropping visual grounding from `254 ms` → **`15.5 ms`**. Today, `menubar_app.py` wastes the entire `1–3 s` hold-to-talk window doing nothing, then sleeps `50 ms` hiding the pill before capturing.
- **The Mantis play:**
  1. Set `NSWindowSharingNone` on Mantis's floating pill/reticle panels → macOS automatically omits them from Quartz screenshots (**eliminates the `50 ms` hide-and-sleep hack**).
  2. On `handleVoiceStart_` (and `toggleTextPill_`), spawn a background pre-warm job while `sounddevice` records audio on CPU (**zero GPU contention** because Whisper hasn't started yet): capture Quartz frame + refresh AX tree + prefill Mantis's `254 ms` visual+LLM KV-prefix.
  3. On `handleVoiceStop_` (`Right ⌥` release): run Whisper (`~65 ms`) → hit Mantis's warm **`15.5 ms` suffix cache** (or `0 ms` cached AX/rule) → inject click (`<1 ms`).
  - **Result:** **~80–95 ms post-speech E2E latency even for pure visual icon clicks** — matching Skyfall's `82 ms` headline on macOS 26/27 without touching the NPU.

### Impact #2 — Zero-ML macOS Speed & Coverage Boosters (`0 CUs`)
Four small deterministic upgrades from Skyfall that remove whole failure modes without spending a single GPU cycle:
1. **`AXObserver`-backed AX tree cache (`30–70 ms → <1 ms`):** Watch `AXFocusedWindowChanged`, `AXWindowCreated`, `AXUIElementDestroyed`, `AXValueChanged`, `AXLayoutChanged`, and `NSWorkspaceDidActivateApplicationNotification` on the frontmost app; serve the cached element list in `~0 ms` when the UI hasn't changed.
2. **Closed-menu AX invocation:** Walk the frontmost app's `AXMenuBar` items (works without visually opening menus!) so commands like `"export as PDF"`, `"new incognito window"`, or `"sort by date"` execute directly via `AXPress` in `<15 ms` with 100% precision.
3. **Apple Vision OCR bridge (`VNRecognizeTextRequest`):** When the AX tree misses (canvas apps, web apps with broken ARIA, games, PDF viewers, remote desktops), run fast native Vision OCR before falling back to Mantis visual grounding. If a single text box uniquely matches the target phrase, click its exact bounding box; otherwise pass cleanly to Mantis v3.
4. **Spoken self-correction & filler normalization:** Clean real speech before routing (`"open Safari, actually open Notes"` → `"open Notes"`, strip leading `"um / uh / okay"`), plus contextual `"search for X"` awareness (use the current window's search field if one exists instead of blindly opening a new Google tab).

### Impact #3 — Tiny 1-Token Semantic AX Router/Decider + Closed-Loop Runner (`~10–15 CUs`)
- **The single biggest intelligence gap in Mantis today:** `RulePlanner` only matches hardcoded regexes, and the optional `MLXLocalPlanner` loads a heavy `4B` (`~2.5 GB`) model to emit multi-token JSON *without seeing the screen*.
- **Skyfall's core ML breakthrough (100% portable to MLX!):** Instead of generating verbose JSON plans blindly, show a tiny model the current frontmost app + linearized AX tree (`51` ranked elements labeled `A..Z, a..z`) and **score 1 token via logits/softmax**:
  - **Router (`1` forward pass):** `click | press | type | scroll | open | answer | decline | ask` (abstain/ask below confidence threshold instead of blind-clicking!).
  - **Decide (`1` forward pass on prefilled AX prefix):** Pick element ID `A..z` or `none` (triggers Vision OCR → Mantis v3 visual pointer).
  - **Verify (`1` forward pass, optional):** Confirm ambiguous clicks or check goal completion.
  - **Follow-up / Answer:** Short generation only when needed (text to type, answer to a screen question).
- **Why this fits Mantis's budget cleanly:**
  - Train a **4-bit `Qwen3.5-0.8B` text-only router/decider (`~0.45 GB` weights!)** on the exact same permissive datasets Kamil used: **[`macpaw-research/Screen2AX-Tree`](https://huggingface.co/datasets/macpaw-research/Screen2AX-Tree)** + **[`macpaw-research/UiPad`](https://huggingface.co/datasets/macpaw-research/UiPad)** + Mantis everyday/decline/ask examples + `oasst1` replay (`~18–25k` rows, ~10–15 Colab L4 CUs).
  - Combined weights stay ultra-light: Mantis v3 Pointer (`0.82 GB`) + 0.8B 4-bit Router (`~0.45 GB`) + Whisper (`0.15 GB`) = **`~1.42 GB` total weights** (fits comfortably on a 16 GB M4 Air!).
  - Wire into a **closed-loop executor** (`observe screen → route/decide 1 step → act → wait for UI settle → re-observe → next step`) with duplicate-step detection, `max_steps` cap, and `Esc`/mouse-takeover abort.

### Impact #4 — Skyfall-Grade Trust, UX & Voice Polish (`0 CUs`)
- **Per-app permission policy:** `Allow Once / Always Allow / Just Show Me (Preview)` per frontmost app, plus sensitive-app blocklist (`1Password`, `Keychain`, password/permission prompts).
- **Legible visual feedback:**
  - Compact target-app chip on the bottom pill (`Done · Finder`, `Listening · Chrome`).
  - Floating click **Tag** tooltip right next to the reticle (`type "pizza ovens"`, `click "Forward"`), matching Skyfall's signature visual clarity.
  - Non-focus-stealing answer/step card above the pill for multi-step progress, `ask`/`decline` messages, and screen Q&A answers (`"what does this error say?"`), with Stop/Undo controls.
- **Optional voice upgrade (`sherpa-onnx` Parakeet TDT 0.6B int8 + Silero VAD):** Keep hold-to-talk `Right ⌥` as the default (zero 300 ms VAD silence penalty!), and add optional hands-free / wake-word mode + better proper-noun WER via Parakeet TDT.
- **Local-only MCP bridge (`mantis --mcp`):** Let coding agents (Claude Code, Antigravity, Codex) call `look` / `act` over a local Unix domain socket with strict human approval + sensitive-app blocks.

### Impact #5 (Deferred / Optional) — Thin SwiftUI Shell & macOS 27+ NPU Backend
- Keep Core AI / Apple Neural Engine (`LiteRT-LM`) **strictly opt-in behind `PlannerBackend`** once it leaves nightly alpha and macOS 27 adoption matures.
- Never make macOS 27+ a hard requirement, and **never** replace Mantis v3's `254 ms` MLX visual pointer with Gemma's `1,154 ms` GPU vision fallback.

---

## 3. Guardrails — What NOT to Copy From Skyfall

1. **Do NOT require macOS 27+ or nightly LiteRT Core AI:** Locks out every Mac on macOS 15/26 (including our own dev Air on `26.6.2`) for marginal battery savings on bursty on-demand commands (`~0.1–0.2%` battery/day at 100 clicks/day).
2. **Do NOT replace Mantis v3's `CrossAttentionPointerHead` with autoregressive VLM clicking:** Skyfall's vision stage is `4.5×` slower (`1,154 ms` vs `254 ms`) and `2.5×` larger (`3.0 GB` vs `0.82 GB`).
3. **Do NOT drop hold-to-talk (`Right ⌥`) for VAD-only voice:** Hold-to-talk has zero end-of-speech silence wait (`0 ms` vs `300 ms` VAD timeout) and pairs naturally with speculative prefill.
4. **Do NOT turn this into a 50-file Swift rewrite before the intelligence & speed loop are proven in Python:** Ship Phases 9–11 fast inside `mantis/`; only consider a thin SwiftUI wrapper later if targeting consumer `.dmg` distribution.

---

## 4. Phased Execution Roadmap (Phases 9 → 12)

Each phase ships as **one cohesive branch + PR** following `AGENTS.md` (verify locally before spending Colab CUs, no direct commits to `main`).

### Phase 9 — Instant-Feel Harness: Speculative Prefill, `AXObserver`, Closed Menus & OCR
- **Branch:** `phase-9/speculative-prefill-and-ax-upgrades`
- **Colab Budget:** **`0 CUs`** (100% local M4 Air)
- **Scope:**
  1. **Zero-sleep panel exclusion (`mantis/runner/menubar_app.py`):** Set `NSWindowSharingNone` on the voice pill, text pill, and reticle panels; remove the `50 ms` hide-and-sleep delay before capture.
  2. **Speculative pre-warm while speaking (`mantis/mlx/runtime.py`, `menubar_app.py`):** Add `MantisMLXPointer.prewarm_frame(image)` (serialized cleanly with Whisper via a single MLX GPU lock) triggered on `handleVoiceStart_` and `toggleTextPill_`, plus parallel AX tree warm-up.
  3. **`AXObserver` live tree cache (`mantis/runner/ax_grounding.py`):** Cache the frontmost app's `LiveAXElement` list per `(pid, window)` and invalidate via macOS `AXObserver` notifications + `NSWorkspace` app-switch observer.
  4. **Closed-menu AX execution (`mantis/runner/ax_grounding.py`, `executor.py`):** Index the frontmost app's `AXMenuBar` leaf items (`enabled=True`) and execute exact/high-confidence menu commands directly via `AXPress` without opening the menu.
  5. **Apple Vision OCR bridge (`mantis/runner/ocr_grounding.py`, `executor.py`):** Add native `Vision.VNRecognizeTextRequest` fallback between AX miss and Mantis v3 visual pointer when an instruction asks to click exact visible on-screen text.
  6. **Speech cleanup & contextual search (`mantis/runner/planner.py`):** Add spoken self-correction normalization (`"X, actually Y"` → `"Y"`, filler stripping) and check for a live search input in the frontmost window before defaulting `"search for X"` to a new browser tab.
- **Definition of Done / Target Numbers (M4 Air):**
  - Post-`Right ⌥`-release E2E visual click latency: **`≤ 95 ms` p50** (down from `~320 ms` — `~65 ms` Whisper + `~15.5 ms` cached Mantis suffix + `<10 ms` overhead).
  - Unchanged-screen AX walk latency: **`< 1 ms`** (down from `30–70 ms`).
  - Zero pill-hide sleep (`0 ms`), full unit test suite passing (`pytest`), plus real M4 benchmark JSON + report.

---

### Phase 10 — Semantic 1-Token AX Router/Decider & Closed-Loop Multi-Step Runner
- **Branch:** `phase-10/semantic-ax-router-and-loop`
- **Colab Budget:** **`~10–15 CUs`** on NVIDIA L4 (`~92.24 CUs` currently available) — gated by a `~1–2 CU` pilot first!
- **Scope:**
  1. **Compact AX serializer & prompt schema (`mantis/runner/ax_serializer.py`):** Format frontmost app + top-51 ranked interactive elements (`A..Z`, `a..z` skipping `n`, plus `none`), preserving role, label, value/toggle state, and row context; reuse the exact KV-prefix across `Router` and `Decide` calls.
  2. **Dataset pipeline (`mantis/data/router_dataset.py`):** Stream & convert Apache-2.0/MIT `Screen2AX-Tree` + `UiPad` (+ UiPad QA + Mantis everyday/decline/ask rows + `oasst1` short replay), keeping UiPad's official test split strictly held out.
  3. **Colab L4 LoRA / SFT training (`scripts/phase10_train_router.py`):** Fine-tune **`Qwen/Qwen3.5-0.8B`** (text-only LoRA merged → `4-bit` MLX export, **`~0.45 GB` weights**) for 1-token `Router` (8 routes), 1-token `Decide` (`A..z / none`), 1-token `Verify` (`yes/no`), and concise `Follow-up / Answer`.
  4. **Single-pass MLX logit scorer (`mantis/mlx/router_runtime.py`):** Prefill screen prefix once per unchanged AX hash, clone/slice suffix, score all candidate token IDs in **1 forward pass** (`softmax` over allowed route/element tokens), abstain/ask below threshold (`0.8` route / `0.9` element).
  5. **Closed-loop executor (`mantis/runner/executor.py`):** Upgrade `run_task` to support step-by-step `observe → route/decide → confirm if risky → act → wait for UI settle → re-observe` (falling back to OCR → **Mantis v3 MLX visual pointer** whenever `Decide` returns `none` or the element isn't in AX).
- **Definition of Done / Target Numbers (M4 Air):**
  - Held-out **UiPad test split**: **`≥ 95%`** Router accuracy, **`≥ 95%`** Decide accuracy (including `none` rejection when target isn't on screen).
  - M4 Air MLX routing/decision latency: **`≤ 120 ms` p50** (and **`< 25 ms`** on prefilled/speculative AX prefix!).
  - Total resident weights (Mantis v3 Pointer `0.82 GB` + 0.8B 4-bit Router `~0.45 GB` + Whisper `0.15 GB`): **`≤ 1.5 GB`** (`≤ 2.0 GB` peak MLX).
  - End-to-end closed-loop execution verified on multi-step local tasks (e.g., in-site search, System Settings toggle with switch-state check, Finder navigation, form fill, screen Q&A, safe decline).

---

### Phase 11 — Skyfall-Grade UX, Trust Policies, Voice & MCP Bridge
- **Branch:** `phase-11/ux-voice-and-mcp`
- **Colab Budget:** **`0 CUs`**
- **Scope:**
  1. **Visual feedback & answer card (`mantis/runner/menubar_app.py`):**
     - Target-app chip on the bottom pill (`Done · Downloads`, `Thinking · Chrome`).
     - Action **Tag** tooltip beside the click reticle (`type "pizza ovens"`, `click "Forward"`).
     - Non-focus-stealing floating card above the pill showing step progress, `ask`/`decline` clarifications, and screen Q&A answers (with `Stop` / `Undo` buttons).
  2. **Per-app permission policy (`mantis/runner/safety.py`, `menubar_app.py`):** `Allow Once`, `Always Allow`, and `Just Show Me` (preview-only) persisted per app bundle ID, plus automatic pause when macOS password/permission prompts appear.
  3. **Optional streaming voice backend (`mantis/runner/voice.py`):** Keep `Right ⌥` Whisper MLX as default; add optional `sherpa-onnx` **Parakeet TDT 0.6B int8 + Silero VAD** mode for hands-free / wake-phrase listening and lower WER on app/UI names.
  4. **Local-only MCP server (`mantis/runner/mcp_server.py`):** Expose `look` and `act` over a local Unix socket (`mantis --mcp`) with mandatory human approval and sensitive-app blocks.
- **Definition of Done:**
  - Full demo flow (Calculator, in-page browser search with labeled tag, Finder offline action, screen Q&A, safe decline, and destructive confirmation) runs smoothly without stealing app focus or appearing in screenshots.

---

### Phase 12 (Optional / Future) — Thin SwiftUI Shell & Pluggable macOS 27+ NPU Backend
- **Trigger:** Only pursue if (a) you want to ship a consumer drag-to-Applications `.dmg` for non-technical users, OR (b) `LiteRT-LM` + Apple Core AI exits nightly alpha and macOS 27 adoption becomes widespread.
- **Architecture (zero rewrite of Mantis core):**
  - **UI:** Thin native SwiftUI menu-bar/pill/card app talking to Mantis's local MLX engine over a private Unix domain socket.
  - **Optional NPU Eco Mode:** Plug a `CoreAIRouterBackend` (e.g., Apache-2.0 `gemma-4-E2B-skyfall` on ANE) behind Phase 10's `RouterBackend` interface on macOS 27+ machines — keeping **Mantis v3 MLX** as the `4.5×` faster visual click grounder for everyone.

---

## 5. Honest Assessment: Can This Roadmap Match or Beat Skyfall's Video?

| Experience Dimension | After Phases 9–10 | After Phase 11 | After Optional Phase 12 |
| :--- | :--- | :--- | :--- |
| **Perceived voice → click speed** | **Beats Skyfall** on visual clicks (`~80–95 ms` vs `1,154 ms`); **matches** on AX/rules | **Beats Skyfall** | **Beats Skyfall** |
| **Clicking messy icons / Electron / web UIs** | **Beats Skyfall decisively** (`254 ms` / `15.5 ms` cached, `95%` Everyday 100) | **Beats Skyfall** | **Beats Skyfall** |
| **Semantic understanding & multi-step flow** | **Matches Skyfall** (`1-token` AX router + closed loop + `decline`/`ask`/`answer`) | **Matches Skyfall** | **Matches Skyfall** |
| **RAM & Mac compatibility** | **Beats Skyfall** (`~1.4 GB` vs `3.5 GB`; works on macOS 15/26/27+) | **Beats Skyfall** | **Beats Skyfall** |
| **Visual sheen (morphing cards, cursor glide) & `.dmg` install** | ~80% of Skyfall's look | ~90% of Skyfall's look (PyObjC/AppKit) | **Matches Skyfall (100%)** |
| **Zero GPU usage during heavy GPU apps / gaming** | Uses tiny `<15–250 ms` GPU bursts | Same (tiny GPU bursts) | **Matches Skyfall** on macOS 27+ (ANE opt-in) |

**Honest bottom line:** By the end of **Phases 9–11** (total spend: **`~10–15 Colab CUs`**), Mantis will **match** Skyfall's semantic intelligence, closed-loop execution, and voice fluidity — and **genuinely beat** Skyfall on **visual click speed (4–10× faster)**, **memory footprint (2× smaller)**, and **Mac user compatibility (no macOS 27 lock-in)**. The only edge Skyfall will keep until an optional Phase 12 is native SwiftUI animation polish and zero-GPU ANE offload on macOS 27+.
