# Mantis — Supporting Projects & Ecosystem Tracker

> **Purpose:** Mantis itself moves intentionally slow (Socratic ML-first learning per [AGENTS.md](AGENTS.md)). This document tracks **standalone, high-impact companion projects** designed to put spare weekly Claude & Antigravity tokens to work on pure SWE, macOS systems, eval tooling, GPU telemetry, and visual craft—each shipping as its own impressive open-source asset while multiplying [GOAL.md](GOAL.md).

---

## Operating Rules

1. **Always Standalone Repos (Never Inside `mantis`):**
   * Keeps Mantis's [AGENTS.md](AGENTS.md) Socratic tutor loop untouched and its git history focused on ML learning & training.
   * Keeps tech stacks clean (Swift/Rust/TypeScript/Next.js/Playwright stay decoupled from PyTorch/Colab/MLX training code).
   * Gives benchmarks and tools independent open-source credibility (especially avoiding the appearance of "a benchmark tuned inside one model's repo").
2. **Zero ML-Learning Spoilage:**
   * Supporting projects cover **SWE, macOS systems, eval harnesses, hardware profiling, synthetic UI generation, and interactive UIs**—never model architectures, spatial losses, backprop, or RLVR.
3. **Strict Train/Eval Firewall (No Data Leakage):**
   * Any public benchmark split (e.g., `v1-eval`) is permanently frozen and off-limits for Mantis training.
   * Mantis may reuse *harvester and procedural generator engines* later in Phase 3, strictly on **disjoint apps, layouts, and random seeds**.
4. **Ship One at a Time:**
   * Avoid splitting focus across multiple half-finished repos. Ship v1 of one companion repo, launch it, then pull the next one from this tracker.

---

## Ecosystem Tracker

| # | Supporting Project | Standalone Repo | Status | Interest / Priority | Mantis Multiplier | Core Stack |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **macOS GUI Grounding Benchmark & Live Failure-Mode Atlas** | *TBD* | `Planned` | **P0 — Build First** | Held-out evals, harvester tooling, public Pareto chart for Mantis launch | Swift/Python (`AXUIElement`, `ScreenCaptureKit`), Playwright, TypeScript/Next.js |
| 2 | **macOS "Action Firewall" & Visual Flight Recorder** | *TBD* | `Backlog` | **High Interest** | Section 3 destructive-action guardrails + 1-click demo replay recorder | Swift / Rust (`CGEvent`, `AXUIElement`, Touch ID), Menu Bar HUD |
| 3 | **`vlm-top` — Apple Silicon VLM Profiler & Memory Stress Lab** | *TBD* | `Backlog` | `Queued` | Phase 1 M4 Air latency benchmark + Phase 5 MLX quantization checks | Python / MLX, Metal telemetry, TUI / Web waterfall |
| 4 | **Procedural "UI-World" Generator** | *TBD* | `Backlog` | `Queued` | Phase 3 Playwright synthetic forms/tables at 100k+ scale (disjoint seeds) | TypeScript, Playwright, Chromium, Parquet / WebDataset |
| 5 | **Sub-20ms Native macOS UI Primitives Engine** | *TBD* | `Backlog` | **High Interest** | Layer 1 (`OS Primitives <20ms`) + automatic "AX failed → vision" router | Rust / Swift (`AXUIElement`, `CGEvent`, hotkeys, visual hint HUD) |

---

## Detailed Project Specs

### 1. macOS GUI Grounding Benchmark & Live Failure-Mode Atlas
* **Status:** `Planned (Build First)`
* **The Gap:** Existing GUI benchmarks are either static, aging screenshot sets with a single lifeless paper score (ScreenSpot) or heavy Linux Docker VMs (OSWorld). Nobody offers a clean, reproducible **macOS Retina grounding benchmark** tracking the real **Accuracy vs. Latency vs. Cost vs. RAM** Pareto frontier—or showing *why* frontier VLMs miss.
* **Three Technical Pillars:**
  1. **Native macOS Ground-Truth Harvester & Scene Compiler:** Uses `AXUIElement` + `CGWindowListCopyWindowInfo` + `ScreenCaptureKit` to capture exact Retina screenshots paired with verified Accessibility bounding boxes, element roles, hit-target area (`pt²`), and z-order occlusion filtering + PII scrubbing. Combines native macOS apps with deterministic local web/Electron fixtures, auto-tagged by failure taxonomy (`icon-only`, `micro-target <24×24pt`, `dense-grid`, `relative-spatial`, `overlapping-modal`, `dark-low-contrast`).
  2. **Reproducible Eval CLI & Spatial Forensics:** Pluggable adapters for cloud VLMs (Claude, Gemini, GPT) and local MLX models (Qwen-VL, UI-TARS, OmniParser, and later Mantis). Records pass/fail, **pixel miss-distance**, **systematic Retina coordinate bias vectors**, end-to-end **latency (ms)**, **cost per 1,000 clicks**, and **peak local RAM**—with disk caching and budget caps.
  3. **Interactive Failure-Mode Atlas & Speed-Click Arena (Web App):**
     * **Multi-Model Crosshair Overlay:** Toggle 6+ models onto any screenshot to see exact click crosshairs against the ground-truth box.
     * **Slice-by-Slice Collapse Explorer:** Filter by hard slices (`micro-target`, `dense-grid`, `icon-only`) to expose where "90% overall" models collapse.
     * **Live Pareto Frontier:** Interactive Accuracy vs. Log-Latency vs. Cost chart linking dots directly to worst misses.
     * **"Human vs. VLM" 30-Second Speed-Click Mode:** Visitors play 10 rapid-fire tasks in-browser and get a shareable card comparing their accuracy & reaction ms against frontier models.
* **Two-Act Mantis Multiplier:**
  * *Act 1:* Launch the open benchmark + interactive Failure-Mode Atlas to build an audience among researchers and computer-use builders.
  * *Act 2:* When Mantis finishes training, drop Mantis onto the live Pareto chart—landing a `<1.5GB`, `~200ms`, `$0` local M4 Air dot next to 2,000–5,000ms cloud APIs.
* **Guardrails:** Version-lock `v1-eval` strictly separate from Mantis training data; cache raw cloud model responses to keep API eval cost tiny (~$5–$15 per model).

---

### 2. macOS "Action Firewall" & Visual Flight Recorder
* **Status:** `Backlog (High Interest)`
* **The Gap:** People won't run computer-use agents on their real Mac because a single hallucinated click can send an email, trigger a payment, or delete files—and asking another slow LLM "is this safe?" is slow and unreliable.
* **What It Does:**
  * Lightweight `<5ms` native macOS interception daemon sitting between *any* computer-use agent (Claude, Gemini, OpenAI CUA, local MLX, Mantis) and macOS `CGEvent` injection.
  * Inspects the exact `AXUIElement` under `(x, y)` before a click/keystroke lands (button text, role, app bundle ID, active URL/domain, form context) and enforces a declarative capability policy.
  * Freezes high-risk actions (`Send`, `Delete`, `Pay`, `Terminal`, `1Password`, etc.) and triggers a native **Touch ID / 1-key confirmation HUD**.
  * **Visual Flight Recorder:** Logs every step into a scrubbable timeline (before/after visual diff, exact click ripple, AX target metadata, latency waterfall) with 1-click MP4/GIF export.
* **Mantis Multiplier:** Directly delivers Mantis's [GOAL.md](GOAL.md) Section 3 destructive-action guardrails and doubles as the replay/demo capture engine for Mantis launches.

---

### 3. `vlm-top` — Apple Silicon VLM Profiler & Unified Memory Stress Lab
* **Status:** `Backlog`
* **The Gap:** Choosing image resolutions, patch budgets, and quantization levels for local VLMs on 16GB Macs is mostly trial-and-error; developers routinely hit Unified Memory swap cliffs without knowing which stage caused the spike.
* **What It Does:**
  * An `asitop` + Chrome Performance Waterfall built specifically for **local MLX Vision-Language models on Apple Silicon**.
  * Breaks each call into millisecond stages (`image resize → ViT vision encoder → multimodal projector → LLM prefill → first token decode`), paired with **Metal GPU utilization**, **memory bandwidth saturation (GB/s)**, and **Unified Memory wired/compressed/swap pressure**.
  * **"Real Laptop Load" Stress Mode:** Sweeps image resolutions and patch counts while simulating Chrome/Slack/VS Code memory pressure to plot an interactive **Resolution vs. Latency vs. RAM cliff chart**.
* **Mantis Multiplier:** Directly accelerates **Phase 1 (M4 Air Latency Benchmark)** and **Phase 5 (MLX quantization verification)** with real hardware telemetry.

---

### 4. Procedural "UI-World" Generator
* **Status:** `Backlog`
* **The Gap:** Real desktop screenshots contain PII, copyright constraints, and noisy Accessibility boxes, and under-represent hard edge cases like 40-column spreadsheets, nested dropdowns, and overlapping modals.
* **What It Does:**
  * A seeded procedural UI compiler (Playwright + headless Chromium + randomized design-system mutator) generating infinite realistic web/Electron/macOS-style interfaces (SaaS dashboards, spreadsheets, multi-step job/checkout forms, chat apps, settings panels).
  * Outputs **100% pixel-accurate DOM hitboxes** with automated visibility, z-index occlusion, scroll-clipping, and 2× Retina checks.
  * **Adversarial Difficulty Knobs:** Inject cookie banners, overlapping popovers, icon-only compact modes, random CSS themes/fonts, and distractor elements (*"3 identical 'Edit' buttons—click row 4"*). Exports straight to Hugging Face Parquet / WebDataset.
* **Mantis Multiplier:** Scales **Phase 3 (Playwright synthetic forms/tables)** to 100k+ clean, zero-PII training pairs using seeds strictly disjoint from Project #1's frozen eval set.

---

### 5. Sub-20ms Native macOS UI Primitives Engine
* **Status:** `Backlog (High Interest)`
* **The Gap:** macOS Accessibility (`AXUIElement`) is slow and inconsistent across Electron/browser apps, yet there is no blazing-fast, open-source, scriptable macOS control engine that pairs native OS primitives with instant **"AX failed → escalate to vision"** detection.
* **What It Does:**
  * Fast Rust/Swift CLI + daemon delivering `<15ms` app launching/focusing, hotkey dispatch, clipboard-safe typing, live Accessibility tree indexing/diffing, and a Vimium-style visual hint overlay.
  * Built-in **opaque-UI detector** that immediately flags canvas/Electron/icon-only surfaces where Accessibility fails so a vision pointer model only runs when actually needed.
* **Mantis Multiplier:** Directly becomes **Layer 1 (`OS Primitives <20ms`)** of Mantis's 3-layer local stack in [GOAL.md](GOAL.md), giving Mantis a battle-tested native execution engine on day one.

---

## Multi-Agent Execution Pattern (Claude + Antigravity)

When executing any project above in its standalone repo:
* **Claude:** Native macOS Swift/Rust daemons, `AXUIElement` / `CGEvent` / `ScreenCaptureKit` harnesses, Playwright compilers, CLI runners, and differential test suites.
* **Antigravity:** Interactive web frontends (Failure-Mode Atlas, Pareto charts, Speed-Click Arena, HUD prototypes), visual QA/verification, documentation, and parallel research/benchmark analysis.

---

## Decision & Progress Log

* **2026-12-08:** Locked in ecosystem strategy—keep Mantis slow and Socratic, build supporting infrastructure as standalone high-aura open-source repos using spare weekly tokens. Selected **#1 (macOS GUI Grounding Benchmark & Failure-Mode Atlas)** as first build; flagged **#2 (Action Firewall & Visual Flight Recorder)** and **#5 (Sub-20ms Native macOS UI Primitives Engine)** as top follow-up candidates.
