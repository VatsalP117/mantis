# Mantis — Project Goal & North Star Spec

> **Mantis:** A speed-first, 100% local macOS visual pointer model and everyday computer-use runner—named after the praying mantis, the fastest visually guided strike in nature.

## Dual Mission
1. **Build something real, fast, and cloud-free:** Handle everyday macOS tasks (clicking UI elements, jumping through apps, filling private forms, light spreadsheet/web actions) entirely on a **16GB M4 MacBook Air**—zero cloud API calls, zero screenshots leaving the laptop.
2. **Learn model training & architecture deeply:** Understand every mechanism inside the model, data pipeline, loss function, PyTorch/Colab training harness, RLVR/GRPO, and MLX inference stack well enough to direct coding agents, read code/papers, predict outcomes, and catch bugs.

---

## 1. Core ML Artifact (What We Train & Own)
* **Architecture:** Speed-first visual pointer model (~0.5B–1.5B LLM backbone + fast vision encoder + single-pass cross-attention pointer head outputting a 2D click heatmap in 1 forward pass—no slow autoregressive coordinate decoding).
* **Hardware & Budget:**
  * **Local runtime:** 16GB M4 MacBook Air (Apple MLX, 4-bit quantized).
  * **Training compute:** Google Colab (~200 credits/month over ~2 months ≈ 400 credits total).
* **Hard Targets:**
  * **Latency:** **~150–300ms per visual click** natively on M4 Air.
  * **Memory footprint:** **<1.5 GB RAM** (small enough to stay resident in memory all day alongside Chrome, Slack, and VS Code).
  * **Accuracy:** Competitive **ScreenSpot-v2** score + **≥85% single-step click accuracy** on a strictly held-out **"Everyday macOS 100"** eval set (Slack, Chrome forms, Google Sheets, Finder, System Settings).

---

## 2. Everyday Tasks We Aim to Solve (100% Local, Zero Cloud)
Delivered via a 3-layer local stack on M4 Air:
* **OS Primitives (<20ms):** `open -a`, hotkeys (`Cmd+K`, `Cmd+N`, etc.), clipboard/typing.
* **System 1 — Mantis Pointer Model (~150–300ms, <1.5 GB RAM):** Our custom-trained visual click/element locator.
* **System 2 — Local 4B MLX Planner (~1s once per task, ~2.5 GB RAM):** Decomposes multi-step intents into clean action plans and supplies private profile values for forms.

### Target Task Buckets
1. **Instant "Click-Anything" (`1 step`, ~200–300ms):**
   * Hotkey trigger → *"mute Slack"*, *"close this popup"*, *"toggle dark mode"*, *"click Export CSV"* → instant click across any app, including icon-only and non-accessible web/Electron UIs.
2. **App Navigation & Quick Actions (`2–4 steps`, ~1–3s total):**
   * *"open Slack and open Harsh's latest message"*
   * *"create a new empty Google Sheet"*
   * *"open System Settings and turn off Bluetooth"*
3. **Private Form Filling (`3–10 steps`, ~2–6s total):**
   * *"fill this form with my profile"* (job applications, signups, Google Forms, checkouts, internal dashboards)—locates inputs, dropdowns, checkboxes, radio buttons, and Submit locally with zero PII sent to cloud APIs.
4. **Light Spreadsheet & Web-App Micro-Actions (`2–5 steps`, ~1–4s total):**
   * *"sort column B A→Z"*, *"download this sheet as CSV"*, *"star this repo and copy the clone URL"*.

---

## 3. Explicitly Out of Scope (v1 Guardrails)
* Open-ended multi-site research & reasoning (*"compare 10 flights across 4 sites and pick the best baggage policy"*).
* Precision creative tools (Photoshop masking, Figma vector drawing, video timelines).
* Unconfirmed destructive actions (auto-sending real messages/emails, payments, deleting files—always pause for explicit confirmation before final submit/send).

---

## 4. Phased Build Plan (~2 Months)
* **Phase 0 — Diagnostic & Foundations:** Place baseline 0–5 levels across the 7 core ML/systems subskills ([notes/SKILL_MAP.md](notes/SKILL_MAP.md)).
* **Phase 1 — M4 Air Latency Benchmark (0 Colab credits):** Benchmark 2–3 candidate vision+LLM backbones directly on the 16GB M4 Air across resolutions to pick our exact base model from real numbers.
* **Phase 2 — Pointer Head Architecture & Spatial Loss (PyTorch):** Build the single-pass cross-attention pointer head + 2D spatial loss and run a tiny overfit sanity check.
* **Phase 3 — Data Pipeline & Held-Out Evals:** Curate ~120k clean grounding pairs (filtered OS-Atlas/WaveUI + local macOS `AXUIElement` harvester + Playwright synthetic forms/tables + local LLM intent paraphrasing) + lock in ScreenSpot-v2, ScreenSpot-Pro, and Everyday macOS 100.
* **Phase 4 — Colab Training Runs & Ablations:** Train on Colab A100 (spatial SFT → data/resolution ablations → optional RLVR/GRPO refinement on hard desktop UIs).
* **Phase 5 — MLX Export & Local Everyday Runner:** Quantize & export Mantis to MLX, verify <300ms latency on M4 Air, and wire up the System-1 + System-2 everyday task runner.
