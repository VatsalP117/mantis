# Mantis — Skill Map & Build Tracker

**Project:** Mantis — Speed-First macOS Visual Pointer Model (see [../GOAL.md](../GOAL.md))
**Status:** Phase 0 diagnostic (in progress)
**Target Mastery:** 5/5 across all 7 subskills
**Decisions:**
- **Displays:** Built-in M4 Air Retina primary; external monitor supported.
- **Storage (Phase 3–4):** Hugging Face Hub private repos (Parquet/WebDataset + checkpoints).

## Scale
`0 unaware · 1 heard of it · 2 can follow along · 3 can do with help · 4 can do independently · 5 can teach it / handle edge cases`

## Current Skill Map (Pending Diagnostic)

```text
Topic: Mantis (Speed-First Visual Pointer)    overall: ░░░░░░░░░░  --%
----------------------------------------------------------------------
1. Inference physics & latency (🟩/🟦)         [░░░░░░░░░░]  ?/5  <- next
2. Tensors, shapes & dot products (🟦)         [░░░░░░░░░░]  ?/5
3. Vision-language & pointer head (🟦)         [░░░░░░░░░░]  ?/5
4. Data pipeline & grounding hygiene (🟥)      [░░░░░░░░░░]  ?/5
5. Losses, softmax & spatial objectives (🟦/🟥) [░░░░░░░░░░]  ?/5
6. Training harness & diagnostics (🟥)         [░░░░░░░░░░]  ?/5
7. Evals, RLVR (GRPO) & local runner (🟥/🟩)   [░░░░░░░░░░]  ?/5
----------------------------------------------------------------------
```

## Build Phases
- [ ] **Phase 0:** Diagnostic & skill map placement
- [ ] **Phase 1:** M4 Air latency benchmark of candidate backbones (zero Colab credits)
- [ ] **Phase 2:** Pointer head architecture & spatial loss design (PyTorch)
- [ ] **Phase 3:** Data pipeline (OS-Atlas/WaveUI + macOS `AXUIElement` harvester + Playwright forms + held-out evals)
- [ ] **Phase 4:** Colab training runs (SFT / spatial loss → ablations → optional RLVR/GRPO)
- [ ] **Phase 5:** MLX quantization/export + 100% local System-1/System-2 everyday macOS runner

## Misconceptions & Spaced Review Log
- *(Populated after diagnostic and during sessions)*
