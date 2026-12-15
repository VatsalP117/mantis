# Mantis — Skill Map & Build Tracker

**Project:** Mantis — Speed-First macOS Visual Pointer Model (see [../GOAL.md](../GOAL.md))
**Status:** Phase 0 complete → starting Subskill 1 (Inference physics & latency) + Phase 1 prep
**Target Mastery:** 5/5 across all 7 subskills
**Decisions:**
- **Displays:** Built-in M4 Air Retina primary; external monitor supported.
- **Storage (Phase 3–4):** Hugging Face Hub private repos (Parquet/WebDataset + checkpoints).

## Scale
`0 unaware · 1 heard of it · 2 can follow along · 3 can do with help · 4 can do independently · 5 can teach it / handle edge cases`

## Current Skill Map

```text
Topic: Mantis (Speed-First Visual Pointer)    overall: ██░░░░░░░░  23%
----------------------------------------------------------------------
1. Inference physics & latency (🟩/🟦)         [░░░░░░░░░░]  0/5  <- current focus
2. Tensors, shapes & dot products (🟦)         [██░░░░░░░░]  1/5
3. Vision-language & pointer head (🟦)         [██░░░░░░░░]  1/5
4. Data pipeline & grounding hygiene (🟥)      [████░░░░░░]  2/5
5. Losses, softmax & spatial objectives (🟦/🟥) [██░░░░░░░░]  1/5
6. Training harness & diagnostics (🟥)         [████░░░░░░]  2/5
7. Evals, RLVR (GRPO) & local runner (🟥/🟩)   [██░░░░░░░░]  1/5
----------------------------------------------------------------------
```

## Build Phases
- [x] **Phase 0:** Diagnostic & skill map placement
- [x] **Phase 1:** M4 Air latency benchmark of candidate backbones (zero Colab credits) — selected `Qwen/Qwen3.5-0.8B` (see `notes/phase1_m4_benchmark_results.md`)
- [x] **Phase 2:** Pointer head architecture & spatial loss design (PyTorch) — `CrossAttentionPointerHead`, `SpatialPointerLoss`, `MantisPointerModel` on `Qwen3_5Model` (see `notes/phase2_overfit_sanity_results.md`)
- [x] **Phase 3:** Data pipeline (OS-Atlas/WaveUI + macOS `AXUIElement` harvester + Playwright forms + held-out evals) — unified Parquet schema, Retina hygiene, perceptual dHash firewall, frozen `Everyday macOS 100` & HF evals (see `notes/phase3_data_pipeline_report.md`)
- [ ] **Phase 4:** Colab training runs (SFT / spatial loss → ablations → optional RLVR/GRPO)
- [ ] **Phase 5:** MLX quantization/export + 100% local System-1/System-2 everyday macOS runner

## Misconceptions & Spaced Review Log
- **Diagnostic baseline (2026-12-05):**
  - Solid intuition on train/test leakage, compounding multi-step accuracy (`0.95^6`), overfitting (train down / val up), and early stopping.
  - Needs grounding from first principles on: prefill vs decode / memory bandwidth (`🟩/🟦`), dot products & tensor shapes (`🟦`), softmax + cross-entropy vs spatial loss (`🟦/🟥` — intuitive reward-style grading instead of probability distribution + differentiable loss), and macOS Retina/coordinate data bugs (`🟥`).
