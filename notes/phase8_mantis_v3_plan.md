# Phase 8 Plan — Targeted Mantis v3 Continuation Training (Icon & Micro-Target Push)

- **Branch:** `phase-8/mantis-v3-training` (branched from `main` @ `ec2fcd8`, post-Phase 7 Skydive Harness merge)
- **Starting Checkpoint (Zero Wasted Work):** `artifacts/phase6b/mantis_v2_final/best` (`Qwen/Qwen3.5-0.8B` full `bf16` backbone + `CrossAttentionPointerHead` `2.5 MB`)
- **Architecture / Runtime Budget (Unchanged):** `0.85B` params · `6-bit` MLX (`g=64`) · **`~243 ms` fresh / `~13 ms` static repeat** · **`1.31 GB` peak MLX** (`<1.5 GB`)
- **Estimated Colab Compute Budget:** **`~25–35 CUs`** on NVIDIA L4 (`~130.24 CUs` available as of end of Phase 6B; Colab units roll over month-to-month and expire 90 days from grant date, drawn FIFO)
- **Status:** **COMPLETE — Verified on M4 Air MLX; see [phase8_mantis_v3_report.md](phase8_mantis_v3_report.md)**

---

## 1. Motivation & Where Mantis v2 Stands Today

Mantis v2 already passes every hard target in [GOAL.md](../GOAL.md) and sits on the fast/lightweight edge of the local GUI-grounding Pareto frontier, while Phase 7 (`PR #11`) added the Skydive-grade local harness (fuzzy+KV prefix caching, `<10 ms` Quartz capture, AX disambiguation, post-click verify + 1-shot Stage-2 zoom fallback).

Looking at Mantis v2's real M4 Air MLX numbers ([phase6b_mantis_v2_report.md](phase6b_mantis_v2_report.md)), the remaining accuracy gap is sharply concentrated in **icons**, **`<24px` micro-targets**, and **dense web UIs**:

| Benchmark Slice (`v2_mlx_6bit_g64`, M4 Air) | Mantis v2 Baseline | **Mantis v3 Target** | Bottleneck Diagnosis |
| :--- | :---: | :---: | :--- |
| **`Everyday macOS 100`** (1-stage `640×384`) | `92.0%` (`4.48 px` L2) | **`≥93–94%`** (`≤4.2 px` L2) | Maintain or improve; prevent forgetting |
| `Everyday macOS 100` `<24px` micro (`n=40`) | `85.0%` | **`≥88–90%`** | Small controls & Finder modals (`80%`) |
| **`ScreenSpot-v2`** 1-stage (`n=400`, `640×400`) | `63.0%` (`46.8 px` L2) | **`≥68–70%`** | Better coarse aim → cleaner Stage-2 crops |
| **`ScreenSpot-v2 Native`** 2-stage zoom (`n=400`) | `80.5%` (`105.7 px` L2) | **`≥84–85%+`** | Main frontier-pushing target |
| └ `ScreenSpot-v2 Native` **text** (`n=235`) | `88.9%` | **`≥90%`** | Already strong |
| └ `ScreenSpot-v2 Native` **icons** (`n=165`) | **`68.5%`** | **`≥76%+`** | **#1 gap (`-20.4 pp` vs. text)** |
| └ `ScreenSpot-v2 Native` **micro** (`n=48`) | **`64.6%`** | **`≥72%+`** | **#2 gap** |
| └ `ScreenSpot-v2 Native` **web** (`n=200`) | `78.0%` (`forum 68.7%`) | **`≥82%+`** | Dense web toolbars & icon buttons |

---

## 2. Hard-Won Guardrails From Prior Phases (Do Not Repeat)

1. **Do NOT use discrete-patch GRPO / RLVR:** Phase 4 ([phase4_training_and_ablations_report.md](phase4_training_and_ablations_report.md)) proved that both loose-KL and tight-KL discrete-patch GRPO *degraded* continuous sub-patch accuracy (`84.0% → 75.0%` Everyday, `54.0% → 51.2%` ScreenSpot-v2) by over-sharpening probability mass onto a single patch and hurting `local_window_soft_argmax` interpolation. Keep our proven continuous **`gaussian (σ=0.5) + Smooth-L1 (coord_w=5.0)`** `SpatialPointerLoss`.
2. **Do NOT run more epochs on the exact same `103k` v2 corpus:** Phase 6B plateaued between step `3000` (`91.0%` / `62.5%`) and step `3700` (`89.0%` / `62.0%`). Gains must come from **new high-signal data, hard-example mining, and better Stage-2 crop distribution**.
3. **Preserve exact M4 inference speed & memory:** Keep `Qwen/Qwen3.5-0.8B` + `CrossAttentionPointerHead` (`proj_dim=256`) untouched so Phase 7's `243 ms` fresh / `13 ms` cached / `1.31 GB` peak MLX profile stays identical.
4. **Strict Leakage Firewall:** Every new dataset MUST pass parent-screen exact SHA-256 + perceptual dHash (`<= 4`) checks against all `1,267+` frozen eval images (including all 1,272 ScreenSpot-v2 desktop+web+mobile screens) *before* zoom cropping.

---

## 3. Targeted Mantis v3 Training Strategy (4 Pillars)

### Pillar 1 — Fresh Icon-Heavy & Multi-OS Grounding Corpus (`+150k–250k` Clean Pairs)
Extend `mantis/data/adapters.py` and `scripts/phase4_prepare_colab_data.py` to pull fresh, non-overlapping grounding splits not yet used in v2, with explicit oversampling of **icon-only controls, toolbars, and `<24px` micro-targets**:
- **Untapped OS-Atlas splits:** `OS-Copilot/OS-Atlas-data` `desktop_domain/linux` (already wired in loader, unused in v2!) + Windows/Web splits if accessible via Hugging Face.
- **Additional open GUI grounding datasets (verify HF availability & schema first in a 0-CU check):**
  - `UGround` / `OSU-NLP-Group/UGround` (dense web & icon-rich grounding pairs)
  - `showlab/ShowUI-web` (pairs well with `ShowUI-desktop` already in v2)
  - `Aria-UI` / `Aguvis` desktop/web grounding subsets (rich referring expressions for icon buttons)
- **Replay buffer from v2 (~20–30% mix):** Retain a stratified replay slice of `ShowUI-desktop`, `OS-Atlas macOS`, `playwright_synth`, and `wave-ui` so `Everyday macOS 100` (`92.0%`) never regresses.

### Pillar 2 — Offline Hard-Example Mining Using `mantis_v2_final/best`
Instead of discrete-patch RLVR:
1. Run a fast batched `bf16` inference pass of `mantis_v2_final/best` over the candidate training pool on Colab L4 (`~1–2 CUs`).
2. Tag examples by `v2` error:
   - **Hard misses** (outside GT bbox, especially icons and `<24px` targets) → **upsample `3×–4×`** (filter out suspected noisy/mislabeled boxes where `L2 > 200 px` *and* box covers `>40%` of screen or empty caption).
   - **Near-misses** (borderline `1–2` patch offset) → **upsample `2×`** (highest leverage for tightening `Smooth-L1` sub-patch precision).
   - **Easy hits** → keep at `1×` (or subsample `0.3×`) as regularization / anti-forgetting anchor.

### Pillar 3 — Stage-2 Zoom Robustness & Multi-Scale Crop Alignment
In Phase 6B, Stage-2 native `384×384` zoom crops jumped ScreenSpot-v2 from `63.0% → 80.5%` (`+17.5 pp`). To push Stage-2 higher:
- Increase zoom crop share from **`25%` → `40–45%`**.
- **Multi-scale crop windows:** Sample native crop boxes across `288×288` to `512×512` (resized to `384×384`) so the model handles both Retina HiDPI and standard 1080p crops cleanly.
- **Realistic Stage-1 error jitter:** Include deliberate off-center crops where the target sits near the edge of the `384×384` window (matching real Stage-1 coarse misses up to `~120 px`), teaching Stage-2 to recover even when Stage-1 lands nearby rather than dead-center.
- **Optional Stage-1 resolution check (local/eval only, 0 architecture change):** Evaluate `v3` at both `640×400` (`~243 ms`) and `768×480` (`~339 ms`) in Stage-1 to map the exact speed/accuracy frontier curve.

### Pillar 4 — Warm-Start Continuation Recipe (`mantis_v2_final/best` → `mantis_v3`)
- **Initialization:** Load `artifacts/phase6b/mantis_v2_final/best` (both backbone + pointer head; **skip Stage-A head-only warmup** since the pointer head is already converged).
- **Precision & Hardware:** Colab **NVIDIA L4** (`22 GB`, full `bf16`, `~2.6 CUs/hr`, proven best CU-efficiency in Phase 4 & 6B).
- **Optimizer & Schedule:**
  - Lower continuation peak LR: `1.5e-5`–`2.5e-5` backbone / `5e-5` pointer head with short warmup (`100` steps) + cosine decay to `1e-6`.
  - Effective batch size `64` (`grad_accum`), `~3,500–4,500` continuation steps (`~20–28 CUs` on L4).
  - Eval checkpoints every `500` steps on frozen `Everyday macOS 100`, `ScreenSpot-v2` 1-stage, and `ScreenSpot-v2 Native` 2-stage; select best composite checkpoint.
- **Sanity-First Gate (Before Spending Big CUs):**
  1. Verify all new HF dataset adapters + LeakageFirewall + unit tests locally (0 CUs).
  2. Run a tiny **`~1–2 CU` L4 pilot** (`300–500` steps) to verify positive delta on `ScreenSpot-v2` icons and zero regression on `Everyday macOS 100` before launching the full `~25–30 CU` run.

---

## 4. Execution Checklist (When Resuming Phase 8)

- [x] **Step 1 (Local, 0 CUs):** Audit accessible HF icon/desktop datasets (`OS-Atlas` linux/web/windows, `UGround`, `ShowUI-web`, `Aria-UI`), add clean streaming adapters + firewall coverage + unit tests in `tests/`.
- [x] **Step 2 (Local, 0 CUs):** Add `--init-from-checkpoint` clean continuation mode (no Stage-A reset) + hard-example mining script (`scripts/phase8_mine_hard_examples.py`) + multi-scale jittered zoom crop config.
- [x] **Step 3 (Colab L4, pilot gate):** Build leakage-firewalled v3 corpus + run `v2` hard-example mining + run `400`-step pilot sanity check. Caught & removed corrupted `aria_ui_desktop` AT-SPI split (`9.5%` v2 hit rate) and re-verified clean pilot lift (`+4.8 pp` icons, `+8.3 pp` micro at step 200).
- [x] **Step 4 (Colab L4, `15.92 CUs`):** Run full `mantis_v3_final` `3,000`-step continuation from `mantis_v2_final/best` via hardened `scripts/colab_poll_and_train.py`, download best checkpoint with SHA-256 verification.
- [x] **Step 5 (Local M4 Air, 0 CUs):** Export to `artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit` (and `4bit`), run full isolated subprocess benchmarks (`Everyday 100`, `ScreenSpot-v2` 1-stage & 2-stage native, `768×480` frontier check, Phase 7 Skydive harness latency/parity).
- [x] **Step 6 (Local, 0 CUs):** Update default bundle resolver in `mantis/runner/cli.py`, write `notes/phase8_mantis_v3_report.md`, and open PR for review.
