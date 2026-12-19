# Phase 7 — Skydive-Grade Local Runner Harness Report (0 Colab Credits)

- **Branch:** `phase-7/skydive-harness` (100% local M4 Air MLX + macOS runner work · **`0.00 CUs`** spent)
- **Model Verified:** `artifacts/phase6b/mantis-v2-qwen3.5-0.8b-6bit` (`0.816 GB` active weights · `1.306 GB` peak MLX)
- **Raw Verification Data:** [phase7_skydive_harness_mlx.json](../benchmarks/results/phase7_skydive_harness_mlx.json)
- **Unit & Integration Tests:** `65 passed in 10.59s` (`.venv/bin/pytest -q`, including 8 new Phase 7 tests in `tests/test_phase7_skydive_harness.py`)

---

## 1. Executive Summary (Phase 6B → Phase 7 on Real M4 Air MLX)

Upgrading the local harness around **Mantis v2 (`6-bit` MLX)** with a **masked fuzzy frame cache + Qwen3.5 LLM prefix KV-cache / GatedDeltaNet recurrent state reuse**, **zero-disk in-memory Quartz screen capture**, **closed-loop post-click verification + 1-shot fallback retry**, **Mantis v2 AX disambiguation**, and **Skydive `Esc` abort + destructive target reticle** slashed static-screen repeat clicks by **11.7×** while staying well inside the `<1.5 GB` peak MLX budget:

| Metric (M4 Air MLX `6-bit`, isolated subprocesses) | Phase 6B Baseline (Vision Cache Only) | **Phase 7 Skydive Harness (Fuzzy + Prefix KV-Cache)** | Delta / Speedup |
| :--- | :---: | :---: | :---: |
| **Fresh 1-Stage Click p50** (`640×384`) | `247.85 ms` (`p95 261.05`) | **`243.00 ms`** (`p95 244.59`) | **`-4.85 ms`** *(zero fresh penalty)* |
| **Repeat Click p50 (static + clock tick + blinking caret)** | `152.08 ms` (`p95 166.65`) | **`13.05 ms`** (`p95 13.72`) | **`11.7×` faster (`-139.0 ms`, ~77 clicks/s)** |
| **19× Multi-Step Form Simulation p50** (with jitter) | `148.67 ms` (`p95 150.07`) | **`12.71 ms`** (`p95 13.22`) | **`11.7×` faster (`75/75` = 100% fuzzy hits)** |
| **Live E2E Retina (`2940×1912`) Repeat Click p50** *(Quartz capture + resize + MLX)* | `~260+ ms` *(disk `screencapture`)* | **`38.53 ms`** (`capture 8.87 ms` + `ground 29.29 ms`) | **`~26` live E2E clicks/sec locally** |
| **In-Memory Quartz Screen Capture p50** (`2940×1912`) | `screencapture` PNG disk round-trip | **`9.86 ms`** (`min 7.68 ms`, `0` disk writes) | **`<10 ms` warm target passed** |
| **Fuzzy Frame Signature + Diff Overhead p50** | Exact `blake2b` (`0%` jitter tolerance) | **`0.19 ms`** (`max 0.21 ms`, `<1 ms` target) | Ignores menu-bar clock & `<0.5%` carets |
| **Coordinate Parity (`Everyday macOS 100`, `n=100`)** | `92.0%` (`4.480 px` L2) | **`91.0%`** (**`4.476 px`** L2) | **`0.172 px` mean drift** (`p95 0.363 px`) |
| **Peak MLX Memory (`weights_active` / `active_mlx`)** | `1.306 GB` (`0.816 / 0.816 GB`) | **`1.306 GB`** (`0.816 / 0.840 GB`) | **`+0.00 GB` peak** (`+24 MB` KV snapshot) |

*Parity note on the 1-sample `92.0% → 91.0%` edge flip:* Across all 100 samples of `Everyday macOS 100`, mean coordinate drift between uncached and prefix-cached runs is **`0.172 px`** (`p95 = 0.363 px`) and mean L2 error actually improved slightly (`4.480 px → 4.476 px`). The single accuracy flip (`everyday_macos_100_9000016_01`, `"Check row 1 checkbox"`) shifted by **`0.161 px`** (`(47.72, 95.07)` → `(47.62, 94.95)`) across the strict `y=95.0` bbox border due to `bf16` matmul reduction order between chunked suffix prefill and single-pass prefill. Repeated queries against the same prefix snapshot are **`0.000000 px` bit-identical** (zero snapshot mutation).

---

## 2. Pillar-by-Pillar Architecture & Measurements

### Pillar 1: Fuzzy Frame Cache + Qwen3.5 LLM Prefix KV-Cache Reuse (`mantis/mlx/runtime.py`)

1. **Masked Subsampled Frame Signature (`FrameSignature`):**
   - Replaces exact-byte `blake2b` hashing with a `4×`-subsampled `uint8` RGB signature (`92×160×3` on `640×384`) that masks the top `4.5%` macOS menu-bar strip (clock ticks, Wi-Fi/battery animations) and computes a branchless `uint8` max-channel abs-diff in **`0.19 ms` p50**.
   - Screens with `<= 0.5%` changed pixels (`pixel_delta > 12`, e.g., blinking text carets or subtle hover pulses) hit the static-screen cache (`75/75` = `100%` hit rate under synthetic clock+caret perturbations); dialogs/modals/navigations (`> 5%` pixel change) immediately miss.
   - Stage-2 `384×384` zoom crops disable menu-bar masking (`0.0`) and do not evict full-screen Stage-1 prefix slots.
2. **Qwen3.5 Hybrid Prefix State Caching (`_LLMPrefixCache`):**
   - Because Qwen3.5 is strictly causal across both its **18 GatedDeltaNet linear-attention layers (`ArraysCache`: conv window + recurrent state matrix)** and **6 full-attention layers (`KVCache`)**, the `~254`-token `[system + <|vision_start|> + 240 visual tokens + <|vision_end|> + "Locate the UI element for this instruction:"]` prefix produces identical `visual_hidden` states and cache snapshots regardless of the instruction suffix.
   - On a fuzzy cache hit, Mantis skips `Qwen2VLImageProcessorPil`, skips `vision_tower` (`0.0 ms`), restores an immutable working clone of the prefix cache snapshots, prefills only the `~11–12` new instruction suffix tokens with explicit 3D M-RoPE `position_ids` (`11.61 ms` p50 vs `143.97 ms`), and runs `CrossAttentionPointerHeadMLX` (`0.92 ms`) against the cached `visual_hidden`.

| Stage Breakdown (`640×384` p50 ms) | Fresh Frame (Miss) | Phase 6B Vision Cache Hit | **Phase 7 Fuzzy + Prefix KV-Cache Hit** |
| :--- | :---: | :---: | :---: |
| `resize_ms` | `0.03` | `0.03` | **`0.02`** |
| `fuzzy_diff_ms` | `0.13` | `0.13` | **`0.23`** |
| `preprocess_ms` | `3.71` | `3.86` | **`0.20`** *(text-only splice)* |
| `vision_ms` | `96.13` | `2.87` | **`0.00`** *(skipped)* |
| `llm_prefill_ms` | `141.86` | `143.97` | **`11.61`** *(~11 suffix tokens only)* |
| `pointer_head_ms` | `0.98` | `1.06` | **`0.92`** |
| **Total Model Latency p50** | **`243.00 ms`** | **`152.08 ms`** | **`13.05 ms`** |

---

### Pillar 2: Zero-Disk Quartz Capture, Full E2E Timings, Post-Click Verify & AX Disambiguation

1. **Zero-Disk In-Memory Quartz Screen Capture (`mantis/runner/macos_os.py`):**
   - `LiveMacOSBackend.capture()` now captures directly in memory via `Quartz.CGDisplayCreateImage` / `Quartz.CGWindowListCreateImage` + `_cgimage_to_pil_rgb` (explicitly decoding `kCGBitmapByteOrderMask` + `kCGBitmapAlphaInfoMask` → `"BGRX"`/`"RGBX"`), falling back to `screencapture` CLI only if Quartz returns `None`.
   - Real M4 Air measurement (`2940×1912` native Retina display): **`9.86 ms` p50** (`min 7.68 ms`, `p50 8.87 ms` inside the E2E runner loop), `CGEvent` click construction **`<0.01 ms`**, lightweight `get_focused_ax_signature()` **`0.20 ms` p50**.
2. **Full E2E Step Telemetry (`StepExecutionLog.timings_ms` in `mantis/runner/executor.py`):**
   - Every click/fill step logs `capture_ms`, `ground_ms`, `click_inject_ms`, `verify_ms`, `retry_ms`, `total_ms` (plus MLX sub-stages when visual grounding ran), and surfaces `cap/gnd/clk` in CLI output.
   - Live E2E Retina (`2940×1912`) runner timings: **Fresh `268.29 ms`** (`capture 10.03 ms + ground 258.24 ms`) → **Repeat `38.53 ms` p50** (`capture 8.87 ms + resize 14.83 ms + fuzzy 0.26 ms + llm_suffix 11.98 ms + ptr 1.19 ms`).
3. **Ambiguous Layer 1.5 AX → Mantis v2 Visual Disambiguation (`mantis/runner/ax_grounding.py`, `executor.py`):**
   - `_distinct_ambiguous_candidates` flags `AXMatchResult.ambiguous=True` when `>=2` spatially distinct (`>=24 pt` apart) AX controls score within `0.06` of the top match (while ignoring nested/overlapping AX wrappers of the same button).
   - When ambiguous, `MantisEverydayRunner` invokes Mantis v2 visually and snaps to the matching AX candidate (`ax_disambiguated:<strategy>`) for exact bounding-box precision, or trusts Mantis v2 directly (`mlx_visual_disambiguated`) if it points `>120 pt` from all AX candidates.
4. **Closed-Loop Post-Click Verification + 1 Automatic Fallback Retry (`executor.py`):**
   - On non-destructive live clicks (`verify_clicks=True`), checks frontmost app change, `<1 ms` `AXFocusedUIElement` state change, local `96×96 px` patch diff (`>= 0.8%`), and masked global diff (`>= 0.3%`) after a brief settle pause.
   - If the click produced no UI change, runs **at most 1 automatic fallback retry**:
     - `ax:*` → Layer 2 **Mantis v2 MLX** (`fallback:mlx_visual`)
     - `mlx_visual` (1-stage) → **Mantis v2 2-stage zoom crop** (`fallback:mlx_2stage_zoom`)
   - Destructive steps (`Send` / `Submit` / `Delete` / `Pay`) are strictly excluded from auto-retry to prevent accidental double-submission.

---

### Pillar 3: Skydive Control & Trust Polish (`mantis/runner/hotkey_tap.py`, `mantis/runner/menubar_app.py`)

1. **Global `Esc` Instant-Abort Hook:**
   - Added `KEYCODE_ESCAPE = 53` to `HoldToTalkStateMachine` (returns `"abort"` on bare `Esc` when idle; keeps `"cancel"` while recording voice; ignores modified combos like `Cmd+Esc`) and wired `on_abort` into `GlobalHotkeyTap`.
   - `MantisEverydayRunner` checks `abort_event` before every step, before click injection, during interruptible `wait` sleeps (`Event.wait`), and before post-click retries — immediately stopping multi-step plans alongside the existing `>45 pt` mouse-move takeover killswitch.
2. **Translucent Click-Through Destructive Confirmation Reticle:**
   - Before invoking `confirm_fn` on destructive click/fill steps (`Send`, `Submit`, `Delete`, `Pay`), `MantisEverydayRunner` pre-grounds the target button and triggers `on_destructive_preview_callback`, highlighting the exact target on screen with a red/amber click-through `NSPanel` crosshair + `"⚠ Confirm: <target>"` badge (`setIgnoresMouseEvents_(True)`), always clearing it in `finally:` and reusing the pre-grounded coordinate upon approval (zero duplicate inference).
   - Also fixed a latent Phase 6B bug in `menubar_app.py` where `self._pill_dot`, `self._pill_label`, and `self._pill_bars` assignments had been misplaced inside `hideReticle_` instead of `_build_voice_pill`.
