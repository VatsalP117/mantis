# Phase 5 — Apple Silicon MLX Export, M4 Air Verification & Local Everyday Runner

- **Source Checkpoint:** `artifacts/phase4/sft_640_main/best` (`Qwen/Qwen3.5-0.8B` + `CrossAttentionPointerHead`, `84.0%` Everyday macOS 100 · `5.90 px` L2 on Colab A100 `bf16`)
- **Hardware:** `Apple M4` (`16.0 GB` Unified Memory) · **Backend:** Apple MLX (`mlx 0.32.5`, `mlx-vlm 0.8.4`, Metal GPU)
- **Targets (`GOAL.md`):** `150–300 ms` per visual click · `<1.5 GB` RAM · `100%` local, zero cloud API calls
- **Raw Data:** [benchmarks/results/phase5_mlx_verification.json](../benchmarks/results/phase5_mlx_verification.json)
- **Colab Credits Spent:** `0`

---

## 1. Executive Summary

1. **Both hard M4 Air targets passed with headroom — and our quantization ablation found a `+7.0 pp` accuracy win for `+1.0 ms`:**
   - **4-bit MLX (`g=64`, minimum-RAM floor):** `0.63 GB` weights · `1.12 GB` peak MLX · **`244.2 ms` p50** (`247.0 ms` p95) · `76.0%` acc (`6.21 px` L2).
   - **6-bit MLX (`g=64`, recommended production default):** **`0.82 GB` weights · `1.30 GB` peak MLX (`<1.5 GB`) · `245.2 ms` p50 (`253.2 ms` p95, `<300 ms`) · `83.0%` acc (`5.96 px` L2)**.
   - **Why 6-bit is essentially free in latency:** Mantis's single-pass pointer architecture does **zero autoregressive token decoding** — a `640×384` forward pass (`240` visual tokens + `~30` text tokens) is **prefill compute-bound**, not memory-bandwidth-bound. Upgrading LLM weights from 4-bit to 6-bit (while keeping `vision_tower` in `bf16` and `pointer_head` in `fp32`) adds only **`+1.0 ms`** and **`+180 MB`** RAM while recovering **`+7.0 pp`** click accuracy (`76.0% → 83.0%`, matching `bf16` L2 at `5.96 px` vs `5.90 px`).
2. **Strict 1-to-1 PyTorch → MLX Export Verified:**
   - Bridged `Qwen3_5Model` bare key prefixes (`language_model.*` / `visual.*`) into `mlx_vlm`'s `qwen3_5.Model.sanitize()` (`473/473` backbone tensors + `12/12` pointer-head tensors strict-loaded with zero missing/unexpected keys, preserving Qwen3.5's `+1.0` RMSNorm shift, `conv1d` axis order, and `Conv3d` patch-embed layout).
   - `CrossAttentionPointerHeadMLX` implements vectorized pure-MLX `local_window_soft_argmax` (`radius=1`, `3×3` window) matching PyTorch to `<1e-5`.
3. **Optional 2-Stage Coarse-to-Fine Zoom Crop (`384×384` = `144` visual tokens):**
   - Stage 2 adds **`~142–146 ms`** (`~391–405 ms` total on `1440×900` screens vs `1,450 ms` for full-frame `1440×900`, a **`3.6×` speedup**).
   - **Empirical finding:** Forcing 2-stage zoom on already-downscaled `640×384` `Everyday macOS 100` frames *hurt* accuracy (`76.0% → 60.0%`) because cropping a `640×384` image yields zero new pixels while stripping global layout context. Therefore `--zoom` defaults to `off` for everyday `<250 ms` clicks and is kept opt-in (`--zoom auto` / `--zoom always`) for native Retina/2K–4K dense pro apps.
4. **Local macOS Everyday Runner Built (`mantis/runner/`):**
   - Full 3-layer local stack (`OS Primitives <20 ms` + `System 1 Mantis MLX ~245 ms` + `System 2 RulePlanner <1 ms / optional local 4B MLX Planner`), private `~/.mantis/profile.json` store with PII log masking, sensitive-app blocklist, destructive-action confirmation gate, default-safe `--dry-run` with annotated click overlays, and keep-resident `interactive` shell.

---

## 2. Quantization Pareto Frontier (Isolated Subprocesses on M4 Air)

Every row was measured in a clean, isolated Python subprocess on strictly held-out `Everyday macOS 100` (`n=100`, `640×384`, `240` visual tokens):

| Export Bundle | Disk (MB) | Load (s) | Weights Active (GB) | Peak MLX (GB) | `Everyday 100` Acc | Mean L2 (px) | 1-Stage p50 / p95 (ms) | 2-Stage `1440+384` p50 (ms) | `<300ms` & `<1.5GB`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Phase 4 Colab A100 PyTorch `bf16` (ref)* | *1,630* | — | *1.71* | — | ***84.0%*** | ***5.90*** | — | — | *Cloud ref* |
| `mlx_bf16` *(unquantized)* | 1,641.8 | 0.93 | 1.71 | 2.20 | 82.0% | **5.90** | 245.5 / 252.3 | 400.0 | NO (`>1.5 GB`) |
| `mlx_8bit_g64` | 969.6 | 0.64 | 1.00 | 1.49 | **83.0%** | 5.92 | **243.2** / 252.7 | 394.8 | TIGHT (`1.49 GB`) |
| **`mlx_6bit_g64` *(default winner)*** | **790.4** | **0.54** | **0.82** | **1.30** | **83.0%** | **5.96** | **245.2 / 253.2** | **404.9** | **YES** |
| `mlx_4bit_g32` | 655.9 | 0.48 | 0.68 | 1.16 | 79.0% | 6.23 | 259.6 / 267.1 | 387.8 | YES |
| `mlx_4bit_g64` *(min-RAM floor)* | **611.1** | **0.47** | **0.63** | **1.12** | 76.0% | 6.21 | **244.2 / 247.0** | 391.4 | YES |

### Stage-by-Stage Single-Pass Latency Breakdown (`640×384`, `20×12 = 240` Visual Tokens, p50)

| Bundle | Resize | Preprocess | Vision Encoder | LLM Prefill (no `lm_head`) | Pointer Head | **Total E2E p50** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlx_4bit_g64` | `0.03 ms` | `4.00 ms` | `96.38 ms` | `141.80 ms` | `0.68 ms` | **`244.18 ms`** |
| **`mlx_6bit_g64`** | **`0.03 ms`** | **`4.13 ms`** | **`95.25 ms`** | **`144.66 ms`** | **`0.68 ms`** | **`245.20 ms`** |

### `Everyday macOS 100` Slice Retention (`mlx_6bit_g64` vs `mlx_4bit_g64`)

| Slice | `mlx_6bit_g64` (`83.0%`) | `mlx_4bit_g64` (`76.0%`) | Delta |
| :--- | :---: | :---: | :---: |
| `chrome_form` | **95.0%** | 75.0% | `+20.0 pp` |
| `system_settings` | **90.0%** | 85.0% | `+5.0 pp` |
| `finder_modal` | **80.0%** | 75.0% | `+5.0 pp` |
| `slack` | **75.0%** | 70.0% | `+5.0 pp` |
| `sheets` | **75.0%** | 75.0% | `0.0 pp` |
| `icon` (`n=29`) | **86.2%** (`4.79 px`) | 75.9% (`5.05 px`) | `+10.3 pp` |
| `checkbox` (`n=12`) | **66.7%** (`4.53 px`) | 41.7% (`5.14 px`) | `+25.0 pp` |
| `micro_target` (`<24px`) | **67.5%** | 55.0% | `+12.5 pp` |

---

## 3. Local macOS Everyday Runner Quickstart

```bash
# 1. Check Metal GPU, exported MLX bundle, and macOS Accessibility/Screen Recording permissions
PYTHONPATH=. .venv/bin/python scripts/mantis_run.py doctor

# 2. Safe dry-run click with annotated crosshair overlay (default is --dry-run)
PYTHONPATH=. .venv/bin/python scripts/mantis_run.py click "Export CSV button" --overlay /tmp/aim.png

# 3. Live 1-step click (requires Accessibility + Screen Recording permissions in System Settings)
PYTHONPATH=. .venv/bin/python scripts/mantis_run.py click "Toggle dark mode" --live

# 4. Multi-step everyday task (OS primitives + System 1 Mantis + Safety confirmation gate)
PYTHONPATH=. .venv/bin/python scripts/mantis_run.py run "open System Settings and turn off Bluetooth" --live

# 5. Keep Mantis resident in RAM (~0.82 GB weights) for instant <250 ms repeated commands
PYTHONPATH=. .venv/bin/python scripts/mantis_run.py interactive --live
```
