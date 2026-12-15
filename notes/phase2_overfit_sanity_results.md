# Phase 2 — Pointer Head & Spatial Loss Overfit Sanity Check

- **Backbone tested:** Real `Qwen3_5Model` (compact config: `1,617,976` total params, `66,560` pointer-head params, zero `lm_head`)
- **Input geometry:** `640x400` (`20x12` = 240 visual tokens, `32 px/patch` — exact Phase 1 M4 Air operating point)
- **Dataset:** `8` labeled macOS UI scenes (tests both multi-instruction same-screen conditioning and shifted-layout visual grounding)
- **Device:** `cpu` · **Colab credits spent:** `0`

## 1. End-to-End Convergence & Loss Comparison

| Objective Mode | Steps | Time (s) | Loss (init → final) | In-Box Acc `local` (init → final) | Mean Pixel Error `local` (init → final) | Mean Pixel Error `argmax` (final) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gaussian` | 80 | 27.96 | `4.6091` → **`0.1810`** | 12.5% → **100.0%** | 213.4 px → **3.8 px** | 12.7 px |
| `box_gaussian` | 80 | 25.24 | `3.9400` → **`0.2356`** | 12.5% → **100.0%** | 213.4 px → **20.8 px** | 30.2 px |
| `onehot` | 80 | 25.17 | `5.4908` → **`0.0566`** | 12.5% → **50.0%** | 213.4 px → **11.9 px** | 11.9 px |

## 2. Step-1 Autograd Health Check (All Branches Receive Non-Zero Gradients)

- **Vision encoder (`backbone.visual`):** grad L2 norm = `0.8719`
- **Hybrid LLM (`backbone.language_model`):** grad L2 norm = `0.6754`
- **Pointer head (`pointer_head`):** grad L2 norm = `0.2875`

> **Takeaway:** Plain `onehot` cross-entropy hits a hard patch-quantization ceiling (`50%` in-box accuracy even at loss `0.0566`) because small macOS controls (traffic lights, checkboxes) sit off patch centers at `32 px/patch`. Adding 2D spatial KL (`gaussian`) + continuous soft-argmax Smooth-L1 breaks far below the `32 px` patch stride (`3.8 px` mean error, `100%` in-box accuracy), while `box_gaussian` also hits `100%` in-box accuracy (`20.8 px` from center across wide buttons). Gradients flow cleanly end-to-end through the vision encoder, 3D M-RoPE hybrid LLM, and pointer head.
