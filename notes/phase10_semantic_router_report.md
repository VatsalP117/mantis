# Phase 10 Report — Semantic 1-Token AX Router/Decider & Closed-Loop Runner

- **Branch:** `phase-10/semantic-ax-router-and-loop`
- **Hardware (inference):** Apple M4 MacBook Air (16 GB unified RAM, MLX)
- **Hardware (training):** Google Colab NVIDIA Tesla T4 (`fp16` base + `LoRA r=16, alpha=32`, `10.82M` trainable params)
- **Colab spend:** **`2.29 CUs`** for the final 350-step training run (`87.3154 → 85.025 CUs`); **`7.21 CUs`** total Phase 10 spend including debugging/retries (`92.2425 → 85.025 CUs`, `85.03 CUs` remaining)
- **Eval artifact:** [`benchmarks/results/phase10_router_uipad_mlx.json`](../benchmarks/results/phase10_router_uipad_mlx.json)

---

## 1. Headline Results (Real M4 Air 4-Bit MLX vs. Held-Out UiPad Test Split)

All accuracy numbers below are measured on the **strictly held-out official `macpaw-research/UiPad` test split** (`49` unseen macOS screens, `804` scored 1-token decisions + `166` open-ended screen QA rows), zero overlap with training or validation screens.

| Metric | Phase 10 Target | Step-0 Base (`Qwen3.5-0.8B`) | Trained PyTorch (`step 350`, `fp16` LoRA) | **M4 Air 4-Bit MLX (`g=64`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Router accuracy** (`n=434`, 8 routes) | `≥ 95%` | `39.40%` | `98.85%` | **`97.93%`** |
| **Decide accuracy** (`n=209`, `A..z` / `none`) | `≥ 95%` | `24.40%` | `96.65%` | **`96.17%`** |
| **Decide `none` rejection** (`n=49`, visual fallback trigger) | High | `0.00%` | `100.00%` | **`97.96%`** |
| **Verify accuracy** (`n=161`, `yes` / `no`) | High | `49.69%` | `100.00%` | **`100.00%`** |
| **Composite 1-token score** | `≥ 95%` | `37.83%` | `98.50%` | **`98.03%`** (`-0.47 pp` quant drop) |
| **Router weights (disk / resident MLX)** | `~0.45 GB` | — | — | **`423.45 MB` / `0.424 GB`** |
| **Combined resident MLX (Mantis v3 6-bit Pointer + Phase 10 4-bit Router)** | `≤ 1.50 GB` | — | — | **`1.240 GB` active / `1.336 GB` peak** |
| **Cached-prefix decision latency (M4 Air)** | `≤ 120 ms` | — | — | **`80.02 ms` p50** (`86.18 ms` p95) |
| **Fresh-screen full AX prefill latency (long UiPad trees)** | — | — | — | **`348.79 ms` p50** (`634.49 ms` p95; hidden during speech via speculative prewarm) |

### Per-Class Router Accuracy (`n=434`, 4-Bit MLX on M4 Air)

| Route | Code | Hits / N | 4-Bit MLX Acc | Step-350 PyTorch |
| :--- | :---: | :---: | :---: | :---: |
| `answer` | `a` | `165 / 166` | **`99.4%`** | `100.0%` |
| `ask` | `q` | `18 / 20` | **`90.0%`** | `100.0%` |
| `click` | `c` | `142 / 143` | **`99.3%`** | `97.9%` |
| `decline` | `d` | `47 / 49` | **`95.9%`** | `95.9%` |
| `open` | `o` | `14 / 14` | **`100.0%`** | `100.0%` |
| `press` | `p` | `10 / 12` | **`83.3%`** | `100.0%` |
| `scroll` | `s` | `13 / 13` | **`100.0%`** | `100.0%` |
| `type` | `t` | `16 / 17` | **`94.1%`** | `100.0%` |

*(Open-ended UiPad QA strict exact-string match on `n=166`: `33.73%`, as expected for exact string comparison on free-form numeric/sentence answers; concise visual screen Q&A works reliably as shown below.)*

---

## 2. Qualitative Skyfall-Style Scenarios (4-Bit MLX on M4 Air)

Tested end-to-end against `artifacts/phase10/mantis-router-qwen3.5-0.8b-4bit` on synthetic macOS Mail, e-commerce, and System Settings AX trees:

| Scenario | Route & Confidence | Element / Output | Cached Suffix Latency |
| :--- | :--- | :--- | :---: |
| Mail: *"Pass this message on to someone"* (indirect semantic phrasing) | `click` (`p=0.98`) | `D` (`Forward`, `p=1.00`) | `80.88 ms` |
| Mail: *"Turn off Bluetooth"* (not present on Mail screen) | `ask` (`p=0.69`, safe abstention) | Does not blind-click | `84.81 ms` |
| Shop: *"Search for pizza ovens"* | `type` (`p=0.88`) | `A` (`Search products`, `p=0.93`), `arg='pizza ovens'` | `78.96 ms` |
| Shop: *"Click Add to Cart"* (ambiguous duplicate buttons) | `ask` (`p=0.97`) | Prompts user instead of guessing | `80.54 ms` |
| Shop: *"Click Add to Cart for Wood-Fired Oven"* (row-disambiguated) | `click` (`p=0.96`) | `C` (`Add to Cart`, `p=0.99`) | `79.50 ms` |
| Settings: *"Is Bluetooth currently on?"* | `answer` (`p=1.00`) | `'Yes'` | `74.02 ms` |

---

## 3. Architecture & Key Engineering Wins

1. **Zero-vision-tower text-only Qwen3.5-0.8B MLX runtime (`mantis/mlx/router_runtime.py`):**
   - Loads `mlx_vlm.models.qwen3_5.language.LanguageModel` directly (no ViT weights), saving `~390 MB` RAM over the multimodal checkpoint.
   - Mirrors Mantis v3's exact `conv1d` axis swap + `+1.0` RMSNorm weight shift (`NORM_WEIGHT_SUFFIXES`) and explicit 3D `position_ids` (`(3, 1, S)`), achieving **`0.000000`** float32 logit parity between PyTorch and MLX.
   - Uses `skip_logits=True, return_hidden=True` and projects `lm_head` **only on the final token** (`_project_last_token_logits`), cutting cached suffix latency from `92.6 ms → 80.02 ms` and peak memory on a 40-element screen to `0.665 GB`.
   - Caches KV + GatedDeltaNet prefix snapshots keyed by `screen_hash`, so speculative prewarming while the user holds `Right ⌥` warms both the Mantis v3 visual prefix and the Phase 10 AX screen prefix on the shared `mlx_lock`.

2. **Compact 1-Token AX Schema (`mantis/runner/ax_serializer.py`):**
   - Top-51 interactive elements mapped to single-token IDs (`A..Z`, `a..z` excluding `n`, plus `none`), 8 single-token route codes (`c/p/t/s/o/a/d/q`), and `yes/no` verify tokens.
   - Shared prompt prefix across `Router → Decide → Verify → Argument → Answer` so every follow-up decision reuses the already-prefilled screen state in ~80 ms.

3. **Permissive Training Corpus (`mantis/data/router_dataset.py`):**
   - Built locally (`0 CUs`) from Apache-2.0/MIT sources only: `macpaw-research/Screen2AX-Tree` (`1,127` screens), `macpaw-research/UiPad` (`189` train / `49` strictly held-out test screens), `OpenAssistant/oasst1` (`1,000` short replay rows), and `216` synthetic everyday macOS scenarios.
   - Total splits: **`26,035` train** (`1,235` screens) / **`1,127` val** (`79` screens) / **`1,026` held-out UiPad test** (`49` screens).

4. **T4-Safe LoRA Training & 23.7 MB Adapter Transfer (`mantis/train/router_trainer.py`, `mantis/mlx/router_export.py`):**
   - Sparse assistant-only `lm_head` cross-entropy eliminates the `4.07 GiB` full-sequence vocab logit allocation on T4.
   - Pure-PyTorch `LoRALinear` (`r=16, alpha=32`, 186 linear projections, `10.82M` trainable params) + `LengthBucketBatchSampler` trains cleanly in ~3.5 GB VRAM on a free/low-cost T4 (`2.29 CUs` for 350 steps; step 0 `37.83%` → step 175 `98.03%` → step 350 `98.50%`).
   - Saves a compact `21.7 MB` `lora_adapters.safetensors` (`23.68 MB` tar.gz) that downloads from Colab in ~15 seconds and merges directly into `Qwen/Qwen3.5-0.8B` → 4-bit MLX locally via `export_lora_router_to_mlx()`.

5. **Closed-Loop Multi-Step Executor (`mantis/runner/executor.py`, `mantis/runner/menubar_app.py`):**
   - `run_closed_loop()` runs deterministic fast rules first (`0 ms`), then enters an `observe → 1-token route/decide → confirm destructive → act → settle → re-observe` loop with duplicate-step detection, `max_steps` cap, and `Esc`/mouse-takeover abort.
   - Whenever `Decide` returns `none` (or abstains below confidence threshold), the executor seamlessly falls through to **Closed-Menu AX → Apple Vision OCR → Mantis v3 6-bit MLX visual pointer** (`19.5 ms` prewarmed).
   - Both models stay resident simultaneously inside `GOAL.md`'s `<1.5 GB` budget (`1.240 GB` active MLX / `1.336 GB` peak MLX).

---

## 4. Verification Commands

```bash
# 1. Full test suite (all 10 phases)
.venv/bin/pytest -q
# -> 87 passed, 1 skipped in 21.10s

# 2. Export trained 22 MB LoRA directly to 4-bit MLX bundle
.venv/bin/python -c "from mantis.mlx.router_export import export_lora_router_to_mlx; ..."
# -> 423.45 MB disk, 0.424 GB resident MLX weights

# 3. Real M4 Air 4-bit MLX held-out UiPad benchmark (n=804 + 166 QA)
# -> benchmarks/results/phase10_router_uipad_mlx.json
# -> Router 97.93%, Decide 96.17% (97.96% none), Verify 100.0%, Composite 98.03%, cached p50 80.02 ms
```
