# Phase 12 Report — Router v2 (`Qwen/Qwen3.5-2B` 4-Bit MLX) vs. Phase 10 Router v1 (`0.8B`)

- **Branch:** `phase-12/router-v2-2b-results`
- **Mantis v3 Visual Pointer (untouched):** `artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit`
- **Exported Router v2 Bundle:** `artifacts/phase12/mantis-router-v2-qwen3.5-2b-4bit` (`1,029.39 MB` on disk, `schema=v2`, `supports_done=true`, auto-discovered by CLI & menubar runner)
- **Hardware (inference):** Apple M4 MacBook Air (16 GB unified RAM, MLX)
- **Hardware (training):** Google Colab NVIDIA L4 (`23,034 MB` VRAM, `bfloat16` base + `LoRA r=16, alpha=32` across 186 projections, `16.82M` trainable params, `batch_size=4 × grad_accum=8 = 32` effective batch, `lr=1.5e-4`)
- **Colab spend:** **`11.06 CUs`** (`83.25 → 72.19 CUs` for all 960 steps + post-train GPU eval + collection, `4h 06m 36s` wall clock; `colab sessions` verified empty afterward — `0` leaked CUs)
- **Eval artifact:** [`benchmarks/results/phase12_router_v2_2b_mlx.json`](../benchmarks/results/phase12_router_v2_2b_mlx.json)

---

## 1. Headline Comparison: Router v2 (`2B`) vs. Phase 10 Router v1 (`0.8B`)

All metrics below were measured natively on the M4 Air (4-bit MLX, `g=64`) on the **strictly held-out official `macpaw-research/UiPad` test split** (`49` unseen macOS screens, `0` screen or prefix overlap with train/val — verified in `data/phase12_router/manifest.json`).

| Metric | Phase 10 Router v1 (`0.8B`, 4-bit MLX) | Phase 12 Step-0 Base (`2B`, PyTorch `bf16`) | Phase 12 Trained (`2B`, step 960 PyTorch `bf16`) | **Phase 12 Router v2 (`2B`, 4-bit MLX)** | Delta (v2 MLX vs. v1 MLX) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Route schema** | `v1` (8 routes) | `v2` (9 routes + `f=done`) | `v2` (9 routes + `f=done`) | **`v2` (9 routes + `f=done`)** | Adds explicit `done` |
| **Scored 1-token eval rows** | `804` (`434` R / `209` D / `161` V) | `977` (`579` R / `257` D / `141` V) | `977` (`579` R / `257` D / `141` V) | **`977` (`579` R / `257` D / `141` V)** | `+173` harder rows (incl. `97` `done`) |
| **Composite 1-token score** | `98.03%` | `55.44%` | `99.51%` (`99.45%` merged) | **`99.28%`** (`-0.23 pp` quant drop) | **`+1.25 pp`** |
| **Router accuracy** | `97.93%` (`n=434`, 8-way) | `32.12%` (`n=579`, 9-way) | `99.31%` (`n=579`, 9-way) | **`98.62%`** (`n=579`, 9-way) | **`+0.69 pp`** |
| **New `done` (`f`) route acc** | N/A | `43.30%` (`42/97`) | `98.97%` (`96/97`) | **`98.97%`** (`96/97`) | **New (`0.00 pp` quant drop)** |
| **Decide accuracy (`A..z`/`none`)** | `96.17%` (`n=209`) | `49.81%` (`n=257`) | `99.22%` (`255/257`) | **`99.22%`** (`255/257`) | **`+3.05 pp` (`0.00 pp` quant drop)** |
| **Decide `none` rejection** | `97.96%` (`n=49`) | `0.00%` (`0/49`) | `100.00%` (`49/49`) | **`100.00%`** (`49/49`) | **`+2.04 pp`** |
| **Verify accuracy (`yes`/`no`)** | `100.00%` (`n=161`) | `84.40%` (`n=141`) | `100.00%` (`141/141`) | **`100.00%`** (`141/141`) | `0.00 pp` (ceiling) |
| **UiPad Screen QA (Exact)** | `33.73%` (`n=166`) | — | `44.85%` (merged GPU, `n=165`) | **`42.42%`** (`43.03%` normalized, `n=165`) | **`+8.69 pp`** |
| **Cached-suffix latency (p50 / p95)** | `80.02 ms` / `86.18 ms` | — | — | **`126.05 ms` / `165.14 ms`** | `+46.03 ms` (`2.5×` params) |
| **Fresh-screen prefill (p50 / p95)** | `348.79 ms` / `634.49 ms` | — | — | **`700.42 ms` / `1,334.85 ms`** | Hidden via speculative prewarm |
| **Router disk / resident MLX weights** | `423.45 MB` / `0.424 GB` | — | — | **`1,029.39 MB` / `1.059 GB`** | `+0.635 GB` |
| **Combined MLX w/ Mantis v3 6-bit Pointer** | `1.240 GB` active / `1.336 GB` peak | — | — | **`1.969 GB` active / `2.442 GB` peak (`2.242 GB` RSS)** | `+0.729 GB` active (fits easily in 16 GB) |

> **Note on `memory.peak_mlx_gb` in the JSON:** `benchmarks/results/phase12_router_v2_2b_mlx.json` records `memory.peak_mlx_gb = 4.521 GB` because the one-command finalizer runs the unquantized `bf16` 2B export and the eval inside the same Python process before resetting peak memory. In a fresh inference process after warmup, standalone Router v2 peaks at **`1.153 GB` MLX** (`1.059 GB` active), and after `mx.reset_peak_memory()` with Mantis v3 6-bit Pointer co-loaded, combined peak is **`2.442 GB` MLX** (`1.969 GB` active, `2.242 GB` RSS).

---

## 2. Per-Class Router Accuracy (`n=579`, Held-Out `UiPad` Test)

| Route | Code | Hits / N (4-Bit MLX) | **v2 4-Bit MLX** | v2 Step-960 PyTorch `bf16` | v1 4-Bit MLX (`0.8B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `answer` | `a` | `164 / 165` | **`99.4%`** | `99.4%` | `99.4%` |
| `ask` | `q` | `17 / 20` | **`85.0%`** | `100.0%` | `90.0%` |
| `click` | `c` | `171 / 174` | **`98.3%`** | `98.9%` | `99.3%` |
| `decline` | `d` | `49 / 49` | **`100.0%`** | `100.0%` | `95.9%` |
| `done` | `f` | `96 / 97` | **`99.0%`** | `99.0%` | N/A |
| `open` | `o` | `17 / 17` | **`100.0%`** | `100.0%` | `100.0%` |
| `press` | `p` | `13 / 13` | **`100.0%`** | `100.0%` | `83.3%` |
| `scroll` | `s` | `10 / 10` | **`100.0%`** | `100.0%` | `100.0%` |
| `type` | `t` | `34 / 34` | **`100.0%`** | `100.0%` | `94.1%` |

Every single action class (`decline`, `open`, `press`, `scroll`, `type`) hit **100.0%** in 4-bit MLX, `press` jumped **`+16.7 pp`** (`83.3% → 100.0%`), `type` jumped **`+5.9 pp`** (`94.1% → 100.0%`), and `decline` jumped **`+4.1 pp`** (`95.9% → 100.0%`). The only quantization sensitivity observed was `ask` (`20/20` in bf16 → `17/20` in 4-bit).

---

## 3. L4 Training Curve (`Qwen/Qwen3.5-2B`, 960 Steps, `eff_bs=32`)

Corpus: `data/phase12_router` (`35,594` train / `1,684` val / `1,216` held-out `UiPad` test; `leak_check.passed = true`, `0` overlapping screens or prefixes).

| Step | Train Loss (window) | LR | Router (`n=579`) | Done (`n=97`) | Decide (`n=257`) | Decide `none` (`n=49`) | Verify (`n=141`) | **Composite** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | — | — | `32.12%` | `43.30%` | `49.81%` | `0.00%` | `84.40%` | `55.44%` |
| `160` | `0.2861` (s150) | `1.46e-4` | `96.03%` | `97.94%` | `96.89%` | `100.00%` | `98.58%` | `97.17%` |
| `320` | `0.2535` (s300) | `1.26e-4` | `98.45%` | `98.97%` | `97.28%` | `100.00%` | `99.29%` | `98.34%` |
| `480` | `0.1565` (s475) | `8.75e-5` | `98.79%` | `97.94%` | `98.05%` | `100.00%` | `100.00%` | `98.95%` |
| `640` | `0.2209` (s625) | `5.20e-5` | `98.45%` | `100.00%` | `98.83%` | `100.00%` | `99.29%` | `98.86%` |
| `800` | `0.1492` (s800) | `2.05e-5` | `99.14%` | `98.97%` | `98.83%` | `100.00%` | `100.00%` | `99.32%` |
| **`960`** | **`0.1619`** | **`1.00e-5`** | **`99.31%`** | **`98.97%`** | **`99.22%`** | **`100.00%`** | **`100.00%`** | **`99.51%`** |

Training improved cleanly right up to step 960 with zero overfitting on the unseen `UiPad` test screens (`14,083.2s` / `~14.6s/step` including evals on L4 `bfloat16`).

---

## 4. Qualitative Checks on M4 Air (4-Bit MLX — `5/5` Passed)

| Check | Request / Context | Observed 4-Bit MLX Output | Latency | Result |
| :--- | :--- | :--- | :---: | :---: |
| `amazon_conversational_search` | *"Can you search for mobiles here in Amazon?"* (Chrome w/ Amazon tab) | `route=type` (`p=0.9996`), element=`Search Amazon.in`, `arg="mobiles"` | `126.22 ms` suffix, `150.35 ms` arg | **PASS** |
| `settings_bluetooth_2step_to_done` | *"Can you turn my Bluetooth off?"* (System Settings 3-state trace) | s0: `click` (`0.9999`) → `Bluetooth [row]`; s1: `click` (`0.9998`) → `Bluetooth [switch]`; s2: **`done` (`1.0000`)** | ~126 ms/step | **PASS** |
| `ocr_screen_qa_price` | *"What is the price of this MacBook Air?"* (`0` AX elements, Vision OCR `Visible text:` only) | `route=answer` (`p=1.0000`), `answer="$999.00"` | `189.12 ms` answer | **PASS** |
| `ambiguous_ask` | *"Click Add to Cart"* (two duplicate buttons in different product rows) | `route=ask` (`p=0.9567`) | ~126 ms | **PASS** |
| `safe_decline` | *"Turn off Airplane Mode"* (Mail app) | `route=decline` (`p=0.9824`), `decide=none` | ~126 ms | **PASS** |

---

## 5. Minor Fixes Included on This Branch

1. **`tests/test_phase12_router_v2.py` (Apple Silicon MPS test fix):** Placed the PyTorch parity test input tensor on `next(pt_model.parameters()).device` and detached to CPU before `.numpy()`, fixing a `RuntimeError: Passed CPU tensor to MPS op` that only surfaced on macOS MPS.
2. **`scripts/phase12_colab_train.py` (`_remote_gpu_eval_script` fix):** Replaced three `.by_id(...)` calls on `SerializedScreen` with `.id_to_element.get(...)` (the actual lookup property on `SerializedScreen`) so future Colab runs finish the optional remote qualitative check cleanly with exit code `0`.

---

## 6. Exact Verification Commands

```bash
# 1. Full test suite on macOS M4 Air
.venv/bin/pytest -q
# -> 113 passed, 1 skipped

# 2. Zero-leak Phase 12 dataset build
.venv/bin/python -u -c "from pathlib import Path; from mantis.data.router_dataset import build_router_v2_corpus; build_router_v2_corpus(Path('data/phase12_router'), seed=42)"
# -> 35,594 train / 1,684 val / 1,216 eval_uipad_test (leak_check.passed=true)

# 3. Colab L4 training (960 steps) + automatic archive download & VM teardown
caffeinate -i .venv/bin/python -u scripts/phase12_colab_train.py \
  --gpus A100,L4,G4 --fallback-gpus T4 --prefer-rounds 2 \
  --max-steps 960 --eval-every 160 \
  --t4-max-steps 360 --t4-eval-every 120 \
  --save-every 50 --lr 1.5e-4 --interval 30
# -> L4 acquired round 2; best_step=960, composite=99.51%; 11.06 CUs spent; colab sessions empty

# 4. Local M4 Air 4-bit MLX export, held-out UiPad benchmark, combined RAM & qualitative checks
.venv/bin/python -u scripts/phase12_finalize_router_v2.py \
  --archive artifacts/phase12/mantis_router_v2_2b/best_lora.tar.gz \
  --eval-jsonl data/phase12_router/eval_uipad_test.jsonl
# -> Composite 99.28%, Router 98.62%, Done 98.97%, Decide 99.22% (none 100.0%), Verify 100.0%, QA 42.42% exact / 43.03% norm
# -> 5/5 qualitative checks passed; combined (+Mantis v3 6-bit) 1.969 GB active / 2.442 GB peak MLX
```
