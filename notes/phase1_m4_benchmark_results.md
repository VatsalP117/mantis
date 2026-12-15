# Phase 1 — M4 Air Latency & Memory Benchmark Results

- **Hardware:** `Apple M4` · `16.0 GB` Unified Memory · `macOS-26.6.2-arm64-arm-64bit`
- **Python:** `3.12.14` · **Backend:** Apple MLX (`mlx 0.32.5`, `mlx-vlm 0.8.4`, Metal GPU)
- **Mantis Targets (`GOAL.md`):** `150–300 ms` single-pass click latency · `<1.5 GB` resident RAM
- **Raw data:** [benchmarks/results/phase1_m4_air.json](../benchmarks/results/phase1_m4_air.json)
- **Colab credits spent:** `0`

---

## Executive Decision: Pick `Qwen/Qwen3.5-0.8B` as Mantis's Base Backbone

Real M4 Air numbers immediately eliminate the 1.6B–2B class and pick a clear winner:

1. **`Qwen/Qwen3.5-0.8B` (4-bit MLX) is our recommended base model.**
   - **Fits both hard budgets:** `0.63 GB` weights (`0.96–1.07 GB` OS RSS, `1.12–1.36 GB` peak MLX RAM at `640×400`–`960×600`, comfortably `<1.5 GB`), and **`234–237 ms` E2E** single-pass click latency at `640×400` (`339 ms` at `768×480`).
   - **Clean single 2D patch grid (zero tiling):** Native dynamic resolution produces an exact `W/32 × H/32` visual token grid (`20×12`, `24×15`, `30×19`, `40×25`, `45×28`) — ideal for our Phase 2 cross-attention pointer head and 2D spatial loss.
   - **Standard PyTorch training:** Native `transformers` support (`Qwen3_5ForConditionalGeneration`) for clean Colab A100 fine-tuning in Phase 4.
2. **1.6B–2B backbones (`LFM2.5-VL-1.6B`, `Qwen3-VL-2B-Instruct`) fail both targets.**
   - Even at `640×400` (`240` visual tokens), both already take **`645–649 ms`** (>2× over our `300 ms` ceiling) and **`2.05–2.39 GB` peak MLX RAM** (over `<1.5 GB`).
3. **`LFM2-VL-450M` is our fastest speed floor (`170 ms` at `640×400`, `0.38 GB`), but has a tiling cliff.**
   - By default, `do_image_splitting=True` kicks in at `960×600+`, exploding from `240` tokens (`170 ms`) to **7 overlapping tiles / `1,776` tokens (`1,131 ms`)** and breaking the single 2D spatial grid.
   - With `--disable-image-splitting`, its processor hard-caps single-grid images at `240` tokens (`20×12`) across all resolutions (blurring `1440×900` down to `74 px/token`).
4. **Key architectural takeaway for Phases 2–5:**
   - The single-pass cross-attention pointer head adds only **`0.56–1.20 ms`** (effectively free) and cuts latency by **`1.39×`** vs. 12-token autoregressive coordinate decoding at `640×400` (`236.5 ms` vs. `327.6 ms`).
   - On M4 Air, **visual token count dominates latency** (`vision_ms` scales quadratically with patch count: `93 ms` at `240` vis tokens → `549 ms` at `1,000` vis tokens).
   - Therefore: train Mantis's pointer head with **continuous soft-argmax / 2D spatial loss** so `640×400`–`768×480` (`~235–340 ms`) achieves sub-patch precision, and keep a **2-stage coarse-to-fine crop** option in Phase 5 (`640×400` full screen `~235 ms` + optional `384×384` full-Retina zoom crop `~120 ms` ≈ `355 ms` total vs. `1,450 ms` for full `1440×900`).

---

## 1. Model Footprint Summary

> *Note:* Initial-sweep `Load (s)` includes first-time Hugging Face Hub download over Wi-Fi for models not yet cached. Warm cached load times measured on re-run: `LFM2-VL-450M` `0.46–0.61 s`, `Qwen3.5-0.8B` `1.36 s`.

| Model | Arch | Layers × Hidden | Weights Active (GB) | RSS After Load (GB) | Peak MLX @ 640×400 (GB) | Meets `<1.5 GB`? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mlx-community/LFM2-VL-450M-4bit` | `lfm2-vl` | 16 × 1024 | **0.38** | 0.58 | 0.78 | YES |
| `mlx-community/Qwen3.5-0.8B-4bit` | `qwen3_5` | 24 × 1024 | **0.63** | 0.96–1.07 | 1.12 | **YES** |
| `mlx-community/LFM2.5-VL-1.6B-4bit` | `lfm2_vl` | 16 × 2048 | **1.50** | 0.56 | 2.05 | NO (peak >2 GB) |
| `mlx-community/Qwen3-VL-2B-Instruct-4bit` | `qwen3_vl` | 28 × 2048 | **1.79** | 0.92 | 2.39 | NO (weights + peak over) |

---

## 2. Single-Pass Pointer Latency by Resolution (Median p50, Zero Decode)

Measured with `warmup=2, runs=5` in isolated subprocesses per model on 16:10 synthetic macOS UI screenshots (`benchmarks/m4_benchmark.py`):

| Model | Res (16:10) | Vis Tokens (Grid) | Eff. px/tok | Preproc (ms) | Vision (ms) | LLM Prefill (ms) | Ptr Head (ms) | **Model Fwd (ms)** | **E2E p50 (ms)** | E2E p95 (ms) | Peak MLX (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LFM2-VL-450M-4bit` | `640x400` | 240 (`20x12`) | 33px | 3.8 | 94.9 | 70.9 | 0.61 | **166.4** | **169.9** | 173.1 | 0.78 |
| `LFM2-VL-450M-4bit` | `768x480` | 240 (`20x12`) | 39px | 4.4 | 94.0 | 70.6 | 0.61 | **165.4** | **169.9** | 170.7 | 0.79 |
| `LFM2-VL-450M-4bit` | `960x600` | 1776 (`7-tiles`) | 18px | 24.5 | 646.4 | 452.5 | 1.49 | **1100.2** | **1124.7** | 1125.9 | 1.21 |
| `LFM2-VL-450M-4bit` | `1280x800` | 1776 (`7-tiles`) | 24px | 25.7 | 646.0 | 454.3 | 1.67 | **1101.9** | **1131.1** | 1150.6 | 1.24 |
| `LFM2-VL-450M-4bit` | `1440x900` | 1776 (`7-tiles`) | 27px | 26.1 | 643.7 | 452.4 | 1.53 | **1096.9** | **1123.1** | 1126.4 | 1.26 |
| **`Qwen3.5-0.8B-4bit`** | **`640x400`** | **240 (`20x12`)** | **33px** | **4.3** | **92.7** | **136.7** | **0.56** | **230.0** | **234.4** | **235.9** | **1.12** |
| **`Qwen3.5-0.8B-4bit`** | **`768x480`** | **360 (`24x15`)** | **32px** | **6.2** | **148.3** | **184.5** | **0.62** | **333.4** | **339.4** | **342.7** | **1.33** |
| `Qwen3.5-0.8B-4bit` | `960x600` | 570 (`30x19`) | 32px | 8.3 | 261.6 | 291.5 | 0.83 | **554.6** | **562.9** | 566.2 | 1.36 |
| `Qwen3.5-0.8B-4bit` | `1280x800` | 1000 (`40x25`) | 32px | 14.9 | 549.4 | 503.5 | 1.12 | **1053.9** | **1068.9** | 1073.5 | 1.59 |
| `Qwen3.5-0.8B-4bit` | `1440x900` | 1260 (`45x28`) | 32px | 15.2 | 781.6 | 649.8 | 1.20 | **1434.6** | **1449.6** | 1452.5 | 1.55 |
| `LFM2.5-VL-1.6B-4bit` | `640x400` | 240 (`20x12`) | 33px | 4.2 | 401.0 | 242.8 | 0.83 | **644.7** | **648.9** | 652.8 | 2.05 |
| `LFM2.5-VL-1.6B-4bit` | `768x480` | 240 (`20x12`) | 39px | 4.8 | 400.9 | 242.6 | 0.77 | **645.1** | **650.1** | 651.4 | 2.06 |
| `LFM2.5-VL-1.6B-4bit` | `960x600` | 1776 (`7-tiles`) | 18px | 24.7 | 2803.6 | 1575.5 | 2.74 | **4384.2** | **4409.3** | 4416.8 | 2.34 |
| `LFM2.5-VL-1.6B-4bit` | `1280x800` | 1776 (`7-tiles`) | 24px | 25.5 | 2815.5 | 1610.6 | 2.76 | **4427.4** | **4452.9** | 4473.7 | 2.39 |
| `LFM2.5-VL-1.6B-4bit` | `1440x900` | 1776 (`7-tiles`) | 27px | 33.8 | 2836.5 | 1644.9 | 3.27 | **4490.7** | **4524.4** | 4555.0 | 2.44 |
| `Qwen3-VL-2B-Instruct-4bit` | `640x400` | 240 (`20x12`) | 33px | 4.9 | 300.4 | 337.7 | 0.73 | **639.7** | **644.6** | 649.9 | 2.39 |
| `Qwen3-VL-2B-Instruct-4bit` | `768x480` | 360 (`24x15`) | 32px | 6.7 | 480.5 | 453.1 | 0.93 | **934.5** | **940.8** | 948.0 | 2.52 |
| `Qwen3-VL-2B-Instruct-4bit` | `960x600` | 570 (`30x19`) | 32px | 8.2 | 834.5 | 723.2 | 1.26 | **1559.2** | **1568.0** | 1591.4 | 2.63 |
| `Qwen3-VL-2B-Instruct-4bit` | `1280x800` | 1000 (`40x25`) | 32px | 14.7 | 1713.9 | 1241.9 | 1.86 | **2957.9** | **2973.0** | 2978.4 | 2.68 |
| `Qwen3-VL-2B-Instruct-4bit` | `1440x900` | 1260 (`45x28`) | 32px | 15.3 | 2410.5 | 1595.7 | 2.19 | **4001.4** | **4016.1** | 4040.3 | 2.81 |

### Supplementary Check: `LFM2-VL-450M-4bit` with `--disable-image-splitting`

Disabling tiling keeps latency flat at **`170–186 ms`**, because its processor hard-caps single-grid visual tokens at `240` (`20×12`), shrinking higher resolutions to `49–74 px/token` (too blurry for dense desktop UIs):

| Res | Vis Tokens (Grid) | Eff. px/tok | E2E p50 (ms) | Peak MLX (GB) |
| :---: | :---: | :---: | :---: | :---: |
| `640x400` | 240 (`20x12`) | 33px | 169.6 | 0.78 |
| `960x600` | 240 (`20x12`) | 49px | 170.5 | 0.79 |
| `1280x800` | 240 (`20x12`) | 65px | 186.0 | 0.79 |
| `1440x900` | 240 (`20x12`) | 74px | 172.2 | 0.80 |

---

## 3. Single-Pass Pointer vs. 12-Token Autoregressive Decode

| Model | Res | Single-Pass E2E (ms) | 12-Tok Autoregressive (ms) | Speedup | Gen tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-0.8B-4bit`** *(target operating point)* | **`640x400`** | **236.5** | 327.6 (12 tok) | **1.39×** | 201.3 |
| `Qwen3.5-0.8B-4bit` | `1280x800` | **1068.9** | 1154.7 (11 tok) | **1.08×** | 193.2 |
| `LFM2-VL-450M-4bit` | `1280x800` | **1131.1** | 1151.8 (12 tok) | **1.02×** | 350.8 |
| `LFM2.5-VL-1.6B-4bit` | `1280x800` | **4452.9** | 4546.4 (8 tok) | **1.02×** | 142.5 |
| `Qwen3-VL-2B-Instruct-4bit` | `1280x800` | **2973.0** | 3212.4 (12 tok) | **1.08×** | 92.1 |
