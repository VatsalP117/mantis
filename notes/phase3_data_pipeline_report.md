# Phase 3 — Data Pipeline, Leakage Firewall & Held-Out Evals Report

- **Elapsed:** `72.32 s` · **Colab credits spent:** `0`
- **Operating resolution:** `640×400` (`32 px`-aligned Qwen3.5 patch grid)
- **Native macOS `AXUIElement` permission (`AXIsProcessTrusted`):** `False`

## 1. Curated Local Pilot Shards (Parquet with Embedded PNGs)

| Split | Records | Unique Screens | Micro-Targets (`<24px`) | Shard Size (MB) | Sources |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `train_pilot` | **155** | 62 | 58 | 5.30 | `{'playwright_synth': 115, 'wave_ui': 40}` |
| `eval_everyday_macos_100` *(frozen)* | **100** | 25 | 40 | 1.40 | `{'everyday_macos_100': 100}` |
| `screenspot_pro_macos_pilot` *(frozen HF eval)* | **25** | 25 | 25 | — | `{'screenspot_pro': 25}` |

## 2. Train / Eval Leakage Firewall Audit

- **Frozen eval images indexed:** `50` (dHash Hamming threshold `<= 4`)
- **Training candidates checked:** `160`
- **Dropped (exact eval SHA-256 leak):** `0`
- **Dropped (perceptual eval dHash leak):** `5`
- **Dropped (duplicate train pairs):** `0`
- **Clean training records passed:** **`155`**

## 3. End-to-End PyTorch Bridge Verification

- `ParquetGroundingDataset` → `DataLoader(batch_size=4)` → `MantisPointerModel` → `SpatialPointerLoss`
- Output heatmap shape: `(4, 240)` · Initial loss: `4.8156` · Backward pass: **OK (finite gradients)**

## 4. Locked Eval Harness Verification (Trivial Center-Click `(0.5, 0.5)` Floor)

### Benchmark: `everyday_macos_100` (`n=100`)

- **Overall In-Box Accuracy:** `0.0%` · **Mean L2 Error:** `225.1 px`
- **Latency:** p50 `0.00 ms` · p95 `0.00 ms`

| Slice | Count | In-Box Acc | Mean L2 (px) |
| :--- | :---: | :---: | :---: |
| type:`button` | 19 | 0.0% | 215.9 |
| type:`cell` | 8 | 0.0% | 73.0 |
| type:`checkbox` | 12 | 0.0% | 201.6 |
| type:`dropdown` | 1 | 0.0% | 132.4 |
| type:`icon` | 29 | 0.0% | 297.1 |
| type:`input` | 10 | 0.0% | 176.5 |
| type:`other` | 1 | 0.0% | 228.2 |
| type:`text` | 20 | 0.0% | 232.9 |
| app:`chrome_form` | 20 | 0.0% | 214.6 |
| app:`finder_modal` | 20 | 0.0% | 236.4 |
| app:`sheets` | 20 | 0.0% | 175.6 |
| app:`slack` | 20 | 0.0% | 253.0 |
| app:`system_settings` | 20 | 0.0% | 245.7 |

### Benchmark: `screenspot_pro_macos_pilot` (`n=25`)

- **Overall In-Box Accuracy:** `0.0%` · **Mean L2 Error:** `137.4 px`
- **Latency:** p50 `0.00 ms` · p95 `0.00 ms`

| Slice | Count | In-Box Acc | Mean L2 (px) |
| :--- | :---: | :---: | :---: |
| type:`icon` | 13 | 0.0% | 136.3 |
| type:`text` | 12 | 0.0% | 138.6 |
| app:`macos_android_studio` | 25 | 0.0% | 137.4 |
