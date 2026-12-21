# Phase 8 — Mantis v3 Targeted Continuation Training, MLX Export & M4 Air Verification Report

- **Model:** `Qwen/Qwen3.5-0.8B` (`853.6M` params, no `lm_head`) + `CrossAttentionPointerHead` (`proj_dim=256`, `2.5 MB`) — **zero architecture/latency/memory overhead vs. v2**
- **Initialization (Zero Wasted Work):** Warm-started directly from `artifacts/phase6b/mantis_v2_final/best` (`stage_a_steps=0`, `3,000` Stage-B continuation steps, `eff_bs=64`, `llm_lr=1.5e-5`, `vision_lr=8e-6`, `head_lr=4e-5`)
- **Final Balanced Corpus:** **`125,122`** strictly leakage-firewalled pairs (`20,197` verified icons · `35,837` multi-scale `288–512 px → 384×384` zoom crops including `9,758` deliberate edge-jitter crops · `33,978` macOS replay anchors)
- **Training Hardware & Cost:** Google Colab **NVIDIA L4** (`22 GB`, full `bf16`, `7.98 GB` peak VRAM) · **`37.77 CUs` total Phase 8 spend** (`130.01 → 92.24 CUs` remaining, `0` active assignments): `11.61 CUs` initial prep+mining+poisoned pilot, `~7.7 CUs` idle during a `colab-cli 0.8.0` bare-exec hang, `2.05 CUs` clean pilot gate, **`15.92 CUs`** full `3,000`-step `mantis_v3_final` continuation + SHA-256 download
- **Production MLX Bundle:** `artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit` (`790.4 MB` disk · `0.816 GB` weights · `1.306 GB` peak MLX · **`254.1 ms` fresh / `15.5 ms` cached / `36.4 ms` live E2E Quartz+ground repeat**)
- **Raw Verification Data:**
  - [phase8_everyday100_mlx.json](../benchmarks/results/phase8_everyday100_mlx.json)
  - [phase8_screenspot_v2_1stage_mlx.json](../benchmarks/results/phase8_screenspot_v2_1stage_mlx.json)
  - [phase8_screenspot_v2_2stage_mlx.json](../benchmarks/results/phase8_screenspot_v2_2stage_mlx.json)
  - [phase8_screenspot_v2_768_frontier_mlx.json](../benchmarks/results/phase8_screenspot_v2_768_frontier_mlx.json)
  - [phase8_skydive_v3_mlx.json](../benchmarks/results/phase8_skydive_v3_mlx.json)

---

## 1. Executive Summary (`Mantis v2` → `Mantis v3` on Real M4 Air MLX `6-bit`)

Warm-starting from `mantis_v2_final/best` on fresh unseen icon-heavy web shards (`SeeClick 20+`), `OS-Atlas Linux + macOS`, multi-scale edge-jittered zoom crops, and balanced macOS replay pushed **Stage-1 local macOS grounding to `95.0%`** (with **`96.5%` icons** and **`95.0%` `<24px` micro-targets**) and lifted **zero-shot `ScreenSpot-v2` 1-stage by `+2.8 pp` (`+5.5 pp` icons, `+6.3 pp` micro)** at identical M4 Air latency & memory:

| Benchmark (M4 Air MLX `6-bit`, isolated subprocesses) | Mantis v2 (`6-bit`) | **Mantis v3 (`6-bit`)** | Delta |
| :--- | :---: | :---: | :---: |
| **`Everyday macOS 100`** (`n=100`, 1-stage `640×384`) | `92.0%` (`4.48 px` L2) | **`95.0%`** (**`3.86 px`** L2) | **`+3.0 pp`** / **`-0.62 px`** |
| └ `Everyday 100` **icons** (`n=29`) | `86.2%` | **`96.5%`** *(28/29)* | **`+10.3 pp`** |
| └ `Everyday 100` **`<24px` micro-targets** (`n=40`) | `85.0%` | **`95.0%`** *(38/40)* | **`+10.0 pp`** |
| └ `Everyday 100` **`finder_modal`** (`n=20`) | `80.0%` | **`95.0%`** | **`+15.0 pp`** |
| **`ScreenSpot-v2`** zero-shot 1-stage (`n=400`, `640×400`) | `63.0%` (`46.82 px`) | **`65.8%`** (`48.89 px`) | **`+2.8 pp`** |
| └ `ScreenSpot-v2` 1-stage **icons** (`n=165`) / **micro** (`n=48`) | `44.2%` / `31.2%` | **`49.7%`** / **`37.5%`** | **`+5.5 pp`** / **`+6.3 pp`** |
| **`ScreenSpot-v2 Native`** 2-stage (`640×400` + `384×384`) | **`80.5%`** (`105.7 px`) | `79.5%` (`109.5 px`) | `-1.0 pp` *(macOS desktop `82.9% → 85.4%`, icons tied `68.5%`)* |
| **`ScreenSpot-v2 Native`** 2-stage (`768×480` + `384×384`, Pillar 3 check) | — | **`81.0%`** (**`93.3 px`**, micro **`75.0%`**) | `+1.5 pp` / `+10.4 pp` micro vs `640×400` (`578 ms`, `1.56 GB`) |
| **Phase 7 Skydive Latency p50** (fresh / fuzzy+KV cached) | `243.0 ms` / `13.0 ms` | **`254.1 ms`** / **`15.5 ms`** | `<300 ms` target passed (`36.4 ms` live E2E Quartz+ground repeat) |
| **Peak MLX Memory** (`weights_active`) | `1.31 GB` (`0.82 GB`) | **`1.31 GB`** (`0.82 GB`) | `<1.5 GB` target passed |

---

## 2. Key Scientific Finding — Why the 400-Step Pilot Gate Paid for Itself

The Phase 8 sanity-first pilot gate caught a major third-party dataset defect before the full 3,000-step run:

1. **Pilot 1 (`mantis_v3_pilot`, with `Aria-UI/Aria-UI_Data` desktop + `3×` hard-miss mining):**
   - `ScreenSpot-v2 Native 2-stage` **dropped `79.5% → 75.0%`** (icons `67.3% → 60.6%`) and `Everyday 100` dropped `92.0% → 90.0%`.
   - **Root cause exposed by `phase8_mine_hard_examples.py`:** `v2`'s hit rate on `aria_ui_desktop` was only **`9.5%`** (vs. `88.0%` Playwright, `61.8%` WaveUI, `45.7%` ShowUI-desktop, `39.2%` SeeClick, `33.2%` OS-Atlas). Direct inspection of raw `aria_ui_desktop_fix_batch_2_with_instructions.json` revealed it dumps entire Ubuntu AT-SPI trees including occluded/off-screen elements (`max_y = 2504` on `1920×1080` screenshots, 200+ hidden nodes/screen).
   - `3×` hard-miss upsampling then amplified those corrupted AT-SPI labels into **`142,584 / 332,694` (`43%`)** of the mined training set — proving that naive hard-miss upsampling amplifies label noise whenever a corpus contains occluded/mislabeled boxes.
2. **Pilot 2 (`mantis_v3_pilot_clean`, dropping `aria_ui_desktop` & `3×` hard-miss amplification):**
   - On the remaining `101,317` clean pairs, in just **200 steps**, `ScreenSpot-v2` 1-stage jumped to `65.0%` (`icon +5.5 pp`, `micro +6.3 pp`) and 2-stage jumped to **`81.75%`** (`icon 72.1%`, `micro 72.9%`), while flagging that `Everyday macOS 100` needed a stronger macOS replay ratio (`87–89%` at `5.4%` Playwright share).
3. **Final Balanced Mix (`125,122` pairs):**
   - Boosted macOS + WaveUI replay anchors (`Playwright 2×`, `OS-Atlas macOS 2×`, `ShowUI-desktop 1.5×`, `WaveUI 1.5×`) alongside `49.1k` unseen icon-heavy `SeeClick` (`shard_offset=20`) and `15.3k` fresh `OS-Atlas Linux` (`0` Aria-UI, `0` eval leaks across `1,267+` indexed screens).

| Source (`phase8_v3_balanced`) | Clean Pairs | Role in Corpus |
| :--- | :---: | :--- |
| `moondream/seeclick` (shards `20+`, `icon_heavy=True`) | `49,139` | 100% unseen real web pages prioritizing `hover` icons & `<40px` controls |
| `agentsea/wave-ui` (`desktop` + `web`, `1.5×` replay) | `26,727` | High-cleanliness multi-domain GUI controls & rich descriptions |
| `OS-Copilot/OS-Atlas-data` (`linux` fresh + `macos 2×` replay) | `25,824` | Native desktop AX + Linux AT-SPI icon-prioritized interactive controls |
| `showlab/ShowUI-desktop` (`1.5×` macOS Retina replay) | `12,554` | Native `3360×2100` macOS desktop across 4 instruction styles |
| `playwright_synth` (`2×` macOS replay, disjoint seeds) | `10,878` | Anti-forgetting macOS Slack/Chrome/Sheets/Settings/Finder anchor |
| **Total Clean Train** | **`125,122`** | **`20,197` icons · `35,837` multi-scale zoom crops (`9,758` edge-jitter)** |

---

## 3. Colab L4 Continuation Progression (`mantis_v3_final`, Full `bf16`, `eff_bs=64`)

| Step | `Everyday 100` (Acc / L2 / Icon / Micro) | `ScreenSpot-v2` 1-Stage (Acc / L2 / Icon) | `ScreenSpot-v2 Native` 2-Stage (Acc / L2 / Icon) |
| :---: | :---: | :---: | :---: |
| `0` *(`v2` baseline)* | `92.0%` / `4.4 px` / `82.8%` / `85.0%` | `63.2%` / `46.6 px` / `44.2%` | `79.5%` / `109.5 px` / `67.3%` |
| `300` | `90.0%` / `4.6 px` / `82.8%` / `85.0%` | `65.0%` / `45.8 px` / **`51.5%`** | `80.8%` / `107.1 px` / `70.3%` |
| `600` | `89.0%` / `4.8 px` / `89.7%` / `80.0%` | `65.0%` / **`42.8 px`** / `50.3%` | **`81.5%`** / **`99.1 px`** / **`73.3%`** |
| `900` | `91.0%` / `4.4 px` / `93.1%` / `92.5%` | `65.0%` / `47.4 px` / `47.9%` | `80.5%` / `112.4 px` / `69.7%` |
| `1500` | `94.0%` / `3.8 px` / `93.1%` / `92.5%` | `65.8%` / `44.4 px` / **`51.5%`** | `80.0%` / `102.5 px` / `70.3%` |
| `2100` | `93.0%` / `3.9 px` / `93.1%` / `95.0%` | `65.2%` / `46.7 px` / `49.7%` | `79.8%` / `109.6 px` / `67.3%` |
| `2700` | `93.0%` / `3.7 px` / `93.1%` / `95.0%` | **`66.0%`** / `46.3 px` / `50.3%` | `79.2%` / `109.7 px` / `67.9%` |
| **`3000` *(`best`)*** | **`95.0%` / `3.6 px` / `96.5%` / `95.0%`** | **`65.8%`** / `46.2 px` / `50.3%` | `79.2%` / `110.9 px` / `67.9%` |

---

## 4. M4 Air MLX Quantization Retention, Speed/Accuracy Frontier & Skydive Harness

### Quantization Retention (`mantis_v3_final/best` on M4 Air Metal GPU)

| Bundle | Disk (MB) | Weights (GB) | Peak MLX (GB) | `Everyday 100` (Acc / L2) | `ScreenSpot-v2` 1-Stage (Acc / L2) | `ScreenSpot-v2` 2-Stage (Acc / L2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3_mlx_6bit_g64` *(default)*** | **`790.4`** | **`0.82`** | **`1.31–1.35`** | **`95.0%`** / **`3.86 px`** | **`65.8%`** / `48.89 px` | `79.5%` / `109.52 px` |
| `v3_mlx_4bit_g64` *(min-RAM)* | `611.1` | `0.63` | `1.17` | `92.0%` / `3.98 px` | `63.5%` / `45.42 px` | — |

### Pillar 3 Stage-1 Resolution Speed/Accuracy Frontier (`v3_mlx_6bit_g64`, 0 Architecture Change)

| Mode (`ScreenSpot-v2 Native`, `n=400`, M4 Air MLX `6-bit`) | Overall Acc | Icon Acc | Micro Acc | Mean L2 | Latency p50 | Peak MLX |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1-Stage `640×400` *(everyday default)* | `65.8%` | `49.7%` | `37.5%` | `48.9 px` | `254 ms` *(fresh)* / `15.5 ms` *(cached)* | `1.31 GB` |
| 1-Stage `768×480` *(hi-res Stage-1)* | **`74.5%`** | **`61.2%`** | `43.8%` | `96.8 px` | `336.7 ms` | `<1.56 GB` |
| 2-Stage `640×400 + 384×384` | `79.5%` | `68.5%` | `64.6%` | `109.5 px` | `~410 ms` | `1.35 GB` |
| 2-Stage `768×480 + 384×384` *(max accuracy)* | **`81.0%`** | **`69.1%`** | **`75.0%`** | **`93.3 px`** | `578.1 ms` | `1.56 GB` |

### Phase 7 Skydive Harness Verification (`v3_mlx_6bit_g64`, M4 Air)
- **Fresh screen p50:** **`254.1 ms`** (`<300 ms` target passed) · **Fuzzy + KV-prefix repeat p50:** **`15.5 ms`** (`14.2 ms` on 19× form sim, `75/75` fuzzy hits, `0.16 px` mean coordinate drift vs. uncached).
- **Live macOS E2E Quartz capture + Mantis ground:** `263.7 ms` fresh (`9.8 ms` Quartz + `253.9 ms` ground) / **`36.4 ms` p50 repeat** (`8.0 ms` Quartz + `28.3 ms` ground).
- **Peak MLX memory:** **`1.306 GB`** (`0.816 GB` weights — `<1.5 GB` target passed).
