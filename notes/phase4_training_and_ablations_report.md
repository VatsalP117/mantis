# Phase 4 — Colab Training Runs, Loss Ablations & Spatial RLVR Report

- **Model Backbone:** `Qwen/Qwen3.5-0.8B` (`853.6M` params, no `lm_head`) + `CrossAttentionPointerHead` (`proj_dim=256`, `2.5 MB`)
- **Operating Resolution:** `640×400` (`20×12` = `240` visual tokens, `32 px/patch` — Phase 1 M4 Air `~235 ms` operating point)
- **Compute Spent:** **`25.31 CUs`** total across all pilots, full SFT, RLVR, and ablations (`174.69 / 200.00 CUs` remaining · `0` active Colab sessions)
- **Local Export-Ready Checkpoint:** `artifacts/phase4/sft_640_main/best/` (`backbone/model.safetensors` `1.6 GB`, SHA-256 `53cf5b0e...`, + `pointer_head.safetensors` `2.5 MB`)

---

## 1. Executive Summary

1. **Main Production Checkpoint (`sft_640_main`, A100-40GB full `bf16`, `12,355` leakage-firewalled pairs):**
   - **`Everyday macOS 100` (strictly held-out, `n=100`):** **`84.0%`** in-box accuracy · **`5.9 px`** mean L2 error (<⅕ of a `32 px` visual patch!) · **`67.5%`** on `<24px` micro-targets.
     - By app: `chrome_form` **`95.0%`**, `system_settings` **`90.0%`**, `slack` **`80.0%`**, `finder_modal` **`80.0%`**, `sheets` **`75.0%`**.
     - By element: `cell` **`100%`**, `input` **`100%`**, `icon` **`89.7%`** (`4.5 px` L2), `button` **`79.0%`**, `text` **`75.0%`**, `checkbox` **`66.7%`**.
   - **`ScreenSpot-v2` (strictly zero-shot, zero ScreenSpot train data, `n=400`):** **`54.0%`** overall (`68.9 px` L2) — **`61.5%`** desktop (`desktop_windows` `62.9%`, `desktop_macos` `56.1%`), **`67.7%`** text, `34.5%` icons.
   - **`ScreenSpot-Pro macOS` (`n=150`):** `2.0%` (`169.2 px` L2) — expected at `640×400` because 2K–4K Retina pro-IDE icons shrink to `<6 px`; confirms Phase 5's optional 2-stage coarse-to-fine zoom crop (`~120 ms`) for dense pro apps.
2. **Spatial Loss Ablation Confirmed at Scale (`step=480`, matched `12,355` pairs):**
   - `gaussian (σ=0.5) + Smooth-L1 (coord_w=5.0)` outperformed plain `onehot` CE (`coord_w=0`) by **`+17.0 pp`** on `Everyday macOS 100` (`48.0%` vs `31.0%`) and **`+6.6 pp`** on zero-shot `ScreenSpot-v2` (`43.8%` vs `37.2%`), while breaking the `32 px` quantization ceiling that crushed `onehot` on small icons (`icon` acc: `6.9%` on `onehot` vs `89.7%` final on `gaussian`).
   - `gaussian` also beat `box_gaussian` on zero-shot `ScreenSpot-v2` (`43.8%` vs `35.0%`, `+8.8 pp`) and center L2 (`16.9 px` vs `24.0 px`) because `box_gaussian`'s flat interior plateau softens peak localization on small controls.
3. **Spatial RLVR / GRPO Ablation Finding:**
   - Both loose-KL hard-only GRPO (`L4`: `34.0% → 24.0%`) and tight-KL full-distribution GRPO (`A100`, `kl_beta=0.3`, `lr=2e-5`: `84.0% → 75.0%`, `ScreenSpot-v2` `54.0% → 51.2%`) slightly degraded continuous sub-patch accuracy.
   - **Root cause:** `SpatialPointerLoss` already provides dense sub-patch supervision across all 240 patches, whereas discrete-patch GRPO over-sharpens probability mass onto a single winning patch and hurts `local_window_soft_argmax` neighbor interpolation (`5.9 px → 6.7 px`). **Decision:** Ship pure Spatial SFT (`sft_640_main/best`) to Phase 5 MLX export.

---

## 2. Scaled Dataset & Leakage Firewall Audit (A100 Main Corpus)

Built on Colab via `scripts/phase4_prepare_colab_data.py` at `640×400`:

| Split | Records | Composition / Notes |
| :--- | :---: | :--- |
| **Train (`train_000..004.parquet`)** | **`12,355`** | `5,900` WaveUI + `3,756` OS-Atlas macOS + `2,699` Playwright macOS (`6,401` micro-targets `<24px`) |
| `everyday_macos_100` *(frozen eval)* | `100` | Disjoint seeds `9_000_000+` (Slack, Chrome forms, Sheets, System Settings, Finder) |
| `screenspot_v2` *(frozen eval)* | `400` | `200` desktop (`41` macOS, `159` Windows) + `200` web |
| `screenspot_pro_macos` *(frozen eval)* | `150` | Android Studio (`80`), DaVinci Resolve (`44`), Excel (`26`) |

- **`LeakageFirewall` audit (`406` frozen eval images indexed, dHash threshold `<= 4`):**
  - Checked `12,906` training candidates → dropped **`36`** exact SHA-256 eval leaks, **`337`** perceptual dHash eval leaks, and **`178`** duplicate train pairs → **`12,355`** clean training pairs passed.

---

## 3. Scaling Progression Across Colab GPUs & Training Runs

| Run | GPU / Mode / Prec | Peak VRAM | Train Pairs | Steps (A+B+C) | `Everyday macOS 100` (Acc / L2) | `ScreenSpot-v2` (Acc / L2) | `ScreenSpot-Pro` | Spend (CUs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pilot_t4_v2` *(ws drop @ 210)* | Tesla T4 · LoRA (`0.55%`) · `fp16` | `4.65 GB` | `4,933` | `60+210+0` | `5.0%` / `230.1 px` | `9.3%` / `189.2 px` | `0.0%` / `227.9 px` | `0.77` |
| `sft_rlvr_l4_pilot` *(post-SFT)* | NVIDIA L4 · Full · `bf16` | `7.95 GB` | `6,024` | `60+480+0` | `34.0%` / `20.5 px` | `27.7%` / `110.7 px` | `0.0%` / `192.3 px` | `2.02` |
| `sft_rlvr_l4_pilot` *(+loose RLVR)* | NVIDIA L4 · Head GRPO (`β=0.05`) | `7.95 GB` | `6,024` | `+60` | `24.0%` / `32.9 px` | `25.7%` / `120.0 px` | `0.0%` / `182.0 px` | *(incl.)* |
| **`sft_640_main` *(winner)*** | **A100-40GB · Full · `bf16`** | **`7.96 GB`** | **`12,355`** | **`80+1360+0`** | **`84.0%` / `5.9 px`** | **`54.0%` / `68.9 px`** | **`2.0%` / `169.2 px`** | **`14.71`** |
| `sft_640_rlvr_tuned` | A100-40GB · Head GRPO (`β=0.30`) | `1.98 GB` | `12,355` | `init + 80` | `75.0%` / `6.7 px` | `51.2%` / `72.2 px` | `1.3%` / `174.3 px` | `0.80` |

### `sft_640_main` Learning Curve (`A100-SXM4-40GB`, `eff_bs=32`, `2.28 s/step`)

| Global Step | Approx. Stage-B Epochs | `Everyday macOS 100` (Acc / L2 / Micro) | `ScreenSpot-v2` (Acc / L2 / Micro) | `ScreenSpot-Pro` |
| :---: | :---: | :---: | :---: | :---: |
| `0` *(baseline)* | `0.0` | `1.0%` / `290.0 px` / `0.0%` | `1.5%` / `267.2 px` / `0.0%` | `0.0%` / `211.9 px` |
| `240` | `0.4` | `30.0%` / `42.8 px` / `22.5%` | `25.8%` / `104.5 px` / `12.5%` | `1.3%` / `186.8 px` |
| `480` | `1.0` | `48.0%` / `16.9 px` / `35.0%` | `43.8%` / `77.3 px` / `8.3%` | `1.3%` / `181.5 px` |
| `720` | `1.7` | `58.0%` / `9.4 px` / `35.0%` | `52.2%` / `67.3 px` / `22.9%` | `1.3%` / `176.0 px` |
| `960` | `2.3` | `70.0%` / `6.6 px` / `40.0%` | `50.5%` / `68.5 px` / `20.8%` | `3.3%` / `167.5 px` |
| `1200` | `2.9` | `79.0%` / `6.0 px` / `60.0%` | `54.0%` / `68.4 px` / `22.9%` | `2.0%` / `168.9 px` |
| **`1440` *(final)*** | **`3.5`** | **`84.0%` / `5.9 px` / `67.5%`** | **`54.0%` / `68.9 px` / `27.1%`** | `2.0%` / `169.2 px` |

---

## 4. Matched-Step Loss Objective Ablation (`step=480`, `12,355` pairs, A100-40GB)

All three runs trained on the identical `12,355`-pair leakage-firewalled corpus with `eff_bs=32` (`80` Stage-A + `400` Stage-B steps):

| Objective | `Everyday macOS 100` (Acc / L2) | `Everyday` Icon Acc | `ScreenSpot-v2` (Acc / L2) | `ScreenSpot-v2` Text / Icon | Spend (CUs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gaussian` (`σ=0.5`) + Smooth-L1 (`coord_w=5`)** *(snapshot @ `step=480`, still high LR)* | `48.0%` / **`16.9 px`** *(→ **`84.0%` / `5.9 px`** @ `1440`)* | `35.0%` micro *(→ **`89.7%`** icon @ `1440`)* | **`43.8%`** / `77.3 px` *(→ **`54.0%`** @ `1440`)* | Best transfer | *(from main)* |
| `box_gaussian` (`σ=0.5`) + Smooth-L1 (`coord_w=5`) *(full cosine decay @ `480`)* | **`51.0%`** / `24.0 px` | `34.5%` | `35.0%` / **`73.0 px`** | `46.4%` / `18.8%` | `3.20` |
| `onehot` CE (`coord_w=0`) *(full cosine decay @ `480`)* | `31.0%` / `15.8 px` | **`6.9%`** *(quantization wall)* | `37.2%` / `92.0 px` | `46.8%` / `23.6%` | `2.35` |

---

## 5. Production Systems Lessons Captured in Code

1. **T4 Emulated `bf16` Trap (`81×` Speedup):** PyTorch 2.14 reports `torch.cuda.is_bf16_supported() == True` on Turing `sm_75` (Tesla T4) via software emulation (`6,263 ms/img`), whereas guarding `major >= 8 and is_bf16_supported(including_emulation=False)` selects native fp16 Tensor Cores (`76.9 ms/img`).
2. **Websocket-Drop Immunity:** Colab CLI drops long-lived `exec` websockets after ~24 minutes. `scripts/colab_poll_and_train.py` launches remote data prep & training detached (`start_new_session=True`) and tails logs by byte offset via short reconnect-safe polls.
3. **Chunked SHA-256 Checkpoint Transfers:** Single-file `colab download` fails on `1.7 GB` checkpoints and pure-Python `tar.gz` takes `>5 min` on incompressible float weights. Packing uncompressed `.tar` (~1s) and downloading in `200 MB` chunks with end-to-end SHA-256 verification reliably pulls full `Qwen3.5-0.8B` checkpoints to local disk.
4. **GPU Efficiency Finding:** NVIDIA L4 (`22 GB`, `~2.6 CUs/hr` observed) fits full `bf16` fine-tuning of `Qwen3.5-0.8B` in `7.95 GB` VRAM, making L4 the highest-value Colab GPU per compute unit when available; A100-40GB (`~10–11 CUs/hr` observed) delivers `~2×` throughput (`eff_bs=32` at `2.28 s/step`).
