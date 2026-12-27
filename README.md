# Mantis

A 100% local, zero-cloud macOS visual pointer model, 1-token semantic Accessibility router, and native desktop runtime built for a 16 GB Apple Silicon MacBook Air. Training runs in PyTorch on Colab GPUs; everyday inference runs locally on Metal via Apple MLX so screenshots never leave the laptop.

Named after the praying mantis (the fastest visually guided strike in nature), it handles everyday desktop actions—clicking controls, opening apps, reading screen text, and filling local forms—with fast deterministic OS paths ahead of MLX vision.

> **Weights & data notice:** Trained checkpoints, datasets, and exported MLX bundles are excluded from git (`.gitignore`: `/artifacts/`, `/checkpoints/`, `/data/`, `*.safetensors`, `*.parquet`, `*.jsonl`). This repository contains the model architecture, data pipelines, training/export scripts, benchmarks, phase reports, tests, and macOS runtime.

---

## Architecture

Instead of decoding pixel coordinates token-by-token from a large language model, Mantis drops the language-model output head (`lm_head`) from a small vision-language backbone and predicts a 2D click heatmap in one forward pass. Around it sits a tiered macOS runtime that resolves structured controls via Accessibility and Apple Vision OCR before touching the pointer model.

```text
Voice (Right Option / Whisper MLX) or Text HUD (Cmd+Shift+M) or Local MCP
                               |
                               v
            +---------------------------------------+
            |   macOS Runner & Safety Gatekeeper    |
            |  - Per-app trust (~/.mantis/...)      |
            |  - Auto-pause on password/TCC prompts |
            |  - NSWindowSharingNone HUD / reticle  |
            +---------------------------------------+
                               |
        +----------------------+----------------------+
        |                      |                      |
        v                      v                      v
[Layer 0/1: OS & AX]    [Layer 1.5: Router v2]   [Layer 1.75: OCR]
- open -a / hotkeys     - Qwen3.5-2B (text-only) - Apple Vision.framework
- AXObserver live cache - 4-bit MLX, no ViT      - Dynamic NSBundle bridge
- Closed AXMenuBar      - 1-token route/decide   - In-memory CGImage
  (direct AXPress)        (9 routes incl. done)    (zero extra pip deps)
                               |
                               | fallback / icon-only / ambiguous
                               v
                   +-------------------------+
                   | Layer 2: Visual Pointer |
                   | - Qwen3.5-0.8B (6-bit)  |
                   | - No lm_head            |
                   | - CrossAttentionPointer |
                   |   Head (2.5 MB, 1-pass) |
                   | - Fuzzy + KV/recurrent  |
                   |   prefix cache          |
                   +-------------------------+
                               |
                               v
              Quartz CGEvent / AXPress Execution
```

- **Visual Pointer (`mantis/model/`, `mantis/mlx/runtime.py`):** `Qwen/Qwen3.5-0.8B` (`853.6M` params, `lm_head` removed) paired with `CrossAttentionPointerHead` (`proj_dim=256`, `2.5 MB`), outputting a 2D spatial probability map and continuous normalized `(x, y)` coordinates in one pass. Exported to 6-bit MLX (`g=64`) with `vision_tower` kept in `bf16` and `pointer_head` in `fp32`. Includes a masked fuzzy frame signature and an immutable prefix snapshot across Qwen3.5's hybrid attention/recurrent caches (`KVCache` + `ArraysCache`) so repeated clicks on mostly static screens skip re-prefilling.
- **Semantic AX Router (`mantis/mlx/router_runtime.py`, `mantis/data/router_dataset.py`):** Text-only `Qwen/Qwen3.5-2B` LoRA model (no vision tower) exported to 4-bit MLX (`g=64`). Projects `lm_head` only on the final token for 1-token decisions over serialized AX trees and Vision OCR text (`schema=v2`, 9 routes: `answer`, `ask`, `click`, `decline`, `done`, `open`, `press`, `scroll`, `type`). CLI and menu bar runner auto-discover Router v2 (`artifacts/phase12/mantis-router-v2-qwen3.5-2b-4bit`) and fall back to Phase 10 Router v1 (`0.8B`, 8 routes).
- **Native macOS Runtime (`mantis/runner/`):**
  - `AXObserver`-backed `LiveAXCache` watching 8 UI mutation notifications plus closed-menu `AXMenuBar` lookup (up to 3 levels deep, skipping ambiguous single-word labels unless explicitly qualified).
  - Zero-dependency Apple `Vision.framework` OCR bridge loaded via `Foundation.NSBundle` directly on in-memory Quartz `CGImage` captures.
  - Non-activating floating pill, action-tag reticle, and answer/step card configured with `NSWindowSharingNone` so Mantis UI never appears in Quartz screenshots.
  - Speculative prewarming on voice-key down (`Right Option`) and HUD open (`Cmd+Shift+M`), serialized with Whisper MLX via a shared `threading.RLock`.
  - Per-app trust policies (`ask`, `allow_once` in memory only, `always_allow`, `show_only` preview mode) stored at `~/.mantis/app_policies.json` (`0o600`). Automatically pauses on system security/TCC prompts (`SecurityAgent`, `LocalAuthenticationUIAgent`, etc.) and focused `AXSecureTextField` inputs even when an app is set to `always_allow`.
  - Pluggable local STT defaulting to Whisper MLX (`~63 ms`), with an optional lazy `sherpa-onnx` Parakeet TDT backend (`--stt-backend parakeet_onnx`).
- **Local-Only MCP Server (`mantis/runner/mcp_server.py`):** Exposes two JSON-RPC 2.0 tools—`look` (read-only compact AX snapshot with auto-redaction) and `act` (preview by default)—over stdio (`mantis mcp` / `mantis --mcp`) or a private `AF_UNIX` socket (`0o600`). Never opens a TCP/IP port, enforces a stricter blocklist (terminals, System Settings, Disk Utility, Activity Monitor), and requires human confirmation before any live `act` execution.

---

## Verified Results (16 GB M4 MacBook Air)

All inference numbers below come from isolated runs on a 16 GB M4 MacBook Air using raw benchmark JSONs in [`benchmarks/results/`](benchmarks/results/) and phase reports in [`notes/`](notes/).

### Visual Pointer Progression (6-bit MLX, `g=64`)

| Milestone | Training Pairs | Everyday macOS 100 | ScreenSpot-v2 (1-stage) | ScreenSpot-v2 Native (2-stage) | Fresh / Cached p50 | Peak MLX RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 5 · v1 | `12.4k` | `83.0%` (`5.96 px` L2) | `53.5%` (`69.97 px`) | `71.2%` (`166.97 px`) | `245.2 ms` / — | `1.30 GB` |
| Phase 6B · v2 | `103.1k` (incl. `384×384` zoom) | `92.0%` (`4.48 px` L2) | `63.0%` (`46.82 px`) | **`80.5%`** (`105.69 px`) | `247.4 ms` / `154.0 ms` (vision LRU) | `1.31 GB` |
| Phase 7 · v2 + Skydive | `103.1k` | `92.0%` (`91.0%` cached) | `63.0%` | **`80.5%`** | `243.0 ms` / `13.1 ms` (KV prefix) | `1.31 GB` |
| **Phase 8 · v3 (default)** | `125.1k` (balanced replay + icons) | **`95.0%`** (`3.86 px` L2) | **`65.8%`** (`48.89 px`) | `79.5%` (`109.52 px`) | `254.1 ms` / `15.5 ms` (KV prefix) | `1.31 GB` |

- On `Everyday macOS 100`, Mantis v3 hits **`96.5%`** on icons (`28/29`) and **`95.0%`** on `<24px` micro-targets (`38/40`).
- Optional hi-res Stage-1 frontier on v3 (`benchmarks/results/phase8_screenspot_v2_768_frontier_mlx.json`, `n=400`):
  - `768×480` 1-stage: **`74.5%`** (`96.79 px` L2, `336.71 ms` p50).
  - `768×480` + `384×384` 2-stage: **`81.0%`** (`93.29 px` L2, `578.07 ms` p50, `1.564 GB` peak MLX).
- Quantized v3 disk footprint: `790.4 MB` (`6-bit`, `0.816 GB` active weights) or `611.1 MB` (`4-bit`, `0.628 GB` active weights, `1.17 GB` peak MLX, `92.0%` Everyday 100).

### Phase 9 Local Harness Latencies (M4 Air, `mantis-v3-qwen3.5-0.8b-6bit`)

Measured from [`benchmarks/results/phase9_skyfall_harness_mlx.json`](benchmarks/results/phase9_skyfall_harness_mlx.json):

| Operation | Cold / Baseline p50 | Warm / Cached p50 | Notes |
| :--- | :---: | :---: | :--- |
| Mantis v3 pointer (`1280×800`) | `262.58 ms` | **`19.52 ms`** | Speculative prewarm, `0.000 px` mean/max drift |
| Prewarm no-op check | — | **`2.38 ms`** | Adaptive-stride signature skips `LANCZOS` resize |
| Live Retina Quartz + Mantis (`2940×1912`) | `286.05 ms` | **`41.20 ms`** | Zero resize on prefix hit |
| Projected post-release voice → click E2E | `399.35 ms` | **`104.50 ms`** | `63.3 ms` Whisper STT + `41.2 ms` cap/ground (`3.82×`) |
| `LiveAXCache` (`Antigravity`, 83 elements) | `188.26 ms` | **`0.10 ms`** | `AXObserver`-backed invalidation (`1,883×`) |
| Closed `AXMenuBar` (`Antigravity`, 85 items) | `9.23 ms` | **`0.00 ms`** | Direct `AXPress` without opening menus |
| Apple `Vision.framework` OCR (`1280×800`) | `8.29 ms` (warm) | **`0.45 ms`** | `4/4` synthetic accuracy; `28.45 ms` on `2940×1912` |

### Semantic AX Router: Phase 12 v2 (`2B`) vs. Phase 10 v1 (`0.8B`)

Measured in 4-bit MLX (`g=64`) on the strictly held-out `macpaw-research/UiPad` test split (`49` unseen macOS screens; [`benchmarks/results/phase12_router_v2_2b_mlx.json`](benchmarks/results/phase12_router_v2_2b_mlx.json) and [`benchmarks/results/phase10_router_uipad_mlx.json`](benchmarks/results/phase10_router_uipad_mlx.json)):

| Metric | Phase 10 Router v1 (`0.8B`, 4-bit) | Phase 12 Router v2 (`2B`, 4-bit) |
| :--- | :---: | :---: |
| Route schema / scored 1-token rows | `v1` (8 routes) / `804` | `v2` (9 routes incl. `done`) / `977` |
| **Composite 1-token accuracy** | `98.03%` | **`99.28%`** (`-0.23 pp` vs `bf16` step 960) |
| Router accuracy | `97.93%` (`n=434`) | **`98.62%`** (`n=579`) |
| `done` (`f`) route accuracy | N/A | **`98.97%`** (`96/97`) |
| Decide accuracy (`A..z` / `none`) | `96.17%` (`n=209`) | **`99.22%`** (`255/257`) |
| Decide `none` rejection (visual fallback) | `97.96%` (`n=49`) | **`100.00%`** (`49/49`) |
| Verify accuracy (`yes` / `no`) | **`100.00%`** (`n=161`) | **`100.00%`** (`141/141`) |
| Open-ended UiPad QA (exact match) | `33.73%` (`n=166`) | **`42.42%`** (`43.03%` normalized, `n=165`) |
| Cached-suffix latency (p50 / p95) | **`80.02 ms`** / `86.18 ms` | `126.05 ms` / `165.14 ms` |
| Fresh-screen AX prefill (p50 / p95) | **`348.79 ms`** / `634.49 ms` | `700.42 ms` / `1,334.85 ms` |
| Router disk / active MLX weights | `423.45 MB` / `0.424 GB` | `1,029.39 MB` / `1.059 GB` |
| Combined active / peak MLX w/ v3 Pointer | **`1.240 GB` / `1.336 GB`** | `1.969 GB` / `2.442 GB` (`2.242 GB` RSS) |

*Note on `phase12_router_v2_2b_mlx.json`: `memory.peak_mlx_gb` (`4.521 GB`) includes the `bf16` export step run in the same finalizer process. In a fresh inference process with Mantis v3 6-bit co-loaded, combined peak is `2.442 GB` MLX (`1.969 GB` active).*

### Known Limitations

- **Dense 4K pro apps:** `ScreenSpot-Pro macOS` (`n=150`) scored `2.0%` (`169.2 px` L2) at `640×400` in Phase 4 (`v1`) because sub-6 px icons vanish on the coarse first pass (`notes/phase4_training_and_ablations_report.md`). 2-stage zoom helps on dense screens but is opt-in (`--zoom auto|always`) to keep everyday latency low.
- **Open-ended screen QA & 4-bit `ask` sensitivity:** Exact-match UiPad QA is `42.42%` (`43.03%` normalized) on free-form numeric/sentence answers. On Router v2, `ask` dropped from `20/20` (`bf16`) to `17/20` (`4-bit`).
- **Fresh-screen Router v2 prefill:** Long serialized AX trees take `700.42 ms` p50 on a cold screen; the runtime hides this behind speculative prewarming during voice input or HUD open.
- **Platform scope:** Training/eval utilities run on PyTorch, while the desktop runner (`AXObserver`, `Vision.framework`, Quartz capture, floating HUD, `pyobjc` dependencies) is macOS-specific.

---

## Repository Structure

```text
mantis/
├── mantis/
│   ├── data/          # Dataset adapters, leakage firewall, zoom crops, Playwright synth, AX harvester, router dataset
│   ├── eval/          # Offline grounding evaluator
│   ├── mlx/           # MLX export, pointer head, pointer runtime (hybrid prefix cache), router export & runtime
│   ├── model/         # MantisPointerModel (Qwen3.5 w/o lm_head), CrossAttentionPointerHead, spatial losses
│   ├── runner/        # AXObserver cache, closed-menu AX, Vision OCR, executor, planner, safety, voice, HUD, MCP, CLI
│   └── train/         # PyTorch pointer trainer, router LoRA trainer, RLVR/GRPO helpers, eval bridge
├── benchmarks/        # Isolated M4 Air MLX benchmark scripts & raw JSON results (benchmarks/results/)
├── notebooks/         # Colab training notebook (Phase 12 Router v2 2B)
├── notes/             # Phase 1–12 engineering reports and design notes
├── scripts/           # Data prep, Colab launchers, MLX export/eval, benchmark runners, app bundler
├── tests/             # pytest suite covering Phases 2–12
├── pyproject.toml     # Package metadata, dependencies, optional extras, and `mantis` CLI entrypoint
├── GOAL.md            # Original scope, latency/memory targets, and phased plan
├── AGENTS.md          # Repo workflow conventions
├── CLAUDE.md          # Agent instructions
└── SUPPORTING_PROJECTS.md
```

---

## Setup & Tests

Requires **Python `>=3.12`**. On macOS Apple Silicon, install the package with the `macos` extra (PyObjC bindings for `ApplicationServices` and `Quartz`) and dev test dependency:

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# Core + macOS runtime bindings + pytest
pip install -e ".[macos]" pytest

# Optional: Playwright synthetic UI data generator
pip install -e ".[synth]"
```

Run the test suite:

```bash
pytest -q
```

*(Last recorded run in [`notes/phase12_router_v2_report.md`](notes/phase12_router_v2_report.md): `113 passed, 1 skipped` on M4 Air.)*

### CLI Entrypoints

`pyproject.toml` installs the `mantis` console script (`mantis.runner.cli:main`). Most commands default to safe `--dry-run` mode unless `--live` is passed:

```bash
mantis doctor                              # Check Metal GPU, local MLX bundles, and macOS permissions
mantis setup                               # Trigger Accessibility / Screen Recording permission prompts
mantis click "Export CSV button"           # Dry-run 1-step click (add --live to actually click)
mantis run "open System Settings and turn off Bluetooth"
mantis interactive                         # Keep models resident in RAM for repeated commands
mantis app                                 # Launch native menu bar app + Cmd+Shift+M HUD / Right Option voice
mantis mcp --look-only                     # Read-only local MCP server over stdio (add --socket PATH for AF_UNIX)
```

---

## License

[MIT](./LICENSE) — Copyright (c) 2026 Vatsal Patel.
