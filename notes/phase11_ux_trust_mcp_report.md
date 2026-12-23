# Phase 11 Report — Skyfall-Grade UX, Per-App Trust Policies, Pluggable Voice & Local MCP Bridge

- **Branch:** `phase-11/ux-voice-and-mcp`
- **Colab spend:** **`0.00 CUs`** (100% local M4 MacBook Air engineering & verification)
- **Test suite:** `.venv/bin/pytest -q` → **`98 passed, 1 skipped in 17.99s`** (+11 new Phase 11 tests, zero regressions across Phases 1–10)

---

## 1. What Shipped (All 4 Pillars from `notes/skyfall_learnings_and_roadmap.md`)

### Pillar 1 — Visual Feedback, Target-App Chip, Action Tag Reticle & Floating Answer/Step Card (`mantis/runner/menubar_app.py`, `mantis/runner/executor.py`)
- **Target-app chip on bottom pill (`format_pill_status`):** Displays compact frontmost-app context across every state (`Listening · Chrome`, `Thinking · Finder`, `✓ Forward · Mail · 84 ms`, `Answer · System Settings · 74 ms`, `👁 Preview · Safari`, `Paused · SecurityAgent`).
- **Action Tag tooltip beside the click reticle (`format_action_tag`, `reticle_style_for_mode`, `on_action_tag_callback`):** Displays Skyfall-style labeled tooltips right next to the target ring (`click "Forward"`, `type "pizza ovens"`, `preview click "Forward"`), plus an indigo **Preview (`"Just Show Me"`)** mode while keeping plain `"strike"` and `"destructive"` reticle modes 100% backward-compatible.
- **Non-activating floating Answer / Step Card (`_build_answer_card`, `compute_answer_card_geometry`, `build_answer_card_state`):**
  - `NSPanel` with `NSWindowStyleMaskNonactivatingPanel`, `becomesKeyOnlyIfNeeded=True`, and **`NSWindowSharingNone`** (`apply_screenshot_exclusion`) so it never steals focus and never appears in Quartz screenshots.
  - Positioned cleanly centered above the bottom voice pill, displaying screen Q&A answers (`"Is Bluetooth currently on?" → "Yes"`), `ask`/`decline`/safety-pause explanations, and live multi-step progress with clickable **`Stop (Esc)`** and **`Undo (⌘Z)`** controls.

### Pillar 2 — Per-App Trust Policies & Automatic Password-Prompt Pause (`mantis/runner/safety.py`, `mantis/runner/executor.py`, `mantis/runner/menubar_app.py`)
- **`AppPolicyStore` (`~/.mantis/app_policies.json`, mode `0o600`):**
  - Persists `"always_allow"`, `"show_only"` (**Just Show Me** — grounds targets and displays the purple preview reticle without ever injecting clicks/keystrokes), and `"ask"` per normalized bundle ID / app name.
  - Keeps `"allow_once"` strictly in memory (never written to disk).
- **Native macOS 4-option permission prompt & status-bar submenu:** First live action in an `"ask"` app prompts `Allow Once` / `Always Allow` / `Just Show Me` / `Cancel`, and the status-bar **App Trust Policies** submenu allows one-click switching or resetting policies at any time.
- **Automatic security-prompt & password-field pause (`is_system_security_prompt`):** Hard-blocks macOS system security/Touch ID/TCC prompts (`SecurityAgent`, `LocalAuthenticationUIAgent`, `CoreServicesUIAgent`, `universalAccessAuthWarn`, etc.) and any focused `AXSecureTextField` — even if the underlying app has `"always_allow"`!

### Pillar 3 — Pluggable Local Voice Architecture + Optional Parakeet TDT & VAD (`mantis/runner/voice.py`, `mantis/runner/cli.py`)
- Preserves zero-latency hold-to-talk **`Right ⌥` + Whisper MLX** (`~65 ms`, `0.15 GB`) as the default.
- Adds `STTBackend` protocol, `create_transcriber()`, and lazy optional **`SherpaOnnxParakeetTranscriber`** (`--stt-backend parakeet_onnx --parakeet-dir ...`) for CPU/CoreML Parakeet TDT 0.6B int8 without Metal GPU contention or mandatory new pip dependencies.
- Adds pure-Python **`SpeechEndpointDetector`** (RMS energy + optional Silero VAD probability hook) and **`strip_wake_phrase()`** (`"Hey Mantis, open Finder"` → `(True, "open Finder")`) ready for optional hands-free listening.

### Pillar 4 — Local-Only MCP Server (`mantis/runner/mcp_server.py`, `mantis/runner/cli.py`)
- Exposes **`look`** (read-only compact AX snapshot with auto-redaction on sensitive/restricted apps or password prompts) and **`act`** (executes via `MantisEverydayRunner` with preview/execute modes) over standard **JSON-RPC 2.0** via **stdio** (`mantis --mcp` or `mantis mcp`) OR a private **`AF_UNIX` domain socket** (`chmod 0o600`, **zero TCP/IP network ports ever opened**).
- Enforces stricter MCP guardrails (`MCP_HARD_BLOCKED_APPS`: terminals, System Settings, Disk Utility, Activity Monitor, plus sensitive apps and password prompts) and **mandatory human approval (`confirm_fn`)** before any live `act` execution (default-deny when approval is unavailable).
- Updated `mantis doctor` and `_build_runner()` in `mantis/runner/cli.py` to auto-discover the Phase 10 4-bit MLX semantic AX router (`artifacts/phase10/mantis-router-qwen3.5-0.8b-4bit`).

---

## 2. Real Verification Commands & Observed Results

```bash
# 1. Full test suite across all 11 phases
.venv/bin/pytest -q
# -> 98 passed, 1 skipped in 17.99s

# 2. Live M4 Air CLI doctor check
.venv/bin/python -m mantis.runner.cli doctor
# -> metal_available: true ("Apple M4")
# -> bundle_ready: true ("artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit", 0.813 GB)
# -> router_bundle_ready: true ("artifacts/phase10/mantis-router-qwen3.5-0.8b-4bit")

# 3. Live JSON-RPC 2.0 MCP stdio smoke test (`initialize` + `tools/list` + live `look`)
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"look","arguments":{}}}\n' \
  | .venv/bin/python -m mantis.runner.cli mcp --look-only
# -> protocolVersion "2024-11-05", tools ["look", "act"], live 51-element macOS AX snapshot
```
