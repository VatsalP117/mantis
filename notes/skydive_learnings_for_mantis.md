# OpenAI Skydive Learnings for Mantis (Local macOS Runner & Post-v1 Roadmap)

> **Context:** OpenAI launched **Skydive** (Dec 2026), a real-time macOS computer-use interface inside the ChatGPT desktop app powered by GPT-6.1 Terra. This note captures what translates cleanly to **Mantis** (our 100% local, zero-cloud M4 Air visual pointer & runner) and what we should intentionally leave out of scope.

---

## 1. Strategic Validation: Why Mantis Still Wins Its Niche

- **Speed parity without the cloud:** Skydive's fastest cloud tier (ChatGPT Pro 500) reaches ~5 actions/sec (**~200 ms/click**) by streaming a continuous live video feed of the user's macOS screen to OpenAI's servers. Mantis hits **~235 ms/click (~4.2 actions/sec)** **100% locally on a 16GB M4 MacBook Air** (`<1.2 GB` RAM, zero screenshots or video ever leaving the laptop).
- **Privacy moat:** Streaming continuous desktop video to a cloud API is a non-starter for private forms, Slack DMs, internal dashboards, and personal PII — the exact core buckets in [GOAL.md](../GOAL.md).

---

## 2. High-Leverage Learnings to Apply in Mantis (Phase 5 / v1.1 Polish)

### 1. In-Memory Screen Capture + Visual Token / KV-Cache Reuse *(Highest Impact)*
- **Skydive insight:** Eliminating discrete screenshot capture/encode/upload round-trips is where much of the 10×–26× latency drop comes from.
- **Mantis local equivalent:**
  1. **Zero disk I/O capture & click injection:** Capture directly into memory via macOS `Quartz` (`CGDisplayCreateImage` / `ScreenCaptureKit`) and inject clicks via `CGEventCreateMouseEvent` — keeping OS overhead **`<10 ms`** instead of shelling out to `screencapture` + PNG disk round-trips.
  2. **Static-screen visual embedding / KV-cache reuse:** In Mantis (`Qwen3.5-0.8B` at `640×400`), vision encoding (`~93 ms`) + visual token prefill accounts for **~70% of our `235 ms` latency**. On multi-step flows over a mostly static screen (e.g., filling 6 fields of a form or clicking multiple controls in one window), run a cheap `<1 ms` pixel-diff / perceptual hash check on the captured frame. If unchanged (or only a tiny caret changed), **reuse the cached `240` visual patch tokens / prefill KV-cache** and only prefill the short new text query — dropping follow-up clicks from **`~235 ms` → `~50–70 ms`** (**>14 clicks/sec locally**).

### 2. Instant Human-Takeover Killswitch (`Esc` / Mouse-Move Abort)
- **Skydive insight:** Users trust fast computer-use agents only when taking back control is instant and zero-friction (moving the mouse or hitting `Esc` immediately yields control).
- **Mantis implementation (~20 lines):** Before every step in our multi-step runner loop, check cursor displacement (`>30 px` unexpected move since Mantis's last synthetic click) and listen for `Esc` via `Quartz` event tap. Any user intervention immediately cancels the remaining plan cleanly.

### 3. Transparent On-Screen Pointer Reticle / Confirmation Overlay
- **Skydive insight:** Drawing lightweight on-screen pointers/annotations directly over macOS apps makes the agent legible and builds trust.
- **Mantis implementation (~50 lines PyObjC `NSWindow` click-through overlay):**
  - **`--dry-run` / inspect mode:** Flash a translucent crosshair at `(x, y)` without clicking — instant visual debugging of real-world Retina grounding.
  - **Destructive-action guard (`GOAL.md` Section 3):** Before final `Send`, `Submit`, `Delete`, or `Pay`, highlight the target button on screen with a reticle and wait for a single Enter/hotkey confirmation.

### 4. End-to-End Pipeline Profiling (Not Just Model ms)
- **Skydive insight:** OpenAI had to optimize capture, transport, inference, and macOS client event injection together so no non-model link became the bottleneck.
- **Mantis rule:** Always benchmark and log the full breakdown on M4 Air (`capture_ms + resize_ms + vision_ms + llm_prefill_ms + pointer_head_ms + click_inject_ms`), targeting **`<15 ms`** total outside the MLX forward pass.

---

## 3. Explicitly Out of Scope (Do Not Copy)

- **Continuous live video / audio token streaming:** Requires massive server-side KV memory and continuous GPU burn; hurts battery life on a MacBook Air and isn't needed for hotkey-triggered everyday tasks.
- **Mid-speech conversational interruption:** Overkill for Mantis v1; hotkey text/quick-command + instant `Esc`/mouse abort covers 95% of the UX at 1% of the complexity.

---

## 4. Suggested Rollout Order (Post-Phase 5 Core)

1. **First (Phase 5 core):** 4-bit MLX export + in-memory `Quartz` capture/click + `<300 ms` M4 Air verification + System 1 / System 2 runner.
2. **Second (quick v1.1 PR, 0 Colab credits):** Add visual-cache / KV-cache reuse for multi-step forms (`~50–70 ms` repeat clicks), `Esc`/mouse-move killswitch, and the click-through reticle overlay for `--dry-run` and destructive-click confirmation.
