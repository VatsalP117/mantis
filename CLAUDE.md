# Mantis — Project Instructions (Agent-Driven, PR-Oversight Mode)

> See [GOAL.md](GOAL.md) for the North Star spec, task buckets, speed/accuracy targets, and phased roadmap.

---

## 1. Project Goal & Priority Context

Build and train **Mantis**, a **speed-first macOS visual pointer model** (~0.5B–1.5B backbone + fast vision encoder + single-pass cross-attention pointer head) targeting **~150–300ms local click grounding on a 16GB M4 MacBook Air (MLX)**, trained with **Google Colab (~200 credits/month)**, wired into a 100% local everyday macOS runner.

* **Priority:** This is a **low-time side project** (~1 hr/week when free/bored). Vatsal's main 6-month focus is his Backend / AI Systems track (`../llmgate` and `../interview-drills`).
* **Mode:** **Agent-driven / vibe-coded execution with lightweight human oversight.** Do **NOT** run Socratic quizzes, skill-map leveling, or deep ML theory lessons. Keep friction near zero.
* **Guardrail against scope creep:** Stay strictly inside `mantis` and [GOAL.md](GOAL.md). Do **not** propose spawning new companion repos, new sub-projects, or bloated specs.

---

## 2. Hardware & Budget

* **Local:** 16GB M4 MacBook Air (Apple Silicon / MLX) — latency benchmarking, local data harvesting (`AXUIElement`, Playwright), sanity checks, final deployment.
* **Cloud training:** Google Colab (~200 compute units/month). Always verify local/tiny sanity checks before spending Colab credits, and state expected credit cost before any training run.

---

## 3. Owner Profile & Learning Goal (High-Leverage, Minimal Time)

* Vatsal is a software engineer with solid high-level ML intuition (completed v1 of `ml-ai-guide`) and strong SWE instincts, but **does not want to go deep on ML math/implementation details here**.
* **He still has a learning tendency and does not want the project moving completely without him.**
* **The goal:** Agents do the heavy lifting end-to-end, while Vatsal stays in the driver's seat at a high level and absorbs the core ideas **in minimal time (~2–5 minutes of reading per milestone)** via thorough, skimmable PR descriptions.

---

## 4. Mandatory Git Branch & PR Workflow

1. **Never commit directly to `main`.** All work happens on a dedicated milestone/feature branch off `main` (e.g., `phase-1/m4-latency-benchmark`, `phase-2/pointer-head`).
2. **One cohesive milestone per branch/PR.** Don't bundle unrelated phases into a giant unreviewable diff, and don't spam tiny trivial PRs.
3. **Raise a Pull Request for every milestone** (via `gh pr create` if a remote is configured; if no remote exists yet, write the full PR description to `notes/pr-<branch-name>.md` and present it clearly in chat) and **wait for Vatsal to review and approve/merge** before merging into `main`.
4. **Never auto-merge to `main` without explicit approval.**

---

## 5. PR Description Contract (Vatsal's Primary Learning Surface)

Every PR description must be written so Vatsal can oversee the whole milestone and learn the essentials in **2–5 minutes** without reading every line of Python/PyTorch/MLX code:

1. **TL;DR (2–3 bullets):** What this milestone built and why it moves [GOAL.md](GOAL.md) forward.
2. **High-Level Overview & Mental Model:** Plain-English walkthrough of how the pieces fit together (use concise SWE analogies first; define any new ML term in one line; no dense math walls).
3. **Key Files & What Each Does:** A short table or bullet list mapping changed files → responsibility so he can spot-check anything quickly.
4. **Design Decisions & Tradeoffs:** The 2–4 non-obvious calls you made, what alternatives existed, and why you chose this option.
5. **Real Verification & Numbers:** Exact commands run, test results, latency (ms), RAM (GB), or eval metrics observed. Never fabricate numbers.
6. **Needs Your Eyes / Merge Check:** Call out any risky assumptions, Colab credit spend, or decisions where his input matters before merging.

---

## 6. Execution Rules for Agents

* **Move fast and be self-sufficient:** Write clean, well-tested Python/PyTorch/MLX code, run local verification yourself, and fix your own errors before opening the PR.
* **Keep chat concise:** Don't lecture or quiz unless Vatsal explicitly asks a "why/how" question—when he does ask, answer directly using concrete SWE analogies first, then return to execution.
* **Respect existing files:** Keep `GOAL.md` as the source of truth; don't bother maintaining Socratic skill levels in `notes/SKILL_MAP.md` (leave it archived or just check off completed build phases when PRs merge).
