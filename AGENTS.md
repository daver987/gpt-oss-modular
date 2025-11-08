# Directory Overview

This file contains background information about what this repository is all about.

## Main Goal

Same as workspace root: serve GPT-OSS MXFP4 models on Modular MAX with a Harmony-compatible Responses API surface, keeping weights compressed and tooling parity.

## New Resources & Where To Look

- **GPT-OSS repo (`../gpt-oss`)**
  - `responses_api/` — upstream FastAPI impl to mirror.
  - `tools/` & `code_interpreter/` — Harmony tool contracts and llguidance examples.
  - `examples/` — Triton, vLLM, H100 benchmarks for MXFP4 behavior.
- **Modular repo (`../modular`)**
  - `CLAUDE.md` (root + subdirs) — follow the rules before editing kernels.
  - `max/kernels/src/linalg/*` — real SM90/SM100 kernels (TMA, WGMMA, Split-K).
  - `examples/custom_ops/*` — Bazel patterns + benchmarking harnesses.
  - `max/tools/benchmarks` — MAX-provided perf utilities for the H100 environment.

## Repo Layout Highlights

- `kernels/` — Mojo MXFP4 ops (+ AGENTS.md for kernel-specific notes).
- `server/` — FastAPI `/v1/responses` shim (+ AGENTS.md).
- `src/gpt_oss_max/` — MAX architecture overrides (+ AGENTS.md).
- `.agents/` — ExecPlan + planning docs; always update after progress.

## ExecPlans

Use `.agents/PLANS.md` + `.agents/EXEC_PLAN.md` for all significant work. Keep Decision Log entries useful for the next agent.
