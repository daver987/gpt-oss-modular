# ExecPlan: MXFP4 GPT-OSS Serving on Modular MAX


## Purpose

Deliver a self-contained MAX-based inference stack that serves the MXFP4-quantized GPT-OSS models through an OpenAI Responses API surface. After completing this plan, a user can launch MAX with our custom Mojo kernels, receive Harmony-formatted streaming responses, run the built-in code interpreter and browser tools, and request structured JSON constrained by llguidance. They will be able to observe working behaviour without owning a high-VRAM GPU by running unit and integration shims that exercise the custom operators and API adapters on synthetic weights.


## Repository Orientation

The workspace contains three sibling repositories. `gptoss-120-server` is the implementation target. It already includes prototype Mojo kernels under `kernels/` and a FastAPI shim in `server/`, but the kernels are not wired into MAX and the shim lacks streaming and tooling. `gpt-oss/` supplies reference implementations for the Responses API, Harmony handling, code interpreter, browser tools, and structured outputs. `modular/` contains MAX’s official kernels, architecture code, and CLAUDE.md guidelines that describe how to package Mojo extensions and integrate with MAX graphs.


## Prerequisites

Install Pixi (already present on the machine) and ensure Modular MAX, Mojo, and the Hugging Face CLI are available. No conda variants should be installed. When this plan asks to run commands, assume the shell is invoked from the root of `gptoss-120-server` unless otherwise stated. Commands appear as indented blocks; copy them exactly.


## Milestones

### Milestone 0: Workspace Layout & Repo Hygiene

Ensure every artifact we actively edit lives inside `gptoss-120-server/` so the repo is self-contained and new contributors never have to touch the parent workspace. Today there is an orphaned `../src/gpt_oss_max/` tree plus `.pytest_cache`/`.ruff_cache` folders at the workspace root, and the planning documents live outside the repo.

1. Diff the parent `../src/gpt_oss_max` tree against `src/gpt_oss_max` inside the repo, migrate any deltas that still matter, then delete the parent copy along with the stray caches.
2. Move `.agents/` (EXEC_PLAN.md, PLANS.md, SOLO_DEV_MINDSET.md) under `gptoss-120-server/.agents/` and update `AGENTS.md` / contributor docs so design material stays with the code.
3. Update `pixi.toml` tasks so their `cwd` is `"."` (the repo root) and verify `pixi run env-check` works when invoked from `gptoss-120-server/` without assuming a parent directory.
4. Add a short "Workspace layout" section to `README.md` that explains `gpt-oss/` and `modular/` are reference checkouts while all commands run inside `gptoss-120-server/`.
5. Provide a cleanup helper (Make target or script) that removes any accidentally created cache folders outside the repo so the top-level workspace stays tidy.

### Milestone 1: Standardise the Development Environment

Create a Pixi environment that replaces all `uv` usage. Delete legacy virtual environment folders and `uv.lock`. Author a `pixi.toml` at the repository root describing Python 3.11 tooling, runtime dependencies (FastAPI, Uvicorn, httpx, openai-harmony, huggingface_hub, numpy, ruff, ty, pytest, anyio, modular SDK), and Pixi tasks for `run:responses-shim`, `lint`, and `test`. Document environment activation in `README.md` and add a short script under `scripts/` that prints diagnostic information (Python version, MAX CLI availability). Validate by running `pixi run responses-shim --help` and capturing any issues in the Decision Log.

### Milestone 2: Validate MXFP4 Mojo Kernels in Isolation

Review `kernels/mxfp4_kernels.mojo` against Modular guidelines. Implement unit tests under `tests/mojo/` using small tensors that run both CPU and GPU paths (guard GPU tests behind availability checks). Provide pytest wrappers that call into the compiled custom ops via MAX Graphs—create helper Python modules under `src/gpt_oss_max/tests/` that build minimal graphs invoking `modular_ops::mxfp4_*`. Add assertions comparing outputs to NumPy baselines. Include a Pixi task `pixi run test-kernels` that executes these tests on CPU so they pass without a large GPU. Record how to re-run GPU tests when hardware is present.

### Milestone 3: Integrate MXFP4 Linear Layers into the MAX Pipeline

Modify `src/gpt_oss_max/architecture/model.py` and the neighbouring `layers` modules to swap the MoE experts’ Linear layers with the `MXFP4Linear` graph wrapper. Implement a weight adapter under `src/gpt_oss_max/architecture/weight_adapters.py` that loads MXFP4 quantized shards (`*.mxfp4.safetensors`), avoiding BF16 expansion. Use the Hugging Face file layout documented in GPT-OSS to locate per-expert blocks and register them with the new graph. Update `arch.py` to advertise `SupportedEncoding.mxfp4` and describe how to request it. Add fallback logic so BF16 weights still work when MXFP4 files are absent. Include configuration knobs (environment variables or CLI flags) that let us load a small synthetic checkpoint for tests.

### Milestone 4: Model Download and Initialization Workflow

Implement a `scripts/prepare_model.py` that pulls MXFP4 weights from Hugging Face, verifies checksums, and stores them under a cache directory (for example `~/.cache/gptoss-mxfp4`). Integrate this with MAX start-up by extending the Makefile target `max-serve` to call the script when needed and to pass the cache path via `--model-path`. Provide mock weight bundles for tests: create a `tests/fixtures/mxfp4_dummy/` folder with tiny tensors and teach `prepare_model.py` to generate them when invoked with `--dummy`. Document the flow in `README.md` so a newcomer can run `pixi run max-serve MODEL=openai/gpt-oss-20b --dummy` and observe the server start without downloading the full checkpoint.

### Milestone 5: Replace the Responses Shim with the Full Harmony Server

Port the reference implementation from `gpt_oss/responses_api/api_server.py` into `gptoss-120-server/server/`. Adapt the MAX client layer so the new server forwards requests to our local MAX instance: replace inference back-ends with a `MaxBackend` that uses httpx to call `/v1/chat/completions` (streaming and non-streaming). Wire up Harmony encoding, structured outputs via llguidance, tool invocation events, code interpreter (Python docker) integration, and browser search (You.com or Exa). Ensure configuration lives in a central `config.py` with environment variables for API keys and feature toggles. Provide explicit instructions for running the server in “stub” mode that uses the GPT-OSS stub backend when MAX is unavailable, enabling end-to-end API tests without loading the full model.

### Milestone 6: Streaming, Tooling, and Structured Output Validation

Author integration tests under `tests/test_responses_api.py` that exercise the new server’s `/v1/responses` endpoint. Cover streaming tokens, tool call payloads, code interpreter sessions, and structured JSON responses. Use the stub backend to deterministically generate tokens. Add tests confirming that Harmony messages preserve Roles and that llguidance schemas enforce the expected shape. Document command sequences for manual smoke tests, including an example cURL request demonstrating structured output enforcement and another showing streaming tool calls with Exa disabled.

### Milestone 7: Quality, CI, and Observability

Add linting (ruff) and formatting enforcement via Pixi tasks. Introduce GitHub Actions workflow files or local scripts that run `pixi run lint`, `pixi run test`, and the kernel tests. Instrument the server with minimal logging and `/health` and `/metrics` endpoints; expose counters for request latency and MAX upstream errors. Provide guidance in the README on interpreting logs and metrics. Ensure all documentation references Pixi. Finish by updating the Decision Log with any deviations and marking completed tasks in the Progress checklist.

### Milestone 8: Hopper MXFP4 Kernel Parity

**Goal:** Align the MXFP4 GPU kernel with `PLAN_LIKE_TRITON_UPDATE.md` so H100 PCIe boards run GPT-OSS with the intended W4A16 GEMM.

1. **Runtime toggles (DONE).** Keep `GPTOSS_MXFP4_FORCE_CPU=1` (force CPU fallback) and `GPTOSS_MXFP4_COMPARE_CPU=1` (GPU + CPU reference diff). Document these in the README for debugging.
2. **Kernel instrumentation.** Add per-tile assertions/logging (hidden-width vs. packed-width, expert index ranges, tile coordinates) so GPU faults emit actionable errors instead of silent crashes. Guard verbose logs behind env vars.
3. **Tiling skeleton.** Replace the scalar GPU loop with BLOCK_M/BLOCK_N/BLOCK_K tiling, double-buffered SMEM, async copies/TMA for BF16 activations, packed MXFP4 tiles + E8M0 scales, LUT-based FP4→BF16 decode, and placeholder WGMMA calls.
4. **Split-K + fused gather.** Loop over router top‑k experts in the kernel, apply gate weights, and add Split‑K grid stripes with FP32 atomics so small-M inference still saturates Hopper.
5. **Telemetry checkpoints.** Capture VRAM usage and kernel timing as the new kernel comes online; note in the Decision Log when the H100 PCIe board stops stalling at ~98% VRAM.


## Testing and Acceptance

The implementation is complete when the following behaviours are observable:

1. `pixi run max-serve MODEL=openai/gpt-oss-20b --dummy` starts MAX, loads synthetic MXFP4 weights, and reports readiness without allocating BF16 buffers.
2. `pixi run responses-server --stub` launches the Responses API server and accepts `/v1/responses` streaming requests that include tool calls and structured outputs; tests show the Harmony format preserved.
3. `pixi run test` and `pixi run test-kernels` both succeed on a CPU-only machine, with GPU tests skipped gracefully when hardware is absent.
4. Running `pixi run lint` passes with no errors, confirming style compliance.

Before sharing the build, run the above commands in order and capture any anomalies in the Decision Log.


## Progress

- [x] Milestone 0: Workspace layout & repo hygiene.
- [x] Milestone 1: Pixi environment established and documented.
- [x] Milestone 2: MXFP4 kernel tests passing on CPU (GPU port pending).
- [x] Milestone 3: MXFP4 linear integration with fallback path implemented.
- [x] Milestone 4: Weight preparation workflow supporting dummy and real checkpoints.
- [x] Milestone 5: Full Responses API server ported with MAX backend.
- [x] Milestone 6: Streaming and structured output integration tests.
- [x] Milestone 7: Linting, CI scaffolding, and observability additions.


## Decision Log

2025-02-22 — Initial ExecPlan drafted to replace prior ad-hoc plan per user request.
2025-02-22 — Milestone 1 complete: replaced uv with Pixi workspace, added env diagnostics script, and configured tasks with repository cwd; Pixi uses the Modular nightly and conda-forge channels for Python runtime.

2025-02-22 — Milestone 2 complete: Ported kernels to Mojo 0.25 CPU API, added MAX Graph harness, and verified parity with numpy references; GPU implementation still TODO.
2025-02-22 — Corrected MXFP4 grouped matmul indexing, restoring parity with the float reference implementation, and added a MoE grouped-matmul integration test to exercise the quantized weights end-to-end; `pixi run test-kernels` now succeeds locally.
2025-02-22 — Updated the GPT-OSS MoE layer to lazily register MXFP4 weights and taught the pipeline to enable/disable the quantized path per checkpoint so BF16 loads remain strict without requiring placeholder tensors.
2025-02-22 — Introduced env-controlled MXFP4 toggles (`GPTOSS_MAX_DISABLE_MXFP4`, `GPTOSS_MAX_FORCE_MXFP4`) and verified toggle behaviour and MoE integration via new unit tests covering both the kernel shim and configuration path.
2025-02-23 — Added Milestone 0 to consolidate the workspace under `gptoss-120-server/` and clean up stray `src/` and cache directories at the parent level; future contributors should not need to leave the repo to follow the plan.
2025-02-23 — Milestone 0 complete: deleted the orphaned workspace-level `src/` tree, relocated `.agents/` and documentation inside `gptoss-120-server/`, updated Pixi tasks/README, and added a cleanup script plus Make/pixi tasks to keep the parent workspace tidy.
2025-02-23 — Milestone 3 complete: MXFP4 MoE layers now call the shared `MXFP4Linear` helper, the MAX graph registers custom kernels automatically, `SupportedEncoding.mxfp4` is exposed when available, and new tests cover the configuration/env toggles.
2025-02-23 — Milestone 5 complete: Responses server exposes Harmony `/v1/responses` with configurable backends/tools, CLI flags, and stub mode; docs and tests cover the new configuration surface so the server can run locally without MAX or proxy to the quantized graph.
2025-02-23 — Milestone 6 complete: Expanded `/v1/responses` integration coverage (streaming, tool calls, llguidance schemas) and documented manual smoke tests so behaviour can be observed without MAX. Added Prometheus metrics + structured logging hooks to prepare for Milestone 7 observability work.
2025-02-23 — Milestone 7 complete: added `/metrics` Prometheus endpoint + logging hooks to the shim, documented the workflow, and introduced `.github/workflows/ci.yml` so Pixi lint/test/test-kernels run on every push/PR.


## Handoff Notes

If work is interrupted, begin with Milestone 1 to ensure the environment is consistent. All subsequent milestones rely on Pixi to build and test components. Keep this document updated after every session; append future notes to the Decision Log and adjust the Progress checklist.
