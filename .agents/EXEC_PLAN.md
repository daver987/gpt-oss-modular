# ExecPlan: MXFP4 GPT-OSS Serving on Modular MAX


## Purpose

Provide an end-to-end GPT-OSS inference stack that (1) keeps MXFP4 weights compressed in HBM, (2) executes Triton-style fused W4A16 MoE kernels inside Modular MAX using Mojo, (3) serves the model via the OpenAI Responses API (Harmony template, structured outputs, tool calls), and (4) requires no CUDA/PyTorch dependencies. Success is defined by running GPT-OSS-20B or -120B on an H100 without BF16 expansion, streaming Harmony tokens (including llguidance-constrained JSON and tool events), and validating behaviour through automated and manual tests that exercise MAX graphs plus the Responses shim.


## Repository Orientation

`gptoss-120-server/` is the only writable repo. It already holds:

- `kernels/` — Mojo custom ops (currently CPU-only) that must be ported to Hopper-class GPUs.
- `packages/gpt_oss_max/src/` — Architecture overrides (MoE, weight adapters), Responses shim, and testing helpers.
- `scripts/` — Workspace utilities (model prep, env check, RunPod bootstrap).
- `.agents/` — This ExecPlan and supporting process docs.

Sibling repos (`gpt-oss/`, `modular/`) are read-only references. Copy any required knowledge into this repo; never edit those trees. Always run commands from `gptoss-120-server/`.


## Prerequisites

- Pixi (already configured) for Python runtime + Modular SDK dependencies.
- Modular MAX + Mojo nightly with GPU support on your PATH.
- Bazel 6.x (match Modular kernel examples) for packaging Mojo kernels.
- Hugging Face CLI for checkpoint downloads (or use the dummy fixtures under `tests/fixtures`).
- For GPU validation: an H100 PCIe/SXM system with drivers plus MAX runtime.

When the plan instructs to run commands, assume the Pixi environment via `pixi run <task>` or `pixi run -- <command>`.


## Guiding Principles

1. Mirror NVIDIA’s Triton implementation: block size 32, on-the-fly E2M1 decode, BF16 Tensor Core MMA, async DRAM→SMEM pipeline, and Split-K for skinny matrices (see `PLAN_LIKE_TRITON_UPDATE.md`).
2. Package kernels like Modular’s official samples: Mojo sources compiled by Bazel into reusable artifacts that MAX loads without recompiling.
3. Maintain Harmony fidelity: Responses shim must preserve roles, emit streaming events (text + tool deltas), support llguidance schemas, and proxy code-interpreter/browser tools safely.
4. Tests precede integration: every milestone introduces deterministic CPU tests; GPU behaviour is validated as hardware becomes available.
5. Toggle everything: environment variables must allow forcing MXFP4 on/off, selecting stub backends, choosing tool sandboxes, and overriding kernel paths.


## Milestones

### Milestone 0: Rebaseline Workspace & Instrumentation

Goal: confirm tooling and diagnostics before kernel work resumes.

- Verify Pixi environment: `pixi run env-check`.
- Install/validate Bazel (`bazel Version`) and document the requirement in README (add a “Tooling” section describing Pixi, Bazel, Mojo/MAX versions).
- Extend `scripts/env_check.py` to report Bazel, Mojo, MAX, `nvidia-smi`/`rocminfo`, and GPU presence. Update CI (`.github/workflows/ci.yml`) to run the enhanced check.
- Ensure documentation clarifies the workspace layout (this repo is authoritative; others are references).

Acceptance: `pixi run env-check` prints Bazel/Mojo/MAX versions plus GPU info; README lists prerequisites; CI runs the updated check without regressions.


### Milestone 1: CPU Reference & Failure Repro Harness

Goal: lock down deterministic CPU behaviour and capture the H100 crash conditions.

- Keep CPU implementations in `kernels/mxfp4_kernels.mojo` as the canonical reference. Remove “TODO GPU” comments; add inline explanations of nibble order, scaling, and rounding per the MX spec.
- Make `tests/mojo/test_mxfp4_kernels.py` run on CPU by default (drop `GPTOSS_RUN_MOJO_TESTS` gate for CPU cases; guard GPU cases via `accelerator_count()`).
- Introduce a repro harness (`tests/mxfp4_harness/` or extend `scripts/mxfp4_gpu_repro.py`) that captures synthetic weights/assignments, expected CPU outputs, and failure toggles (force MXFP4, compare CPU/GPU).
- Update `pixi run test-kernels` and CI to set `GPTOSS_RUN_MOJO_TESTS=1` so the suite always executes.

Acceptance: `pixi run test-kernels` passes on CPU-only machines; documentation explains how to re-run with GPU by setting `GPTOSS_RUN_MOJO_TESTS_GPU=1`.


### Milestone 2: Mojo GPU Kernel (Triton-style) + Bazel Packaging

Goal: implement the fused W4A16 kernel via Mojo, matching Triton’s algorithm, and ship it as a Bazel-built MAX extension.

Steps:

1. **Bazel scaffolding**
   - Add `WORKSPACE` referencing Modular toolchains.
   - Create `kernels/BUILD` with a `mojo_library` (or equivalent) that compiles to `.mojopkg`/`.so`.
   - Provide a helper script `scripts/build_kernels.py` (`pixi run build-kernels`) that runs `bazel build //kernels:mxfp4` and copies artifacts into `kernels/dist/`.
2. **GPU kernel implementation**
   - Use `tma_async` for BF16 activations and raw async copies for packed FP4/scales (per PLAN_LIKE_TRITON_UPDATE §2.2).
   - Double-buffer shared memory tiles (BLOCK_M × BLOCK_K for activations, BLOCK_K × BLOCK_N/2 bytes for weights).
   - Decode FP4 via a 16-entry LUT and multiplies with the decoded E8M0 scale.
   - Invoke Tensor Core MMA (BF16×BF16→FP32) with Split-K support; accumulate per-gate contributions.
   - Handle ragged tails and ensure barrier counts match block dimensions.
3. **Validation / Benchmarking (H100 environment)**
   - On H100, run `scripts/mxfp4_gpu_repro.py --device gpu --kernels kernels/dist --compare` for a correctness diff against the CPU reference.
   - Use MAX’s benchmarking utilities (see `modular/examples/custom_ops/benchmarks.mojo`, `modular/max/tools/benchmarks`, and the repo CLAUDEs) to capture latency/throughput for the MXFP4 op. Log results + configs in the ExecPlan Decision Log.
   - When iterating on WGMMA/TMA, profile with `max bench`/`nsys` and record the working tile sizes, Split-K factors, and occupancy observations so we can reproduce the setup.

Acceptance: `bazel build //kernels:mxfp4` succeeds; GPU tests match reference within tolerance; docs describe tile/default configs and how to override env vars (e.g., `BLOCK_M`, `SPLIT_K`).


### Milestone 3: MAX Graph Integration & Safety Toggles

Goal: load the Bazel-built kernels into MAX graphs by default, and ensure MXFP4 toggles are explicit.

- Update `packages/gpt_oss_max/src/architecture/model.py` to locate Bazel artifacts (default to `packages/mojo-kernels/kernels/dist/`). Fail fast with actionable errors when artifacts are missing and MXFP4 is requested.
- Extend `MXFP4Linear` to log whether CPU fallback is active; support `GPTOSS_MXFP4_FORCE_CPU` for debugging.
- Enhance `should_enable_mxfp4` to verify artifact presence/version metadata (e.g., read a `VERSION.json` emitted by Bazel).
- Add tests covering new env vars and error cases (`tests/test_model_toggle.py`).
- Provide CLI/Mk targets: `make build-kernels`, `make max-serve MXFP4_MODE=force`, etc., documenting the workflow in README.

Acceptance: Starting MAX with MXFP4 weights fails loudly if kernels are missing; toggles are fully tested; docs walk through building and running both BF16 and MXFP4 modes.


### Milestone 4: Responses API Streaming & Tooling Parity

Goal: Align the Harmony shim with OpenAI’s Responses API, including streaming tool events and sandboxed execution.

- Allow streaming even when tools are present: emit `response.output_text.delta` for text and `response.code_interpreter_call_code.delta/done` for tool execution. Do not block streaming on tool definitions.
- Sandbox the code interpreter: run user code in a subprocess with resource limits (time, memory, filesystem). Capture stdout/stderr, enforce timeouts, and return structured errors. Document the sandbox strategy.
- Harden the browser tool: configurable search providers, timeouts, query sanitization, and rate limiting.
- Extend tests in `tests/test_responses_api.py` to cover streaming with tools, sandbox errors, llguidance schemas, and metrics.

Acceptance: `pixi run responses-shim` streams text + tool events for stub and MAX backends; tests cover sandboxed execution; README documents how to enable/disable tools safely.


### Milestone 5: End-to-End GPU Validation & RunPod Automation

Goal: prove GPT-OSS-20B/120B run on H100 without BF16 blow-up and automate the workflow.

- Replace the legacy RunPod bootstrap (old scripts have been removed) with a fresh helper that:
  - Builds kernels via Bazel and exports `GPTOSS_MXFP4_KERNELS`.
  - Detects GPU model (PCIe vs SXM) and selects tile/Split-K defaults accordingly.
  - Runs smoke tests (Harmony streaming with code interpreter + web search) and prints metrics.
- Add `scripts/runpod_report.py` to summarize Prometheus metrics, tokens/sec, and memory usage from the latest run.
- Document manual validation in README:

        bazel build //kernels:mxfp4
        export GPTOSS_MXFP4_KERNELS=$(pwd)/bazel-bin/kernels
        pixi run -- make max-serve MODEL=openai/gpt-oss-20b MXFP4_MODE=force
        pixi run responses-shim
        curl -N http://localhost:9000/v1/responses ...  # tool-heavy prompt

- Record perf data (latency, VRAM) in Decision Log for each hardware test.

Acceptance: Automated script starts MAX + Responses on RunPod with MXFP4 enabled; manual instructions verified; Decision Log captures metrics for future tuning.


### Milestone 6: Observability, CI, and Release Packaging

Goal: make the project shippable and observable.

- CI:
  - Add a Bazel build step to produce kernel artifacts (uploaded as workflow artifacts).
  - Ensure `pixi run test-kernels` runs CPU tests on CI (GPU tests skipped gracefully).
  - Keep `pixi run test` and `pixi run lint` gates.
- Observability:
  - Extend Prometheus metrics (per-backend latency, tool call counts, sandbox errors).
  - Add structured logging (JSON) for both MAX driver interactions and Responses shim.
  - Provide a sample Grafana dashboard (or document queries) for tokens/sec, latency, errors.
- Release packaging:
  - `scripts/package_kernels.py` to tar Bazel outputs with version metadata.
  - Document how downstream users consume the package (untar, set env vars, run MAX).

Acceptance: CI artifacts include kernel packages; observability docs describe metrics/logs; packaging script tested end-to-end.


## Progress

- [x] Milestone 0: Rebaseline workspace & instrumentation.
- [x] Milestone 1: CPU reference & failure repro harness.
- [ ] Milestone 2: Mojo GPU kernel + Bazel packaging.
- [ ] Milestone 3: MAX graph integration & safety toggles.
- [ ] Milestone 4: Responses API streaming & tooling parity.
- [ ] Milestone 5: End-to-end GPU validation & RunPod automation.
- [ ] Milestone 6: Observability, CI, and release packaging.


## Decision Log

2025-02-22 — Initial ExecPlan created to replace ad-hoc efforts; focused on MXFP4 kernels + Responses API.
2025-02-23 — Workspace consolidated inside `gptoss-120-server`, Pixi environment established, Responses shim prototyped, but GPU kernels remained CPU-only and streaming/tooling was incomplete.
2025-03-03 — ExecPlan rewritten to align with PLAN_LIKE_TRITON_UPDATE after H100 crashes highlighted the need for a Triton-style kernel, Bazel packaging, and fully streamed Harmony tooling.
2025-03-03 — Completed Milestone 0: extended `env_check.py` with Bazel/Mojo/MAX and GPU diagnostics, documented the toolchain requirements in README, and wired the Pixi task into CI so missing prerequisites are caught automatically.
2025-03-03 — Completed Milestone 1: documented MXFP4 packing semantics in the Mojo kernels, removed stale GPU placeholders, expanded the CPU reference test suite to run by default, added the reproducible MXFP4 harness (`scripts/mxfp4_gpu_repro.py`), and documented how to use it for failure capture.
2025-03-03 — Milestone 2 kickoff: added a Bazel workspace (MODULE/WORKSPACE), a reusable `mojo_package` rule that shells out via `pixi run`, and a `//kernels:mxfp4_kernels_pkg` target that emits `bazel-bin/kernels/mxfp4_kernels.mojopkg`; README now documents the build + env expectations.
2025-03-04 — Milestone 2 progress: implemented a shared-memory tiled GPU MXFP4 matmul kernel (16×16×64) that cooperatively dequantizes MXFP4 blocks on-device, added SIMD-based decode helpers, and routed the Bazel-built `.mojopkg` through `kernels/dist` with metadata so it can be consumed by MAX.


## Handoff Notes

- Always start a session with `pixi run env-check` and `bazel version` to ensure the toolchain is healthy.
- When modifying kernels, capture tile sizes/Split-K settings and perf notes via `scripts/mxfp4_gpu_repro.py --log` and add summaries to the Decision Log.
- Keep this ExecPlan accurate: after each working block record what changed, which milestone moved, and any open risks.
- For GPU testing, prefer the dummy MXFP4 fixtures first, then graduate to GPT-OSS-20B before attempting 120B.

## H100 Benchmarking Primer

- Once on an H100 node, use the MAX benchmarking utilities (`modular/max/tools/benchmarks`, `examples/custom_ops/benchmarks.mojo`) to measure the custom op. These scripts are documented in the repo CLAUDEs.
- Record every run in the Decision Log (tile sizes, Split-K, occupancy, tokens/sec).
- While tuning, rely on:
  - `scripts/mxfp4_gpu_repro.py --compare` for correctness.
  - `max bench` or `max profile` for latency/throughput.
  - `nsys profile` when debugging stalls (async copy overlap, barrier waits).
- Keep `PLAN_LIKE_TRITON_UPDATE.md` open — it lists the target WGMMA shapes, async copy ordering, and debugging checklist for “GPU dies instantly” failures.


---

Revision note (2025-03-XX): Plan updated to incorporate the Triton-style MXFP4 strategy, reinstate Bazel packaging, and expand Harmony streaming/tooling requirements after observing GPU instability in the previous attempt. Update the date above once merged.
