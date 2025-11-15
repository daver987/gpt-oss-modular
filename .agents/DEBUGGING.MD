# Debugging a mojo kernel

Below is a practical, end‑to‑end playbook for debugging and observing a Mojo‑authored custom GPU kernel that will ultimately run inside Modular MAX on an NVIDIA H100. It’s centered on a single recommended workflow:

Debug the kernel outside MAX (with a Mojo GPU harness) until it’s correct, then integrate it back into a MAX custom op and instrument it for production.

This matches current tooling constraints and gives you real signal when “it just dies.” Where I cite docs, it’s because those are the canonical, tool‑maintainer references.

⸻

0) First, the ground rule that shapes the workflow
 • You can’t (today) debug Mojo GPU code while it’s running inside a MAX custom op. MAX custom ops are debuggable indirectly by reproducing the kernel from a plain Mojo program using the gpu.host API. So we create a stand‑alone harness for the kernel, iterate there with CUDA tools, and once stable, wire it into the custom op.  ￼

⸻

1) Build a debug harness for your kernel (outside MAX)

Mojo’s gpu.host.DeviceContext gives you a host‑side control surface to compile/launch kernels, allocate device buffers, map them to host for checks, etc. This is the minimal pattern to reproduce any crash deterministically:

## harness.mojo

from gpu import block_dim, block_idx, thread_idx   # GPU launch intrinsics
from gpu.host import DeviceContext                 # host-side control
from sys import exit

## A deliberately buggy kernel to demonstrate memcheck catching an OOB

fn fill_buggy(dst: UnsafePointer[Int32], n: Int32):
    let i = block_dim.x * block_idx.x + thread_idx.x
    if i <= n:                      # bug: should be i < n
        dst[i] = i                  # OOB write when i == n

def main():
    let n: Int32 = 1024
    with DeviceContext() as ctx:
        var buf = ctx.enqueue_create_buffer[Int32](n)  # device global memory

        # Launch many threads so somebody hits i == n
        ctx.enqueue_function_checked[fill_buggy, fill_buggy](
            buf, n, grid_dim=33, block_dim=32
        )
        # Make the host wait so errors surface synchronously when asked
        ctx.synchronize()

        # Map back if you want to sanity-check results
        with buf.map_to_host() as host:
            print("host[0..3]:", host[0], host[1], host[2], "...")

    # Exit code is useful for scripts/CI
    exit(0)

Key pieces:
 • DeviceContext + enqueue_function_checked are the supported way to compile/launch a Mojo kernel from a host program; mapping buffers to host gives you a cheap oracle for post‑conditions.  ￼
 • The same kernel function you debug here is what you’ll call inside your MAX custom op later.

⸻

2) Crash triage on a live H100 VM: make failure loud and synchronous

When a GPU kernel faults, the default is “asynchronous nothing.” Flip the usual CUDA switches so you see concrete errors at the exact launch that broke:

## 1) Make every CUDA call synchronous so the error appears at the guilty op

export CUDA_LAUNCH_BLOCKING=1            # sampled at CUDA init

## 2) Load modules eagerly so invalid kernels fail at startup instead of first use

export CUDA_MODULE_LOADING=EAGER         # default is often LAZY; set EAGER for debugging

## 3) (Optional) On device exceptions, make the process *wait* so you can attach cuda-gdb

export CUDA_DEVICE_WAITS_ON_EXCEPTION=1

 • CUDA_LAUNCH_BLOCKING=1 forces sync error reporting; set before process start.  ￼
 • CUDA_MODULE_LOADING controls eager vs lazy module loading; eager catches bad kernels earlier.  ￼
 • CUDA_DEVICE_WAITS_ON_EXCEPTION=1 halts when the device faults so you can attach cuda-gdb.  ￼

MIG note: cuda-gdb and Compute Sanitizer are supported with MIG/H100; you can attach and run sanitizers on a MIG slice.  ￼

⸻

3) Memory/race/sync correctness: use Compute Sanitizer on the harness

This is your fastest route from “it dies” to a line number and defect class.

## Classic out-of-bounds, misalignment, illegal address

compute-sanitizer --tool memcheck --lineinfo --leak-check full mojo run harness.mojo

## Data races in shared/global memory

compute-sanitizer --tool racecheck --lineinfo mojo run harness.mojo

## Barrier/synchronization misuse (e.g., some threads skip a barrier)

compute-sanitizer --tool synccheck --lineinfo mojo run harness.mojo

## Uninitialized reads (often missed in GPU code)

compute-sanitizer --tool initcheck --lineinfo mojo run harness.mojo

These tools report failing instruction addresses, source correlation (with --lineinfo), and a readable defect type. They’re the go‑to for “I get nothing” crashes.

⸻

4) Interactive kernel debugging (when you need state): cuda‑gdb with Mojo

Mojo ships first‑class hooks to start CUDA‑GDB from the CLI or VS Code. Typical flows:

## Stop on kernel launch so you can set breakpoints in device code

mojo debug --cuda-gdb --break-on-launch harness.mojo

## VS Code (remote or local target): same as above but add `--vscode`

mojo debug --cuda-gdb --break-on-launch --vscode harness.mojo

If the universal backend is flaky on your system, switch to the legacy debugger as per docs. While stopped, use cuda block 0,0,0 thread 0,0,0 to change focus; stepping is limited but breakpoints work fine.  ￼

Tip: If you used CUDA_DEVICE_WAITS_ON_EXCEPTION=1, simply attach cuda-gdb to the waiting PID when the process hangs on a device exception.  ￼

⸻

5) Make performance and kernel timelines visible: Nsight Systems + NVTX + Nsight Compute

A. Whole‑process/timeline view with Nsight Systems
This shows host API calls (Mojo/driver), kernel launches, and any NVTX spans you emit. Run your harness under nsys:

## Timeline with CUDA + NVTX; produce .nsys-rep for local GUI

nsys profile -t cuda,nvtx -o run1 --force-overwrite=true mojo run harness.mojo

Open run1.nsys-rep in the GUI to see kernel launch timing, overlaps, and your NVTX spans. CLI-only targets are supported as well.  ￼

Emit NVTX markers from Mojo by using runtime tracing (MAX/Modular emits NVTX under the hood for Trace spans). At minimum, wrap hot sections or pre/post around kernel dispatches:

from runtime.tracing import Trace, TraceLevel

def main():
    with DeviceContext() as ctx:
        var span = Trace[TraceLevel.USER]()     # USER category; shows in Nsight Systems
        # ... allocate buffers ...
        # "begin" a span by creating it and giving it a label:
        span.detail = "fill_buggy launch"
        # enqueue; you’ll see this as an NVTX range in Nsight Systems
        ctx.enqueue_function_checked[fill_buggy, fill_buggy](buf, n, grid_dim=33, block_dim=32)
        ctx.synchronize()

The Trace struct includes metadata like color used by the NVTX backend, and spans appear in Nsight Systems.  ￼

B. Kernel‑level metrics with Nsight Compute
Use ncu to inspect SM occupancy, memory transactions, register pressure, and warp‑level stalls:

## One pass with the "full" section set

ncu --set full --target-processes all -o kreport mojo run harness.mojo

## Or focus on a specific kernel (regex on demangled name)

ncu --kernel-name-base demangled --kernel-name "fill_buggy" --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum mojo run harness.mojo

Modular also ships a short guide for profiling MAX kernels with Nsight Compute if you prefer to attach in the MAX environment.  ￼

⸻

6) Device‑side instrumentation that actually works (and doesn’t spam prints)

Printing from kernels is a last resort. Two patterns are more effective:

Pattern A — Per‑block error slots (no atomics required)

Give each block one slot to write a code; only thread 0 writes:

from gpu import block_idx, thread_idx, block_dim

## err slots: one Int32 per block; 0 = ok, non-zero = error code

fn kernel_with_checks(x: UnsafePointer[Float32], n: Int32,
                      err_per_block: UnsafePointer[Int32]):
    let i = block_dim.x * block_idx.x + thread_idx.x
    if i < n:
        if x[i].is_nan():                      # your precondition here
            if thread_idx.x == 0:
                err_per_block[block_idx.x] = 1 # mark this block as failed

On the host, map err_per_block and quickly find bad blocks (no contention, no printf). This works the same whether running in the harness or inside a MAX custom op after you integrate.

Pattern B — Assertions you can enable/disable

Mojo’s debug_assert lets you keep checks that disappear (or become warnings) in release builds:

from builtin.debug_assert import debug_assert

fn safe_divide(dst: UnsafePointer[Float32], a: UnsafePointer[Float32],
               b: UnsafePointer[Float32], n: Int):
    let i = block_dim.x * block_idx.x + thread_idx.x
    if i < n:
        debug_assert[assert_mode="safe"](b[i] != 0.0, "divide by zero at i=", i)
        dst[i] = a[i] / b[i]

Enable all assertions when running the harness:

mojo -D ASSERT=all run harness.mojo

The assert machinery is part of Mojo’s stdlib and can be dialed between safe, all, warn, and none.  ￼

⸻

7) Integrate into MAX and add production observability

Once the kernel is correct under the harness, wire it back into your MAX custom op (the docs show how to write/plug custom ops and load them with the MAX graph).  ￼

Then turn on observability that survives production:

A. Logs and metrics from max serve or the MAX container
 • Structured logs to stdout (JSON by default). Increase verbosity and/or disable JSON if you prefer readable console during bring‑up:

export MAX_SERVE_LOGS_CONSOLE_LEVEL=DEBUG
export MODULAR_STRUCTURED_LOGGING=0

 • Prometheus metrics at GET /metrics, including request latency histograms and token counters. Scrape and dashboard them so you can correlate spikes with your kernel rollouts:

curl <http://localhost:8000/metrics> | grep maxserve_

Metrics include: maxserve_request_time_milliseconds, maxserve_time_to_first_token_milliseconds, maxserve_num_input_tokens_total, maxserve_num_output_tokens_total, etc.  ￼

 • You can also set prometheus_metrics_mode from the MAX Python pipeline config (e.g., instrument_only, launch_server), if you’re embedding.  ￼

B. MAX Python‑level profiling / traces (optional)
 • Enable the MAX profiler with MODULAR_ENABLE_PROFILING=1 and wrap stages you care about using max.profiler. These spans combine well with Nsight Systems for a full “CPU→GPU” picture.  ￼

Reminder: you still can’t single‑step Mojo GPU code inside MAX yet; do that in the harness, but keep NVTX/Trace in both places so timelines look the same.  ￼

⸻

8) Example: full, repeatable session from zero to signal

 1. Run sanitizers to nail correctness first:

export CUDA_LAUNCH_BLOCKING=1
export CUDA_MODULE_LOADING=EAGER
compute-sanitizer --tool memcheck --lineinfo mojo run harness.mojo

Fix what it reports; repeat with racecheck and synccheck.
 2. Interactive inspect a crash with state:

export CUDA_DEVICE_WAITS_ON_EXCEPTION=1
mojo debug --cuda-gdb --break-on-launch harness.mojo

- In cuda-gdb
- (gdb) b harness.mojo:LINE
- (gdb) cuda block 0,0,0 thread 0,0,0
- (gdb) continue

￼
 3. Record a timeline with NVTX ranges:

nsys profile -t cuda,nvtx -o run1 --force-overwrite=true mojo run harness.mojo

Open the .nsys-rep and line up NVTX spans with your kernel launch.  ￼
 4. Get kernel metrics (occupancy, warps stalled, memory BW):

ncu --set full --target-processes all -o kreport mojo run harness.mojo

￼
 5. Ship to MAX and watch service health:

## Start MAX (NVIDIA flavor). Add your --model-path as required

docker run --gpus=1 \
  -p 8000:8000 \
  -e MAX_SERVE_LOGS_CONSOLE_LEVEL=DEBUG \
  modular/max-nvidia-full:latest --model-path google/gemma-3-27b-it

## Observe metrics quickly

curl <http://localhost:8000/metrics> | grep maxserve_

Metrics list/behavior and logging flags are documented in the MAX container page.  ￼

⸻

9) Common failure signatures & what to do
 • Illegal memory access / OOB: memcheck pinpoints the offending store/load; often an <= vs <, bad pitch, or wrong tensor layout when constructing from an UnsafePointer. (See Mojo’s recommendation that kernels receive an UnsafePointer when you pass a DeviceBuffer.)  ￼
 • Race conditions: racecheck flags clobbers in shared/global memory; add per‑block reductions, barriers, or convert to warp‑level ops; validate barrier symmetry (then synccheck goes green).
 • Silent failures under MAX: Move to the harness, set CUDA_LAUNCH_BLOCKING=1, run memcheck, fix, then re‑deploy with MAX’s /metrics + DEBUG logs to ensure system‑level correctness.  ￼
 • Debugger disconnects: Switch CUDA‑GDB to the classic backend (CUDBG_USE_LEGACY_DEBUGGER=1) in launch config per Mojo docs.  ￼

⸻

10) Where to look things up (why these sources)
 • Mojo GPU debugging & CUDA‑GDB integration (limitations + launch commands): official Mojo tools docs.  ￼
 • Mojo GPU programming & DeviceContext API for harnessing kernels: Mojo stdlib docs/tutorials.  ￼
 • Compute Sanitizer (memcheck/racecheck/synccheck/initcheck): NVIDIA docs.
 • CUDA env knobs used above (launch blocking, waits on exception, module loading): NVIDIA docs.  ￼
 • Nsight Systems (timeline) + NVTX: NVIDIA user guide + NVTX docs.  ￼
 • Nsight Compute with MAX kernels: Modular guidance.  ￼
 • Production metrics/logging in MAX (/metrics, log level, telemetry flags): MAX container docs; pipeline config for Prometheus mode; Python profiler env.  ￼

⸻

## Repo-specific quickstart (MXFP4 harness + observability)

1. **Deterministic Mojo harness**

- Run `make mxfp4-harness` to execute `packages/mojo-kernels/kernels/mxfp4_kernel_harness.mojo`. It quantizes a fixed 128×256 weight matrix, launches the tensor-core path (with NVTX spans), and compares GPU vs CPU output.
- Tune Split‑K/tolerance via env vars:

```bash
export MXFP4_HARNESS_SPLIT_K=4
export MXFP4_HARNESS_TOLERANCE=2e-3
make mxfp4-harness
```

2. **Sanitizers / interactive debugging**

- `make mxfp4-memcheck` → `compute-sanitizer --tool memcheck --lineinfo ...` with the harness.
- Swap the tool flag for `racecheck`, `synccheck`, or `initcheck` when chasing races/barriers.
- Attach cuda-gdb to the harness process exactly as described earlier once `CUDA_DEVICE_WAITS_ON_EXCEPTION=1` is set.

3. **Nsight Systems & Nsight Compute**

- `make mxfp4-nsys HARNESS_NSYS_OUT=harness_run` records a CUDA+NVTX timeline you can open in Nsight Systems. The harness already tags the kernel with an NVTX span named `mxfp4_tensor_core`.
- `make mxfp4-ncu` gathers the “full” metric set. Use `HARNESS_ARGS`/env overrides when you want to capture different configs.

4. **MAX observability once the harness is green**

- Launch with verbose logs:

```bash
MAX_SERVE_LOGS_CONSOLE_LEVEL=DEBUG MODULAR_STRUCTURED_LOGGING=0 \
  make max-serve
```

- Scrape metrics on every run: `curl http://localhost:${PORT}/metrics | grep maxserve_`.
- Flip `GPUProfilingMode.DETAILED` (already wired in `tools/mxfp4_gpu_repro.py`) or enable `MODULAR_ENABLE_PROFILING=1` if you need MAX-level spans.
- Use `GPTOSS_MXFP4_COMPARE_CPU=1` to emit per-call diffs when running inside MAX, or `GPTOSS_MXFP4_FORCE_CPU=1` to fall back entirely during triage.

⸻

TL;DR checklist you can keep next to your terminal

 1. Reproduce inside a Mojo harness (DeviceContext, same kernel).  ￼
 2. export CUDA_LAUNCH_BLOCKING=1 CUDA_MODULE_LOADING=EAGER (and optionally CUDA_DEVICE_WAITS_ON_EXCEPTION=1).  ￼
 3. Run Compute Sanitizer (memcheck, then racecheck/synccheck). Fix.
 4. If needed, cuda‑gdb (mojo debug --cuda-gdb --break-on-launch) and inspect per‑thread state.  ￼
 5. Record Nsight Systems timeline (nsys …) with NVTX spans from Trace. Then Nsight Compute for kernel metrics (ncu …).  ￼
 6. Integrate into MAX custom op; turn on DEBUG logs and /metrics; optionally enable max.profiler.  ￼
