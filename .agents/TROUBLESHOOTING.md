# Troubleshooting

Great context. Here’s a focused, technical playbook to get your MXFP4 custom kernels executing on an H100 **PCIe** under
MAX, plus concrete patches and CLI incantations the agent can try right now. I’m assuming:

* You’re packaging kernels as a `.mojopkg` and loading them via `custom_extensions`.
* The crash happens at the first `model.execute(...)` on GPU, with exit code 1 and no stderr.

---

## 0) Goals

1. **Force real logs / crash dumps** from MAX runtime and the GPU driver.
3. **Eliminate H100 PCIe vs. SXM arch-mismatch pitfalls** (sm_90 vs sm_90a, PTX/SASS selection).
4. **Narrow to a minimal failing op** (or a trivial custom op) to localize the fault.
5. **Instrument the MAX execution** to capture op scheduling, GPU launches, and device-side faults.

---

## 1) Make MAX actually log (programmatically, not via env vars)

Rely on the **Python Engine API** (documented) to turn on per‑op launch logging and Mojo op logging inside the compiled
graph—these are more reliable than env flags:

```py
# tools/mxfp4_gpu_repro.py  (add near session/model creation)
from pathlib import Path
from max import engine, driver

# device 0, you can pass multiple IDs if needed
gpu = driver.Accelerator(0)

# 1) emit op-launch logs to stderr
session = engine.InferenceSession(
    devices=[gpu],
    logging="op",  # new optional arg that prints op launch info to stderr
    custom_extensions=[Path(args.kernels)]  # or the .mojopkg path you already pass
)

# 2) very verbose Mojo-side logging from compiled ops
session.set_mojo_log_level(engine.LogLevel.TRACE)

# 3) enable GPU profiling hooks (emits additional traces/markers)
session.gpu_profiling(engine.GPUProfilingMode.DETAILED)

model = session.load(Path(args.model_or_graph))  # whatever you currently load
```

* `logging="op"` in `InferenceSession(...)` surfaces op launch output to stderr (added in v25.6), and
  `set_mojo_log_level()`/`gpu_profiling()` increase runtime verbosity. ([Modular Documentation][1])

> If you instantiate the session elsewhere, apply the same three calls before `load()`.

### Optional: enable runtime crash dumps to a directory (documented C API)

MAX’s C API exposes **`M_enableCrashLog(config, crashDir)`**. If your wheel exposes the native symbols, you can enable
this via `ctypes` before creating the Python `InferenceSession`. (This installs crash signal handlers and writes dumps
to the chosen directory.)

Reference (C API): `M_enableCrashLog(M_RuntimeConfig*, const char* crashDir)`. ([Modular Documentation][2])

---

## 2) Always get a GPU-side error if the device faults

Even if MAX aborts early, **Compute Sanitizer** will intercept illegal instructions, OOB, use-after-free, etc., and
print diagnostics:

```bash
# Enable core dumps (helpful if the process dies abruptly)
ulimit -c unlimited

# Run your repro under Compute Sanitizer
compute-sanitizer --tool memcheck --report-api-errors yes \
  --set-checker check-warpgroup-mma=yes \  # Hopper-specific checker
  --coredump-behavior full \
  pixi run -- python tools/mxfp4_gpu_repro.py \
    --device gpu --hidden-dim 64 --moe-dim 64 --experts 2 --tokens 4 \
    --kernels packages/mojo-kernels/kernels/dist
```

`--coredump-behavior full` forces a dump even when the runtime aborts; Hopper’s `wgmma` checker is available on sm90a
devices and catches common misuse. ([NVIDIA Docs][3])

---

## 3) H100 PCIe: avoid sm_90a gotchas

On Hopper, **`sm_90a`-targeted code is *not* forward/backward compatible** and may trip “illegal instruction” if run on
a device without those extensions or when the runtime selects the wrong image. Prefer **`sm_90`** (or PTX JIT) unless
you are certain you need 90a-only features. If a 90a SASS blob gets picked on a PCIe board (or vice versa), the first
kernel launch may just kill the process. ([NVIDIA Docs][4])

**Mitigations you can try immediately:**

* **Force PTX JIT** to dodge a mismatched embedded SASS image:

  ```bash
  export CUDA_FORCE_PTX_JIT=1
  ```

  This makes the driver ignore embedded SASS and JIT the PTX for the actual GPU present. If no PTX is embedded, it will
  fail (useful signal). ([NVIDIA Docs][5])

* **Verify the GPU’s compute capability** is exactly what you think:

  ```bash
  nvidia-smi --query-gpu=name,compute_cap --format=csv
  ```

  Expect `compute_cap` around `9.0` for H100 PCIe. ([Stack Overflow][6])

* If you have build flags for GPU specialization in your Mojo/Bazel path, **ensure you’re not hard‑targeting 90a**. (In
  CUDA terms: don’t bake `sm_90a`-only codepaths unless you intend to require them on this node.)

---

## 4) Minimal custom‑op smoke test (isolate packaging vs. kernel)

Use Modular’s **“Build custom ops for GPUs”** tutorial skeleton and run the trivial “add 1” custom op on the **same**
H100 PCIe node with **your** packaging path:

* Build the sample `.mojopkg`, and in a tiny Python graph do:

  ```py
  from pathlib import Path
  from max import graph, ops, engine, driver

  lib = Path("path/to/your_or_sample_op.mojopkg")
  g = graph.Graph(custom_extensions=[lib])  # or during session.load(...)
  # … add an op that exercises the custom library …

  session = engine.InferenceSession(devices=[driver.Accelerator(0)], logging="op")
  session.set_mojo_log_level(engine.LogLevel.DEBUG)
  model = session.load(g)
  out = model.execute(...)
  print("custom-op ok")
  ```

  If **this** runs, your `.mojopkg` placement & `custom_extensions` wiring are correct; the MXFP4 kernel implementation
  is the variable. ([Modular Documentation][7])

---

## 5) Tighten the repro inside MAX

Add these to your repro script:

* **Echo the target device** and installed versions:

  ```py
  from max import driver
  print("accelerators:", driver.accelerator_count())
  print("using:", driver.Accelerator(0))
  import max as _max
  import importlib.metadata as md
  print("max version:", md.version("max"))
  ```

* **Print graph I/O metadata** right before execution to catch silent dtype/shape mismatches:

  ```py
  for t in model.input_metadata: print("IN", t.name, t.shape, t.dtype)
  for t in model.output_metadata: print("OUT", t.name, t.shape, t.dtype)
  ```

  (These properties are standard on `Model`.) ([Modular Documentation][8])

* **Try safer accumulators** (if you’re using split‑K in MXFP4 GEMMs):

  ```py
  session.set_split_k_reduction_precision("fp32")
  ```

  This removes one class of silent numeric UB while you bring up the kernels. ([Modular Documentation][8])

---

## 6) If it still dies with no logs: catch it externally

* **GDB**:

  ```bash
  gdb --args python tools/mxfp4_gpu_repro.py --device gpu ... \
    --kernels packages/mojo-kernels/kernels/dist
  (gdb) run
  (gdb) bt
  ```

  Even with no stderr, `bt` will show where the runtime died.

* **Nsight Systems** (timeline + exit reason):

  ```bash
  nsys profile -t cuda,nvtx,osrt -o trace \
    pixi run -- python tools/mxfp4_gpu_repro.py --device gpu ...
  ```

* **Core dumps**: if you used Compute Sanitizer `--coredump-behavior full`, inspect with `gdb python core.<pid>`.

---

## 7) MXFP4‑specific kernel pitfalls worth checking quickly

These are the common foot‑guns that *do* cause device aborts on Hopper when bringing up custom packed formats:

* **Bit‑packing alignment & vectorization**: ensure your 4‑bit lanes are read with proper alignment (e.g.,
  `ld.shared.v4.u32`-like patterns in PTX terms). Misaligned shared/global loads that cross CTA tile boundaries can
  SIGILL on WGMMA pipelines.
* **TMA descriptors**: If you’re using TMA loads, confirm row/stride & tiles match actual tensor strides. Invalid TMA
  descriptors typically surface as **illegal instruction** at first kernel issue (Compute Sanitizer will flag this).
* **Cluster launch vs. no cluster**: Hopper cluster launch is sm_90+ only; if you request cluster dims inconsistently (
  or the runtime thinks you do), expect a quick abort. Strip clustering from your first bring‑up path; add it back after
  baseline correctness. (PTX docs call this out as an sm_90+ feature.) ([NVIDIA Docs][9])
* **WGMMA vs. MMA**: If you aren’t sure the runtime is selecting compatible images, first bring up using the *
  *older `mma.sync` path** (if you have a fallback) and add WGMMA once correctness is proven. TMA+WGMMA together raise
  the surface area for descriptor/capability mismatches. (CUTLASS docs and Hopper notes cover
  this.) ([Colfax Research][10])

---

## 8) Environment sanity checklist (quick to run)

* **Driver/toolchain**: Confirm the node’s driver supports Hopper (any recent R55x/R56x is fine). `nvidia-smi` will show
  it; make sure Docker container runtime & host driver major versions are compatible.
* **Compute capability**: `nvidia-smi --query-gpu=compute_cap --format=csv`. Expect `9.0` for H100 PCIe. If it’s not
  9.0, you’re not on the device you think you are. ([Stack Overflow][6])
* **PTX vs. SASS selection**: Try with `CUDA_FORCE_PTX_JIT=1` once. If your package doesn’t embed PTX, fix the build so
  it does, or ensure the arch‑specific images match the PCIe board. ([NVIDIA Docs][5])

---

## 9) What to hand the agent (copy/paste)

**A)** Patch your repro to enable logs:

```diff
--- a/tools/mxfp4_gpu_repro.py
+++ b/tools/mxfp4_gpu_repro.py
@@
-from max import engine
+from max import engine, driver

- session = engine.InferenceSession(devices=[engine.GPU()], custom_extensions=[kernels_path])
+ gpu = driver.Accelerator(0)
+ session = engine.InferenceSession(
+     devices=[gpu],
+     logging="op",
+     custom_extensions=[kernels_path]
+ )
+ session.set_mojo_log_level(engine.LogLevel.TRACE)
+ session.gpu_profiling(engine.GPUProfilingMode.DETAILED)

 model = session.load(model_or_graph)
 print("[gpu] compiling graph complete, launching inference")
 out = model.execute(*inputs)
```

**B)** Try Compute Sanitizer once:

```bash
ulimit -c unlimited
CUDA_LAUNCH_BLOCKING=1 compute-sanitizer --tool memcheck --report-api-errors yes \
  --coredump-behavior full \
  pixi run -- python tools/mxfp4_gpu_repro.py --device gpu --hidden-dim 64 \
  --moe-dim 64 --experts 2 --tokens 4 --kernels packages/mojo-kernels/kernels/dist
```

**C)** Try with PTX JIT forced:

```bash
export CUDA_FORCE_PTX_JIT=1
pixi run -- python tools/mxfp4_gpu_repro.py ...  # same args
```

**D)** One stock MAX model on GPU (prove env):

```bash
max generate --model-path google/gemma-3-4b-it --devices gpu:0 --max-new-tokens 1 \
  --prompt "ping"
```

---

## 10) Why these steps

* The **Engine API knobs** (`logging="op"`, `set_mojo_log_level`, `gpu_profiling`) are documented ways to surface
  execution detail from MAX/Mojo ops. They do not depend on older `MODULAR_*` env vars. ([Modular Documentation][1])
* **Crash dumps via C API** (`M_enableCrashLog`) give you post‑mortem proof even if the process aborts before flushing
  logs. ([Modular Documentation][2])
* **Hopper (H100) 90 vs. 90a** differences are real; compiling/choosing the wrong image can produce an immediate illegal
  instruction—forcing **PTX JIT** is the quickest diagnostic. ([NVIDIA Docs][4])
* **Compute Sanitizer** catches device faults and prints them even when your process doesn’t. ([NVIDIA Docs][3])
* **Custom‑op tutorial skeleton** verifies your `.mojopkg` + `custom_extensions` path independently of MXFP4 kernel
  complexity. ([Modular Documentation][7])

---

## 11) If/when you get a specific error

* **`illegal instruction` right at first launch** → almost always wrong code image (sm_90a vs. sm_90) or a malformed
  TMA/WGMMA descriptor. Rebuild to ensure PTX is present and/or remove 90a‑only specializations; sanitize TMA desc.
* **`misaligned address` / `out of bounds`** → check 4‑bit pack/unpack addressing, tile strides, and shared‑memory
  layouts; run memcheck again with reduced tile sizes.
* **`shape` or `dtype` mismatch before kernel launch** → print `model.input_metadata` / `output_metadata` and ensure
  your graph producers/consumers agree on tensor ranks/dtypes; BF16 vs. custom 4‑bit staging tensors are easy to
  cross‑wire. ([Modular Documentation][8])

---

If you paste back the first crash line from Compute Sanitizer (or the crash dump backtrace from `M_enableCrashLog`), I
can map it to the exact kernel path (TMA descriptor, Split‑K reduce, or WGMMA launch) and give a targeted patch.

[1]: https://docs.modular.com/max/changelog/ "What's new | Modular"

[2]: https://docs.modular.com/max/api/c/context/ "Context | Modular"

[3]: https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html?utm_source=chatgpt.com "compute-sanitizer 13.0.1 documentation"

[4]: https://docs.nvidia.com/cuda/hopper-compatibility-guide/?utm_source=chatgpt.com "Hopper Compatibility Guide 13.0 documentation"

[5]: https://docs.nvidia.com/cuda/archive/12.0.0/pdf/Hopper_Compatibility_Guide.pdf?utm_source=chatgpt.com "Hopper Compatibility Guide for CUDA Applications"

[6]: https://stackoverflow.com/questions/40695455/what-utility-binary-can-i-call-to-determine-an-nvidia-gpus-compute-capability?utm_source=chatgpt.com "What utility/binary can I call to determine an nVIDIA GPU's ..."

[7]: https://docs.modular.com/max/tutorials/build-custom-ops/ "Build custom ops for GPUs | Modular"

[8]: https://docs.modular.com/max/api/python/engine/ "engine | Modular"

[9]: https://docs.nvidia.com/cuda/archive/12.2.1/parallel-thread-execution/index.html?utm_source=chatgpt.com "Parallel Thread Execution 8.2"

[10]: https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/?utm_source=chatgpt.com "CUTLASS Tutorial: Fast Matrix-Multiplication with WGMMA on ..."
