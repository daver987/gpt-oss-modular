# Code Review

Excellent—thanks for the tree and key files. I walked the MXFP4 path end‑to‑end and flagged the places most likely to
hard‑abort the process when you flip `--device gpu`. Below are **specific suspects in your code** with **exact
fixes/tests** you can apply now.

---

## 1) Op dtype contract mismatch (very likely)

**Files:**

* `packages/gpt_oss_max/mxfp4_linear.py`
* `packages/mojo-kernels/kernels/mxfp4_kernels.mojo`

Your dense path calls:

```py
# mxfp4_linear.py
result = ops.custom(
    name="modular_ops::mxfp4_qmatmul_f32_exq",
    ...
    values=[q_weight, e_weight, inputs],  # <-- inputs dtype propagates here
)
```

But the kernel requires:

```mojo
@compiler.register("modular_ops::mxfp4_qmatmul_f32_exq")
struct MXFP4QMatMulF32EXQ:
  @staticmethod
  fn execute[ in_dtype: DType, ... ](..., b: InputTensor[dtype=in_dtype, rank=2], ...)
    constrained[in_dtype == DType.float32, "B must be float32"]()
```

If your activations are **BF16** (likely, given `default_encoding=bfloat16`), this constraint is violated *at
specialization time* for the **GPU target**, and the runtime can abort before it surfaces a Python exception.

**Fix (defensive cast, dense path):**

```diff
# packages/gpt_oss_max/mxfp4_linear.py
 from max.graph import DeviceRef, TensorType, TensorValue, Weight, ops
+from max.dtype import DType

 ...
     def matmul(self, inputs: TensorValue) -> TensorValue:
         """Apply the MXFP4 linear to a dense activation matrix."""
         batch_dim = inputs.shape[1]
         force_cpu = self._force_cpu()
         orig_device = inputs.device
         target_device = DeviceRef.CPU() if force_cpu else orig_device
-        out_type = TensorType(
-            dtype=inputs.dtype,
+        out_type = TensorType(
+            dtype=DType.float32,                # kernel accum/output is f32
             shape=[self.out_features, batch_dim],
             device=target_device,
         )
+        # Ensure B (inputs) is float32 for the kernel contract on GPU
+        if not force_cpu and inputs.dtype != DType.float32:
+            inputs = ops.cast(inputs, DType.float32)

         ...
         result = ops.custom(
             name="modular_ops::mxfp4_qmatmul_f32_exq",
             device=target_device,
             values=[q_weight, e_weight, inputs],
             out_types=[out_type],
         )[0].tensor
-        if force_cpu:
+        if force_cpu:
             result = result.to(orig_device)
+        # Optionally cast back to the model dtype if callers expect it
+        if orig_device == target_device and inputs.dtype != DType.float32:
+            result = ops.cast(result, inputs.dtype)
```

**Why:** guarantees the kernel sees `B=float32` and avoids the specialization‑time abort; you can cast the output back
to the pipeline dtype if needed.

> The **grouped** path (`mxfp4_grouped_matmul_f32_exq`) does **not** constrain `in_dtype` and already casts loads to
`float32` internally, so it’s fine.

---

## 2) WGMMA (tensor‑core) path can SIGILL/OOB if anything’s off (quick isolation)

**File:** `packages/mojo-kernels/kernels/mxfp4_kernels.mojo`

The tensor‑core qmatmul path is selected when `M,N,K` are multiples of `{TC_BLOCK_M, TC_BLOCK_N, TC_BLOCK_K}` and
`split_k==1`:

```mojo
if (M % TC_BLOCK_M != 0 or N % TC_BLOCK_N != 0 or K % TC_BLOCK_K != 0 or config.split_k != 1):
    _mxfp4_qmatmul_fma(...)
else:
    _mxfp4_tensor_core_kernel(...)
```

If your H100 runtime happens to pick the tensor‑core path (your default tiles are 128×128×64), any subtle mismatch (A/B
tile layouts, swizzle, `transpose_b`, `_store_accum_to_shared` mapping) will crash *at first launch*.

**Immediate triage:** force FMA on GPU to confirm the culprit:

```bash
export GPTOSS_MXFP4_DISABLE_WGMMA=1
```

If the process stops crashing, the issue is isolated to `_mxfp4_tensor_core_kernel` (layout/transpose or store‑back
mapping). Keep FMA during bring‑up; re‑enable WGMMA after §1 is fixed and correctness is validated.

**Two low‑risk hardenings while you’re here:**

* Make the tensor‑core path **opt‑in** until stable:

  ```diff
  alias DEFAULT_DISABLE_WGMMA: Bool = env_get_bool["GPTOSS_MXFP4_DISABLE_WGMMA", True]()  # default True
  ```
* Reduce footprint while debugging:

  ```bash
  export GPTOSS_MXFP4_BLOCK_M=64 GPTOSS_MXFP4_BLOCK_N=64 GPTOSS_MXFP4_BLOCK_K=32
  ```

---

## 3) Possible ABI/toolchain mismatch when building `.mojopkg`

**File:** `bazel/mojo_pkg.bzl`

You’re packaging with:

```bzl
PIXICMD="pixi run --" ; eval "$PIXICMD mojo package ..."
```

That’s correct, but it is **critical** that the `mojo` used here matches the **MAX runtime** that loads the package. A
mismatch between `stdlib.mojopkg`/compiler and the Python wheel often manifests as a silent exit at first GPU launch.

**Harden the rule:**

* Fail early if `pixi` is not the same env used to run tests (e.g., check `max.__version__` vs. CLI’s `mojo --version`
  in `tools/build_kernels.py` and stamp that into your `mxfp4_kernels.json`).
* Don’t rely on copying `stdlib.mojopkg` next to your package—your `model.py` already sets `MOJO_PACKAGE_LIBRARY_PATH`;
  make the build fail if it’s missing rather than silently continuing.

---

## 4) Dense path output dtype vs. op name (cleanliness & safety)

Your op is named `..._f32_...` but you allowed arbitrary output dtype from Python (`out_type.dtype=inputs.dtype`). Even
with §1’s input cast, keeping the **output** as `float32` simplifies life (no accidental bf16 accum truncation during
store):

* Keep `out_type.dtype = DType.float32` in dense path (see §1).
* If callers need bf16 tensors, do a final `ops.cast` at the call site.

---

## 5) Potential forward‑reference pitfalls in tile constants (low‑probability but easy to fix)

**File:** `mxfp4_kernels.mojo`

You define `TC_BLOCK_*` **before** `DEFAULT_BLOCK_*`:

```mojo
alias TC_BLOCK_M: Int = DEFAULT_BLOCK_M if DEFAULT_BLOCK_M > 0 else 128
...
alias DEFAULT_BLOCK_M: Int = env_get_int["GPTOSS_MXFP4_BLOCK_M", 128]()
```

Most of the time Mojo resolves these, but it’s fragile across compiler versions. Reorder to:

```mojo
alias DEFAULT_BLOCK_M: Int = env_get_int["GPTOSS_MXFP4_BLOCK_M", 128]()
alias DEFAULT_BLOCK_N: Int = env_get_int["GPTOSS_MXFP4_BLOCK_N", 128]()
alias DEFAULT_BLOCK_K: Int = env_get_int["GPTOSS_MXFP4_BLOCK_K", 64]()
alias DEFAULT_SPLIT_K: Int = env_get_int["GPTOSS_MXFP4_SPLIT_K", 1]()
alias DEFAULT_PIPELINE_STAGES: Int = env_get_int["GPTOSS_MXFP4_PIPELINE_STAGES", 2]()
alias DEFAULT_DISABLE_WGMMA: Bool = env_get_bool["GPTOSS_MXFP4_DISABLE_WGMMA", False]()

alias TC_BLOCK_M: Int = DEFAULT_BLOCK_M if DEFAULT_BLOCK_M > 0 else 128
alias TC_BLOCK_N: Int = DEFAULT_BLOCK_N if DEFAULT_BLOCK_N > 0 else 128
alias TC_BLOCK_K: Int = DEFAULT_BLOCK_K if DEFAULT_BLOCK_K > 0 else 64
```

This removes any chance of uninitialized alias values propagating into layouts at compile time.

---

## 6) Safety checks in grouped matmul (nice‑to‑have)

**File:** `mxfp4_kernels.mojo` (`_mxfp4_grouped_matmul_kernel` / CPU twin)

You’ve already got bounds checks on `expert_idx` and width. Two small guards protect against mis‑shaped weights that can
slip through state‑dict conversion:

```mojo
# Before num_blocks loop:
if (packed_width * 2) != hidden.shape[1]():
    raise Error("hidden width does not match packed weights*2")
if E.shape[2]() != (packed_width / (QK_MXFP4 / 2)):
    raise Error("scale blocks mismatch with packed width")
```

They’ll fail fast with a clear error instead of letting GPU touch invalid E/Q rows.

---

## 7) Tests that currently explode on any GPU

**File:** `packages/mojo-kernels/__tests__/test_mxfp4_kernels.py`

You have a GPU test:

```py
@pytest.mark.skipif(accelerator_count() == 0, ...)
def test_matvec_gpu_matches_reference(...):
    result_gpu = run_matvec(..., device_kind="gpu")
```

But the GPU path for `qmatvec` is **explicitly unimplemented** in your kernels:

```mojo
# mxfp4_matvec: GPU target not yet implemented
```

On a machine with a GPU, this test will raise a Mojo `Error("... not yet implemented")`. If your CI or local run happens
to include GPU, this can look like a “crash”. Either skip it on GPU for now or implement the path.

---

## 8) Quick “does it still crash?” matrix

Run your tiny repro with these toggles to narrow it fast:

* **Cast inputs to f32 (dense path)**: after applying §1, run again.
* **Force FMA**: `GPTOSS_MXFP4_DISABLE_WGMMA=1` → if stable, WGMMA path needs work (§2).
* **Make dims non‑TC‑eligible**: set `--hidden-dim 48` or `export GPTOSS_MXFP4_BLOCK_*` to sizes that force the FMA
  path.
* **Ensure `inputs` dtype**: print `inputs.dtype` right before the `ops.custom` call in `mxfp4_linear.py` to confirm
  it’s f32 on GPU.

If any single change eliminates the exit‑code‑1 abort, you’ve isolated the failure.

---

## 9) (Optional) Two micro‑improvements that prevent silent shape errors

* In `MXFP4QMatMulF32EXQ.execute`, add `constrained[Y.dtype == DType.float32, "Y must be float32"]()` if you decide to
  keep the op strictly f32 (and cast at the call site).
* In `MXFP4GroupedMatMulF32EXQ.execute`, add an explicit `rank` check that `hidden.rank==2`, `q.rank==3`, `e.rank==3`,
  `assignments.rank==1` the same way you did elsewhere.

---

### TL;DR — top two code changes to try now

1. **Force f32 inputs for dense MXFP4 matmul** (and make its output f32):

    * Apply the **diff in §1** (`mxfp4_linear.py`).

2. **Disable WGMMA** to validate FMA path stability:

    * `export GPTOSS_MXFP4_DISABLE_WGMMA=1` (or default it to True during bring‑up per §2).

If the abort disappears with either, you’ve found the root class of issue (dtype contract vs. tensor‑core path). Send me
the next failing stack/line (or confirm it runs) and I’ll help tighten the WGMMA path (layout/transpose/store mapping)
once the dense path is solid.
