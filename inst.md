# Plan Review

This is a really solid map. It’s not fundamentally wrong, but there *are* a few important gaps / landmines you’ll want to fill in before you start cutting code off of it.

I’ll go through it in chunks.

---

## 1. Overall structure

✅ **Good / correct big-picture stuff**

* It correctly identifies the main integration points:

  * `gpt_oss` MoE wiring in Python (`moe.py`, `transformer_block.py`, `model.py`).
  * The `max/nn/kernels.py` wrappers around `mo.moe.create.indices` and `mo.grouped.matmul.ragged`.
  * The `MOGGKernelAPI` site where Mojo kernels get registered and launched via `enqueue_function_checked`.
  * The low-level `moe.mojo` & `grouped_matmul.mojo` implementations.
  * Your `mxfp4_kernels.mojo` as “parallel universe” kernels with a mismatch at the grouped matmul level.

* It correctly calls out the **semantics gap**:

  * MAX’s MoE path is wired around **ragged packing** (`expert_start_indices`, `expert_ids`, `max_tokens_per_expert`, `num_active_experts`).
  * Your MXFP4 grouped matmul uses **per-row `assignments[t]`** instead.

* It correctly diagnoses the **new nightly error**: the old code only *appeared* to compile because the type constraints on `enqueue_function_checked` weren’t enforced. Once enforced, your kernel type no longer satisfies `DevicePassable`.

So the “shape” of the plan is right. The repo map is plausible, the identified chokepoints are the ones you actually need to care about, and the staged plan (tiny harness → 20B → 120B on 1×H100) is sane.

The issues are in the **details**: ragged semantics, type signature details, and how much of MoE behavior is being papered over.

---

## 2. Ragged vs `assignments`: what’s missing

> Semantics gap: kernel consumes assignments (per-token expert id) and does not use expert_start_indices / expert_ids / max_tokens_per_expert that grouped_matmul_ragged supplies. Hidden states are assumed in original token order, not expert-packed.

This part is basically right, but it’s underspecified in a way that matters.

### 2.1. What `grouped_matmul_ragged` is really solving

Under the hood (conceptually), grouped matmul ragged is doing this:

* Gating picks **top‑k** experts per token (for GPT‑OSS it’s 4 experts per token).([Cinco Días][1])
* You conceptually expand to a “token‑expert” dimension of size `T * k`:

  * `hidden_expanded[ T*k, K ]` (each original token duplicated k times with different expert ids and gating weights).
* To make the kernel efficient, you **reorder** that into “tokens grouped by expert”:

  * `hidden_packed[ T_flat, K ]` where all tokens for expert 0 come first, then for expert 1, etc.
  * `expert_start_indices[i]..expert_start_indices[i+1]` gives the slice for expert `expert_ids[i]`.

That lets you:

* Launch **per‑expert tiles** that walk contiguous rows for that expert.
* Avoid striding around HBM doing random per-token expert lookups.

Your MXFP4 kernel:

```mojo
hidden: [tokens, K]
assignments: [tokens]  # per-row expert
```

does *not* assume “original” token order – it just assumes **one expert id per row**. That can be:

* “true tokens” (`tokens = T`, assignments = top‑1 expert), or
* “token‑expert pairs” (`tokens = T * k`, assignments = expert index per pair).

So semantically, it can match the MoE usage *if* the caller pre-expands / reorders appropriately.

The real gaps:

1. **You’re not taking advantage of the packed-by-expert layout** that `grouped_matmul_ragged` gives you. You’d be doing random access into Q/E by expert, but sequential in tokens; the ragged kernel is designed to be sequential in both weight and token dimensions per expert.
2. You’re **not explicitly modeling capacity / dropped tokens** (`max_tokens_per_expert` and inactive experts) at the kernel level. The ragged API uses those stats heavily for performance and correctness.

So the plan is right that you have two options:

* (A) **Conform to ragged semantics**: change the MXFP4 kernel signature to accept `hidden_packed`, `expert_start_indices`, `expert_ids`, and the host stats. This is the cleanest way to plug into existing `moe_create_indices → grouped_matmul_ragged → scatter` flow.
* (B) **Break out of ragged**: change the Python side to produce `hidden_expanded` + `assignments` and call your assignment-based kernel instead of `grouped_matmul_ragged`.

What the plan *understates*:

* If you choose (B), you’re basically **reimplementing parts of `moe_create_indices` + scatter/gather on your own**, and you’ll likely regress performance vs MAX’s ragged path.
* If you choose (A), you *must* very carefully mirror:

  * The **exact invariants** of `expert_start_indices` (inclusive/exclusive, padded vs not, inactive experts),
  * How `expert_ids` is defined wrt active experts vs all experts,
  * How `max_tokens_per_expert` is used in the GPU kernels to size blocks and avoid OOB.

**Suggestion:** the plan is correct to say “(a) is safer”, but I’d explicitly add:

> Before implementing the MXFP4 ragged kernel, read the *existing* `grouped_matmul_ragged` sm90 kernel and duplicate the **outer indexing pattern** verbatim (just swap the inner `bf16` loads with your `MXFP4` dequant). Your risk is not in math, it’s in indexing.

---

## 3. DevicePassable / `enqueue_function_checked` fix

The plan’s diagnosis is good:

* New nightly enforces that the kernel type must implement `DevicePassable`.
* Your current `_mxfp4_grouped_matmul_kernel[...]` template is too wild: you propagate layout/origin/address_space generics into the kernel type, which no longer matches `DevicePassable[T]`.

Where it’s slightly dangerous is this snippet:

```mojo
fn _mxfp4_grouped_matmul_kernel[
    hidden_dtype: DType,
    q_dtype: DType,
    e_dtype: DType,
    assignments_dtype: DType,
    out_dtype: DType,
](
    hidden: LayoutTensor[mut=False, hidden_dtype, **_],
    Q: LayoutTensor[mut=False, q_dtype, **_],
    E: LayoutTensor[mut=False, e_dtype, **_],
    assignments: LayoutTensor[mut=False, assignments_dtype, **_],
    mut Y: LayoutTensor[mut=True, out_dtype, **_],
) raises:
    ...
```

This is the right *direction* (fewer generics, `mut` explicit), but you should **not guess** the LayoutTensor generic order. MAX’s internals are very particular here.

Better approach:

1. Open **one of MAX’s working kernels** that uses `enqueue_function_checked` today (e.g. the existing `grouped_matmul` or a simple matmul kernel).

2. Copy its **exact signature pattern**, e.g. (made up syntax, but pattern is the point):

   ```mojo
   fn grouped_matmul_kernel[
       a_dtype: DType,
       b_dtype: DType,
       c_dtype: DType,
   ](
       A: LayoutTensor[a_dtype, **_],
       B: LayoutTensor[b_dtype, **_],
       mut C: LayoutTensor[c_dtype, **_],
   ) raises:
       ...
   ```

3. Then adjust only the number of args and their dtypes for your MXFP4 kernel.

The plan is right that the fix is “simplify generics + match MAX patterns”, but I’d not trust the specific `LayoutTensor[mut=False, dtype, **_]` ordering without cross‑checking their current definition.

One more thing the plan doesn’t mention:

* `enqueue_function_checked` takes *two* template arguments: one for the “logical” function type and one for the “device passable” one. In most MAX code they’re the same (e.g. `enqueue_function_checked[f, f](...)`). Make sure you pattern-match **that** too; don’t invent a different second type.

---

## 4. MoE math & gating: what’s not addressed

The plan is focused on GEMM, but MoE correctness lives at the graph level too.

Things it **doesn’t talk about explicitly** that you should keep in your head:

1. **Top‑k > 1 experts per token**
   GPT‑OSS 120B uses 4 experts per token.([Cinco Días][1])
   That means:

   * `moe_create_indices` is building indices for `T * k` rows.
   * `grouped_matmul_ragged` is applied on that expanded set.
   * After matmul, there’s a **scatter+weighted sum** back into `[T, hidden]` with gate weights.

   Your `assignments`‑based kernel is totally fine with this *as long as* the caller passes:

   * `hidden.shape[0] == T * k`,
   * `assignments[t]` is the expert for that specific `(token, expert)` pair,
   * gating weights are applied after your kernel (unchanged).

   The plan kind of implies “one expert per token”; I’d make a note that in practice, `tokens` is already “flattened token‑expert pairs”, not original tokens.

2. **Capacity / dropping overloaded experts**
   `max_tokens_per_expert` and `num_active_experts` are there to:

   * enforce capacity constraints,
   * and mark which experts actually have work.

   If you conform to the ragged API, your MXFP4 kernel must respect those stats to avoid:

   * reading uninitialized rows,
   * or skipping real work.

   The plan mentions them, but doesn’t say “you must literally copy the same outer loops that use them.”

3. **Bias and residual handling**
   `grouped_matmul_ragged` in the current graph is likely “just the matmul”; bias add + residual + dropout + layernorm are often handled in Python or via fused kernels elsewhere. When you integrate MXFP4 you need to ensure:

   * you’re not accidentally assuming bias in the MXFP4 kernel if the original path is bias‑free,
   * and that your MXFP4 MoE module in Python still matches the original module’s forward math exactly (gate * expert_out + residual, etc.).

The plan is fine as a GEMM-level view, but I’d mentally add:

> Sanity‑check the **full MoE block output** (not just grouped matmul) vs the baseline bf16 implementation at small sizes.

---

## 5. MXFP4 coverage beyond MoE

Another thing the plan only lightly touches:

> Ensure no bf16 materialization of MXFP4 weights … check matmul paths outside MoE (dense MLP/attn) also use MXFP4 if available or stay bf16 if not.

This is important enough to call out harder:

* The **120B memory story** (“fits on 80GB with MXFP4+MoE”) assumes:

  * A large fraction of weights (not just MoE experts) are in some compressed format.
  * You *don’t* secretly make bf16 copies of those layers.

On one H100, you probably need:

* At minimum: **MoE experts in MXFP4** and the heaviest MLPs / some attention projections in MXFP4 too.
* A quick audit script: walk the MAX graph at runtime and log:

  * any tensors with `dtype=bf16` and size > some threshold (say >128MB),
  * where they came from (weight vs activation).

So I’d add to the plan:

> After hooking MXFP4 MoE, build a small “graph auditor” that walks the live MAX graph and flags large bf16 weights, so you know what still **has** to be converted to MXFP4 for 120B-on-1×H100 to be realistic.

---

## 6. On the staged path

The staged plan is good; I’d make two small tweaks:

1. **Stage 0: match Triton numerics on a single layer**

   Before even touching MAX, pick one expert layer and:

   * Dequantize weights with:

     * your MXFP4 CPU path,
     * the Triton reference implementation from the GPT‑OSS repo.
   * Compare the resulting bf16 weight matrices and one forward pass on random `x`.

   That gives you confidence that your **MXFP4 decode is bit‑compatible** with what GPT‑OSS expects. If those disagree, everything else is noise.

2. **Stage 1.5: “fake ragged” wrapper**

   If you decide to keep your `assignments` kernel for now, you can implement a tiny Mojo/Python wrapper that:

   * Takes `hidden_packed`, `expert_start_indices`, `expert_ids`, stats,
   * Builds an `assignments` array and reinterprets `hidden` without copy when possible, or does a small gather for tiny shapes,
   * Calls your kernel.

   That lets you plug into the existing MoE path **without** writing a ragged MXFP4 kernel yet, and you can then profile whether the overhead is acceptable or if you need the full ragged kernel.

---

## 7. Verdict & concrete tweaks

So, answering your question directly:

* **Is the plan “correct”?**
  Yeah, directionally it’s solid. It found the right hooks, the DevicePassable issue, the semantics gap, and a sane staged rollout.

* **What is it overlooking?**

  * Exact **ragged semantics** (tokens are token‑expert pairs, capacity/dropped tokens, per‑expert segments).
  * The need to **copy the outer loop/indexing structure** from the existing ragged kernel rather than “just accept those tensors”.
  * The risk of **guessing** LayoutTensor generic order instead of mirroring a known-good kernel signature.
  * The full **MoE math** (top‑k gating + scatter) and the importance of verifying block‑level outputs, not just GEMM.
  * A hard requirement to audit **other big bf16 weights** if your goal is truly 120B on *one* H100.

If you adjust the plan with those points in mind, it’s a very workable blueprint.

If you want, next step we can pick *one* path—either “adapt MXFP4 kernel to ragged” or “build assignments wrapper”—and I’ll help you sketch the exact kernel signature + call site that should satisfy `enqueue_function_checked` on the new nightly.

[1]: https://cincodias.elpais.com/smartlife/lifestyle/2025-08-06/openai-presenta-gpt-oss-120b-gpt-oss-20b.html?utm_source=chatgpt.com "OpenAI presenta gpt-oss-120B y gpt-oss-20B: razonamiento con IA de código abierto"

Yeah, your instinct here is right: you *do* want to “own” the MoE layer, but that doesn’t mean you have to mirror Triton’s exact kernel – you just have to preserve three invariants:

1. **Only the MoE weights are MXFP4.**
   Everything else (embeddings, attention, MLP, layernorms, router MLP) stays bf16/fp32 exactly as MAX expects.

2. **To the rest of the graph, MoE is still “just a bf16 matmul block”.**
   Inputs into the MoE block: bf16 hidden states.
   Outputs out of the MoE block: bf16 activations.
   Inside that block: MXFP4 Q/E + on‑the‑fly dequant + tensor core math.

3. **MXFP4 storage never gets fully upcast to a dense bf16 weight matrix in HBM.**
   Dequant happens *per tile*, into shared memory / registers, then immediately multiplied, then discarded.

If you hold those, the “MAX way” doesn’t have to be the unsafe “just cast to bf16 and call grouped_matmul_ragged” path you’re afraid of.

Let me break it down in terms of your concrete worries.

---

## 1. Mixed bf16 + MXFP4 is not inherently dangerous

MAX (and PyTorch / JAX / etc.) don’t have a global assumption like “all linear layers must be bf16”. They have *op‑local* contracts:

* attention projection: `bf16 → bf16`
* MLP: `bf16 → bf16`
* existing `grouped_matmul_ragged`: `bf16 hidden, bf16 weights → bf16 / fp32 output`
* your future `mxfp4_grouped_matmul_ragged`: **we define this** as:

  * hidden: `bf16`
  * Q/E: `uint8` / MXFP4 layout
  * output: `bf16` (with fp32 accum inside kernel)

As long as **you own the MoE module** and **you choose which op to call**, nothing “expects” MoE weights to be bf16. The rest of the transformer just sees:

```python
hidden = ...  # bf16
hidden = gpt_oss_moe(hidden, ...)  # still bf16 from its POV
hidden = hidden + residual         # bf16 + bf16, fine
```

Internally, the MoE module calls your MXFP4 op instead of the stock grouped_matmul_ragged.

So: mixed‑precision is *local*:

* MoE weights: MXFP4
* MoE math: fp32 accum, bf16 out
* Everything else: bf16/fp32

That’s exactly the regime GPT‑OSS was trained for.

---

## 2. Where the “safe way” *can* blow up

There *is* a trap, and you’ve already sniffed it:

> “Safe way might blow up in our face, if they are expecting bf16 instead of a mixed quant…”

The “safe but bad” implementation looks like this:

1. Load MXFP4 weights Q/E.
2. Dequantize **the whole expert weight tensor** into bf16 (HBM).
3. Call existing `grouped_matmul_ragged` with that bf16 weight.
4. Maybe even cache the bf16 weights across steps for “performance”.

That works numerically, but:

* you’ve just recreated the 120B MoE in bf16 in HBM → **OOM city**,
* even if it fits, you lose the whole MXFP4 memory win and likely a lot of perf.

The whole goal is:

> emulate the effect of step (2)+(3) **inside** the kernel, with *tiled* dequant, so that no full bf16 copy ever exists.

So when we say “use the MAX way”, we mean:

* **reuse MAX’s routing / ragged packing interface** (moe_create_indices + expert_start_indices + expert_ids + stats),
* **write your own MXFP4 grouped matmul kernel** that consumes those ragged buffers directly and does dequant on the fly.

We do *not* mean “call the existing bf16 grouped_matmul_ragged and do dequant on the Python side”.

---

## 3. What you actually need to “own” in the MoE stack

There are three layers of ownership, from outside to inside:

### 3.1. Arch / module level (Python, gpt_oss layers)

You want a MoE block that you control, e.g.:

```python
class MxFp4MoE(Module):
    def __init__(self, ..., mxfp4_weights, mxfp4_scales, ...):
        # gate/mlp etc in bf16
        # store Q/E for experts

    def __call__(self, hidden, ...):
        # 1) call moe_create_indices (unchanged MAX op)
        # 2) pack tokens according to token_expert_order (unchanged)
        # 3) call *your* mxfp4_grouped_matmul_ragged(hidden_packed, Q, E, expert_start_indices, expert_ids, stats)
        # 4) unpack / combine / add residual exactly like the original MoE
```

From the rest of GPT‑OSS’s point of view, it’s just a drop‑in replacement for the existing MoE module that happens to take its weights in MXFP4 form.

### 3.2. Python kernel wrapper

You’ll define a new nn kernel wrapper for MXFP4 grouped matmul, analogous to the stock one:

```python
def mxfp4_grouped_matmul_ragged(
    hidden_packed,   # [T_flat, K], bf16
    q_packed,        # [E, N, K/2], uint8
    e_scales,        # [E, N, K/32], uint8
    expert_start_indices,
    expert_ids,
    max_tokens_per_expert,
    num_active_experts,
):
    # dtype/shape asserts
    # build and issue the CustomCall to modular_ops::mxfp4_grouped_matmul...
```

This is where you declare the **contract** the rest of the system sees. As long as this function only takes bf16 hidden and MXFP4 weights and returns bf16 output, nothing outside cares what the internals are.

### 3.3. Mojo kernel + MOGGKernelAPI entry

Inside `mxfp4_kernels.mojo` and MOGGKernelAPI:

* You update `_mxfp4_grouped_matmul_kernel` to take **ragged inputs** (hidden_packed, expert_start_indices, expert_ids, stats) instead of your current `assignments` style.
* You use the updated `LayoutTensor` generics so `enqueue_function_checked` is happy.
* In the kernel, you:

  ```mojo
  for active_expert in 0 .. num_active_experts:
      let e_id   = expert_ids[active_expert]
      let start  = expert_start_indices[active_expert]
      let end    = expert_start_indices[active_expert + 1]

      # tile tokens [start:end] x features [0:N] with BLOCK_TOKENS/BLOCK_OUT
      # per tile:
      #   - dequant Q/E[e_id, :] into shared tile a_tile
      #   - load hidden_packed[start:end, :] tile into b_tile
      #   - tensor core / FMA matmul with fp32 accum
  ```

No step in there ever needs a full `[E, N, K]` bf16 weight in HBM.

---

## 4. Why this doesn’t hurt quality

You’re not “re‑quantizing” a bf16 model down to MXFP4. GPT‑OSS 120B was *trained* with these MXFP4 MoE weights. So if:

* your dequant path exactly matches the spec (E8M0 scales, the same LUT, same per‑32‑value scaling rule),
* you accumulate in fp32 and only cast to bf16 at the very end,
* you keep the same routing / top‑k / capacity logic,

then numerically:

> `MXFP4_gemm(hidden, Q, E)` ≈ `dense_bf16_gemm(hidden, W_triton)`

where `W_triton` is the implicit bf16 matrix the Triton kernel sees *if* it dequantizes on the fly.

You might see tiny differences vs their Triton kernel (different tiling / FMA ordering), but that’ll be on the order of normal fp32/bf16 noise, not “model is broken”.

The only ways you tank quality are:

* wrong scale computation (mis‑interpreting E8M0),
* wrong packing/unpacking of FP4 codes,
* messing up ragged routing (tokens going to wrong expert or wrong segment slicing).

Those are testable with the small harnesses we talked about.

---

## 5. OOM risk and how this design avoids it

At 30–32k context on a single H100, memory is dominated by:

* KV cache & activations from attention,
* any large temporary buffers in attention / MLP,
* plus whatever you do with weights.

This MXFP4 MoE design helps in two ways:

1. **Weights**
   MXFP4 shrinks MoE weights from “bf16 per param” to roughly `0.5 bytes/param + scales`. That’s what makes the **base 120B parameters** fit in ~80GB.

   By not materializing full bf16 weights, your MoE memory cost is basically “Q/E + some shared‑mem tiles”, which is exactly what you want.

2. **No extra bloat from MAX**
   Your concerns (“MAX will expect bf16 and allocate something big”) are valid *only* if you use generic ops that don’t understand MXFP4. That’s why owning the MoE block + having a dedicated MXFP4 op is important. You can audit that path and make sure no op does something like `weights = q_packed.to(bf16)` behind the scenes.

What MAX might still do that you’ll need to watch:

* **Attention implementation**: How big is the KV cache, does it use bf16 or fp16/fp8, does it pre‑allocate max_seq instead of actual seq_len?
* **Workspace allocations**: Some matmul kernels allocate big scratch buffers. Your custom MXFP4 kernel can be written to stream and not require large HBM workspaces.

But that’s orthogonal to having MXFP4 in MoE. As long as you don’t accidentally introduce a full bf16 copy of MoE weights, MXFP4 is a net win for OOM, not a liability.

---

## 6. TL;DR in practical terms

To keep MAX “safe” and still hit the one‑H100 / 32k window goal:

* **Yes, own the MoE layer**, but only in these places:

  * a custom `MxFp4MoE` module in the gpt_oss arch,
  * a Python wrapper `mxfp4_grouped_matmul_ragged`,
  * a Mojo MXFP4 grouped‑matmul kernel plus MOGGKernelAPI entry.

* **Keep everything else exactly as MAX expects**:

  * attention, MLP, layernorm, embeddings, router all bf16/fp32,
  * MoE input/output bf16.

* **Hard‑ban** any implementation where you:

  * dequantize the entire MoE weight tensor to bf16 in HBM,
  * or cache large bf16 weight copies between steps.

* Treat your kernel as:

  > “bf16 → [do MXFP4 matmul internally] → bf16”
  > from the outside world.
