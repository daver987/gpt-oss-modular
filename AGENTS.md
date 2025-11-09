# Directory Overview

This file contains background information about what this directory is all about.

## Main Goal

Ever since the release of GPT-OSS I have searched for a provider/setup that I could use that takes full advantage of
GPT-OSS.
Many of the current providers have half backed inference setups, whether its de-quantizing and not using mxfp4 or using
a chat completions adapter instead of the responses api/harmony template setup to not taking advatage of the built in
tools. I have also been interested in mojo and modular max for a long time. Currently the only available version of
GPT-OSS from modular is the dequantized bf16 version that is massive compared to the mxfp4 version, it was a feeble
attempt to also offer GPT-OSS. Modular wants to make code portable and thier philosophy is that you should be able to
have one setup that you can use anywhere. This means they don't necessarly focus on a single model but the overall tech.
I have tried their bf16 version of GPT-OSS is was quite slow and could barely run on a H100. The main goal here is to
make a kernel aka a GPU function that allows mxfp4 to run on modular max's framework. The next goal which is equally
important is to be able to run inference using the responses api format.

## Deliverables

- Kernel written in mojo built using bazel that works with the Max framework that allows serving mxfp4 wihout needing to
  decompress it in memory. We are following the Triton Example for H100 which jit dequats to bf16 on the fly. (Technical
  details are in `.agents/general-plans/PLAN_LIKE_TRITON-v2.md`)
- A responses api style serving api
- The abilty to stream either text tokens or structured output tokens
- The integration of the code interpreter and basic websearch tools
- Using the harmony template
- Proper handling of structured outputs using llguidance.

## New Resources

In this dir I have cloned down the GPT-OSS repo (`ref-docs/gpt-oss/`) which contains the following items for reference:

- `responses` folder — upstream Responses API proxy that preserves the Harmony template. Compare our FastAPI shim with
  `gpt-oss/responses_api` to ensure parity.
- `gpt-oss/tools/` - This contains an example browser and code interpreter example
- `examples/triton`, `examples/vllm`, `examples/h100_benchmarks.ipynb` — useful when reasoning about MXFP4 or H100
  performance expectations.

I also cloned down the Modular/Max repo (`ref-docs/modular`). Key places to look:

- `CLAUDE.md` files in the repo root and under `max/` and `mojo/` — these outline the dos/don'ts for writing kernels and
  extending MAX. Always read the closest CLAUDE before editing those areas.
- `max/kernels/src/linalg/*` (grouped matmul, SM90/SM100 kernels) — real Tensor-Core kernels that show how to use
  `layout.tma_async`, `layout.tensor_core_async`, Split-K schedulers, etc.
- `examples/custom_ops/*` and `examples/mojo/gpu-functions/*` — Bazel build patterns plus simple GPU kernels that can be
  adapted.
- `max/tools/benchmarks` and `examples/custom_ops/benchmarks.mojo` — MAX benchmarking harnesses to run once you have
  H100 access.

## Dirs

`ref-docs/` - This is the contains the official openai repo for GPT-OSS and includes the above stated resources
it also contains the officail `modular` repo. which has helpful examples

## MISC

Always look for the CLAUDE.md files when in the modular repo as they include invaluable information for working with max
and mojo. and also the .cursor/rules files which are helful when working with modular and mojo.

## ExecPlans

When writing complex features or significant refactors, use an ExecPlan (as described in
`.agents/PLANS.md`) from design to implementation.

## Solo Dev Mindset

There is also a `SOLO_DEV_MINDSET.md` document that is very important. It contians information about how the dev you are
assisting likes to work, and rules you should follow to keep the whole experience pleasent for you and the developer. 
