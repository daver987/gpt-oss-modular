# Architecture Agent Notes

## MXFP4 Integration
- `architecture/model.py` decides whether MXFP4 weights are enabled (`should_enable_mxfp4`). Respect the env toggles (`GPTOSS_MAX_FORCE_MXFP4`, `GPTOSS_MAX_DISABLE_MXFP4`, `GPTOSS_MXFP4_KERNELS`).
- `architecture/moe.py` swaps in `MXFP4Linear` when quantized weights are present; grouped matmuls are in `mxfp4_linear.py`.

## Custom kernels
- When running MAX, `custom_extensions` must point at the Bazel-built Mojo package. Use `tools/build_kernels.py` + `packages/mojo-kernels/kernels/dist/` rather than the raw sources.
- For debugging, set `GPTOSS_MXFP4_FORCE_CPU=1` to keep everything on CPU, or `GPTOSS_MXFP4_COMPARE_CPU=1` to print diffs between GPU and CPU outputs.

## Reference Material
- Modular repo `CLAUDE.md` + `max/kernels/src/*` for kernel do/don'ts.
- GPT-OSS repo `examples/harmony/*` for the Responses surface.
- `.agents/EXEC_PLAN.md` Milestones 3-4 describe the remaining integration tasks (error handling, fallback behavior, benchmarking).
