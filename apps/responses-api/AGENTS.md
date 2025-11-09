# Responses Shim Notes

## Purpose
`apps/responses-api/src/responses_api/main.py` exposes the OpenAI `/v1/responses` surface (Harmony format) and proxies to MAX or the stub backend. It must stay behaviorally aligned with the upstream GPT-OSS implementation.

## Key Files
- `apps/responses-api/src/responses_api/main.py` — CLI entrypoint, env overrides.
- `apps/responses-api/src/responses_api/core/*` — FastAPI app, tool handlers, metrics, Harmony serialization.
- Tests: `apps/responses-api/__tests__/test_responses_api.py` covers streaming, tools, structured outputs, metrics.

## When Making Changes
1. Mirror upstream behavior in `gpt-oss/responses_api/*` if unsure about Harmony semantics.
2. Run `pixi run test` after any change (tests rely on the stub backend, so no MAX needed).
3. Keep tool configs in sync with README (browser + code interpreter toggles) and update docs when you add env vars.

## Future Work Hooks
- Milestone 4 in `.agents/EXEC_PLAN.md` tracks the remaining streaming/tooling work (sandboxed interpreter, streaming tool deltas, llguidance integration).
- `gpt-oss/tools/browser` and `modular/examples/custom_ops` include HTTP and sandbox patterns you can reuse.
