# max-gpt-oss-mxfp4

Run **OpenAI gpt-oss** on **Modular MAX** with **custom MXFP4 kernels** (Mojo) for MoE FFN linears, and serve via an **OpenAI Responses API** shim that preserves Harmony.

### Prereqs

- Linux or macOS with a recent NVIDIA/AMD GPU and drivers.
- [Pixi](https://pixi.sh/latest/) (manages the Python toolchain; no separate conda install required — it will install Python 3.13 so MAX wheels work on both macOS and Linux).
- Modular MAX + Mojo installed and on `PATH` (see Modular docs for your platform).
- Hugging Face CLI (`pip install huggingface_hub`) if you plan to mirror checkpoints locally; MAX can also pull them directly.

> References: MAX OpenAI server and custom architectures/ops.  
> GPT‑OSS + Harmony format.

### Quickstart (one terminal runs MAX, one runs the Responses shim)

1. Clone and enter the repository.

        git clone https://github.com/you/max-gpt-oss-mxfp4.git
        cd max-gpt-oss-mxfp4

2. Install dependencies into the Pixi environment (first time only).

        pixi install
        pixi run env-check  # optional sanity report

3. Configure Hugging Face auth + model cache (run once per machine).

        cp .env.example .env  # adjust MODEL_CACHE if needed
        pixi run hf auth login

   The `.env` file is loaded by the Makefile so `MODEL_CACHE` is required. Point it at a fast disk (e.g. `/workspace/model-cache` on RunPod).  
   `hf auth login` stores your token under `~/.cache/huggingface`, so downloads run full-speed without deprecated CLI flags.

3. Start MAX with the custom architecture. Choose a model that fits your hardware.

        pixi run -- make max-serve MODEL=openai/gpt-oss-20b DEVICES=gpu:0
        pixi run -- make max-serve MODEL=openai/gpt-oss-20b MXFP4_MODE=disable  # force BF16 weights
        pixi run -- make max-serve MODEL=openai/gpt-oss-20b MXFP4_MODE=force    # require MXFP4 weights

4. In a second terminal, launch the `/v1/responses` adapter.

        pixi run responses-shim
        # or run in stub mode without MAX:
        make responses-shim RESPONSES_BACKEND=stub RESPONSES_STUB_TEXT="MXFP4 stub response"

### Workspace layout

This repository lives alongside the upstream `gpt-oss/` and `modular/` checkouts for reference, but all active development (code, tests, ExecPlans) happens directly inside this `gpt-oss-modular/` tree. The planning documents sit in `.agents/` within this directory so you never need to leave the repo to follow the current ExecPlan. If tooling ever drops caches in the parent workspace (for example `../src` or `.pytest_cache`), run `pixi run cleanup-workspace` or `make workspace-clean` to remove them safely.

### Tooling

You need the following command-line tools on your PATH before building kernels or running MAX:

- **Pixi** (manages the Python/Modular toolchain). Install from https://pixi.sh and ensure `pixi --version` works.
- **Bazel 6.x** (used to build Mojo kernels). Install via your OS package manager or Bazelisk.
- **Modular MAX & Mojo** (nightly channel recommended) so `max --version` and `mojo --version` succeed.
- **GPU diagnostics** (`nvidia-smi` on NVIDIA, `rocminfo` on AMD) so the build scripts can detect devices.

Run `pixi run env-check` anytime you bring up a new machine; it prints the versions above plus Python site-packages and warns when something is missing.

### Environment variables

The Makefile reads a local `.env` file (see `.env.example`) and requires `MODEL_CACHE` so weights land on a disk with enough space. Optional variables such as `HUGGINGFACE_HUB_TOKEN` can go in the same file if you prefer environment-based auth over `hf auth login`.

## Test

### Responses API-style request with Harmony role/messages; tools are passed through.

In another terminal, run:

```bash
curl -s http://localhost:9000/v1/responses \
  -H 'content-type: application/json' \
  -d '{
        "model": "openai/gpt-oss-20b",
        "input": [
          {"role":"system","content":"You are helpful."},
          {"role":"user","content":"Explain MXFP4 in 2 bullets."}
        ],
        "max_output_tokens": 128
      }' | jq
```

### Structured output smoke test (llguidance)

```bash
RESPONSES_BACKEND=stub \
RESPONSES_STUB_TEXT='{"answer":"MXFP4","citations":[]}' \
pixi run responses-shim
```

Then request a JSON schema and confirm the stub output stays within the required shape:

```bash
curl -s http://localhost:9000/v1/responses \
  -H 'content-type: application/json' \
  -d '{
        "model": "openai/gpt-oss-20b",
        "input": [{"role":"user","content":"Return JSON only"}],
        "response_format": {
          "type": "json_schema",
          "json_schema": {
            "name": "mx_response",
            "schema": {
              "type": "object",
              "properties": {
                "answer": {"type": "string"},
                "citations": {"type": "array","items":{"type":"string"}}
              },
              "required": ["answer"]
            }
          }
        }
      }' | jq
```

### Streaming tool calls with Exa disabled

Launch the shim with browser search off while MAX is running:

```bash
ENABLE_BROWSER_TOOL=0 \
RESPONSES_BACKEND=max \
MAX_UPSTREAM=http://127.0.0.1:8000 \
pixi run responses-shim
```

Now stream a request that forces a python/code-interpreter tool call:

```bash
curl -N http://localhost:9000/v1/responses \
  -H 'content-type: application/json' \
  -d '{
        "model": "openai/gpt-oss-20b",
        "input": [{"role":"user","content":"Use python to add 2+2 and explain the result."}],
        "tools": [{"type":"code_interpreter"}],
        "tool_choice": "auto",
        "stream": true
      }'
```

Watch for `response.output_item.added` and `response.code_interpreter_call.*` events before the final `response.completed`, proving that tool streaming works even when the Exa/browser tool is disabled.

### MXFP4 repro harness

Use `tools/mxfp4_gpu_repro.py` to capture deterministic MXFP4 grouped-matmul runs for debugging. The harness seeds synthetic weights/assignments, runs the MAX graph on the selected device, and can diff GPU vs CPU outputs while saving logs.

```
pixi run -- python tools/mxfp4_gpu_repro.py \
  --device gpu \
  --compare \
  --kernels kernels \
  --log repro.json \
  --dump repro.npy
```

If you only have a CPU handy, switch `--device cpu` to produce the reference tensor and swap in bazel-built kernels later when re-testing on GPU hardware.

### MXFP4 Mojo kernels via Bazel

We wrap the Mojo sources in a Bazel target so you can produce a reusable `.mojopkg` for MAX without leaving this repo:

```
pixi run env-check  # optional: confirm toolchain
pixi run build-kernels
```

The helper script shells out to Bazel with `PIXICMD="pixi run --"` so Mojo/MAX env vars are available. If you prefer to run Bazel manually, either set `PIXICMD` yourself or point at a specific Mojo binary:

```
PIXICMD="pixi run --" bazel build //packages/mojo-kernels/kernels:mxfp4_kernels_pkg
bazel build --action_env=MOJO_BIN=/absolute/path/to/mojo //packages/mojo-kernels/kernels:mxfp4_kernels_pkg
```

The script copies the result into `packages/mojo-kernels/kernels/dist/mxfp4_kernels.mojopkg` alongside a JSON manifest. Point `GPTOSS_MXFP4_KERNELS` at `$(pwd)/packages/mojo-kernels/kernels/dist` (or the absolute path to that directory) when launching MAX.

### Notes

Harmony: gpt-oss expects Harmony formatting; MAX will apply the model’s HF chat_template.jinja automatically, and the shim keeps Responses semantics while forwarding messages intact.

Performance: MoE FFN linears use the fused MXFP4 dequantized matvec/matmul in Mojo; attention and non‑MoE bits use MAX’s highly optimized kernels.

CPU: The kernels have CPU fallbacks but this repo targets GPU.

MXFP4 toggles: the loader enables MXFP4 automatically when `.weight.q/.weight.e` tensors are present, but you can override behaviour with Make variables or environment variables before starting MAX:

- `MXFP4_MODE=disable` — use BF16 weights (Makefile helper; sets the env var above).
- `MXFP4_MODE=force` — require MXFP4 shards.
- `GPTOSS_MAX_DISABLE_MXFP4=1` / `GPTOSS_MAX_FORCE_MXFP4=1` — direct env toggles if you are invoking MAX without the Makefile.
- `GPTOSS_MXFP4_KERNELS` — optional override pointing at the compiled `packages/mojo-kernels/kernels/dist` folder if you run outside the repo tree.
- `GPTOSS_MXFP4_SPLIT_K` — positive integer enabling Split-K along the K dimension (default `1`). When this is greater than 1 the kernel accumulates into FP32 and casts back to the activation dtype afterward.
- `GPTOSS_MXFP4_PREPACK_SWIZZLE=1` — pre-swizzle MXFP4 `.q/.e` tensors during conversion so Hopper kernels can stream weights in Tensor Core–friendly order. Set this both when converting weights (or pass `prepack_hopper_swizzle=True`) **and** in the runtime environment so the kernel knows to unswizzle the packed tensors.
- If your MAX SDK exposes `--encoding mxfp4`, pass it to `max serve` to request the quantized graph explicitly; otherwise rely on the env toggles above.

Responses server knobs:

- `RESPONSES_BACKEND` (`max` or `stub`) controls whether requests are proxied to MAX or handled locally. The CLI flag `--backend` on `apps/responses-api/src/responses_api/main.py` mirrors this.
- `RESPONSES_STUB_TEXT` provides deterministic text for stub mode.
- `ENABLE_BROWSER_TOOL` / `ENABLE_CODE_INTERPRETER` (or the CLI flags `--browser-tool {on,off}` and `--code-interpreter {on,off}`) toggle tool availability in Harmony messages.
- `REQUEST_TIMEOUT` and `STREAM_CHUNK_SIZE` map to `--request-timeout` / `--stream-chunk-size` for long-running or high-frequency streams.

Examples:

```bash
# Run the HTTP server in stub mode (no MAX process required)
make responses-shim RESPONSES_BACKEND=stub RESPONSES_STUB_TEXT="MXFP4 stub"

# Run directly with custom knobs
python apps/responses-api/src/responses_api/main.py \
  --backend max \
  --upstream http://127.0.0.1:8000 \
  --browser-tool on \
  --code-interpreter off
```

## Working with MXFP4 kernels

### GPU kernel status

The MXFP4 matmul path now double-buffers activations with Hopper’s TMA engine, decodes packed weights into Tensor Core layouts, and issues BF16×BF16→FP32 WGMMA instructions. Split-K launches (`GPTOSS_MXFP4_SPLIT_K>1`) atomically accumulate partial tiles across the 3rd grid dimension so small-M cases keep the H100 busy. Packed weights can be pre-swizzled offline (`GPTOSS_MXFP4_PREPACK_SWIZZLE=1`) to match the Hopper-friendly load order used by the kernel. Fallback FMA kernels remain available for ragged shapes or when tensor cores are disabled.

- Need to debug or profile? Run `make mxfp4-harness` to execute the standalone Mojo harness (`packages/mojo-kernels/kernels/mxfp4_kernel_harness.mojo`) and compare GPU vs CPU output. Additional helpers: `make mxfp4-memcheck`, `make mxfp4-nsys`, and `make mxfp4-ncu` wrap Compute Sanitizer, Nsight Systems, and Nsight Compute respectively. See `DEBUGGING.MD` for the full workflow.

If you need deterministic behavior or are debugging graph integration, force the CPU path with `GPTOSS_MXFP4_FORCE_CPU=1` or use the repro harness described above.

## Observability

- `GET /health` returns `{"ok": true}` once the FastAPI shim has finished initializing.
- `GET /metrics` exposes Prometheus counters and histograms (patterned after Modular MAX server examples) such as `gptoss_responses_requests_total`, `gptoss_responses_latency_seconds`, and `gptoss_responses_backend_errors_total`. Point Prometheus or `curl` at this endpoint while MAX is running to watch request rates and latency buckets.
- Structured logging is emitted via the `gpt_oss_max.responses` logger. Uvicorn/Modular MAX picks this up automatically, but you can set `PYTHONLOGLEVEL=DEBUG` (or configure logging however you like) to see per-request `responses_start`, `responses_completed`, and error events inline with the MAX traces.

Example scrape:

```bash
curl -s http://localhost:9000/metrics | grep gptoss_responses
```

### Make targets

make max-serve MODEL=openai/gpt-oss-20b DEVICES=gpu:0 # start MAX OpenAI server with custom arch
make responses-shim # start /v1/responses adapter on :9000
make clean # remove py cache
make workspace-clean # delete ../src, ../.pytest_cache, ../.ruff_cache if they appear
