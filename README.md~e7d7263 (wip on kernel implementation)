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

This repository lives alongside the upstream `gpt-oss/` and `modular/` checkouts for reference, but all active development (code, tests, ExecPlans) now happens inside `gptoss-120-server/`. The planning documents sit in `.agents/` within this directory so you never need to leave the repo to follow the current ExecPlan. If tooling ever drops caches in the parent workspace (for example `../src` or `.pytest_cache`), run `pixi run cleanup-workspace` or `make workspace-clean` to remove them safely.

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

### Notes

Harmony: gpt-oss expects Harmony formatting; MAX will apply the model’s HF chat_template.jinja automatically, and the shim keeps Responses semantics while forwarding messages intact.

Performance: MoE FFN linears use the fused MXFP4 dequantized matvec/matmul in Mojo; attention and non‑MoE bits use MAX’s highly optimized kernels.

CPU: The kernels have CPU fallbacks but this repo targets GPU.

MXFP4 toggles: the loader enables MXFP4 automatically when `.weight.q/.weight.e` tensors are present, but you can override behaviour with Make variables or environment variables before starting MAX:

- `MXFP4_MODE=disable` — use BF16 weights (Makefile helper; sets the env var above).
- `MXFP4_MODE=force` — require MXFP4 shards.
- `GPTOSS_MAX_DISABLE_MXFP4=1` / `GPTOSS_MAX_FORCE_MXFP4=1` — direct env toggles if you are invoking MAX without the Makefile.
- `GPTOSS_MXFP4_KERNELS` — optional override pointing at the compiled `kernels/` folder if you run outside the repo tree.
- If your MAX SDK exposes `--encoding mxfp4`, pass it to `max serve` to request the quantized graph explicitly; otherwise rely on the env toggles above.

Responses server knobs:

- `RESPONSES_BACKEND` (`max` or `stub`) controls whether requests are proxied to MAX or handled locally. The CLI flag `--backend` on `server/responses_app.py` mirrors this.
- `RESPONSES_STUB_TEXT` provides deterministic text for stub mode.
- `ENABLE_BROWSER_TOOL` / `ENABLE_CODE_INTERPRETER` (or the CLI flags `--browser-tool {on,off}` and `--code-interpreter {on,off}`) toggle tool availability in Harmony messages.
- `REQUEST_TIMEOUT` and `STREAM_CHUNK_SIZE` map to `--request-timeout` / `--stream-chunk-size` for long-running or high-frequency streams.

Examples:

```bash
# Run the HTTP server in stub mode (no MAX process required)
make responses-shim RESPONSES_BACKEND=stub RESPONSES_STUB_TEXT="MXFP4 stub"

# Run directly with custom knobs
python server/responses_app.py \
  --backend max \
  --upstream http://127.0.0.1:8000 \
  --browser-tool on \
  --code-interpreter off
```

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
