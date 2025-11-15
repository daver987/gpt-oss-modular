ifneq (,$(wildcard .env))
include .env
export
endif

ifndef MODEL_CACHE
$(error MODEL_CACHE is not set. Create a .env file (see README) or export MODEL_CACHE before running make.)
endif

PYTHON := python -u

export PYTHONPATH := $(PWD)/packages:$(PWD)/apps/responses-api/src:$(PYTHONPATH)

MODEL ?= openai/gpt-oss-20b
DEVICES ?= gpu:0
PORT ?= 8000
RESPONSES_PORT ?= 9000
MXFP4_MODE ?= auto
MODEL_CACHE ?= $(HOME)/.cache/gptoss-mxfp4
REVISION ?=
DUMMY ?= 0
RESPONSES_BACKEND ?= max
RESPONSES_STUB_TEXT ?= This is a stubbed response from the MXFP4 server stub backend.
RESPONSES_REQUEST_TIMEOUT ?= 300
RESPONSES_STREAM_CHUNK_SIZE ?= 80
RESPONSES_BROWSER_TOOL ?= on
RESPONSES_CODE_TOOL ?= on

MODEL_SLUG := $(subst /,--,$(MODEL))
MODEL_PATH_BASE := $(MODEL_CACHE)/$(MODEL_SLUG)

ifeq ($(strip $(REVISION)),)
MODEL_PATH := $(MODEL_PATH_BASE)
PREP_REVISION :=
else
MODEL_PATH := $(MODEL_PATH_BASE)/$(REVISION)
PREP_REVISION := --revision $(REVISION)
endif

SERVE_MODEL_FLAG := --model-path $(MODEL_PATH)

ifeq ($(strip $(DUMMY)),1)
PREP_DUMMY := --dummy
else
PREP_DUMMY :=
endif

max-serve:
	@echo "Starting MAX for $(MODEL) on $(DEVICES)"
	$(PYTHON) tools/prepare_model.py --model $(MODEL) --cache-dir $(MODEL_CACHE) $(PREP_REVISION) $(PREP_DUMMY)
	@MXFP4_ENV=""; \
	if [ "$(MXFP4_MODE)" = "force" ]; then \
		MXFP4_ENV="GPTOSS_MAX_FORCE_MXFP4=1"; \
	elif [ "$(MXFP4_MODE)" = "disable" ]; then \
		MXFP4_ENV="GPTOSS_MAX_DISABLE_MXFP4=1"; \
	fi; \
	# --custom-architectures picks up packages/gpt_oss_max/src/architecture (ARCHITECTURES list)
	# --trust-remote-code is harmless for openai/gpt-oss-* (and often required by HF repos)
	env $$MXFP4_ENV \
	max serve \
	  --devices $(DEVICES) \
	  --custom-architectures gpt_oss_max.architecture \
	  --trust-remote-code \
	  $(SERVE_MODEL_FLAG) \
	  --port $(PORT)

responses-shim:
	$(PYTHON) apps/responses-api/src/responses_api/main.py \
	  --upstream http://127.0.0.1:$(PORT) \
	  --port $(RESPONSES_PORT) \
	  --backend $(RESPONSES_BACKEND) \
	  --stub-text "$(RESPONSES_STUB_TEXT)" \
	  --request-timeout $(RESPONSES_REQUEST_TIMEOUT) \
	  --stream-chunk-size $(RESPONSES_STREAM_CHUNK_SIZE) \
	  --browser-tool $(RESPONSES_BROWSER_TOOL) \
	  --code-interpreter $(RESPONSES_CODE_TOOL)

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} +

workspace-clean:
	$(PYTHON) tools/cleanup_workspace.py

HARNESS_SRC := packages/mojo-kernels/harness/mxfp4_kernel_harness.mojo
HARNESS_ARGS ?=
HARNESS_NSYS_OUT ?= mxfp4_harness

.PHONY: mxfp4-harness mxfp4-memcheck mxfp4-nsys mxfp4-ncu

mxfp4-harness:
	mojo run $(HARNESS_SRC) $(HARNESS_ARGS)

mxfp4-memcheck:
	CUDA_LAUNCH_BLOCKING=1 CUDA_MODULE_LOADING=EAGER compute-sanitizer --tool memcheck --lineinfo mojo run $(HARNESS_SRC) $(HARNESS_ARGS)

mxfp4-nsys:
	CUDA_LAUNCH_BLOCKING=1 nsys profile -t cuda,nvtx -o $(HARNESS_NSYS_OUT) --force-overwrite=true mojo run $(HARNESS_SRC) $(HARNESS_ARGS)

mxfp4-ncu:
	CUDA_LAUNCH_BLOCKING=1 ncu --set full --target-processes all mojo run $(HARNESS_SRC) $(HARNESS_ARGS)
