from max.graph.weights import WeightsFormat
from max.interfaces import PipelineTask
from max.nn.kv_cache import KVCacheStrategy
from max.pipelines.architectures.llama3 import (
    weight_adapters as llama3_weight_adapters,
)
from max.pipelines.lib import (
    RopeType,
    SupportedArchitecture,
    SupportedEncoding,
    TextTokenizer,
)
from .model import GptOssModel
from . import weight_adapters as gpt_oss_weight_adapters

try:
    MXFP4_ENCODING = SupportedEncoding.mxfp4
except AttributeError:  # MAX SDK without MXFP4 enum
    MXFP4_ENCODING = None

_supported_encodings = {
    SupportedEncoding.bfloat16: [KVCacheStrategy.PAGED],
    SupportedEncoding.float32: [KVCacheStrategy.PAGED],
    SupportedEncoding.gptq: [KVCacheStrategy.PAGED],
}
if MXFP4_ENCODING is not None:
    _supported_encodings[MXFP4_ENCODING] = [KVCacheStrategy.PAGED]

gpt_oss_arch = SupportedArchitecture(
    # Name must match the HF config's model class naming convention.
    # GPT‑OSS repos use "gpt_oss" with causal LM; using this canonical name ensures mapping.
    name="GptOssForCausalLM",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
    default_weights_format=WeightsFormat.safetensors,
    default_encoding=SupportedEncoding.bfloat16,  # non‑MoE kept bf16, MoE weights are U8+E internally
    supported_encodings=_supported_encodings,
    pipeline_model=GptOssModel,
    tokenizer=TextTokenizer,
    rope_type=RopeType.normal,
    weight_adapters={
        WeightsFormat.safetensors: gpt_oss_weight_adapters.convert_safetensor_state_dict,
        WeightsFormat.gguf: llama3_weight_adapters.convert_gguf_state_dict,
    },
)
