"""Register GPT-OSS extensions with MAX."""

from __future__ import annotations

import max.pipelines.architectures.gpt_oss.layers.moe as base_moe
import max.pipelines.architectures.gpt_oss.gpt_oss as gpt_oss_module
import max.pipelines.architectures.gpt_oss.layers.transformer_block as transformer_block

from .arch import gpt_oss_arch
from .moe import GptOssMoE as MXFP4GptOssMoE

base_moe.GptOssMoE = MXFP4GptOssMoE
gpt_oss_module.GptOssMoE = MXFP4GptOssMoE
transformer_block.GptOssMoE = MXFP4GptOssMoE

ARCHITECTURES = [gpt_oss_arch]

__all__ = ["gpt_oss_arch", "ARCHITECTURES"]
