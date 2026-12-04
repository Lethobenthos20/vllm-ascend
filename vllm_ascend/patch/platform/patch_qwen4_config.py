# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read released Qwen4 MoE checkpoints with the paired Qwen4 implementation."""

from transformers import Qwen4ExpConfig
from vllm.config import vllm as vllm_config
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.transformers_utils.config import _CONFIG_REGISTRY


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config = dict(config_dict, model_type="qwen4_exp")
        for section in ("text", "vision"):
            key = f"{section}_config"
            if isinstance(config.get(key), dict):
                config[key] = dict(config[key], model_type=f"qwen4_exp_{section}")
        return Qwen4ExpConfig.from_dict(config, **kwargs)


_CONFIG_REGISTRY.setdefault("qwen4_moe", Qwen4MoeConfig)
_architecture = "Qwen4MoeForConditionalGeneration"
MODELS_CONFIG_MAP.setdefault(_architecture, MODELS_CONFIG_MAP["Qwen4ExpForConditionalGeneration"])
if "Qwen4ExpForConditionalGeneration" in vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES:
    vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES |= {_architecture}
