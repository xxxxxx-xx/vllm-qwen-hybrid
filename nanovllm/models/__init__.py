from torch import nn

from nanovllm.config import Config
from nanovllm.layers.quant_linear import parse_quant_config, scan_quantized_modules
from nanovllm.models.qwen3 import Qwen3ForCausalLM


def build_model(config: Config) -> nn.Module:
    model_type = config.model_type
    if model_type == "qwen3":
        return Qwen3ForCausalLM(config.text_config)
    if model_type in ("qwen3_5", "qwen3_5_text"):
        from nanovllm.models.qwen3_5 import Qwen3_5ForCausalLM
        quant_cfg = parse_quant_config(config.hf_config)
        quant_modules = (
            scan_quantized_modules(config.model, Qwen3_5ForCausalLM.weight_prefix_remap)
            if quant_cfg is not None else None
        )
        return Qwen3_5ForCausalLM(
            config.text_config,
            quant_cfg=quant_cfg,
            quant_modules=quant_modules,
        )
    raise ValueError(f"Unsupported model_type: {model_type!r}")
