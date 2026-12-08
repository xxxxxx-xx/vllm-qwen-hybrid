import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open

from nanovllm.layers.quant_linear import QUANT_TENSOR_SUFFIXES, W4A16Linear


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    skip_prefixes = getattr(model, "weight_skip_prefixes", ())
    prefix_remap = getattr(model, "weight_prefix_remap", ())
    for file in sorted(glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                if skip_prefixes and weight_name.startswith(skip_prefixes):
                    continue
                mapped_name = weight_name
                for old_prefix, new_prefix in prefix_remap:
                    if mapped_name.startswith(old_prefix):
                        mapped_name = new_prefix + mapped_name[len(old_prefix):]
                        break

                # Route packed W4A16 tensors (compressed-tensors / AWQ) to W4A16Linear.
                if "." in mapped_name:
                    module_name, suffix = mapped_name.rsplit(".", 1)
                    if suffix in QUANT_TENSOR_SUFFIXES:
                        module = model.get_submodule(module_name)
                        assert isinstance(module, W4A16Linear), (
                            f"Checkpoint has quantized tensor {mapped_name}, but module {module_name} is {type(module).__name__}"
                        )
                        module.load_quant_tensor(suffix, f.get_tensor(weight_name))
                        continue

                for k in packed_modules_mapping:
                    if k in mapped_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = mapped_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(mapped_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
