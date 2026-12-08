import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.layers.gated_deltanet import GatedDeltaNet
from nanovllm.layers.layernorm import CenteredRMSNorm
from nanovllm.layers.linear import ColumnParallelLinear, RowParallelLinear
from nanovllm.layers.quant_linear import W4A16Linear
from nanovllm.layers.rotary_embedding import get_rope


def _make_linear(
    full_name: str,
    in_features: int,
    out_features: int,
    bias: bool,
    quant_cfg: dict | None,
    quant_modules: set[str] | None,
    row_parallel: bool = False,
) -> nn.Module:
    if quant_cfg is not None and quant_modules is not None and full_name in quant_modules:
        return W4A16Linear(
            in_features,
            out_features,
            group_size=quant_cfg["group_size"],
            symmetric=quant_cfg["symmetric"],
            bias=bias,
        )
    if row_parallel:
        return RowParallelLinear(in_features, out_features, bias=bias)
    return ColumnParallelLinear(in_features, out_features, bias=bias)


class Qwen3_5Attention(nn.Module):
    """Qwen3.5 / Qwen3.8 full attention layer with output gate and partial RoPE."""

    def __init__(
        self,
        config,
        quant_cfg: dict | None = None,
        quant_modules: set[str] | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = getattr(config, "head_dim", config.hidden_size // self.total_num_heads)
        self.scaling = self.head_dim ** -0.5
        qkv_bias = getattr(config, "attention_bias", False)

        # q_proj emits interleaved [q, gate] per head: shape [..., num_heads, head_dim * 2]
        self.q_proj = _make_linear(
            f"{prefix}.q_proj", config.hidden_size, self.total_num_heads * self.head_dim * 2,
            qkv_bias, quant_cfg, quant_modules,
        )
        self.k_proj = _make_linear(
            f"{prefix}.k_proj", config.hidden_size, self.total_num_kv_heads * self.head_dim,
            qkv_bias, quant_cfg, quant_modules,
        )
        self.v_proj = _make_linear(
            f"{prefix}.v_proj", config.hidden_size, self.total_num_kv_heads * self.head_dim,
            qkv_bias, quant_cfg, quant_modules,
        )
        self.o_proj = _make_linear(
            f"{prefix}.o_proj", self.total_num_heads * self.head_dim, config.hidden_size,
            qkv_bias, quant_cfg, quant_modules, row_parallel=True,
        )

        self.q_norm = CenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = CenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        rope_params = getattr(config, "rope_parameters", None) or {}
        rope_theta = rope_params.get("rope_theta", getattr(config, "rope_theta", 10000000.0))
        partial_rotary_factor = rope_params.get(
            "partial_rotary_factor",
            getattr(config, "partial_rotary_factor", 0.25),
        )
        rotary_dim = int(self.head_dim * partial_rotary_factor)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=rotary_dim,
            max_position=config.max_position_embeddings,
            base=rope_theta,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        self.q_size = self.num_heads * self.head_dim * 2
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj: nn.Module | None = None

    def fuse_weights(self) -> None:
        """Post-load horizontal fusion of q_proj + k_proj + v_proj into one projection."""
        if self.qkv_proj is not None:
            return
        projs = [self.q_proj, self.k_proj, self.v_proj]
        if all(isinstance(m, W4A16Linear) for m in projs):
            self.qkv_proj = W4A16Linear.fuse_horizontal(projs)
            del self.q_proj, self.k_proj, self.v_proj
        elif all(isinstance(m, ColumnParallelLinear) and m.bias is None for m in projs):
            w = torch.cat([m.weight.data for m in projs], dim=0).contiguous()
            fused = nn.Linear(w.size(1), w.size(0), bias=False, device=w.device, dtype=w.dtype)
            fused.weight.data.copy_(w)
            self.qkv_proj = fused
            del self.q_proj, self.k_proj, self.v_proj

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.qkv_proj is not None:
            qkv = self.qkv_proj(hidden_states)
            q_raw, k_raw, v_raw = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q_and_gate = q_raw.view(-1, self.num_heads, self.head_dim * 2)
            k_in = k_raw.view(-1, self.num_kv_heads, self.head_dim)
            v = v_raw.view(-1, self.num_kv_heads, self.head_dim).contiguous()
        else:
            q_and_gate = self.q_proj(hidden_states).view(-1, self.num_heads, self.head_dim * 2)
            k_in = self.k_proj(hidden_states).view(-1, self.num_kv_heads, self.head_dim)
            v = self.v_proj(hidden_states).view(-1, self.num_kv_heads, self.head_dim)
        q, gate = q_and_gate.chunk(2, dim=-1)
        q = self.q_norm(q.contiguous())
        k = self.k_norm(k_in.contiguous())
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        o = o.reshape(-1, self.num_heads * self.head_dim)
        gate = gate.reshape(-1, self.num_heads * self.head_dim)
        # Note: config.output_gate_type="swish" refers to GDN's RMSNormGated (SiLU),
        # whereas Full Attention output gate is always sigmoid(gate) in Qwen3.5/3.8.
        o = o * torch.sigmoid(gate)
        return self.o_proj(o)


@torch.compile(dynamic=True)
def _fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


class Qwen3_5MLP(nn.Module):
    """Loads gate_proj / up_proj 1:1 from checkpoints, then fuses post-load into gate_up_proj."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_cfg: dict | None = None,
        quant_modules: set[str] | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        assert hidden_act == "silu"
        self.gate_proj = _make_linear(
            f"{prefix}.gate_proj", hidden_size, intermediate_size, False, quant_cfg, quant_modules
        )
        self.up_proj = _make_linear(
            f"{prefix}.up_proj", hidden_size, intermediate_size, False, quant_cfg, quant_modules
        )
        self.down_proj = _make_linear(
            f"{prefix}.down_proj", intermediate_size, hidden_size, False, quant_cfg, quant_modules, row_parallel=True
        )
        self.gate_up_proj: nn.Module | None = None

    def fuse_weights(self) -> None:
        """Post-load horizontal fusion of gate_proj + up_proj into one W4A16/BF16 linear."""
        if self.gate_up_proj is not None:
            return
        if isinstance(self.gate_proj, W4A16Linear) and isinstance(self.up_proj, W4A16Linear):
            self.gate_up_proj = W4A16Linear.fuse_horizontal([self.gate_proj, self.up_proj])
            del self.gate_proj, self.up_proj
        elif (
            isinstance(self.gate_proj, ColumnParallelLinear)
            and isinstance(self.up_proj, ColumnParallelLinear)
            and self.gate_proj.bias is None
            and self.up_proj.bias is None
        ):
            w = torch.cat([self.gate_proj.weight.data, self.up_proj.weight.data], dim=0).contiguous()
            fused = nn.Linear(w.size(1), w.size(0), bias=False, device=w.device, dtype=w.dtype)
            fused.weight.data.copy_(w)
            self.gate_up_proj = fused
            del self.gate_proj, self.up_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_proj is not None:
            return self.down_proj(_fused_swiglu(self.gate_up_proj(x)))
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5DecoderLayer(nn.Module):

    def __init__(
        self,
        config,
        layer_idx: int,
        quant_cfg: dict | None = None,
        quant_modules: set[str] | None = None,
    ) -> None:
        super().__init__()
        prefix = f"model.layers.{layer_idx}"
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None:
            self.layer_type = layer_types[layer_idx]
        else:
            interval = getattr(config, "full_attention_interval", 4)
            self.layer_type = "full_attention" if (layer_idx + 1) % interval == 0 else "linear_attention"

        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(
                hidden_size=config.hidden_size,
                num_k_heads=config.linear_num_key_heads,
                num_v_heads=config.linear_num_value_heads,
                head_k_dim=config.linear_key_head_dim,
                head_v_dim=config.linear_value_head_dim,
                conv_kernel_size=getattr(config, "linear_conv_kernel_dim", 4),
                rms_norm_eps=config.rms_norm_eps,
                quant_cfg=quant_cfg,
                quant_modules=quant_modules,
                prefix=f"{prefix}.linear_attn",
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(
                config,
                quant_cfg=quant_cfg,
                quant_modules=quant_modules,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Unknown Qwen3_5 layer_type: {self.layer_type!r}")

        self.mlp = Qwen3_5MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_cfg=quant_cfg,
            quant_modules=quant_modules,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = CenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3_5Model(nn.Module):

    def __init__(
        self,
        config,
        quant_cfg: dict | None = None,
        quant_modules: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3_5DecoderLayer(config, i, quant_cfg=quant_cfg, quant_modules=quant_modules)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = CenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3_5ForCausalLM(nn.Module):
    weight_skip_prefixes = ("model.visual.", "mtp.")
    weight_prefix_remap = (("model.language_model.", "model."),)

    def __init__(
        self,
        config,
        quant_cfg: dict | None = None,
        quant_modules: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.model = Qwen3_5Model(config, quant_cfg=quant_cfg, quant_modules=quant_modules)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def fuse_weights(self) -> None:
        """Horizontally fuse MLP gate+up and Full Attention q+k+v after checkpoint loading."""
        for layer in self.model.layers:
            layer.mlp.fuse_weights()
            if hasattr(layer, "self_attn"):
                layer.self_attn.fuse_weights()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)
