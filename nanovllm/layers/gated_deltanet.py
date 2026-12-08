import torch
from torch import nn
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

from nanovllm.layers.layernorm import RMSNormGated
from nanovllm.layers.linear import ReplicatedLinear, RowParallelLinear
from nanovllm.layers.quant_linear import W4A16Linear
from nanovllm.utils.context import get_context


class GatedDeltaNet(nn.Module):
    """Qwen3.5 / Qwen3.8 linear attention block backed by fla-core Triton kernels."""

    def __init__(
        self,
        hidden_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        quant_cfg: dict | None = None,
        quant_modules: set[str] | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = conv_kernel_size
        assert self.num_v_heads % self.num_k_heads == 0
        self.head_repeat = self.num_v_heads // self.num_k_heads

        def _linear(name: str, in_dim: int, out_dim: int, row_parallel: bool = False):
            full_name = f"{prefix}.{name}" if prefix else name
            if quant_cfg is not None and quant_modules is not None and full_name in quant_modules:
                return W4A16Linear(
                    in_dim,
                    out_dim,
                    group_size=quant_cfg["group_size"],
                    symmetric=quant_cfg["symmetric"],
                    bias=False,
                )
            return RowParallelLinear(in_dim, out_dim, bias=False) if row_parallel else ReplicatedLinear(in_dim, out_dim, bias=False)

        self.in_proj_qkv = _linear("in_proj_qkv", hidden_size, self.conv_dim)
        self.in_proj_z = _linear("in_proj_z", hidden_size, self.value_dim)
        self.in_proj_b = _linear("in_proj_b", hidden_size, self.num_v_heads)
        self.in_proj_a = _linear("in_proj_a", hidden_size, self.num_v_heads)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.norm = RMSNormGated(self.head_v_dim, eps=rms_norm_eps)
        self.out_proj = _linear("out_proj", self.value_dim, hidden_size, row_parallel=True)

        # Bound by ModelRunner.allocate_kv_cache():
        #   conv_state_cache:      [num_slots, conv_dim, conv_kernel_size - 1] (model dtype)
        #   recurrent_state_cache: [num_slots, num_v_heads, head_k_dim, head_v_dim] (fp32 or bf16)
        self.conv_state_cache = torch.tensor([])
        self.recurrent_state_cache = torch.tensor([])

    def _prefill_conv1d(
        self,
        mixed_qkv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        state_indices: torch.Tensor | None,
        has_initial_state: torch.Tensor | None,
        cu_seqlens_cpu: tuple[int, ...] | None = None,
        state_indices_cpu: tuple[int, ...] | None = None,
        has_initial_state_cpu: tuple[bool, ...] | None = None,
    ) -> torch.Tensor:
        # Reuse CPU metadata passed from ModelRunner.prepare_prefill() to avoid 48x .tolist() GPU->CPU syncs.
        cu = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.tolist()
        num_seqs = len(cu) - 1
        hist_len = self.conv_kernel_size - 1
        use_cache = self.conv_state_cache.numel() > 0 and (
            state_indices_cpu is not None or state_indices is not None
        )
        if use_cache:
            slots = state_indices_cpu if state_indices_cpu is not None else state_indices.tolist()
            if has_initial_state_cpu is not None:
                has_init = has_initial_state_cpu
            elif has_initial_state is not None:
                has_init = has_initial_state.tolist()
            else:
                has_init = (False,) * num_seqs
        else:
            slots = (-1,) * num_seqs
            has_init = (False,) * num_seqs

        conv_outs = []
        for i in range(num_seqs):
            s, e = cu[i], cu[i + 1]
            x_i = mixed_qkv[s:e].transpose(0, 1).unsqueeze(0)  # [1, conv_dim, L]
            slot = slots[i]
            if use_cache and slot >= 0 and has_init[i]:
                prev_conv = self.conv_state_cache[slot].unsqueeze(0)
            else:
                prev_conv = torch.zeros(
                    1, self.conv_dim, hist_len, dtype=x_i.dtype, device=x_i.device
                )
            x_padded = torch.cat((prev_conv, x_i), dim=-1)  # [1, conv_dim, hist_len + L]
            if use_cache and slot >= 0:
                self.conv_state_cache[slot].copy_(x_padded[0, :, -hist_len:])
            y_i = F.silu(
                F.conv1d(x_padded, self.conv1d.weight, bias=None, padding=0, groups=self.conv_dim)
            )
            conv_outs.append(y_i[0].transpose(0, 1))
        return torch.cat(conv_outs, dim=0)

    def _decode_conv1d(
        self,
        mixed_qkv: torch.Tensor,
        state_indices: torch.Tensor,
    ) -> torch.Tensor:
        # Vectorized depthwise causal conv1d update (CUDA-Graph friendly)
        prev_conv = self.conv_state_cache[state_indices]          # [bs, conv_dim, K-1]
        conv_window = torch.cat((prev_conv, mixed_qkv.unsqueeze(-1)), dim=-1)  # [bs, conv_dim, K]
        self.conv_state_cache[state_indices] = conv_window[:, :, 1:]
        weight = self.conv1d.weight.squeeze(1)                    # [conv_dim, K]
        out = (conv_window * weight.unsqueeze(0)).sum(dim=-1)     # [bs, conv_dim]
        return F.silu(out)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = get_context()
        num_tokens = hidden_states.shape[0]

        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).view(num_tokens, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        if context.is_prefill and context.num_decode_tokens > 0:
            # Mixed Co-Batching (Sarathi-Serve / vLLM V1 style):
            # Shared W4A16 projections above ran ONCE for [prefill_tokens | decode_tokens];
            # here we cleanly split the 0.6% GDN recurrence between chunked prefill & fused_recurrent decode.
            np_tok = context.num_prefill_tokens
            nd_tok = context.num_decode_tokens
            assert np_tok + nd_tok == num_tokens

            # --- Prefill slice [:np_tok] ---
            p_cu_seqlens = context.gdn_prefill_cu_seqlens
            p_qkv = self._prefill_conv1d(
                mixed_qkv[:np_tok],
                p_cu_seqlens,
                context.gdn_state_indices,
                context.gdn_has_initial_state,
                cu_seqlens_cpu=context.gdn_prefill_cu_seqlens_cpu,
                state_indices_cpu=context.gdn_state_indices_cpu,
                has_initial_state_cpu=context.gdn_has_initial_state_cpu,
            )
            p_q, p_k, p_v = p_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
            p_q = p_q.view(1, np_tok, self.num_k_heads, self.head_k_dim)
            p_k = p_k.view(1, np_tok, self.num_k_heads, self.head_k_dim)
            p_v = p_v.view(1, np_tok, self.num_v_heads, self.head_v_dim)
            if self.head_repeat > 1:
                p_q = p_q.repeat_interleave(self.head_repeat, dim=2)
                p_k = p_k.repeat_interleave(self.head_repeat, dim=2)

            slots_cpu = (
                context.gdn_state_indices_cpu
                if context.gdn_state_indices_cpu is not None
                else (context.gdn_state_indices.tolist() if context.gdn_state_indices is not None else None)
            )
            has_init_cpu = (
                context.gdn_has_initial_state_cpu
                if context.gdn_has_initial_state_cpu is not None
                else (context.gdn_has_initial_state.tolist() if context.gdn_has_initial_state is not None else None)
            )
            use_cache = self.recurrent_state_cache.numel() > 0 and slots_cpu is not None
            init_state = None
            if use_cache and has_init_cpu is not None and any(has_init_cpu):
                init_state = torch.zeros(
                    len(slots_cpu), self.num_v_heads, self.head_k_dim, self.head_v_dim,
                    dtype=torch.float32, device=p_q.device,
                )
                for i, (slot, flag) in enumerate(zip(slots_cpu, has_init_cpu)):
                    if flag and slot >= 0:
                        init_state[i].copy_(self.recurrent_state_cache[slot].float())

            p_cu_long = (
                context.gdn_prefill_cu_seqlens_long
                if context.gdn_prefill_cu_seqlens_long is not None
                else p_cu_seqlens.to(torch.long)
            )
            p_out, p_last_state = chunk_gated_delta_rule(
                p_q,
                p_k,
                p_v,
                g=g[:np_tok].contiguous().unsqueeze(0),
                beta=beta[:np_tok].contiguous().unsqueeze(0),
                initial_state=init_state,
                output_final_state=use_cache,
                cu_seqlens=p_cu_long,
                use_qk_l2norm_in_kernel=True,
            )
            if use_cache and p_last_state is not None:
                cache_dtype = self.recurrent_state_cache.dtype
                for i, slot in enumerate(slots_cpu):
                    if slot >= 0:
                        self.recurrent_state_cache[slot].copy_(p_last_state[i].to(cache_dtype))
            prefill_out = p_out.squeeze(0)

            # --- Decode slice [np_tok:] ---
            d_indices = context.gdn_decode_state_indices
            assert d_indices is not None
            d_qkv = self._decode_conv1d(mixed_qkv[np_tok:], d_indices)
            d_q, d_k, d_v = d_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
            d_q = d_q.view(nd_tok, 1, self.num_k_heads, self.head_k_dim)
            d_k = d_k.view(nd_tok, 1, self.num_k_heads, self.head_k_dim)
            d_v = d_v.view(nd_tok, 1, self.num_v_heads, self.head_v_dim)
            if self.head_repeat > 1:
                d_q = d_q.repeat_interleave(self.head_repeat, dim=2)
                d_k = d_k.repeat_interleave(self.head_repeat, dim=2)

            d_init_state = self.recurrent_state_cache[d_indices].float()
            d_out, d_last_state = fused_recurrent_gated_delta_rule(
                d_q,
                d_k,
                d_v,
                g=g[np_tok:].contiguous().unsqueeze(1),
                beta=beta[np_tok:].contiguous().unsqueeze(1),
                initial_state=d_init_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            self.recurrent_state_cache[d_indices] = d_last_state.to(self.recurrent_state_cache.dtype)
            decode_out = d_out.squeeze(1)

            core_attn_out = torch.cat([prefill_out, decode_out], dim=0)
        elif context.is_prefill:
            mixed_qkv = self._prefill_conv1d(
                mixed_qkv,
                context.cu_seqlens_q,
                context.gdn_state_indices,
                context.gdn_has_initial_state,
                cu_seqlens_cpu=context.gdn_prefill_cu_seqlens_cpu,
                state_indices_cpu=context.gdn_state_indices_cpu,
                has_initial_state_cpu=context.gdn_has_initial_state_cpu,
            )
            q, k, v = mixed_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.view(1, num_tokens, self.num_k_heads, self.head_k_dim)
            k = k.view(1, num_tokens, self.num_k_heads, self.head_k_dim)
            v = v.view(1, num_tokens, self.num_v_heads, self.head_v_dim)
            if self.head_repeat > 1:
                q = q.repeat_interleave(self.head_repeat, dim=2)
                k = k.repeat_interleave(self.head_repeat, dim=2)

            slots_cpu = (
                context.gdn_state_indices_cpu
                if context.gdn_state_indices_cpu is not None
                else (context.gdn_state_indices.tolist() if context.gdn_state_indices is not None else None)
            )
            has_init_cpu = (
                context.gdn_has_initial_state_cpu
                if context.gdn_has_initial_state_cpu is not None
                else (context.gdn_has_initial_state.tolist() if context.gdn_has_initial_state is not None else None)
            )
            use_cache = self.recurrent_state_cache.numel() > 0 and slots_cpu is not None
            init_state = None
            if use_cache and has_init_cpu is not None and any(has_init_cpu):
                init_state = torch.zeros(
                    len(slots_cpu), self.num_v_heads, self.head_k_dim, self.head_v_dim,
                    dtype=torch.float32, device=q.device,
                )
                for i, (slot, flag) in enumerate(zip(slots_cpu, has_init_cpu)):
                    if flag and slot >= 0:
                        init_state[i].copy_(self.recurrent_state_cache[slot].float())

            cu_long = (
                context.gdn_prefill_cu_seqlens_long
                if context.gdn_prefill_cu_seqlens_long is not None
                else context.cu_seqlens_q.to(torch.long)
            )
            core_attn_out, last_state = chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g.unsqueeze(0),
                beta=beta.unsqueeze(0),
                initial_state=init_state,
                output_final_state=use_cache,
                cu_seqlens=cu_long,
                use_qk_l2norm_in_kernel=True,
            )
            if use_cache and last_state is not None:
                cache_dtype = self.recurrent_state_cache.dtype
                for i, slot in enumerate(slots_cpu):
                    if slot >= 0:
                        self.recurrent_state_cache[slot].copy_(last_state[i].to(cache_dtype))
            core_attn_out = core_attn_out.squeeze(0)
        else:
            state_indices = context.gdn_state_indices
            assert state_indices is not None, "gdn_state_indices must be set during decode"
            mixed_qkv = self._decode_conv1d(mixed_qkv, state_indices)
            q, k, v = mixed_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.view(num_tokens, 1, self.num_k_heads, self.head_k_dim)
            k = k.view(num_tokens, 1, self.num_k_heads, self.head_k_dim)
            v = v.view(num_tokens, 1, self.num_v_heads, self.head_v_dim)
            if self.head_repeat > 1:
                q = q.repeat_interleave(self.head_repeat, dim=2)
                k = k.repeat_interleave(self.head_repeat, dim=2)

            init_state = self.recurrent_state_cache[state_indices].float()
            core_attn_out, last_state = fused_recurrent_gated_delta_rule(
                q,
                k,
                v,
                g=g.unsqueeze(1),
                beta=beta.unsqueeze(1),
                initial_state=init_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            self.recurrent_state_cache[state_indices] = last_state.to(self.recurrent_state_cache.dtype)
            core_attn_out = core_attn_out.squeeze(1)

        core_attn_out = self.norm(
            core_attn_out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        )
        core_attn_out = core_attn_out.reshape(num_tokens, self.value_dim)
        return self.out_proj(core_attn_out)
