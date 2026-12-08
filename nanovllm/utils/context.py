from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    gdn_state_indices: torch.Tensor | None = None
    gdn_has_initial_state: torch.Tensor | None = None
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    gdn_prefill_cu_seqlens: torch.Tensor | None = None
    gdn_decode_state_indices: torch.Tensor | None = None
    gdn_prefill_cu_seqlens_cpu: tuple[int, ...] | None = None
    gdn_state_indices_cpu: tuple[int, ...] | None = None
    gdn_has_initial_state_cpu: tuple[bool, ...] | None = None
    gdn_prefill_cu_seqlens_long: torch.Tensor | None = None


_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    gdn_state_indices=None,
    gdn_has_initial_state=None,
    num_prefill_tokens=0,
    num_decode_tokens=0,
    gdn_prefill_cu_seqlens=None,
    gdn_decode_state_indices=None,
    gdn_prefill_cu_seqlens_cpu=None,
    gdn_state_indices_cpu=None,
    gdn_has_initial_state_cpu=None,
    gdn_prefill_cu_seqlens_long=None,
):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        slot_mapping,
        context_lens,
        block_tables,
        gdn_state_indices,
        gdn_has_initial_state,
        num_prefill_tokens,
        num_decode_tokens,
        gdn_prefill_cu_seqlens,
        gdn_decode_state_indices,
        gdn_prefill_cu_seqlens_cpu,
        gdn_state_indices_cpu,
        gdn_has_initial_state_cpu,
        gdn_prefill_cu_seqlens_long,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
