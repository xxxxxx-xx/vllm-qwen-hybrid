import os
from dataclasses import dataclass
import torch
from transformers import AutoConfig


_DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_torch_dtype(raw_dtype) -> torch.dtype:
    if isinstance(raw_dtype, torch.dtype):
        return raw_dtype
    if isinstance(raw_dtype, str) and raw_dtype.lower() in _DTYPE_MAP:
        return _DTYPE_MAP[raw_dtype.lower()]
    return torch.bfloat16


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    text_config: AutoConfig | None = None
    model_type: str = ""
    torch_dtype: torch.dtype = torch.bfloat16
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    # Hybrid GDN + Full Attention & 4090-oriented controls (Steps 2-6)
    num_gdn_state_slots: int = 0
    gdn_state_dtype: str = "fp32"
    cudagraph_reserve_mb: int = 512
    cache_pool_mode: str = "unified"
    total_hybrid_pages: int = 0
    gdn_pages_per_slot: int = 0
    gdn_base_page: int = 0
    max_gdn_slots: int = 0
    hybrid_cache_policy: str = "adaptive_fork"
    scheduling_policy: str = "prefill_first"
    prefix_affinity_scheduling: bool = False
    prefill_chunk_size: int | None = None
    align_checkpoint_interval: int = 1
    watermark_min_gdn_slots: int = 2
    boundary_token_ids: tuple[int, ...] = ()

    def __post_init__(self):
        assert os.path.isdir(self.model), f"model path does not exist: {self.model}"
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.gdn_state_dtype in ("fp32", "bf16"), f"unsupported gdn_state_dtype: {self.gdn_state_dtype}"
        assert self.cudagraph_reserve_mb >= 0
        assert self.cache_pool_mode in ("unified", "static"), f"unsupported cache_pool_mode: {self.cache_pool_mode}"
        assert self.hybrid_cache_policy in ("end_only", "fixed_align", "adaptive_fork")
        assert self.scheduling_policy in ("prefill_first", "decode_first", "co_batch")
        assert self.align_checkpoint_interval >= 1
        assert self.watermark_min_gdn_slots >= 0
        if self.prefill_chunk_size is not None:
            assert self.prefill_chunk_size > 0
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.text_config = getattr(self.hf_config, "text_config", self.hf_config)
        self.model_type = (
            getattr(self.text_config, "model_type", None)
            or getattr(self.hf_config, "model_type", "")
        )
        raw_dtype = (
            getattr(self.text_config, "dtype", None)
            or getattr(self.text_config, "torch_dtype", None)
            or getattr(self.hf_config, "dtype", None)
            or getattr(self.hf_config, "torch_dtype", None)
        )
        self.torch_dtype = resolve_torch_dtype(raw_dtype)
        self.max_model_len = min(self.max_model_len, self.text_config.max_position_embeddings)
