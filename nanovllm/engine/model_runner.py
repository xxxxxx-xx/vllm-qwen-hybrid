import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models import build_model
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.num_gdn_layers = 0
        self.dummy_gdn_slot = -1

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(config.torch_dtype)
        torch.set_default_device("cuda")
        self.model = build_model(config)
        load_model(self.model, config.model)
        if hasattr(self.model, "fuse_weights"):
            self.model.fuse_weights()
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager and hasattr(self, "graphs"):
            del self.graphs, self.graph_pool
            if hasattr(self, "graph_vars"):
                del self.graph_vars
        if hasattr(self, "unified_pool"):
            del self.unified_pool
        if hasattr(self, "kv_cache"):
            del self.kv_cache
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        text_config = config.text_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        attn_modules = [
            module for module in self.model.modules()
            if hasattr(module, "k_cache") and hasattr(module, "v_cache")
        ]
        gdn_modules = [
            module for module in self.model.modules()
            if hasattr(module, "conv_state_cache") and hasattr(module, "recurrent_state_cache")
        ]
        num_kv_layers = len(attn_modules)
        self.num_gdn_layers = len(gdn_modules)
        assert num_kv_layers > 0, "Model has no attention layers with k_cache/v_cache"

        cudagraph_reserve_bytes = 0 if self.enforce_eager else config.cudagraph_reserve_mb * 1024 * 1024
        available_bytes = int(total * config.gpu_memory_utilization) - used - peak + current - cudagraph_reserve_bytes

        num_kv_heads = text_config.num_key_value_heads // self.world_size
        head_dim = getattr(text_config, "head_dim", text_config.hidden_size // text_config.num_attention_heads)
        page_bytes = 2 * num_kv_layers * self.block_size * num_kv_heads * head_dim * config.torch_dtype.itemsize

        if self.num_gdn_layers > 0:
            # Dual-ended unified physical page pool:
            #   Left end  (1 page/block) : Full Attention KV cache
            #   Right end (P pages/slot) : GDN State slots (last P pages reserved as CUDA Graph dummy slot)
            gdn0 = gdn_modules[0]
            gdn_dtype = torch.float32 if config.gdn_state_dtype == "fp32" else torch.bfloat16
            conv_hist = gdn0.conv_kernel_size - 1
            conv_total_bytes = self.num_gdn_layers * gdn0.conv_dim * conv_hist * config.torch_dtype.itemsize
            conv_aligned_bytes = (conv_total_bytes + 255) // 256 * 256
            rec_total_bytes = (
                self.num_gdn_layers * gdn0.num_v_heads * gdn0.head_k_dim * gdn0.head_v_dim * gdn_dtype.itemsize
            )
            slot_bytes_needed = conv_aligned_bytes + rec_total_bytes
            P = (slot_bytes_needed + page_bytes - 1) // page_bytes

            total_pages = available_bytes // page_bytes
            usable_pages = total_pages - P  # reserve rightmost P pages for dummy_gdn_slot
            assert usable_pages >= P + 1, (
                f"Not enough GPU memory for hybrid unified pool: available={available_bytes / 1024**2:.1f} MiB, "
                f"page_bytes={page_bytes / 1024**2:.2f} MiB, gdn_pages_per_slot={P}, total_pages={total_pages}"
            )

            max_gdn_slots = usable_pages // P
            gdn_base_page = usable_pages - max_gdn_slots * P
            total_gdn_slots = max_gdn_slots + 1  # [0 .. max_gdn_slots-1] usable + [max_gdn_slots] dummy
            self.dummy_gdn_slot = max_gdn_slots

            config.total_hybrid_pages = usable_pages
            config.gdn_pages_per_slot = P
            config.gdn_base_page = gdn_base_page
            config.max_gdn_slots = max_gdn_slots
            config.num_gdn_state_slots = max_gdn_slots
            config.num_kvcache_blocks = usable_pages

            # Single flat GPU allocation shared zero-copy by both Full KV and GDN State views.
            self.unified_pool = torch.empty(total_pages * page_bytes, dtype=torch.uint8, device="cuda")

            kv_view = self.unified_pool.view(config.torch_dtype).view(
                total_pages, num_kv_layers, 2, self.block_size, num_kv_heads, head_dim
            )
            self.kv_cache = kv_view
            for layer_id, module in enumerate(attn_modules):
                module.k_cache = kv_view[:, layer_id, 0]
                module.v_cache = kv_view[:, layer_id, 1]

            # Zero-copy strided views for GDN conv_state & recurrent_state over the right end of unified_pool.
            gdn_byte_start = gdn_base_page * page_bytes
            slot_bytes = P * page_bytes
            slot_stride_conv = slot_bytes // config.torch_dtype.itemsize
            conv_flat = self.unified_pool[gdn_byte_start:].view(config.torch_dtype)
            self.conv_state_cache = torch.as_strided(
                conv_flat,
                size=(total_gdn_slots, self.num_gdn_layers, gdn0.conv_dim, conv_hist),
                stride=(slot_stride_conv, gdn0.conv_dim * conv_hist, conv_hist, 1),
            )
            slot_stride_rec = slot_bytes // gdn_dtype.itemsize
            rec_flat = self.unified_pool[gdn_byte_start + conv_aligned_bytes:].view(gdn_dtype)
            rec_layer_elems = gdn0.num_v_heads * gdn0.head_k_dim * gdn0.head_v_dim
            self.recurrent_state_cache = torch.as_strided(
                rec_flat,
                size=(total_gdn_slots, self.num_gdn_layers, gdn0.num_v_heads, gdn0.head_k_dim, gdn0.head_v_dim),
                stride=(slot_stride_rec, rec_layer_elems, gdn0.head_k_dim * gdn0.head_v_dim, gdn0.head_v_dim, 1),
            )
            # Zero-init the dedicated CUDA Graph dummy padding slot.
            self.conv_state_cache[self.dummy_gdn_slot].zero_()
            self.recurrent_state_cache[self.dummy_gdn_slot].zero_()

            for layer_id, module in enumerate(gdn_modules):
                module.conv_state_cache = self.conv_state_cache[:, layer_id]
                module.recurrent_state_cache = self.recurrent_state_cache[:, layer_id]
        else:
            config.total_hybrid_pages = 0
            config.num_gdn_state_slots = 0
            config.num_kvcache_blocks = available_bytes // page_bytes
            assert config.num_kvcache_blocks > 0, (
                f"Not enough GPU memory for KV cache: available={available_bytes / 1024**2:.1f} MiB, "
                f"block_bytes={page_bytes / 1024**2:.2f} MiB, cudagraph_reserve={cudagraph_reserve_bytes / 1024**2:.1f} MiB"
            )
            self.kv_cache = torch.empty(
                2, num_kv_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim
            )
            for layer_id, module in enumerate(attn_modules):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]

    def copy_gdn_states(self, copies: list[tuple[int, int]]) -> None:
        """GPU-to-GPU copy of all GDN layers' conv & recurrent states from src_slot -> dst_slot."""
        if not copies or self.num_gdn_layers == 0:
            return
        for src_slot, dst_slot in copies:
            if src_slot == dst_slot:
                continue
            self.conv_state_cache[dst_slot].copy_(self.conv_state_cache[src_slot])
            self.recurrent_state_cache[dst_slot].copy_(self.recurrent_state_cache[src_slot])

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        # Supports both pure Prefill batches and Mixed Co-Batching ([prefill_seqs..., decode_seqs...]).
        prefill_seqs = [s for s in seqs if s.is_prefill]
        decode_seqs = [s for s in seqs if not s.is_prefill]
        assert seqs == prefill_seqs + decode_seqs, "Mixed batch must place prefill seqs before decode seqs"

        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None

        for seq in prefill_seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))

        num_prefill_tokens = len(input_ids)
        gdn_prefill_cu_seqlens_list = list(cu_seqlens_q)
        gdn_prefill_cu_seqlens_cpu = tuple(gdn_prefill_cu_seqlens_list)

        for seq in decode_seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            cu_seqlens_q.append(cu_seqlens_q[-1] + 1)
            cu_seqlens_k.append(cu_seqlens_k[-1] + len(seq))
            max_seqlen_q = max(1, max_seqlen_q)
            max_seqlen_k = max(len(seq), max_seqlen_k)
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)

        num_decode_tokens = len(decode_seqs)
        if cu_seqlens_k[-1] > cu_seqlens_q[-1] or num_decode_tokens > 0:    # prefix cache or mixed batch
            block_tables = self.prepare_block_tables(seqs)

        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        gdn_state_indices = None
        gdn_has_initial_state = None
        gdn_prefill_cu_seqlens = None
        gdn_prefill_cu_seqlens_long = None
        gdn_decode_state_indices = None
        gdn_state_indices_cpu = None
        gdn_has_initial_state_cpu = None
        if self.num_gdn_layers > 0:
            gdn_prefill_cu_seqlens_long = torch.tensor(
                gdn_prefill_cu_seqlens_list, dtype=torch.int64, pin_memory=True
            ).cuda(non_blocking=True)
            if any(seq.block_table for seq in seqs):
                # Copy-on-Write: clone read-only cached GDN checkpoints into each prefill seq's active slot.
                init_copies = [
                    (seq.gdn_init_from_slot, seq.gdn_state_slot)
                    for seq in prefill_seqs
                    if seq.gdn_init_from_slot != -1
                ]
                if init_copies:
                    self.copy_gdn_states(init_copies)
                    for seq in prefill_seqs:
                        seq.gdn_init_from_slot = -1
                gdn_state_indices_cpu = tuple(seq.gdn_state_slot for seq in prefill_seqs)
                gdn_has_initial_state_cpu = tuple(seq.num_cached_tokens > 0 for seq in prefill_seqs)
                gdn_state_indices = torch.tensor(
                    gdn_state_indices_cpu, dtype=torch.int64, pin_memory=True
                ).cuda(non_blocking=True)
                gdn_has_initial_state = torch.tensor(
                    gdn_has_initial_state_cpu, dtype=torch.bool, pin_memory=True
                ).cuda(non_blocking=True)
                if num_decode_tokens > 0:
                    gdn_prefill_cu_seqlens = torch.tensor(
                        gdn_prefill_cu_seqlens_list, dtype=torch.int32, pin_memory=True
                    ).cuda(non_blocking=True)
                    gdn_decode_state_indices = torch.tensor(
                        [seq.gdn_state_slot for seq in decode_seqs], dtype=torch.int64, pin_memory=True
                    ).cuda(non_blocking=True)

        set_context(
            True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables,
            gdn_state_indices=gdn_state_indices,
            gdn_has_initial_state=gdn_has_initial_state,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            gdn_prefill_cu_seqlens=gdn_prefill_cu_seqlens,
            gdn_decode_state_indices=gdn_decode_state_indices,
            gdn_prefill_cu_seqlens_cpu=gdn_prefill_cu_seqlens_cpu,
            gdn_state_indices_cpu=gdn_state_indices_cpu,
            gdn_has_initial_state_cpu=gdn_has_initial_state_cpu,
            gdn_prefill_cu_seqlens_long=gdn_prefill_cu_seqlens_long,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        gdn_state_indices = None
        if self.num_gdn_layers > 0:
            gdn_state_indices = torch.tensor(
                [seq.gdn_state_slot for seq in seqs], dtype=torch.int64, pin_memory=True
            ).cuda(non_blocking=True)
        set_context(
            False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables,
            gdn_state_indices=gdn_state_indices,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or not getattr(self, "graph_bs", None) or input_ids.size(0) > self.graph_bs[-1]:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            if self.num_gdn_layers > 0:
                graph_vars["gdn_state_indices"].fill_(self.dummy_gdn_slot)
                graph_vars["gdn_state_indices"][:bs] = context.gdn_state_indices
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def forward_prefill_logits(self, token_ids: list[int]) -> torch.Tensor | None:
        seqlen = len(token_ids)
        input_ids = torch.tensor(token_ids, dtype=torch.int64, device="cuda")
        positions = torch.arange(seqlen, dtype=torch.int64, device="cuda")
        cu_seqlens = torch.tensor([0, seqlen], dtype=torch.int32, device="cuda")
        cu_seqlens_long = torch.tensor([0, seqlen], dtype=torch.int64, device="cuda")
        # Fill slot_mapping with -1 so store_kvcache_kernel skips writing and leaves KV cache untouched.
        slot_mapping = torch.full((seqlen,), -1, dtype=torch.int32, device="cuda")
        set_context(
            True, cu_seqlens, cu_seqlens, seqlen, seqlen, slot_mapping, None, None,
            gdn_prefill_cu_seqlens_cpu=(0, seqlen),
            gdn_prefill_cu_seqlens_long=cu_seqlens_long,
        )
        try:
            logits = self.model.compute_logits(self.model(input_ids, positions))
        finally:
            reset_context()
        return logits[0].float().cpu() if self.rank == 0 else None

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        text_config = config.text_config
        max_bs = min(self.config.max_num_seqs, 512)
        if self.num_gdn_layers > 0 and config.max_gdn_slots > 0:
            # Hybrid decode concurrency can never exceed max_gdn_slots; capping graph_bs avoids
            # capturing unreachable large graphs (saving hundreds of MiB VRAM on 24GB GPUs).
            max_bs = min(max_bs, config.max_gdn_slots)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.full((max_bs,), -1, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, text_config.hidden_size)
        gdn_state_indices = (
            torch.full((max_bs,), self.dummy_gdn_slot, dtype=torch.int64)
            if self.num_gdn_layers > 0 else None
        )
        base_sizes = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graph_bs = [b for b in base_sizes if b <= max_bs]
        if not self.graph_bs or self.graph_bs[-1] < max_bs:
            self.graph_bs.append(max_bs)
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            gdn_idx = gdn_state_indices[:bs] if gdn_state_indices is not None else None
            set_context(
                False,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
                gdn_state_indices=gdn_idx,
            )
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        if self.num_gdn_layers > 0:
            self.conv_state_cache[self.dummy_gdn_slot].zero_()
            self.recurrent_state_cache[self.dummy_gdn_slot].zero_()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
        if gdn_state_indices is not None:
            self.graph_vars["gdn_state_indices"] = gdn_state_indices
