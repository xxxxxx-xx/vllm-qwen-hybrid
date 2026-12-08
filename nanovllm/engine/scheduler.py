from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.hybrid_cache_manager import UnifiedHybridCacheManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.prefill_chunk_size = config.prefill_chunk_size
        self.scheduling_policy = config.scheduling_policy
        self.prefix_affinity_scheduling = getattr(config, "prefix_affinity_scheduling", False)
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.is_hybrid = config.total_hybrid_pages > 0
        if self.is_hybrid:
            self.block_manager = UnifiedHybridCacheManager(
                usable_pages=config.total_hybrid_pages,
                block_size=config.kvcache_block_size,
                gdn_pages_per_slot=config.gdn_pages_per_slot,
                pool_mode=config.cache_pool_mode,
                cache_policy=config.hybrid_cache_policy,
                align_checkpoint_interval=config.align_checkpoint_interval,
                watermark_min_gdn_slots=config.watermark_min_gdn_slots,
                boundary_token_ids=config.boundary_token_ids,
            )
        else:
            self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self._last_step_was_prefill = False
        self._affinity_skips: dict[int, int] = {}
        self.prefix_affinity_reorders = 0
        self._terminated_seqs: list[tuple[Sequence, str]] = []

    def pop_terminated(self) -> list[tuple[Sequence, str]]:
        """Return and clear sequences gracefully rejected/truncated due to single-seq capacity ceiling."""
        out = self._terminated_seqs
        self._terminated_seqs = []
        return out

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def abort(self, seq_id: int) -> bool:
        """Safely cancel a request in WAITING (including mid-chunked-prefill) or RUNNING state."""
        self._affinity_skips.pop(seq_id, None)
        for queue in (self.waiting, self.running):
            for seq in queue:
                if seq.seq_id == seq_id:
                    queue.remove(seq)
                    if seq.block_table or seq.gdn_state_slot != -1:
                        self.block_manager.deallocate(seq)
                    seq.status = SequenceStatus.FINISHED
                    return True
        return False

    def _reorder_waiting_by_prefix_affinity(self) -> None:
        """Pull the highest hot-prefix-hit waiting request to the front (with anti-starvation cap).

        Never preempts an in-progress mid-chunked-prefill head (where `block_table` is already allocated).
        """
        if not (self.is_hybrid and self.prefix_affinity_scheduling and len(self.waiting) > 1):
            return
        head = self.waiting[0]
        if head.block_table:
            return
        if self._affinity_skips.get(head.seq_id, 0) >= 4:
            # Anti-starvation guard: head has been skipped enough times; let it run now.
            self._affinity_skips.pop(head.seq_id, None)
            return

        best_idx = 0
        best_cached = len(self.block_manager.match_prefix(head)[0])
        scan_limit = min(len(self.waiting), 16)
        for idx in range(1, scan_limit):
            cand = self.waiting[idx]
            if cand.block_table:
                continue
            cached = len(self.block_manager.match_prefix(cand)[0])
            if cached > best_cached:
                best_cached = cached
                best_idx = idx

        if best_idx > 0 and best_cached > 0:
            items = list(self.waiting)
            chosen = items.pop(best_idx)
            items.insert(0, chosen)
            self.waiting = deque(items)
            self._affinity_skips[head.seq_id] = self._affinity_skips.get(head.seq_id, 0) + 1
            self.prefix_affinity_reorders += 1

    def _schedule_prefill(
        self,
        token_budget: int | None = None,
        seq_budget: int | None = None,
    ) -> list[Sequence]:
        scheduled_seqs: list[Sequence] = []
        num_batched_tokens = 0
        prefill_cap = (
            min(self.max_num_batched_tokens, self.prefill_chunk_size)
            if self.prefill_chunk_size is not None
            else self.max_num_batched_tokens
        )
        if token_budget is not None:
            prefill_cap = min(prefill_cap, token_budget)
        max_seqs = self.max_num_seqs if seq_budget is None else min(self.max_num_seqs, seq_budget)
        if prefill_cap <= 0 or max_seqs <= 0:
            return scheduled_seqs

        self._reorder_waiting_by_prefix_affinity()

        while self.waiting and len(scheduled_seqs) < max_seqs:
            seq = self.waiting[0]
            remaining = prefill_cap - num_batched_tokens
            if remaining <= 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_cached_blocks = seq.num_cached_tokens // self.block_size
                num_tokens = seq.num_tokens - seq.num_cached_tokens

            # Compute policy-guided prefill chunk length (adaptive_fork / fixed_align / end_only).
            force_fork_barrier = False
            if self.is_hybrid:
                # Preview planned chunk using projected num_cached_tokens for unallocated seq.
                orig_cached = seq.num_cached_tokens
                if not seq.block_table:
                    seq.num_cached_tokens = num_cached_blocks * self.block_size
                try:
                    waiting_peers = list(self.waiting)[1:]
                    sched_tokens, force_fork_barrier = self.block_manager.plan_prefill_chunk(
                        seq, waiting_peers, remaining
                    )
                finally:
                    if not seq.block_table:
                        seq.num_cached_tokens = orig_cached
            else:
                sched_tokens = min(num_tokens, remaining)

            # Keep invariant: only waiting[0] (first seq in this prefill batch) may be chunk-split.
            if sched_tokens < num_tokens and scheduled_seqs:
                break

            if not seq.block_table:
                allocated = self.block_manager.allocate(seq, num_cached_blocks)
                if allocated is False:
                    break

            self._affinity_skips.pop(seq.seq_id, None)
            seq.is_prefill = True
            seq.num_scheduled_tokens = sched_tokens
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

            if force_fork_barrier:
                # Fork-Barrier: stop batching peers this step so `seq` creates the shared GDN
                # checkpoint first; queued peers will hit it on the very next step!
                break

        return scheduled_seqs

    def _schedule_decode(self) -> list[Sequence]:
        scheduled_seqs: list[Sequence] = []
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                elif scheduled_seqs:
                    # Other sequences already scheduled this step will progress and free pages later.
                    self.preempt(seq)
                    break
                else:
                    # Sole remaining running sequence cannot allocate even 1 more KV page on an empty pool:
                    # terminate ONLY this sequence cleanly (finish_reason="length") instead of crashing engine.
                    self.block_manager.deallocate(seq)
                    seq.status = SequenceStatus.FINISHED
                    self._terminated_seqs.append((seq, "length"))
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        if scheduled_seqs:
            self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs

    def schedule(self) -> tuple[list[Sequence], bool]:
        while self.waiting or self.running:
            if self.scheduling_policy == "co_batch" and self.running and self.waiting:
                # Dual-Mode Co-Batching: piggyback active Decode tokens onto Prefill chunks in ONE forward pass
                # (eliminates reading 17 GB weights twice), while pure Decode still replays Full CUDA Graph!
                decode_seqs = self._schedule_decode()
                if decode_seqs:
                    # Cap total mixed batch (prefill + decode) to `prefill_chunk_size` (e.g. 256)
                    # so M stays an exact multiple of BLOCK_M=64 (avoids spilling into a 5th GEMM tile!).
                    cap = (
                        min(self.max_num_batched_tokens, self.prefill_chunk_size)
                        if self.prefill_chunk_size is not None
                        else self.max_num_batched_tokens
                    )
                    rem_tokens = cap - len(decode_seqs)
                    rem_seqs = self.max_num_seqs - len(decode_seqs)
                    prefill_seqs = (
                        self._schedule_prefill(token_budget=rem_tokens, seq_budget=rem_seqs)
                        if (rem_tokens > 0 and rem_seqs > 0)
                        else []
                    )
                    if prefill_seqs:
                        self._last_step_was_prefill = True
                        return prefill_seqs + decode_seqs, True
                    self._last_step_was_prefill = False
                    return decode_seqs, False

            if self.scheduling_policy == "decode_first" and self.running and self._last_step_was_prefill:
                # Interleaved decode-priority: never starve running decode streams across consecutive prefills.
                decode_seqs = self._schedule_decode()
                if decode_seqs:
                    self._last_step_was_prefill = False
                    return decode_seqs, False

            prefill_seqs = self._schedule_prefill()
            if prefill_seqs:
                self._last_step_was_prefill = True
                return prefill_seqs, True

            decode_seqs = self._schedule_decode()
            if decode_seqs:
                self._last_step_was_prefill = False
                return decode_seqs, False

            # Neither prefill nor decode could proceed: if running is empty and waiting still has an
            # un-admittable request exceeding physical pool capacity, fail ONLY that request cleanly
            # and continue to the next valid request in `waiting`!
            if not self.running and self.waiting:
                bad_seq = self.waiting.popleft()
                self._affinity_skips.pop(bad_seq.seq_id, None)
                if bad_seq.block_table or bad_seq.gdn_state_slot != -1:
                    self.block_manager.deallocate(bad_seq)
                bad_seq.status = SequenceStatus.FINISHED
                self._terminated_seqs.append((bad_seq, "capacity_exceeded"))
                continue
            break

        return [], False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(
        self,
        seqs: list[Sequence],
        token_ids: list[int],
        is_prefill: bool,
    ) -> tuple[list[tuple[int, int]], list[Sequence]]:
        gdn_copies: list[tuple[int, int]] = []
        finished_seqs: list[Sequence] = []
        for seq, token_id in zip(seqs, token_ids):
            seq_is_prefill = is_prefill and seq.is_prefill
            if self.is_hybrid:
                copies = self.block_manager.hash_blocks(seq, is_prefill=seq_is_prefill)
            else:
                copies = self.block_manager.hash_blocks(seq)
            if copies:
                gdn_copies.extend(copies)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq_is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.running.remove(seq)
                finished_seqs.append(seq)
        return gdn_copies, finished_seqs

    def release_finished(self, finished_seqs: list[Sequence]) -> None:
        for seq in finished_seqs:
            self.block_manager.deallocate(seq)
