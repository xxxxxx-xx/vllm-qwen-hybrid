from collections import OrderedDict
import heapq
import numpy as np
import xxhash

from nanovllm.engine.sequence import Sequence


class PrefixNode:
    """A full-block node in the hybrid prefix tree.

    Invariant:
      - `kv_page_id` is always valid (>= 0) while the node is in `hash_to_node`.
      - `gdn_slot_id` is >= 0 iff a read-only GDN state checkpoint exact at the end of
        this block is attached; otherwise -1.
      - Eviction is leaf-only and atomic (Co-eviction): evicting a node frees BOTH
        `kv_page_id` and `gdn_slot_id` (if attached) in one step.
    """

    __slots__ = (
        "block_hash",
        "token_ids",
        "kv_page_id",
        "gdn_slot_id",
        "parent_hash",
        "children",
        "ref_count",
    )

    def __init__(
        self,
        block_hash: int,
        token_ids: tuple[int, ...],
        kv_page_id: int,
        parent_hash: int = -1,
    ) -> None:
        self.block_hash = block_hash
        self.token_ids = token_ids
        self.kv_page_id = kv_page_id
        self.gdn_slot_id = -1
        self.parent_hash = parent_hash
        self.children: set[int] = set()
        self.ref_count = 0


class DualEndedPageAllocator:
    """Boundary-compacting dual-ended physical page pool shared by Full KV blocks and GDN slots.

    Eliminates static cross-pool partition waste and compacts boundaries via min/max heaps
    (note: pinned active KV pages near `kv_hi` can still prevent cross-boundary coalescing
    into contiguous P-page GDN slots until those pages are freed).

    Physical layout over `usable_pages = total_pages - P` (the rightmost P pages are reserved
    for `dummy_gdn_slot = max_gdn_slots` used by Decode CUDA Graph padding):

        [ 0 .. kv_hi )  <-- shared middle free pages -->  [ gdn_base + gdn_lo_slot * P .. usable_pages )
          Full KV (1 page/block)                            GDN State Slots (P pages/slot)

    Boundary-compacting allocation:
      - KV allocations prefer the LEFTMOST free page (min-heap) so `kv_hi` shrinks readily.
      - GDN allocations prefer the RIGHTMOST free slot (max-heap) so `gdn_lo_slot` shrinks readily.
    In `mode="unified"`, both sides expand into the shared middle region on demand and shrink back.
    In `mode="static"`, a fixed 35%/65% partition is enforced for fair A/B benchmarking.
    """

    def __init__(
        self,
        usable_pages: int,
        gdn_pages_per_slot: int,
        mode: str = "unified",
        static_gdn_ratio: float = 0.35,
    ) -> None:
        assert usable_pages >= gdn_pages_per_slot + 1, (
            f"usable_pages ({usable_pages}) too small for P={gdn_pages_per_slot}"
        )
        assert mode in ("unified", "static")
        self.usable_pages = usable_pages
        self.P = gdn_pages_per_slot
        self.mode = mode

        self.max_gdn_slots = usable_pages // self.P
        self.gdn_base_page = usable_pages - self.max_gdn_slots * self.P

        if mode == "static":
            self.static_gdn_slots = max(1, min(self.max_gdn_slots, int(usable_pages * static_gdn_ratio) // self.P))
            self.static_kv_limit = usable_pages - self.static_gdn_slots * self.P
            self.static_min_gdn_slot = self.max_gdn_slots - self.static_gdn_slots
        else:
            self.static_gdn_slots = self.max_gdn_slots
            self.static_kv_limit = usable_pages
            self.static_min_gdn_slot = 0

        self.kv_hi = 0
        self.gdn_lo_slot = self.max_gdn_slots
        self.free_kv_pages: set[int] = set()
        self._free_kv_heap: list[int] = []          # min-heap (leftmost page first)
        self.used_kv_pages: set[int] = set()
        self.free_gdn_slots: set[int] = set()
        self._free_gdn_max_heap: list[int] = []     # max-heap via negated slot_id (rightmost slot first)
        self.used_gdn_slots: set[int] = set()

    @property
    def gdn_lo_page(self) -> int:
        return self.gdn_base_page + self.gdn_lo_slot * self.P

    @property
    def middle_free_pages(self) -> int:
        return self.gdn_lo_page - self.kv_hi

    def avail_kv_pages(self) -> int:
        if self.mode == "static":
            return len(self.free_kv_pages) + (self.static_kv_limit - self.kv_hi)
        return len(self.free_kv_pages) + self.middle_free_pages

    def avail_gdn_slots(self) -> int:
        if self.mode == "static":
            return len(self.free_gdn_slots) + (self.gdn_lo_slot - self.static_min_gdn_slot)
        return len(self.free_gdn_slots) + min(self.gdn_lo_slot, self.middle_free_pages // self.P)

    def can_reserve(self, need_kv: int, need_gdn: int) -> bool:
        if need_kv < 0 or need_gdn < 0:
            return False
        if self.mode == "static":
            return need_kv <= self.avail_kv_pages() and need_gdn <= self.avail_gdn_slots()
        extra_kv = max(0, need_kv - len(self.free_kv_pages))
        extra_gdn = max(0, need_gdn - len(self.free_gdn_slots))
        if extra_gdn > self.gdn_lo_slot:
            return False
        return (self.kv_hi + extra_kv) <= (self.gdn_base_page + (self.gdn_lo_slot - extra_gdn) * self.P)

    def alloc_kv_page(self) -> int:
        page_id = -1
        while self._free_kv_heap:
            cand = heapq.heappop(self._free_kv_heap)
            if cand in self.free_kv_pages:
                self.free_kv_pages.remove(cand)
                page_id = cand
                break
        if page_id == -1:
            limit = self.static_kv_limit if self.mode == "static" else self.gdn_lo_page
            assert self.kv_hi < limit, "No free KV page available"
            page_id = self.kv_hi
            self.kv_hi += 1
        self.used_kv_pages.add(page_id)
        return page_id

    def free_kv_page(self, page_id: int) -> None:
        self.used_kv_pages.remove(page_id)
        self.free_kv_pages.add(page_id)
        heapq.heappush(self._free_kv_heap, page_id)
        while self.kv_hi > 0 and (self.kv_hi - 1) in self.free_kv_pages:
            self.kv_hi -= 1
            self.free_kv_pages.remove(self.kv_hi)

    def alloc_gdn_slot(self) -> int:
        slot_id = -1
        while self._free_gdn_max_heap:
            cand = -heapq.heappop(self._free_gdn_max_heap)
            if cand in self.free_gdn_slots:
                self.free_gdn_slots.remove(cand)
                slot_id = cand
                break
        if slot_id == -1:
            min_slot = self.static_min_gdn_slot if self.mode == "static" else 0
            assert self.gdn_lo_slot > min_slot, "No GDN slot index available"
            next_lo_page = self.gdn_base_page + (self.gdn_lo_slot - 1) * self.P
            assert self.kv_hi <= next_lo_page, "No middle pages available for new GDN slot"
            self.gdn_lo_slot -= 1
            slot_id = self.gdn_lo_slot
        self.used_gdn_slots.add(slot_id)
        return slot_id

    def free_gdn_slot(self, slot_id: int) -> None:
        self.used_gdn_slots.remove(slot_id)
        self.free_gdn_slots.add(slot_id)
        heapq.heappush(self._free_gdn_max_heap, -slot_id)
        while self.gdn_lo_slot < self.max_gdn_slots and self.gdn_lo_slot in self.free_gdn_slots:
            self.free_gdn_slots.remove(self.gdn_lo_slot)
            self.gdn_lo_slot += 1

    def check_invariants(self) -> None:
        assert 0 <= self.kv_hi <= self.gdn_lo_page <= self.usable_pages
        assert len(self.free_kv_pages) + len(self.used_kv_pages) == self.kv_hi
        assert len(self.free_gdn_slots) + len(self.used_gdn_slots) == self.max_gdn_slots - self.gdn_lo_slot
        assert self.free_kv_pages.isdisjoint(self.used_kv_pages)
        assert self.free_gdn_slots.isdisjoint(self.used_gdn_slots)
        total_accounted = (
            len(self.used_kv_pages)
            + len(self.free_kv_pages)
            + self.middle_free_pages
            + (len(self.used_gdn_slots) + len(self.free_gdn_slots)) * self.P
        )
        assert total_accounted == self.usable_pages


class UnifiedHybridCacheManager:
    """Unified Hybrid KV + GDN Cache Manager with O(1) leaf-first atomic Co-eviction.

    Directly addresses:
      - vLLM #45238 / #61281: Prefix divergence when KV blocks and GDN states are evicted separately.
      - SGLang #26796: O(N) tree sanity_check freezing the scheduler; all hot-path bookkeeping is O(1).
      - Static memory split waste on 24GB GPUs: DualEndedPageAllocator dynamically balances KV vs GDN.
    """

    def __init__(
        self,
        usable_pages: int,
        block_size: int,
        gdn_pages_per_slot: int,
        pool_mode: str = "unified",
        cache_policy: str = "adaptive_fork",
        align_checkpoint_interval: int = 1,
        watermark_min_gdn_slots: int = 2,
        boundary_token_ids: tuple[int, ...] = (),
    ) -> None:
        self.block_size = block_size
        self.P = gdn_pages_per_slot
        self.pool_mode = pool_mode
        self.cache_policy = cache_policy
        self.align_checkpoint_interval = align_checkpoint_interval
        self.watermark_min_gdn_slots = watermark_min_gdn_slots
        self.boundary_token_ids = set(boundary_token_ids)
        self.allocator = DualEndedPageAllocator(
            usable_pages=usable_pages,
            gdn_pages_per_slot=gdn_pages_per_slot,
            mode=pool_mode,
        )

        self.hash_to_node: dict[int, PrefixNode] = {}
        self.evictable_leaves: OrderedDict[int, None] = OrderedDict()

        # Lightweight bounded LRU frequency table for cross-request prefix reuse detection (adaptive_fork).
        self._seen_block_freq: OrderedDict[int, int] = OrderedDict()
        self._seen_freq_cap = 2048
        # Per-seq planned fork checkpoint block index -> reason ("in_flight_fork", "freq_fork", "boundary", "align").
        self._planned_ckpt_reason: dict[int, tuple[int, str]] = {}

        self.cached_kv_pages = 0
        self.cached_gdn_slots = 0
        self.total_prefix_hits = 0
        self.total_cached_tokens_reused = 0
        self.total_evictions = 0
        self.gdn_checkpoints_created = 0
        self.gdn_checkpoints_skipped_watermark = 0

    @classmethod
    def compute_hash(cls, token_ids: list[int] | tuple[int, ...], prefix: int = -1) -> int:
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.asarray(token_ids, dtype=np.int64).tobytes())
        return h.intdigest()

    def _update_leaf_status(self, node: PrefixNode) -> None:
        h = node.block_hash
        if node.ref_count == 0 and not node.children:
            self.evictable_leaves[h] = None
            self.evictable_leaves.move_to_end(h)
        else:
            self.evictable_leaves.pop(h, None)

    def _pin_node(self, node: PrefixNode) -> None:
        if node.ref_count == 0:
            self.cached_kv_pages -= 1
            if node.gdn_slot_id != -1:
                self.cached_gdn_slots -= 1
        node.ref_count += 1
        self.evictable_leaves.pop(node.block_hash, None)

    def _prune_unrecoverable_chain(self, node: PrefixNode) -> None:
        """Immediately reclaim cold leaf nodes with no GDN checkpoint (100% unrecoverable dead weight).

        In a hybrid GDN+KV cache, a cold KV block without a GDN checkpoint at or below it can never
        be recovered by `match_prefix`. Reclaiming it immediately prevents unrecoverable KV-only
        blocks from bloating `kv_hi` and pinning the dual-ended boundary on tight 24GB GPUs.
        """
        cur: PrefixNode | None = node
        while cur is not None and cur.ref_count == 0 and not cur.children and cur.gdn_slot_id == -1:
            h = cur.block_hash
            self.evictable_leaves.pop(h, None)
            self.hash_to_node.pop(h)
            self.cached_kv_pages -= 1
            self.allocator.free_kv_page(cur.kv_page_id)
            if cur.parent_hash != -1:
                parent = self.hash_to_node[cur.parent_hash]
                parent.children.remove(h)
                cur = parent
            else:
                cur = None
        if cur is not None:
            self._update_leaf_status(cur)

    def _unpin_node(self, node: PrefixNode) -> None:
        assert node.ref_count > 0
        node.ref_count -= 1
        if node.ref_count == 0:
            self.cached_kv_pages += 1
            if node.gdn_slot_id != -1:
                self.cached_gdn_slots += 1
                self._update_leaf_status(node)
            else:
                self._prune_unrecoverable_chain(node)

    def _evict_one_leaf(self) -> bool:
        """Atomically evict the oldest cold leaf node (both its KV page and GDN slot if any)."""
        if not self.evictable_leaves:
            return False
        h, _ = self.evictable_leaves.popitem(last=False)
        node = self.hash_to_node.pop(h)
        assert node.ref_count == 0 and not node.children

        self.cached_kv_pages -= 1
        self.allocator.free_kv_page(node.kv_page_id)
        if node.gdn_slot_id != -1:
            self.cached_gdn_slots -= 1
            self.allocator.free_gdn_slot(node.gdn_slot_id)
            node.gdn_slot_id = -1

        if node.parent_hash != -1:
            parent = self.hash_to_node[node.parent_hash]
            parent.children.remove(h)
            self._prune_unrecoverable_chain(parent)

        self.total_evictions += 1
        return True

    def _ensure_capacity(self, need_kv: int, need_gdn: int) -> bool:
        while not self.allocator.can_reserve(need_kv, need_gdn):
            if not self._evict_one_leaf():
                return False
        return True

    def match_prefix(self, seq: Sequence) -> tuple[list[PrefixNode], int]:
        """Find longest recoverable prefix: contiguous KV blocks ending at a valid GDN checkpoint."""
        h = -1
        matched_chain: list[PrefixNode] = []
        best_len = 0
        best_ckpt_slot = -1
        for i in range(seq.num_blocks - 1):
            token_ids = tuple(seq.block(i))
            h = self.compute_hash(token_ids, h)
            node = self.hash_to_node.get(h)
            if node is None or node.token_ids != token_ids:
                break
            matched_chain.append(node)
            if node.gdn_slot_id != -1:
                best_len = i + 1
                best_ckpt_slot = node.gdn_slot_id
        return matched_chain[:best_len], best_ckpt_slot

    def can_allocate(self, seq: Sequence) -> int:
        """Return recoverable cached block count if allocatable (possibly after cold eviction), else -1."""
        matched_nodes, _ = self.match_prefix(seq)
        num_cached = len(matched_nodes)
        need_kv = seq.num_blocks - num_cached
        need_gdn = 1

        if self.allocator.can_reserve(need_kv, need_gdn):
            return num_cached

        protected_cold_kv = sum(1 for n in matched_nodes if n.ref_count == 0)
        protected_cold_gdn = sum(1 for n in matched_nodes if n.ref_count == 0 and n.gdn_slot_id != -1)
        reclaimable_kv = self.cached_kv_pages - protected_cold_kv
        reclaimable_gdn = self.cached_gdn_slots - protected_cold_gdn

        if self.pool_mode == "static":
            ok_kv = (self.allocator.avail_kv_pages() + reclaimable_kv) >= need_kv
            ok_gdn = (self.allocator.avail_gdn_slots() + reclaimable_gdn) >= need_gdn
            return num_cached if (ok_kv and ok_gdn) else -1

        avail_total_pages = (
            len(self.allocator.free_kv_pages)
            + self.allocator.middle_free_pages
            + len(self.allocator.free_gdn_slots) * self.P
            + reclaimable_kv
            + reclaimable_gdn * self.P
        )
        if avail_total_pages >= (need_kv + need_gdn * self.P):
            return num_cached
        return -1

    def allocate(self, seq: Sequence, num_cached_blocks: int) -> bool:
        """Pin matched prefix first, evict cold leaves as needed, and allocate KV pages + 1 GDN slot.

        Returns True on success, or rolls back cleanly and returns False if a pinned boundary page
        temporarily blocks dual-ended expansion.
        """
        assert not seq.block_table and seq.gdn_state_slot == -1
        matched_nodes, ckpt_slot = self.match_prefix(seq)
        if len(matched_nodes) > num_cached_blocks:
            matched_nodes = matched_nodes[:num_cached_blocks]
            ckpt_slot = matched_nodes[-1].gdn_slot_id if matched_nodes else -1
        actual_cached = len(matched_nodes)

        # Step 1: Pin matched prefix BEFORE eviction so we never evict our own prefix.
        for node in matched_nodes:
            self._pin_node(node)
            seq.block_table.append(node.kv_page_id)
            seq.block_hashes.append(node.block_hash)

        # Step 2: Evict other cold leaves until remaining KV + 1 active GDN slot fit.
        need_kv = seq.num_blocks - actual_cached
        if not self._ensure_capacity(need_kv, 1):
            for node in reversed(matched_nodes):
                self._unpin_node(node)
            seq.block_table.clear()
            seq.block_hashes.clear()
            return False

        # Step 3: Allocate active GDN working slot + private KV pages.
        seq.gdn_state_slot = self.allocator.alloc_gdn_slot()
        seq.gdn_init_from_slot = ckpt_slot if actual_cached > 0 else -1
        for _ in range(need_kv):
            seq.block_table.append(self.allocator.alloc_kv_page())
            seq.block_hashes.append(-1)
        seq.num_cached_tokens = actual_cached * self.block_size
        if actual_cached > 0:
            self.total_prefix_hits += 1
            self.total_cached_tokens_reused += seq.num_cached_tokens
        return True

    def deallocate(self, seq: Sequence) -> None:
        """Unpin prefix-tree blocks (leaving them as cold cache) and free private pages + work slot."""
        for page_id, h in zip(reversed(seq.block_table), reversed(seq.block_hashes)):
            if h != -1:
                self._unpin_node(self.hash_to_node[h])
            else:
                self.allocator.free_kv_page(page_id)
        seq.block_table.clear()
        seq.block_hashes.clear()
        seq.num_cached_tokens = 0
        if seq.gdn_state_slot != -1:
            self.allocator.free_gdn_slot(seq.gdn_state_slot)
            seq.gdn_state_slot = -1
        seq.gdn_init_from_slot = -1
        self._planned_ckpt_reason.pop(seq.seq_id, None)

    def can_append(self, seq: Sequence) -> bool:
        if len(seq) % self.block_size != 1:
            return True
        if self.allocator.can_reserve(1, 0):
            return True
        return self._ensure_capacity(1, 0)

    def may_append(self, seq: Sequence) -> None:
        if len(seq) % self.block_size == 1:
            ok = self._ensure_capacity(1, 0)
            assert ok, "No KV page available during may_append"
            seq.block_table.append(self.allocator.alloc_kv_page())
            seq.block_hashes.append(-1)

    def _record_block_seen(self, h: int) -> int:
        cnt = self._seen_block_freq.get(h, 0) + 1
        self._seen_block_freq[h] = cnt
        self._seen_block_freq.move_to_end(h)
        if len(self._seen_block_freq) > self._seen_freq_cap:
            self._seen_block_freq.popitem(last=False)
        return cnt

    def _seq_full_block_hashes(
        self,
        seq: Sequence,
        max_blocks: int = 32,
        include_exact_end: bool = False,
    ) -> list[int]:
        """Compute chained xxhash64 for full prefix blocks.

        When `include_exact_end=False` (consumer view), excludes the final block so at least 1
        token remains uncached. When `include_exact_end=True` (producer view), includes a final
        block if `seq.num_tokens` is an exact multiple of `block_size`.
        """
        limit = (seq.num_tokens // self.block_size) if include_exact_end else (seq.num_blocks - 1)
        n_full = min(limit, max_blocks)
        hashes: list[int] = []
        h = -1
        for i in range(n_full):
            h = self.compute_hash(seq.block(i), h)
            hashes.append(h)
        return hashes

    def _has_healthy_watermark(self) -> bool:
        """Check whether enough free GDN capacity remains for speculative checkpoints."""
        if self.watermark_min_gdn_slots == 0:
            return True
        return self.allocator.avail_gdn_slots() >= self.watermark_min_gdn_slots

    def plan_prefill_chunk(
        self,
        seq: Sequence,
        waiting_peers: list[Sequence],
        budget: int,
    ) -> tuple[int, bool]:
        """Determine how many tokens of `seq` to prefill this step and whether to enforce a Fork-Barrier.

        Returns:
            (tokens_to_schedule, force_fork_barrier)
            When `force_fork_barrier=True`, the Scheduler stops adding subsequent peer sequences
            into the same prefill step so `seq` creates the shared GDN checkpoint first, allowing
            all queued peers to hit the cached prefix on the very next step!
        """
        rem = seq.num_tokens - seq.num_cached_tokens
        max_sched = min(rem, budget)
        start_block = seq.num_cached_tokens // self.block_size
        # Full blocks strictly before the final block (indices 0 .. max_full_blocks - 1)
        max_full_blocks = seq.num_blocks - 1
        self._planned_ckpt_reason.pop(seq.seq_id, None)

        if self.cache_policy == "end_only":
            # SGLang PR #49886 Level 2 baseline: never artificially split prefill for intermediate checkpoints.
            return max_sched, False

        if self.cache_policy == "fixed_align":
            # vLLM --mamba-cache-mode align baseline: split at every fixed `align_checkpoint_interval` blocks.
            interval = self.align_checkpoint_interval
            next_align_block = ((start_block // interval) + 1) * interval
            if next_align_block <= max_full_blocks:
                target_tokens = next_align_block * self.block_size - seq.num_cached_tokens
                if 0 < target_tokens <= max_sched:
                    self._planned_ckpt_reason[seq.seq_id] = (next_align_block, "align")
                    return target_tokens, False
            return max_sched, False

        # === adaptive_fork (our core contribution) ===
        producer_full_blocks = seq.num_tokens // self.block_size
        if producer_full_blocks <= start_block:
            return max_sched, False

        seq_hashes = self._seq_full_block_hashes(seq, include_exact_end=True)

        # Trigger 1 (Highest priority): In-flight concurrent prefix sharing across queued waiting peers.
        # Directly solves SGLang #50873 (concurrent shared-prefix 0% hit rate under Level 2).
        best_inflight_block = 0
        for peer in waiting_peers[:16]:
            if peer.seq_id == seq.seq_id or peer.num_blocks <= 1:
                continue
            peer_hashes = self._seq_full_block_hashes(peer, max_blocks=len(seq_hashes), include_exact_end=False)
            common = 0
            for a, b in zip(seq_hashes, peer_hashes):
                if a == b:
                    common += 1
                else:
                    break
            if common > start_block:
                # Choose the earliest fork point if multiple peers diverge at different depths,
                # or the shared depth if all share the same prefix.
                if best_inflight_block == 0 or common < best_inflight_block:
                    best_inflight_block = common

        if best_inflight_block > start_block:
            target_tokens = best_inflight_block * self.block_size - seq.num_cached_tokens
            if 0 < target_tokens <= max_sched:
                node = self.hash_to_node.get(seq_hashes[best_inflight_block - 1])
                if node is None or node.gdn_slot_id == -1:
                    self._planned_ckpt_reason[seq.seq_id] = (best_inflight_block, "in_flight_fork")
                    return target_tokens, True

        # Trigger 2: Repeated cross-request prefix detected by lightweight frequency table (freq >= 2).
        best_freq_block = 0
        for b_idx in range(start_block, min(max_full_blocks, len(seq_hashes))):
            h = seq_hashes[b_idx]
            if self._seen_block_freq.get(h, 0) >= 1:
                node = self.hash_to_node.get(h)
                if node is None or node.gdn_slot_id == -1:
                    best_freq_block = b_idx + 1
        if best_freq_block > start_block:
            target_tokens = best_freq_block * self.block_size - seq.num_cached_tokens
            if 0 < target_tokens <= max_sched:
                self._planned_ckpt_reason[seq.seq_id] = (best_freq_block, "freq_fork")
                return target_tokens, False

        # Trigger 3: Multi-turn / </think> semantic boundary hint (solves SGLang #52720).
        if self.boundary_token_ids and self._has_healthy_watermark():
            boundary_block = 0
            for b_idx in range(start_block, max_full_blocks):
                blk_tokens = seq.block(b_idx)
                if any(t in self.boundary_token_ids for t in blk_tokens):
                    boundary_block = b_idx + 1
            if boundary_block > start_block:
                target_tokens = boundary_block * self.block_size - seq.num_cached_tokens
                if 0 < target_tokens <= max_sched:
                    self._planned_ckpt_reason[seq.seq_id] = (boundary_block, "boundary")
                    return target_tokens, False

        return max_sched, False

    def should_save_gdn_checkpoint(
        self,
        seq: Sequence,
        end_tokens: int,
        is_prefill: bool,
    ) -> bool:
        """Decide whether to persist a read-only GDN checkpoint at block boundary `end_tokens`."""
        if end_tokens <= 0 or end_tokens % self.block_size != 0:
            return False
        end_block = end_tokens // self.block_size
        planned = self._planned_ckpt_reason.pop(seq.seq_id, None)

        if self.cache_policy == "end_only":
            # SGLang Level 2: only checkpoint at exact request prefill end or decode block crossings.
            if is_prefill:
                return end_tokens == seq.num_tokens
            return True

        if self.cache_policy == "fixed_align":
            # vLLM align: checkpoint on every `align_checkpoint_interval`-th block unconditionally.
            return end_block % self.align_checkpoint_interval == 0

        # === adaptive_fork ===
        if planned is not None and planned[0] == end_block:
            reason = planned[1]
            if reason == "in_flight_fork":
                # Highest priority: queued peers will immediately reuse this checkpoint on the next step.
                return True
            if self._has_healthy_watermark():
                return True
            self.gdn_checkpoints_skipped_watermark += 1
            return False

        # Request naturally ended on a full-block boundary or crossed a block during decode:
        # only snapshot if memory watermark is healthy (protects tight 4090 VRAM).
        if (is_prefill and end_tokens == seq.num_tokens) or (not is_prefill):
            if self._has_healthy_watermark():
                return True
            self.gdn_checkpoints_skipped_watermark += 1
            return False
        return False

    def hash_blocks(
        self,
        seq: Sequence,
        is_prefill: bool = True,
        save_gdn_checkpoint: bool | None = None,
    ) -> list[tuple[int, int]]:
        """Register newly filled full KV blocks into the prefix tree and optionally snapshot GDN state."""
        start_block = seq.num_cached_tokens // self.block_size
        end_tokens = seq.num_cached_tokens + seq.num_scheduled_tokens
        end_block = end_tokens // self.block_size
        if start_block >= end_block:
            self._planned_ckpt_reason.pop(seq.seq_id, None)
            return []

        parent_hash = seq.block_hashes[start_block - 1] if start_block > 0 else -1
        if start_block > 0 and parent_hash == -1:
            self._planned_ckpt_reason.pop(seq.seq_id, None)
            return []

        last_node: PrefixNode | None = None
        for i in range(start_block, end_block):
            if seq.block_hashes[i] != -1:
                parent_hash = seq.block_hashes[i]
                last_node = self.hash_to_node[parent_hash]
                continue
            token_ids = tuple(seq.block(i))
            h = self.compute_hash(token_ids, parent_hash)
            self._record_block_seen(h)
            existing = self.hash_to_node.get(h)
            if existing is not None and existing.token_ids == token_ids:
                # Deduplicate seq's private KV page onto the existing prefix node immediately
                # so we reclaim 1 KV page and preserve a valid parent_hash chain across chunks.
                old_page = seq.block_table[i]
                if old_page != existing.kv_page_id:
                    self.allocator.free_kv_page(old_page)
                    seq.block_table[i] = existing.kv_page_id
                self._pin_node(existing)
                seq.block_hashes[i] = h
                last_node = existing
                parent_hash = h
                continue

            node = PrefixNode(
                block_hash=h,
                token_ids=token_ids,
                kv_page_id=seq.block_table[i],
                parent_hash=parent_hash,
            )
            node.ref_count = 1
            self.hash_to_node[h] = node
            if parent_hash != -1:
                parent = self.hash_to_node[parent_hash]
                parent.children.add(h)
                self.evictable_leaves.pop(parent_hash, None)
            seq.block_hashes[i] = h
            parent_hash = h
            last_node = node

        do_save = (
            self.should_save_gdn_checkpoint(seq, end_tokens, is_prefill)
            if save_gdn_checkpoint is None
            else (save_gdn_checkpoint and end_tokens % self.block_size == 0)
        )

        copies: list[tuple[int, int]] = []
        if (
            do_save
            and last_node is not None
            and last_node.gdn_slot_id == -1
            and seq.gdn_state_slot != -1
        ):
            self._pin_node(last_node)
            try:
                if self._ensure_capacity(0, 1):
                    ckpt_slot = self.allocator.alloc_gdn_slot()
                    last_node.gdn_slot_id = ckpt_slot
                    self.gdn_checkpoints_created += 1
                    copies.append((seq.gdn_state_slot, ckpt_slot))
            finally:
                self._unpin_node(last_node)
        return copies

    def stats(self) -> dict:
        a = self.allocator
        return dict(
            pool_mode=self.pool_mode,
            cache_policy=self.cache_policy,
            usable_pages=a.usable_pages,
            gdn_pages_per_slot=self.P,
            used_kv_pages=len(a.used_kv_pages),
            free_kv_pages=len(a.free_kv_pages),
            used_gdn_slots=len(a.used_gdn_slots),
            free_gdn_slots=len(a.free_gdn_slots),
            middle_free_pages=a.middle_free_pages,
            avail_kv_pages=a.avail_kv_pages(),
            avail_gdn_slots=a.avail_gdn_slots(),
            prefix_nodes=len(self.hash_to_node),
            evictable_leaves=len(self.evictable_leaves),
            cached_kv_pages=self.cached_kv_pages,
            cached_gdn_slots=self.cached_gdn_slots,
            total_prefix_hits=self.total_prefix_hits,
            total_cached_tokens_reused=self.total_cached_tokens_reused,
            total_evictions=self.total_evictions,
            gdn_checkpoints_created=self.gdn_checkpoints_created,
            gdn_checkpoints_skipped_watermark=self.gdn_checkpoints_skipped_watermark,
        )

    def verify_all_invariants(self) -> None:
        """Exhaustive invariant verifier for unit tests (never called on scheduler hot path)."""
        self.allocator.check_invariants()
        cold_kv = 0
        cold_gdn = 0
        expected_leaves = set()
        tree_kv_pages = set()
        tree_gdn_slots = set()
        for h, node in self.hash_to_node.items():
            assert node.block_hash == h
            assert node.kv_page_id in self.allocator.used_kv_pages
            assert node.kv_page_id not in tree_kv_pages
            tree_kv_pages.add(node.kv_page_id)
            if node.gdn_slot_id != -1:
                assert node.gdn_slot_id in self.allocator.used_gdn_slots
                assert node.gdn_slot_id not in tree_gdn_slots
                tree_gdn_slots.add(node.gdn_slot_id)
            if node.parent_hash != -1:
                assert node.parent_hash in self.hash_to_node
                assert h in self.hash_to_node[node.parent_hash].children
            for ch in node.children:
                assert ch in self.hash_to_node
                assert self.hash_to_node[ch].parent_hash == h
            if node.ref_count == 0:
                cold_kv += 1
                if node.gdn_slot_id != -1:
                    cold_gdn += 1
                if not node.children:
                    expected_leaves.add(h)
        assert cold_kv == self.cached_kv_pages, f"cached_kv_pages drift: {self.cached_kv_pages} vs {cold_kv}"
        assert cold_gdn == self.cached_gdn_slots, f"cached_gdn_slots drift: {self.cached_gdn_slots} vs {cold_gdn}"
        assert set(self.evictable_leaves.keys()) == expected_leaves, "evictable_leaves mismatch"
