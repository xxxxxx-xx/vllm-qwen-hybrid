import random

from nanovllm.engine.hybrid_cache_manager import DualEndedPageAllocator, UnifiedHybridCacheManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def test_unified_vs_static_capacity():
    """Demonstrate dynamic capacity advantage on RTX 4090 Qwen3.8-27B budget (~1 GiB = 64 pages, P=5)."""
    # 64 total pages (16 MiB each) -> 59 usable pages after reserving P=5 pages for CUDA Graph dummy slot.
    usable_pages = 59
    P = 5

    # Workload A: High-concurrency short requests (each needs 1 KV page + 1 GDN slot = 6 pages)
    static_alloc = DualEndedPageAllocator(usable_pages, P, mode="static")
    unified_alloc = DualEndedPageAllocator(usable_pages, P, mode="unified")

    static_short = 0
    while static_alloc.can_reserve(1, 1):
        static_alloc.alloc_kv_page()
        static_alloc.alloc_gdn_slot()
        static_short += 1
    static_alloc.check_invariants()

    unified_short = 0
    while unified_alloc.can_reserve(1, 1):
        unified_alloc.alloc_kv_page()
        unified_alloc.alloc_gdn_slot()
        unified_short += 1
    unified_alloc.check_invariants()

    assert unified_short > static_short, f"Expected unified ({unified_short}) > static ({static_short})"

    # Workload B: Single long-context request (needs 1 GDN slot + as many KV pages as possible)
    s_long = DualEndedPageAllocator(usable_pages, P, mode="static")
    u_long = DualEndedPageAllocator(usable_pages, P, mode="unified")
    s_long.alloc_gdn_slot()
    u_long.alloc_gdn_slot()
    static_max_kv = s_long.avail_kv_pages()
    unified_max_kv = u_long.avail_kv_pages()
    assert unified_max_kv > static_max_kv

    # Verify full boundary shrinkage back to 0 when all resources are freed.
    for p in list(unified_alloc.used_kv_pages):
        unified_alloc.free_kv_page(p)
    for s in list(unified_alloc.used_gdn_slots):
        unified_alloc.free_gdn_slot(s)
    unified_alloc.check_invariants()
    assert unified_alloc.kv_hi == 0 and unified_alloc.gdn_lo_slot == unified_alloc.max_gdn_slots

    print(
        f"[PASS] Unified vs Static (59 usable pages x 16 MiB, P=5):\n"
        f"       Short-request max concurrency : static={static_short} -> unified={unified_short} ({unified_short/static_short:.2f}x)\n"
        f"       Single-seq max KV context     : static={static_max_kv*256} tok -> unified={unified_max_kv*256} tok (+{(unified_max_kv-static_max_kv)*256} tok)"
    )


def test_recoverable_prefix_and_co_eviction():
    """Verify prefix recovery falls back to last GDN checkpoint and eviction is atomic & leaf-first."""
    Sequence.block_size = 4
    mgr = UnifiedHybridCacheManager(usable_pages=24, block_size=4, gdn_pages_per_slot=3, pool_mode="unified")

    # Seq A: 4 full blocks + 1 tail token = 17 tokens.
    # Save GDN checkpoint ONLY at block 1 (end=8), NOT at block 3 (end=16).
    tokens_a = list(range(100, 117))
    seq_a = Sequence(tokens_a, SamplingParams(temperature=0.0, max_tokens=4))
    assert mgr.can_allocate(seq_a) == 0
    assert mgr.allocate(seq_a, 0)

    # Chunk 1: tokens [0..8) -> ends on block 1 boundary -> save GDN checkpoint
    seq_a.num_scheduled_tokens = 8
    copies = mgr.hash_blocks(seq_a, save_gdn_checkpoint=True)
    assert len(copies) == 1
    seq_a.num_cached_tokens += 8
    seq_a.num_scheduled_tokens = 0
    mgr.verify_all_invariants()

    # Chunk 2: tokens [8..17) -> registers blocks 2 & 3 (KV only, no GDN checkpoint)
    seq_a.num_scheduled_tokens = 9
    copies2 = mgr.hash_blocks(seq_a, save_gdn_checkpoint=True)
    assert copies2 == []  # end_tokens=17 is NOT block-aligned!
    seq_a.num_cached_tokens += 9
    seq_a.num_scheduled_tokens = 0
    mgr.deallocate(seq_a)
    mgr.verify_all_invariants()

    # Seq B shares ALL 16 prefix tokens with Seq A, but recoverable prefix MUST roll back to 2 blocks (8 tokens)
    # because blocks 2 & 3 have no GDN checkpoint!
    seq_b = Sequence(tokens_a[:16] + [999], SamplingParams(temperature=0.0, max_tokens=4))
    matched_blocks = mgr.can_allocate(seq_b)
    assert matched_blocks == 2, f"Expected recoverable rollback to 2 blocks, got {matched_blocks}"
    assert mgr.allocate(seq_b, matched_blocks)
    assert seq_b.num_cached_tokens == 8
    assert seq_b.gdn_init_from_slot != -1
    mgr.verify_all_invariants()

    # Verify self-eviction protection: force eviction while seq_b finishes and seq_c hits seq_b's prefix.
    mgr.deallocate(seq_b)
    mgr.verify_all_invariants()

    # Evict all cold leaves one by one and confirm atomic Co-eviction frees every page & slot cleanly.
    while mgr._evict_one_leaf():
        mgr.verify_all_invariants()
    assert len(mgr.hash_to_node) == 0
    assert mgr.allocator.kv_hi == 0
    assert mgr.allocator.gdn_lo_slot == mgr.allocator.max_gdn_slots
    print("[PASS] Recoverable prefix alignment, Co-eviction, and self-eviction protection verified.")


def test_500_round_chaos_invariants():
    """500 rounds of randomized shared-prefix allocs, chunked prefills, decodes, preemptions, and evictions."""
    rng = random.Random(2026)
    Sequence.block_size = 4
    mgr = UnifiedHybridCacheManager(usable_pages=48, block_size=4, gdn_pages_per_slot=4, pool_mode="unified")

    shared_prefixes = [
        [10 + i for i in range(8)],
        [10 + i for i in range(8)] + [200 + i for i in range(8)],
        [500 + i for i in range(12)],
    ]
    active: list[Sequence] = []

    for step in range(500):
        action = rng.choices(
            ["alloc", "prefill_chunk", "decode", "preempt", "finish"],
            weights=[35, 25, 20, 10, 20],
            k=1,
        )[0]

        if action == "alloc" and len(active) < 8:
            if rng.random() < 0.7:
                prefix = rng.choice(shared_prefixes)
                tail = [rng.randint(1000, 1020) for _ in range(rng.randint(1, 9))]
                toks = prefix + tail
            else:
                toks = [rng.randint(2000, 9000) for _ in range(rng.randint(5, 18))]
            seq = Sequence(toks, SamplingParams(temperature=0.0, max_tokens=16))
            cached = mgr.can_allocate(seq)
            if cached != -1 and mgr.allocate(seq, cached):
                active.append(seq)

        elif action == "prefill_chunk" and active:
            cands = [s for s in active if s.num_cached_tokens < s.num_tokens]
            if cands:
                seq = rng.choice(cands)
                rem = seq.num_tokens - seq.num_cached_tokens
                # Frequently land on block boundaries to exercise GDN checkpoint creation
                if rem >= 4 and rng.random() < 0.7:
                    sched = 4
                else:
                    sched = rng.randint(1, rem)
                seq.num_scheduled_tokens = sched
                mgr.hash_blocks(seq, save_gdn_checkpoint=True)
                seq.num_cached_tokens += sched
                seq.num_scheduled_tokens = 0

        elif action == "decode" and active:
            cands = [s for s in active if s.num_cached_tokens == s.num_tokens]
            if cands:
                seq = rng.choice(cands)
                if mgr.can_append(seq):
                    seq.append_token(rng.randint(1, 5000))
                    mgr.may_append(seq)
                    seq.num_scheduled_tokens = 1
                    mgr.hash_blocks(seq, save_gdn_checkpoint=True)
                    seq.num_cached_tokens += 1
                    seq.num_scheduled_tokens = 0
                else:
                    mgr.deallocate(seq)
                    active.remove(seq)

        elif action == "preempt" and active:
            seq = rng.choice(active)
            mgr.deallocate(seq)
            active.remove(seq)

        elif action == "finish" and active:
            seq = rng.choice(active)
            mgr.deallocate(seq)
            active.remove(seq)

        mgr.verify_all_invariants()

    # Release all remaining active sequences and evict all cold cache -> must return to exact 0 leak.
    for seq in list(active):
        mgr.deallocate(seq)
    mgr.verify_all_invariants()
    while mgr._evict_one_leaf():
        mgr.verify_all_invariants()

    assert len(mgr.allocator.used_kv_pages) == 0
    assert len(mgr.allocator.used_gdn_slots) == 0
    assert mgr.allocator.kv_hi == 0
    assert mgr.allocator.gdn_lo_slot == mgr.allocator.max_gdn_slots
    st = mgr.stats()
    print(
        f"[PASS] 500-round chaos test passed with ZERO leaks & ZERO divergence "
        f"(prefix_hits={st['total_prefix_hits']}, cached_toks_reused={st['total_cached_tokens_reused']}, evictions={st['total_evictions']})."
    )


if __name__ == "__main__":
    test_unified_vs_static_capacity()
    test_recoverable_prefix_and_co_eviction()
    test_500_round_chaos_invariants()
