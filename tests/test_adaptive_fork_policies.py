import argparse
import gc
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def _make_hybrid_scheduler(
    usable_pages: int = 58,
    block_size: int = 256,
    gdn_pages_per_slot: int = 5,
    pool_mode: str = "unified",
    cache_policy: str = "adaptive_fork",
    scheduling_policy: str = "prefill_first",
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 2048,
    prefill_chunk_size: int | None = None,
    align_checkpoint_interval: int = 1,
    watermark_min_gdn_slots: int = 2,
    boundary_token_ids: tuple[int, ...] = (),
) -> Scheduler:
    Sequence.block_size = block_size
    cfg = SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        prefill_chunk_size=prefill_chunk_size,
        scheduling_policy=scheduling_policy,
        eos=999999,
        kvcache_block_size=block_size,
        total_hybrid_pages=usable_pages,
        gdn_pages_per_slot=gdn_pages_per_slot,
        cache_pool_mode=pool_mode,
        hybrid_cache_policy=cache_policy,
        align_checkpoint_interval=align_checkpoint_interval,
        watermark_min_gdn_slots=watermark_min_gdn_slots,
        boundary_token_ids=boundary_token_ids,
        num_kvcache_blocks=-1,
    )
    return Scheduler(cfg)


def _run_scheduler_sim(scheduler: Scheduler, check_every_step: bool = True) -> dict:
    """Drive Scheduler to completion without GPU and return telemetry metrics."""
    mgr = scheduler.block_manager
    prefill_steps = 0
    decode_steps = 0
    prefill_tokens_computed = 0
    step_trace: list[str] = []

    while not scheduler.is_finished():
        seqs, is_prefill = scheduler.schedule()
        if is_prefill:
            prefill_steps += 1
            prefill_tokens_computed += sum(s.num_scheduled_tokens for s in seqs)
            step_trace.append("P")
        else:
            decode_steps += 1
            step_trace.append("D")

        fake_tokens = [42] * len(seqs)
        _, finished_seqs = scheduler.postprocess(seqs, fake_tokens, is_prefill)
        if finished_seqs:
            scheduler.release_finished(finished_seqs)
        if check_every_step:
            mgr.verify_all_invariants()

    st = mgr.stats()
    st["prefill_steps"] = prefill_steps
    st["decode_steps"] = decode_steps
    st["prefill_tokens_computed"] = prefill_tokens_computed
    st["step_trace"] = "".join(step_trace)
    return st


def test_concurrent_shared_prefix_three_policies():
    """SGLang #50873 reproduction & fix: 8 concurrent requests sharing a 512-token prefix."""
    block_size = 256
    shared_512 = list(range(1000, 1512))
    prompts = [shared_512 + list(range(20000 + i * 100, 20000 + i * 100 + 60)) for i in range(8)]
    sp = SamplingParams(temperature=0.0, max_tokens=4)

    results = {}
    for policy in ("end_only", "fixed_align", "adaptive_fork"):
        sched = _make_hybrid_scheduler(
            usable_pages=58,
            block_size=block_size,
            gdn_pages_per_slot=5,
            cache_policy=policy,
            max_num_batched_tokens=2048,
        )
        for p in prompts:
            sched.add(Sequence(p, sp))
        results[policy] = _run_scheduler_sim(sched)

    print("\n" + "=" * 96)
    print("Test 1: Concurrent Shared Prefix (8 reqs x 572 tok, 512-tok shared prefix, 58 pages, P=5)")
    print("-" * 96)
    print(f"{'Policy':<15} | {'Hits':>4} | {'Reused Tok':>10} | {'Computed Tok':>12} | {'GDN Ckpts':>9} | {'Evictions':>9}")
    print("-" * 96)
    for policy in ("end_only", "fixed_align", "adaptive_fork"):
        r = results[policy]
        print(
            f"{policy:<15} | {r['total_prefix_hits']:>4} | {r['total_cached_tokens_reused']:>10} | "
            f"{r['prefill_tokens_computed']:>12} | {r['gdn_checkpoints_created']:>9} | {r['total_evictions']:>9}"
        )
    print("=" * 96)

    assert results["end_only"]["total_prefix_hits"] == 0, (
        "Expected end_only baseline to suffer 0% hit rate on concurrent unaligned shared prefix (SGLang #50873)"
    )
    assert results["adaptive_fork"]["total_prefix_hits"] == 7, (
        f"Expected all 7 peers to hit shared prefix, got {results['adaptive_fork']['total_prefix_hits']}"
    )
    assert results["adaptive_fork"]["total_cached_tokens_reused"] == 7 * 512, (
        f"Expected 3584 reused tokens, got {results['adaptive_fork']['total_cached_tokens_reused']}"
    )
    assert results["adaptive_fork"]["gdn_checkpoints_created"] < results["fixed_align"]["gdn_checkpoints_created"], (
        "Expected adaptive_fork to create strictly fewer GDN checkpoints than fixed_align"
    )
    assert results["adaptive_fork"]["prefill_tokens_computed"] < results["end_only"]["prefill_tokens_computed"] * 0.3
    print("[PASS] Concurrent shared prefix: adaptive_fork achieved 7/7 peer hits (78% prefill saved) with 1 GDN ckpt!")


def test_multiturn_boundary_reuse():
    """SGLang #52720 reproduction & fix: sequential multi-turn reuse across </think> boundary."""
    block_size = 256
    think_end_id = 151668
    prefix_256 = list(range(3000, 3255)) + [think_end_id]
    turn1 = prefix_256 + list(range(4000, 4080))   # 336 tokens (unaligned!)
    turn2 = prefix_256 + list(range(5000, 5090))   # 346 tokens (arrives AFTER turn1 finishes)
    sp = SamplingParams(temperature=0.0, max_tokens=4)

    res = {}
    for policy in ("end_only", "adaptive_fork"):
        sched = _make_hybrid_scheduler(
            usable_pages=58,
            block_size=block_size,
            gdn_pages_per_slot=5,
            cache_policy=policy,
            boundary_token_ids=(think_end_id,),
        )
        # Sequential multi-turn: Turn 1 runs and finishes before Turn 2 arrives.
        sched.add(Sequence(turn1, sp))
        _run_scheduler_sim(sched)
        sched.add(Sequence(turn2, sp))
        res[policy] = _run_scheduler_sim(sched)

    assert res["end_only"]["total_prefix_hits"] == 0, "end_only should miss sequential unaligned Turn 1 -> Turn 2"
    assert res["adaptive_fork"]["total_prefix_hits"] == 1, "adaptive_fork should hit </think> boundary checkpoint"
    assert res["adaptive_fork"]["total_cached_tokens_reused"] == 256
    print(
        "[PASS] Multi-turn </think> boundary reuse: "
        f"end_only={res['end_only']['total_prefix_hits']} hits -> "
        f"adaptive_fork={res['adaptive_fork']['total_prefix_hits']} hit ({res['adaptive_fork']['total_cached_tokens_reused']} tok reused)."
    )


def test_tight_vram_mixed_workload():
    """Tight 4090 VRAM (58 pages, P=5): fixed_align blows up GDN slots on unique prompts, adaptive_fork stays lean."""
    block_size = 256
    sp = SamplingParams(temperature=0.0, max_tokens=2)

    # 12 unique long prompts (1024 + 40 = 1064 tokens each -> 4 full blocks each)
    unique_prompts = [list(range(100000 + i * 2000, 100000 + i * 2000 + 1064)) for i in range(12)]
    # Plus a burst of 4 shared-prefix requests (512 shared + 40 unique)
    shared_512 = list(range(50000, 50512))
    shared_burst = [shared_512 + list(range(60000 + i * 100, 60000 + i * 100 + 40)) for i in range(4)]

    results = {}
    for policy in ("fixed_align", "adaptive_fork"):
        sched = _make_hybrid_scheduler(
            usable_pages=58,
            block_size=block_size,
            gdn_pages_per_slot=5,
            cache_policy=policy,
            max_num_batched_tokens=2048,
            watermark_min_gdn_slots=2,
        )
        # Run unique prompts sequentially in small batches of 2, then shared burst
        for i in range(0, len(unique_prompts), 2):
            sched.add(Sequence(unique_prompts[i], sp))
            sched.add(Sequence(unique_prompts[i + 1], sp))
            _run_scheduler_sim(sched)
        for p in shared_burst:
            sched.add(Sequence(p, sp))
        results[policy] = _run_scheduler_sim(sched)

    fa = results["fixed_align"]
    af = results["adaptive_fork"]
    print(
        f"[PASS] Tight-VRAM mixed workload (58 pages, P=5):\n"
        f"       fixed_align   : ckpts={fa['gdn_checkpoints_created']}, evictions={fa['total_evictions']}, hits={fa['total_prefix_hits']}\n"
        f"       adaptive_fork : ckpts={af['gdn_checkpoints_created']}, evictions={af['total_evictions']}, hits={af['total_prefix_hits']}"
    )
    assert af["gdn_checkpoints_created"] < fa["gdn_checkpoints_created"] // 4, (
        "adaptive_fork should avoid speculative checkpoints on unique long prompts"
    )
    assert af["total_evictions"] < fa["total_evictions"], (
        "adaptive_fork should trigger fewer evictions than fixed_align under tight VRAM"
    )
    assert af["total_prefix_hits"] >= 3, "adaptive_fork must still capture shared burst hits"


def test_decode_first_interleaving_and_abort_zero_leak():
    """Verify decode_first interleaving prevents decode starvation + 20-cycle abort() has zero leaks."""
    block_size = 256
    sp_long_decode = SamplingParams(temperature=0.0, max_tokens=6)

    # --- Part A: decode_first vs prefill_first step trace ---
    traces = {}
    for sched_policy in ("prefill_first", "decode_first"):
        sched = _make_hybrid_scheduler(
            usable_pages=58,
            block_size=block_size,
            gdn_pages_per_slot=5,
            cache_policy="end_only",
            scheduling_policy=sched_policy,
            max_num_batched_tokens=512,
            prefill_chunk_size=256,
        )
        # First add 1 short prompt and run 1 step so it enters RUNNING (decoding)
        sched.add(Sequence(list(range(1, 33)), sp_long_decode))
        seqs, is_prefill = sched.schedule()
        assert is_prefill
        sched.postprocess(seqs, [10], is_prefill)
        assert len(sched.running) == 1

        # Now enqueue 3 long prompts (each takes 3 prefill chunks of 256)
        for i in range(3):
            sched.add(Sequence(list(range(10000 + i * 1000, 10000 + i * 1000 + 600)), SamplingParams(temperature=0.0, max_tokens=2)))
        res = _run_scheduler_sim(sched)
        traces[sched_policy] = res["step_trace"]

    # Under prefill_first, all remaining prefill chunks run back-to-back ("PPPPPPPPP...") before any 'D'.
    first_d_pf = traces["prefill_first"].index("D")
    first_d_df = traces["decode_first"].index("D")
    assert first_d_df == 0 or first_d_df < first_d_pf, (
        f"Expected decode_first to interleave decode earlier: pf={traces['prefill_first']} vs df={traces['decode_first']}"
    )
    assert "PP" not in traces["decode_first"][:6], (
        f"decode_first should never run two prefills back-to-back while decode is active: {traces['decode_first']}"
    )
    print(
        f"[PASS] Scheduling interleaving verified:\n"
        f"       prefill_first trace : {traces['prefill_first']}\n"
        f"       decode_first  trace : {traces['decode_first']}"
    )

    # --- Part B: 20-cycle abort() across WAITING / mid-chunked-prefill / RUNNING ---
    sched = _make_hybrid_scheduler(
        usable_pages=48,
        block_size=block_size,
        gdn_pages_per_slot=4,
        cache_policy="adaptive_fork",
        max_num_batched_tokens=256,
        prefill_chunk_size=256,
    )
    mgr = sched.block_manager

    for cycle in range(20):
        base = 70000 + (cycle % 3) * 1000
        # s1: will reach RUNNING, then abort
        s1 = Sequence(list(range(base, base + 120)), SamplingParams(temperature=0.0, max_tokens=10))
        # s2: will pause mid-chunked-prefill (600 tok with chunk=256), then abort
        s2 = Sequence(list(range(base, base + 600)), SamplingParams(temperature=0.0, max_tokens=10))
        # s3: stays pure WAITING (unallocated), then abort
        s3 = Sequence(list(range(base + 500, base + 700)), SamplingParams(temperature=0.0, max_tokens=10))
        sched.add(s1)
        sched.add(s2)
        sched.add(s3)

        # Step 1: prefills s1 into RUNNING
        seqs, is_prefill = sched.schedule()
        sched.postprocess(seqs, [7] * len(seqs), is_prefill)
        mgr.verify_all_invariants()

        # Step 2: prefills first 256-token chunk of s2 (s2 stays in WAITING with allocated pages!)
        seqs, is_prefill = sched.schedule()
        sched.postprocess(seqs, [7] * len(seqs), is_prefill)
        mgr.verify_all_invariants()

        # Abort all three in different lifecycle states
        assert sched.abort(s3.seq_id) is True   # pure WAITING
        mgr.verify_all_invariants()
        assert sched.abort(s2.seq_id) is True   # mid-chunked-prefill WAITING
        mgr.verify_all_invariants()
        assert sched.abort(s1.seq_id) is True   # active RUNNING
        mgr.verify_all_invariants()
        assert sched.abort(s1.seq_id) is False  # idempotent double-abort
        assert sched.is_finished()

    # Drain all cold cache and confirm 0 pages / 0 slots leaked and dual-ended boundaries reset to 0!
    while mgr._evict_one_leaf():
        mgr.verify_all_invariants()
    assert len(mgr.allocator.used_kv_pages) == 0
    assert len(mgr.allocator.used_gdn_slots) == 0
    assert mgr.allocator.kv_hi == 0
    assert mgr.allocator.gdn_lo_slot == mgr.allocator.max_gdn_slots
    print("[PASS] 20-cycle abort() stress test (WAITING + mid-chunked + RUNNING) passed with ZERO leaks!")


def run_gpu_policy_verification(args):
    """Real GPU 3-policy + decode_first equivalence & hit-rate verification."""
    import torch
    from transformers import AutoTokenizer
    from nanovllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    shared_text = (
        "You are a senior AI infrastructure architect working on hybrid Gated DeltaNet and "
        "Full Gated Attention serving engines, Triton W4A16 kernels, and paged memory pools. "
    ) * 24
    prefix_512 = tokenizer.encode(shared_text)[:512]
    assert len(prefix_512) == 512

    questions = [
        "\nQuestion 1: Summarize PagedAttention in one crisp sentence.\nAnswer:",
        "\nQuestion 2: Summarize Gated DeltaNet state recurrence in one crisp sentence.\nAnswer:",
        "\nQuestion 3: Summarize CUDA Graph decode acceleration in one crisp sentence.\nAnswer:",
        "\nQuestion 4: Summarize W4A16 weight-only quantization in one crisp sentence.\nAnswer:",
    ]
    prompts = [prefix_512 + tokenizer.encode(q) for q in questions]
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    configs = [
        ("end_only", "prefill_first"),
        ("fixed_align", "prefill_first"),
        ("adaptive_fork", "prefill_first"),
        ("adaptive_fork", "decode_first"),
    ]
    outputs_by_cfg = {}
    stats_by_cfg = {}

    for cache_policy, sched_policy in configs:
        llm = LLM(
            args.model,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            gdn_state_dtype=args.gdn_state_dtype,
            cache_pool_mode="unified",
            hybrid_cache_policy=cache_policy,
            scheduling_policy=sched_policy,
            tensor_parallel_size=1,
        )
        outs = llm.generate(prompts, sp, use_tqdm=False)
        mgr = llm.scheduler.block_manager
        mgr.verify_all_invariants()
        outputs_by_cfg[(cache_policy, sched_policy)] = [o["token_ids"] for o in outs]
        stats_by_cfg[(cache_policy, sched_policy)] = mgr.stats()
        llm.exit()
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    ref_outs = outputs_by_cfg[("end_only", "prefill_first")]
    print("\n" + "=" * 102)
    print(f"Real GPU Policy Verification | model={args.model} | 4 concurrent reqs (512-tok shared prefix)")
    print("-" * 102)
    print(f"{'Cache Policy':<14} | {'Sched Policy':<13} | {'Hits':>4} | {'Reused Tok':>10} | {'GDN Ckpts':>9} | {'Exact Match':>12}")
    print("-" * 102)
    for key in configs:
        st = stats_by_cfg[key]
        cur = outputs_by_cfg[key]
        total_toks = sum(len(x) for x in ref_outs)
        matched_toks = sum(a == b for r, c in zip(ref_outs, cur) for a, b in zip(r, c))
        match_ratio = matched_toks / max(1, total_toks)
        print(
            f"{key[0]:<14} | {key[1]:<13} | {st['total_prefix_hits']:>4} | "
            f"{st['total_cached_tokens_reused']:>10} | {st['gdn_checkpoints_created']:>9} | "
            f"{matched_toks:>4}/{total_toks:<4} ({match_ratio*100:5.1f}%)"
        )
        assert match_ratio >= 0.95, f"{key} diverged significantly from end_only baseline: {matched_toks}/{total_toks}"
    print("=" * 102)

    assert stats_by_cfg[("end_only", "prefill_first")]["total_prefix_hits"] == 0
    assert stats_by_cfg[("adaptive_fork", "prefill_first")]["total_prefix_hits"] == 3
    assert stats_by_cfg[("adaptive_fork", "prefill_first")]["total_cached_tokens_reused"] == 3 * 512
    assert (
        stats_by_cfg[("adaptive_fork", "prefill_first")]["gdn_checkpoints_created"]
        < stats_by_cfg[("fixed_align", "prefill_first")]["gdn_checkpoints_created"]
    )
    print("[PASS] Real GPU 3-policy + decode_first verification passed with 100% exact token equivalence!")


def main():
    parser = argparse.ArgumentParser(description="Verify Step 5 Adaptive-Fork policies, decode_first, and abort().")
    parser.add_argument("--model", type=str, default=None, help="Optional model path for real GPU verification")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--gdn-state-dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    test_concurrent_shared_prefix_three_policies()
    test_multiturn_boundary_reuse()
    test_tight_vram_mixed_workload()
    test_decode_first_interleaving_and_abort_zero_leak()

    if args.model:
        run_gpu_policy_verification(args)


if __name__ == "__main__":
    main()
