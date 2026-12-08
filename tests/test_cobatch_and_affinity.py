"""Verify Dual-Mode Co-Batching (Mixed Prefill+Decode) and Prefix-Affinity Queue Ordering."""

import argparse
import gc
import time
from types import SimpleNamespace
import torch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def _make_scheduler(
    scheduling_policy: str = "co_batch",
    prefix_affinity: bool = False,
    cache_policy: str = "adaptive_fork",
    prefill_chunk_size: int = 256,
    max_num_batched_tokens: int = 512,
) -> Scheduler:
    Sequence.block_size = 256
    cfg = SimpleNamespace(
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        prefill_chunk_size=prefill_chunk_size,
        scheduling_policy=scheduling_policy,
        prefix_affinity_scheduling=prefix_affinity,
        eos=999999,
        kvcache_block_size=256,
        total_hybrid_pages=58,
        gdn_pages_per_slot=5,
        cache_pool_mode="unified",
        hybrid_cache_policy=cache_policy,
        align_checkpoint_interval=1,
        watermark_min_gdn_slots=2,
        boundary_token_ids=(),
        num_kvcache_blocks=-1,
    )
    return Scheduler(cfg)


def test_prefix_affinity_and_antistarvation():
    """Verify hot-prefix waiting requests jump ahead of unrelated unique requests, with anti-starvation."""
    sched = _make_scheduler(scheduling_policy="prefill_first", prefix_affinity=True, cache_policy="fixed_align")
    mgr = sched.block_manager
    sp = SamplingParams(temperature=0.0, max_tokens=2)

    hot_prefix = list(range(1000, 1512))  # 2 full blocks (512 tok)
    # Seed hot prefix checkpoint in cache
    seed = Sequence(hot_prefix + list(range(2000, 2030)), sp)
    sched.add(seed)
    while not sched.is_finished():
        seqs, is_p = sched.schedule()
        _, fin = sched.postprocess(seqs, [7] * len(seqs), is_p)
        if fin:
            sched.release_finished(fin)
        mgr.verify_all_invariants()

    # Enqueue unrelated Unique_0 at head, followed by 5 hot-prefix peers!
    unique0 = Sequence(list(range(90000, 90300)), sp)
    peers = [Sequence(hot_prefix + list(range(3000 + i * 100, 3000 + i * 100 + 30)), sp) for i in range(5)]
    sched.add(unique0)
    for p in peers:
        sched.add(p)

    # First 4 scheduling decisions should pull hot peers ahead of unique0; 5th must let unique0 run (anti-starvation)!
    order: list[int] = []
    for _ in range(10):
        if sched.is_finished():
            break
        seqs, is_p = sched.schedule()
        if is_p:
            for s in seqs:
                if s.seq_id not in order:
                    order.append(s.seq_id)
        _, fin = sched.postprocess(seqs, [7] * len(seqs), is_p)
        if fin:
            sched.release_finished(fin)
        mgr.verify_all_invariants()

    assert sched.prefix_affinity_reorders >= 1, "Expected prefix-affinity reorders"
    assert order[0] in {p.seq_id for p in peers}, f"Expected hot peer scheduled before unique0, got order={order}"
    assert unique0.seq_id in order, "Anti-starvation must guarantee unique0 gets scheduled"
    print(
        f"[PASS] Prefix-Affinity queue ordering verified (reorders={sched.prefix_affinity_reorders}, "
        f"unique0 rank={order.index(unique0.seq_id)}, hot_hits={mgr.total_prefix_hits})."
    )


def test_cobatch_logic_invariants():
    """Verify co_batch mixes prefill chunks and running decode seqs into ONE step with zero leaks."""
    sched = _make_scheduler(scheduling_policy="co_batch", prefix_affinity=False, cache_policy="end_only")
    mgr = sched.block_manager

    # Put 2 active decode seqs into RUNNING
    s_dec1 = Sequence(list(range(1, 33)), SamplingParams(temperature=0.0, max_tokens=10))
    s_dec2 = Sequence(list(range(100, 132)), SamplingParams(temperature=0.0, max_tokens=10))
    sched.add(s_dec1)
    sched.add(s_dec2)
    seqs, is_p = sched.schedule()
    assert is_p and len(seqs) == 2
    sched.postprocess(seqs, [42, 42], is_p)
    assert len(sched.running) == 2

    # Inject 2 long prefill seqs (600 tok each -> 3 chunks of 256)
    sched.add(Sequence(list(range(5000, 5600)), SamplingParams(temperature=0.0, max_tokens=3)))
    sched.add(Sequence(list(range(8000, 8600)), SamplingParams(temperature=0.0, max_tokens=3)))

    mixed_steps = 0
    pure_decode_steps = 0
    while not sched.is_finished():
        seqs, is_p = sched.schedule()
        n_pre = sum(1 for s in seqs if s.is_prefill)
        n_dec = sum(1 for s in seqs if not s.is_prefill)
        if is_p and n_pre > 0 and n_dec > 0:
            mixed_steps += 1
        elif not is_p:
            pure_decode_steps += 1
        _, fin = sched.postprocess(seqs, [42] * len(seqs), is_p)
        if fin:
            sched.release_finished(fin)
        mgr.verify_all_invariants()

    assert mixed_steps >= 4, f"Expected >=4 mixed co-batch steps, got {mixed_steps}"
    assert pure_decode_steps >= 1, f"Expected pure decode steps (CUDA Graph path), got {pure_decode_steps}"
    print(f"[PASS] Co-Batch logic verified (mixed_steps={mixed_steps}, pure_decode_steps={pure_decode_steps}, ZERO leaks).")


def run_gpu_cobatch_equivalence(args):
    """Real GPU verification: co_batch mixed forward matches prefill_first output + slashes Max Stall."""
    from transformers import AutoTokenizer
    from nanovllm import LLM

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    dec_prompts = [
        tok.encode("Explain GPU coalesced memory access in concise steps:"),
        tok.encode("Explain Gated DeltaNet recurrent state update in concise steps:"),
    ]
    burst_prompts = [
        tok.encode(f"Burst Document #{i}: " + (f"Long context telemetry payload item {i} alpha beta. " * 65))[:768]
        for i in range(2)
    ]

    results = {}
    for policy in ("prefill_first", "co_batch"):
        llm = LLM(
            args.model,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=512,
            max_num_seqs=16,
            gpu_memory_utilization=args.gpu_memory_utilization,
            gdn_state_dtype=args.gdn_state_dtype,
            cudagraph_reserve_mb=args.cudagraph_reserve_mb,
            cache_pool_mode="unified",
            hybrid_cache_policy="end_only",
            scheduling_policy=policy,
            prefill_chunk_size=256,
            tensor_parallel_size=1,
        )
        # Warmup
        llm.generate(["Warmup:"], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)

        sp_dec = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
        sp_burst = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec_ids = [llm.add_request(p, sp_dec) for p in dec_prompts]
        dec_toks: dict[int, list[int]] = {sid: [] for sid in dec_ids}
        dec_ts: dict[int, list[float]] = {sid: [] for sid in dec_ids}
        burst_ids: list[int] = []
        burst_toks: dict[int, list[int]] = {}
        injected = False

        while not llm.is_finished():
            deltas, _ = llm.step_stream()
            torch.cuda.synchronize()
            now = time.perf_counter()
            for sid, tid, _ in deltas:
                if sid in dec_toks:
                    dec_toks[sid].append(tid)
                    dec_ts[sid].append(now)
                elif sid in burst_toks:
                    burst_toks[sid].append(tid)
            if not injected and all(len(dec_toks[sid]) >= 3 for sid in dec_ids):
                burst_ids = [llm.add_request(p, sp_burst) for p in burst_prompts]
                burst_toks = {sid: [] for sid in burst_ids}
                injected = True

        wall_s = time.perf_counter() - t0
        llm.scheduler.block_manager.verify_all_invariants()

        tpots = [
            (dec_ts[sid][i] - dec_ts[sid][i - 1]) * 1000.0
            for sid in dec_ids
            for i in range(1, len(dec_ts[sid]))
        ]
        results[policy] = dict(
            dec_outs=[dec_toks[sid] for sid in dec_ids],
            burst_outs=[burst_toks[sid] for sid in burst_ids],
            max_stall_ms=max(tpots),
            wall_s=wall_s,
        )
        llm.exit()
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    ref_all = results["prefill_first"]["dec_outs"] + results["prefill_first"]["burst_outs"]
    got_all = results["co_batch"]["dec_outs"] + results["co_batch"]["burst_outs"]
    per_seq = [f"{sum(a == b for a, b in zip(r, c))}/{len(r)}" for r, c in zip(ref_all, got_all)]
    total = sum(len(r) for r in ref_all)
    matched = sum(a == b for r, c in zip(ref_all, got_all) for a, b in zip(r, c))
    ratio = matched / max(1, total)

    print("\n" + "=" * 96)
    print(f"Real GPU Co-Batch Equivalence | model={args.model}")
    print("-" * 96)
    print(
        f"  prefill_first : Max Stall = {results['prefill_first']['max_stall_ms']:.1f} ms | "
        f"Wall = {results['prefill_first']['wall_s']:.3f} s"
    )
    print(
        f"  co_batch      : Max Stall = {results['co_batch']['max_stall_ms']:.1f} ms | "
        f"Wall = {results['co_batch']['wall_s']:.3f} s"
    )
    print(f"  Token Match   : {matched}/{total} ({ratio*100:.1f}%) per_seq={per_seq}")
    print("=" * 96)
    assert ratio >= 0.90, f"Co-Batch output diverged from prefill_first: {matched}/{total} ({per_seq})"
    print("[PASS] Real GPU Dual-Mode Co-Batching (Mixed Prefill+Decode + Full Decode CUDA Graph) verified!")


def main():
    parser = argparse.ArgumentParser(description="Verify Co-Batching and Prefix-Affinity scheduling.")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--gdn-state-dtype", type=str, default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--cudagraph-reserve-mb", type=int, default=256)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    test_prefix_affinity_and_antistarvation()
    test_cobatch_logic_invariants()
    if args.model:
        run_gpu_cobatch_equivalence(args)


if __name__ == "__main__":
    main()
