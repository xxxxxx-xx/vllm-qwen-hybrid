"""Step 7 End-to-End Ablation Benchmark Suite for Hybrid Nano-vLLM on Single RTX 4090.

Suites:
  1. SM89 GDN State Precision vs VRAM Stability (vLLM #54308): fp32 vs bf16 on 0.8B (long-ctx) & 27B (capacity)
  2. Dual-Ended Unified Pool vs Static Partition (vLLM #45238): high-concurrency short + long-context on 27B
  3. Hybrid Prefix Caching 3-Policy Ablation (SGLang #49886/#50873/#52720): end_only vs fixed_align vs adaptive_fork
  4. Serving Latency & Scheduling Ablation: Eager+PF vs CUDAGraph+PF vs CUDAGraph+DF under mixed arrival bursts

Outputs clean Markdown tables + optional JSON dump for EXPERIMENTS.md.
"""

import argparse
import gc
import json
import math
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _teardown(llm: LLM) -> None:
    llm.exit()
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def _make_llm(
    model_path: str,
    *,
    enforce_eager: bool = False,
    max_model_len: int = 4096,
    max_num_batched_tokens: int = 512,
    max_num_seqs: int = 16,
    gpu_memory_utilization: float = 0.95,
    gdn_state_dtype: str = "bf16",
    cudagraph_reserve_mb: int = 256,
    cache_pool_mode: str = "unified",
    hybrid_cache_policy: str = "adaptive_fork",
    scheduling_policy: str = "prefill_first",
    prefill_chunk_size: int | None = None,
) -> LLM:
    return LLM(
        model_path,
        enforce_eager=enforce_eager,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        gdn_state_dtype=gdn_state_dtype,
        cudagraph_reserve_mb=cudagraph_reserve_mb,
        cache_pool_mode=cache_pool_mode,
        hybrid_cache_policy=hybrid_cache_policy,
        scheduling_policy=scheduling_policy,
        prefill_chunk_size=prefill_chunk_size,
        tensor_parallel_size=1,
    )


def _run_batch_timed(
    llm: LLM,
    prompts: list[list[int]] | list[str],
    max_tokens: int,
    ignore_eos: bool = True,
) -> dict:
    """Submit prompts together and measure TTFT P50/P95, TPOT P50/P95/Max, throughput, and cache deltas."""
    st_before = llm.get_cache_stats()
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=ignore_eos)

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    seq_ids = [llm.add_request(p, sp) for p in prompts]
    submit_t = {sid: t_start for sid in seq_ids}
    token_ts: dict[int, list[float]] = {sid: [] for sid in seq_ids}
    token_ids_out: dict[int, list[int]] = {sid: [] for sid in seq_ids}

    while not llm.is_finished():
        deltas, _ = llm.step_stream()
        torch.cuda.synchronize()
        now = time.perf_counter()
        for sid, tok_id, _ in deltas:
            token_ts[sid].append(now)
            token_ids_out[sid].append(tok_id)

    total_s = time.perf_counter() - t_start
    st_after = llm.get_cache_stats()
    if llm.scheduler.is_hybrid:
        llm.scheduler.block_manager.verify_all_invariants()

    ttfts_ms = [
        (token_ts[sid][0] - submit_t[sid]) * 1000.0
        for sid in seq_ids
        if token_ts[sid]
    ]
    tpots_ms: list[float] = []
    for sid in seq_ids:
        ts = token_ts[sid]
        for i in range(1, len(ts)):
            tpots_ms.append((ts[i] - ts[i - 1]) * 1000.0)

    total_gen = sum(len(token_ids_out[sid]) for sid in seq_ids)
    return dict(
        ttft_p50_ms=round(_percentile(ttfts_ms, 50), 2),
        ttft_p95_ms=round(_percentile(ttfts_ms, 95), 2),
        tpot_p50_ms=round(_percentile(tpots_ms, 50), 2),
        tpot_p95_ms=round(_percentile(tpots_ms, 95), 2),
        tpot_max_ms=round(max(tpots_ms) if tpots_ms else 0.0, 2),
        wall_s=round(total_s, 3),
        gen_tokens=total_gen,
        gen_tok_s=round(total_gen / max(total_s, 1e-9), 2),
        prefix_hits=st_after.get("total_prefix_hits", 0) - st_before.get("total_prefix_hits", 0),
        reused_tokens=st_after.get("total_cached_tokens_reused", 0) - st_before.get("total_cached_tokens_reused", 0),
        gdn_ckpts=st_after.get("gdn_checkpoints_created", 0) - st_before.get("gdn_checkpoints_created", 0),
        evictions=st_after.get("total_evictions", 0) - st_before.get("total_evictions", 0),
        outputs=[token_ids_out[sid] for sid in seq_ids],
    )


def _flush_cache(llm: LLM) -> None:
    if llm.scheduler.is_hybrid:
        mgr = llm.scheduler.block_manager
        while mgr._evict_one_leaf():
            pass
        mgr._seen_block_freq.clear()


def _check_gdn_nan_inf(llm: LLM) -> bool:
    """Check active/cached + most-recently-used GDN slots for NaN/Inf without allocating a full-pool mask."""
    alloc = llm.scheduler.block_manager.allocator
    slots = set(alloc.used_gdn_slots)
    if alloc.max_gdn_slots > 0:
        slots.add(alloc.max_gdn_slots - 1)  # rightmost slot allocated first by DualEndedPageAllocator
    for s in sorted(slots):
        t = llm.model_runner.recurrent_state_cache[s]
        if torch.isnan(t).any().item() or torch.isinf(t).any().item():
            return True
    return False


def run_suite1_gdn_precision(model_08b: str | None, model_27b: str | None) -> dict:
    """Suite 1: SM89 GDN state fp32 vs bf16 numerical stability & 4090 capacity trade-off (vLLM #54308)."""
    print("\n" + "=" * 108)
    print("SUITE 1: SM89 GDN State Precision vs VRAM Stability & Capacity (vLLM #54308)")
    print("=" * 108)
    suite_res: dict = {}

    if model_08b:
        tok = AutoTokenizer.from_pretrained(model_08b, use_fast=True)
        base_para = (
            "Gated DeltaNet combines linear-time delta rule recurrence with data-dependent decay gates "
            "to compress long-range context into fixed-size associative state matrices while Full Attention "
            "layers preserve sharp token-level retrieval across thousands of tokens. "
        )
        long_prompt = tok.encode(base_para * 55)[:1536] + tok.encode("\nSummarize the key trade-off in 3 bullet points:\n")
        outs_by_dtype = {}
        rows = []
        for dtype in ("fp32", "bf16"):
            llm = _make_llm(
                model_08b,
                max_model_len=2048,
                max_num_batched_tokens=512,
                gpu_memory_utilization=0.85,
                gdn_state_dtype=dtype,
                cudagraph_reserve_mb=256,
            )
            _run_batch_timed(llm, ["Warmup:"], max_tokens=4)
            _flush_cache(llm)
            st = llm.get_cache_stats()
            m = _run_batch_timed(llm, [long_prompt], max_tokens=64, ignore_eos=True)
            # Verify no NaN/Inf in used/recent recurrent states (without materializing full-pool bool mask)
            nan_or_inf = _check_gdn_nan_inf(llm)
            outs_by_dtype[dtype] = m["outputs"][0]
            rows.append(dict(
                model="Qwen3.5-0.8B",
                gdn_dtype=dtype,
                prompt_len=len(long_prompt),
                pages_per_slot=st["gdn_pages_per_slot"],
                usable_pages=st["usable_pages"],
                max_gdn_slots=llm.scheduler.block_manager.allocator.max_gdn_slots,
                ttft_ms=m["ttft_p50_ms"],
                tpot_p50_ms=m["tpot_p50_ms"],
                gen_tok_s=m["gen_tok_s"],
                nan_or_inf=nan_or_inf,
            ))
            _teardown(llm)

        ref, got = outs_by_dtype["fp32"], outs_by_dtype["bf16"]
        exact = sum(a == b for a, b in zip(ref, got))
        suite_res["qwen35_08b"] = {"rows": rows, "fp32_vs_bf16_exact": f"{exact}/{len(ref)}"}
        print(f"  [Qwen3.5-0.8B, prompt={len(long_prompt)} tok, gen=64 tok]")
        print(f"  {'GDN Dtype':<10} | {'P(pg/slot)':>10} | {'Max Slots':>9} | {'TTFT(ms)':>9} | {'TPOT(ms)':>9} | {'NaN/Inf':>7}")
        print("  " + "-" * 70)
        for r in rows:
            print(
                f"  {r['gdn_dtype']:<10} | {r['pages_per_slot']:>10} | {r['max_gdn_slots']:>9} | "
                f"{r['ttft_ms']:>9.2f} | {r['tpot_p50_ms']:>9.2f} | {str(r['nan_or_inf']):>7}"
            )
        print(f"  -> Long-context (1536+64 tok) fp32 vs bf16 exact token match: {exact}/{len(ref)} ({exact/len(ref)*100:.1f}%)")

    if model_27b:
        tok27 = AutoTokenizer.from_pretrained(model_27b, use_fast=True)
        long_p27 = tok27.encode("Hybrid linear attention and PagedAttention co-design for single-GPU serving. " * 90)[:1024] + tok27.encode("\nExplain briefly:")
        outs27 = {}
        rows27 = []
        for dtype in ("fp32", "bf16"):
            llm = _make_llm(
                model_27b,
                max_model_len=2048,
                max_num_batched_tokens=512,
                max_num_seqs=16,
                gpu_memory_utilization=0.95,
                gdn_state_dtype=dtype,
                cudagraph_reserve_mb=256,
            )
            _run_batch_timed(llm, ["Warmup:"], max_tokens=4)
            _flush_cache(llm)
            st = llm.get_cache_stats()
            alloc = llm.scheduler.block_manager.allocator
            max_short_conc = min(alloc.max_gdn_slots, alloc.usable_pages // (alloc.P + 1))
            m = _run_batch_timed(llm, [long_p27], max_tokens=32, ignore_eos=True)
            nan_or_inf = _check_gdn_nan_inf(llm)
            outs27[dtype] = m["outputs"][0]
            rows27.append(dict(
                model="Qwen3.8-27B-AWQ-INT4",
                gdn_dtype=dtype,
                pages_per_slot=st["gdn_pages_per_slot"],
                slot_mib=st["gdn_pages_per_slot"] * 16,
                usable_pages=st["usable_pages"],
                max_gdn_slots=alloc.max_gdn_slots,
                max_short_conc=max_short_conc,
                graph_bs=st["graph_bs"],
                ttft_ms=m["ttft_p50_ms"],
                tpot_p50_ms=m["tpot_p50_ms"],
                nan_or_inf=nan_or_inf,
            ))
            _teardown(llm)

        ref, got = outs27["fp32"], outs27["bf16"]
        exact = sum(a == b for a, b in zip(ref, got))
        suite_res["qwen38_27b"] = {"rows": rows27, "fp32_vs_bf16_exact": f"{exact}/{len(ref)}"}
        print(f"\n  [Qwen3.8-27B-AWQ-INT4 on RTX 4090, prompt={len(long_p27)} tok, gen=32 tok]")
        print(f"  {'GDN Dtype':<10} | {'Slot MiB':>8} | {'Usable Pg':>9} | {'Max Slots':>9} | {'Short Conc':>10} | {'TPOT(ms)':>9} | {'NaN/Inf':>7}")
        print("  " + "-" * 80)
        for r in rows27:
            print(
                f"  {r['gdn_dtype']:<10} | {r['slot_mib']:>8} | {r['usable_pages']:>9} | "
                f"{r['max_gdn_slots']:>9} | {r['max_short_conc']:>10} | {r['tpot_p50_ms']:>9.2f} | {str(r['nan_or_inf']):>7}"
            )
        print(f"  -> 27B (1024+32 tok) fp32 vs bf16 exact token match: {exact}/{len(ref)} ({exact/len(ref)*100:.1f}%)")

    return suite_res


def run_suite2_unified_vs_static(model_27b: str) -> dict:
    """Suite 2: Dual-Ended Unified Pool vs Static Partition on Qwen3.8-27B (CUDA Graph ON)."""
    print("\n" + "=" * 108)
    print("SUITE 2: Dual-Ended Unified Page Pool vs Static Partition (Qwen3.8-27B-AWQ-INT4, CUDA Graph)")
    print("=" * 108)
    tok = AutoTokenizer.from_pretrained(model_27b, use_fast=True)
    short_prompts = [
        tok.encode(f"Request #{i}: Explain why GPU memory bandwidth bounds LLM decode throughput in one sentence:")
        for i in range(8)
    ]
    long_prompt = tok.encode(
        "Modern LLM serving engines combine PagedAttention with hybrid linear attention layers to maximize GPU utilization. " * 170
    )[:3072] + tok.encode("\nSummarize the key architectural insight:")

    rows = []
    for mode in ("static", "unified"):
        llm = _make_llm(
            model_27b,
            max_model_len=4096,
            max_num_batched_tokens=512,
            max_num_seqs=16,
            gpu_memory_utilization=0.95,
            gdn_state_dtype="bf16",
            cudagraph_reserve_mb=256,
            cache_pool_mode=mode,
            hybrid_cache_policy="end_only",  # isolate pure pool capacity effect
            scheduling_policy="prefill_first",
        )
        _run_batch_timed(llm, ["Warmup:"], max_tokens=4)
        _flush_cache(llm)

        alloc = llm.scheduler.block_manager.allocator
        if mode == "static":
            max_short = min(alloc.static_gdn_slots, alloc.static_kv_limit)
            max_kv_tok = alloc.static_kv_limit * 256
        else:
            max_short = min(alloc.max_gdn_slots, alloc.usable_pages // (alloc.P + 1))
            max_kv_tok = (alloc.usable_pages - alloc.P) * 256

        m_short = _run_batch_timed(llm, short_prompts, max_tokens=32, ignore_eos=True)
        _flush_cache(llm)
        m_long = _run_batch_timed(llm, [long_prompt], max_tokens=32, ignore_eos=True)

        rows.append(dict(
            pool_mode=mode,
            usable_pages=alloc.usable_pages,
            max_short_conc=max_short,
            max_single_kv_tok=max_kv_tok,
            short8_ttft_p50_ms=m_short["ttft_p50_ms"],
            short8_ttft_p95_ms=m_short["ttft_p95_ms"],
            short8_wall_s=m_short["wall_s"],
            short8_tok_s=m_short["gen_tok_s"],
            long3k_ttft_ms=m_long["ttft_p50_ms"],
            long3k_tpot_ms=m_long["tpot_p50_ms"],
        ))
        _teardown(llm)

    print(
        f"  {'Pool Mode':<10} | {'Short Conc':>10} | {'Max KV Tok':>10} | "
        f"{'8-Req TTFT P50/P95(ms)':>22} | {'8-Req Wall(s)':>13} | {'8-Req tok/s':>11} | {'3K TPOT(ms)':>11}"
    )
    print("  " + "-" * 102)
    for r in rows:
        ttft_str = f"{r['short8_ttft_p50_ms']:.1f} / {r['short8_ttft_p95_ms']:.1f}"
        print(
            f"  {r['pool_mode']:<10} | {r['max_short_conc']:>10} | {r['max_single_kv_tok']:>10} | "
            f"{ttft_str:>22} | {r['short8_wall_s']:>13.3f} | {r['short8_tok_s']:>11.2f} | {r['long3k_tpot_ms']:>11.2f}"
        )
    return {"rows": rows}


def run_suite3_prefix_policies(model_27b: str) -> dict:
    """Suite 3: end_only vs fixed_align vs adaptive_fork on Qwen3.8-27B (CUDA Graph ON)."""
    print("\n" + "=" * 108)
    print("SUITE 3: Hybrid Prefix Caching 3-Policy Ablation (Qwen3.8-27B-AWQ-INT4, CUDA Graph)")
    print("=" * 108)
    tok = AutoTokenizer.from_pretrained(model_27b, use_fast=True)

    # Workload 3A: 8 concurrent requests sharing 512-token system prompt + ~45-token unique questions
    sys_text = (
        "You are an expert AI infrastructure engineer specializing in GPU kernels, Triton W4A16 quantization, "
        "PagedAttention, Gated DeltaNet state management, CUDA Graph replay, and continuous batching schedulers. "
    ) * 26
    prefix_512 = tok.encode(sys_text)[:512]
    assert len(prefix_512) == 512
    topics = [
        "PagedAttention block table indirection",
        "Gated DeltaNet recurrent state update",
        "W4A16 coalesced memory layout",
        "CUDA Graph decode padding with dummy slots",
        "Dual-ended physical page pool compaction",
        "Leaf-first atomic Co-eviction in prefix trees",
        "Fork-Barrier concurrent prefix sharing",
        "Decode-first interleaved scheduling for TPOT",
    ]
    shared_8 = [prefix_512 + tok.encode(f"\nUser Question #{i}: Briefly explain {t} in one sentence.\nAnswer:") for i, t in enumerate(topics)]

    # Workload 3B: 6 unique 780-token prompts (3 pairs) followed by 4 shared-prefix requests
    unique_6 = [
        tok.encode(f"Unique Document #{i}: " + (f"Section {i} discusses distinct architectural detail {i*7+3}. " * 70))[:780]
        for i in range(6)
    ]
    shared_4 = shared_8[:4]

    rows_3a = []
    rows_3b = []
    for policy in ("end_only", "fixed_align", "adaptive_fork"):
        llm = _make_llm(
            model_27b,
            max_model_len=2048,
            max_num_batched_tokens=512,
            max_num_seqs=16,
            gpu_memory_utilization=0.95,
            gdn_state_dtype="bf16",
            cudagraph_reserve_mb=256,
            cache_pool_mode="unified",
            hybrid_cache_policy=policy,
            scheduling_policy="prefill_first",
        )
        _run_batch_timed(llm, ["Warmup:"], max_tokens=4)
        _flush_cache(llm)

        # --- Workload 3A ---
        m3a = _run_batch_timed(llm, shared_8, max_tokens=24, ignore_eos=True)
        rows_3a.append(dict(
            policy=policy,
            hits=m3a["prefix_hits"],
            reused_tok=m3a["reused_tokens"],
            gdn_ckpts=m3a["gdn_ckpts"],
            evictions=m3a["evictions"],
            ttft_p50_ms=m3a["ttft_p50_ms"],
            ttft_p95_ms=m3a["ttft_p95_ms"],
            wall_s=m3a["wall_s"],
            gen_tok_s=m3a["gen_tok_s"],
        ))

        # --- Workload 3B ---
        _flush_cache(llm)
        st_b0 = llm.get_cache_stats()
        t_b0 = time.perf_counter()
        for idx in range(0, len(unique_6), 2):
            _run_batch_timed(llm, unique_6[idx:idx + 2], max_tokens=8, ignore_eos=True)
        m_burst = _run_batch_timed(llm, shared_4, max_tokens=16, ignore_eos=True)
        wall_3b = time.perf_counter() - t_b0
        st_b1 = llm.get_cache_stats()
        rows_3b.append(dict(
            policy=policy,
            total_ckpts=st_b1["gdn_checkpoints_created"] - st_b0["gdn_checkpoints_created"],
            total_evictions=st_b1["total_evictions"] - st_b0["total_evictions"],
            burst_hits=m_burst["prefix_hits"],
            burst_reused_tok=m_burst["reused_tokens"],
            burst_ttft_p95_ms=m_burst["ttft_p95_ms"],
            wall_s=round(wall_3b, 3),
        ))
        _teardown(llm)

    print("  [Workload 3A: 8 Concurrent Shared-Prefix Requests (512 shared + ~45 tail, gen=24)]")
    print(f"  {'Policy':<15} | {'Hits':>4} | {'Reused Tok':>10} | {'GDN Ckpts':>9} | {'TTFT P50/P95(ms)':>18} | {'Wall(s)':>7} | {'tok/s':>7}")
    print("  " + "-" * 86)
    for r in rows_3a:
        ttft_s = f"{r['ttft_p50_ms']:.1f} / {r['ttft_p95_ms']:.1f}"
        print(
            f"  {r['policy']:<15} | {r['hits']:>4} | {r['reused_tok']:>10} | {r['gdn_ckpts']:>9} | "
            f"{ttft_s:>18} | {r['wall_s']:>7.3f} | {r['gen_tok_s']:>7.2f}"
        )

    print("\n  [Workload 3B: Mixed Tight-VRAM (6 Unique 780-tok Prompts + 4 Shared-Prefix Burst)]")
    print(f"  {'Policy':<15} | {'Total Ckpts':>11} | {'Evictions':>9} | {'Burst Hits':>10} | {'Burst TTFT P95(ms)':>18} | {'Wall(s)':>7}")
    print("  " + "-" * 86)
    for r in rows_3b:
        print(
            f"  {r['policy']:<15} | {r['total_ckpts']:>11} | {r['total_evictions']:>9} | "
            f"{r['burst_hits']:>10} | {r['burst_ttft_p95_ms']:>18.1f} | {r['wall_s']:>7.3f}"
        )

    return {"workload_3a": rows_3a, "workload_3b": rows_3b}


def run_suite4_scheduling_and_cudagraph(model_27b: str) -> dict:
    """Suite 4: Eager+PF vs CUDAGraph+PF vs CUDAGraph+DF under active Decode + sudden long Prefill bursts."""
    print("\n" + "=" * 108)
    print("SUITE 4: CUDA Graph + Decode-First Interleaving under Mixed Arrival Burst (Qwen3.8-27B-AWQ-INT4)")
    print("=" * 108)
    tok = AutoTokenizer.from_pretrained(model_27b, use_fast=True)

    active_decode_prompts = [
        tok.encode("Explain how GPU warp scheduling hides memory latency in concise steps:"),
        tok.encode("Explain how Triton tiled matrix multiplication utilizes shared memory:"),
    ]
    burst_long_prompts = [
        tok.encode(f"Long Burst Request #{i}: " + (f"Detailed system telemetry record block {i} payload alpha beta gamma. " * 70))[:768]
        for i in range(3)
    ]

    configs = [
        ("eager + prefill_first", True, "prefill_first"),
        ("cudagraph + prefill_first", False, "prefill_first"),
        ("cudagraph + decode_first", False, "decode_first"),
        ("cudagraph + co_batch", False, "co_batch"),
    ]
    rows = []

    for label, enforce_eager, sched_policy in configs:
        llm = _make_llm(
            model_27b,
            enforce_eager=enforce_eager,
            max_model_len=2048,
            max_num_batched_tokens=512,
            max_num_seqs=16,
            gpu_memory_utilization=0.95,
            gdn_state_dtype="bf16",
            cudagraph_reserve_mb=256,
            cache_pool_mode="unified",
            hybrid_cache_policy="end_only",  # isolate pure CUDA Graph + scheduling latency effect
            scheduling_policy=sched_policy,
            prefill_chunk_size=256,
        )
        _run_batch_timed(llm, ["Warmup:"], max_tokens=4)
        _flush_cache(llm)

        sp_dec = SamplingParams(temperature=0.0, max_tokens=48, ignore_eos=True)
        sp_burst = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec_ids = [llm.add_request(p, sp_dec) for p in active_decode_prompts]
        dec_ts: dict[int, list[float]] = {sid: [] for sid in dec_ids}
        burst_ids: list[int] = []
        burst_submit_t = 0.0
        burst_first_t: dict[int, float] = {}
        injected = False

        while not llm.is_finished():
            deltas, _ = llm.step_stream()
            torch.cuda.synchronize()
            now = time.perf_counter()
            for sid, _tok_id, _ in deltas:
                if sid in dec_ts:
                    dec_ts[sid].append(now)
                elif sid in burst_ids and sid not in burst_first_t:
                    burst_first_t[sid] = now

            # Once active decode streams have emitted 4 tokens, inject the 3x768-tok prefill burst!
            if not injected and all(len(dec_ts[sid]) >= 4 for sid in dec_ids):
                burst_submit_t = time.perf_counter()
                burst_ids = [llm.add_request(p, sp_burst) for p in burst_long_prompts]
                injected = True

        wall_s = time.perf_counter() - t0

        # Compute Decode TPOT distribution of the 2 active streaming users!
        dec_tpots_ms: list[float] = []
        for sid in dec_ids:
            ts = dec_ts[sid]
            for i in range(1, len(ts)):
                dec_tpots_ms.append((ts[i] - ts[i - 1]) * 1000.0)
        burst_ttfts_ms = [(burst_first_t[sid] - burst_submit_t) * 1000.0 for sid in burst_ids if sid in burst_first_t]

        rows.append(dict(
            config=label,
            decode_tpot_p50_ms=round(_percentile(dec_tpots_ms, 50), 2),
            decode_tpot_p95_ms=round(_percentile(dec_tpots_ms, 95), 2),
            decode_tpot_max_ms=round(max(dec_tpots_ms), 2),
            burst_ttft_p50_ms=round(_percentile(burst_ttfts_ms, 50), 2),
            burst_ttft_p95_ms=round(_percentile(burst_ttfts_ms, 95), 2),
            wall_s=round(wall_s, 3),
        ))
        _teardown(llm)

    print(
        f"  {'Configuration':<26} | {'Decode TPOT P50':>15} | {'Decode TPOT P95':>15} | "
        f"{'Max Stall(ms)':>13} | {'Burst TTFT P50/P95(ms)':>22} | {'Wall(s)':>7}"
    )
    print("  " + "-" * 112)
    for r in rows:
        bttft = f"{r['burst_ttft_p50_ms']:.1f} / {r['burst_ttft_p95_ms']:.1f}"
        print(
            f"  {r['config']:<26} | {r['decode_tpot_p50_ms']:>13.2f}ms | {r['decode_tpot_p95_ms']:>13.2f}ms | "
            f"{r['decode_tpot_max_ms']:>11.2f}ms | {bttft:>22} | {r['wall_s']:>7.3f}"
        )
    return {"rows": rows}


def run_suite5_fragmentation_and_long_context(model_27b: str | None, cpu_only: bool = False) -> dict:
    """Suite 5: Mixed-length cross-boundary fragmentation stress (5A) + real 27B long-context ladder (5B)."""
    import random
    from nanovllm.engine.hybrid_cache_manager import UnifiedHybridCacheManager
    from nanovllm.engine.sequence import Sequence

    print("\n" + "=" * 108)
    print("SUITE 5: Mixed-Length Fragmentation Stress (5A) & Progressive 27B Long-Context Ladder (5B)")
    print("=" * 108)

    # --- Part 5A: 1,000-round mixed-length allocation fragmentation stress (58 pages, P=5, block=256) ---
    frag_rows = []
    Sequence.block_size = 256
    for mode in ("static", "unified"):
        rng = random.Random(2026)
        mgr = UnifiedHybridCacheManager(
            usable_pages=58,
            block_size=256,
            gdn_pages_per_slot=5,
            pool_mode=mode,
            cache_policy="end_only",
        )
        active: list[Sequence] = []
        attempts = 0
        admitted = 0
        cap_deferrals = 0
        boundary_rollbacks = 0
        conc_samples: list[int] = []
        util_samples: list[float] = []

        for step in range(1000):
            # Release a random active seq with probability 0.35 to create realistic hole patterns
            if active and rng.random() < 0.35:
                s_done = active.pop(rng.randrange(len(active)))
                mgr.deallocate(s_done)

            # Mix short (1-2 KV pages), medium (3-6 KV pages), and long (8-16 KV pages) requests
            tier = rng.choices(["short", "med", "long"], weights=[55, 30, 15], k=1)[0]
            if tier == "short":
                tok_len = rng.randint(64, 480)
            elif tier == "med":
                tok_len = rng.randint(520, 1500)
            else:
                tok_len = rng.randint(2000, 4000)

            seq = Sequence([step + 1] * tok_len, SamplingParams(temperature=0.0, max_tokens=16))
            attempts += 1
            cached = mgr.can_allocate(seq)
            if cached == -1:
                cap_deferrals += 1
            else:
                ok = mgr.allocate(seq, cached)
                if ok:
                    admitted += 1
                    active.append(seq)
                else:
                    # Total free pages >= need_kv + P, yet pinned KV pages near kv_hi blocked contiguous P-page GDN slot!
                    boundary_rollbacks += 1

            conc_samples.append(len(active))
            used_total = len(mgr.allocator.used_kv_pages) + len(mgr.allocator.used_gdn_slots) * 5
            util_samples.append(used_total / 58.0 * 100.0)
            mgr.verify_all_invariants()

        for s in active:
            mgr.deallocate(s)
        mgr.verify_all_invariants()

        frag_rows.append(dict(
            pool_mode=mode,
            attempts=attempts,
            admitted=admitted,
            admit_rate_pct=round(admitted / attempts * 100.0, 2),
            capacity_deferrals=cap_deferrals,
            boundary_pinning_rollbacks=boundary_rollbacks,
            rollback_rate_pct=round(boundary_rollbacks / attempts * 100.0, 2),
            avg_concurrency=round(sum(conc_samples) / len(conc_samples), 2),
            avg_pool_util_pct=round(sum(util_samples) / len(util_samples), 1),
        ))

    print("  [Part 5A: 1,000-Step Mixed-Length Fragmentation Stress (58 pages x 16 MiB, P=5)]")
    print(
        f"  {'Pool Mode':<10} | {'Admitted':>10} | {'Cap Defer':>9} | {'Pin Rollbacks':>13} | "
        f"{'Rollback %':>10} | {'Avg Conc':>8} | {'Avg Util%':>9}"
    )
    print("  " + "-" * 86)
    for r in frag_rows:
        print(
            f"  {r['pool_mode']:<10} | {r['admitted']:>4}/{r['attempts']:<5} | {r['capacity_deferrals']:>9} | "
            f"{r['boundary_pinning_rollbacks']:>13} | {r['rollback_rate_pct']:>9.2f}% | "
            f"{r['avg_concurrency']:>8.2f} | {r['avg_pool_util_pct']:>8.1f}%"
        )

    res: dict = {"fragmentation_5a": frag_rows}
    if cpu_only or not model_27b:
        return res

    # --- Part 5B: Real GPU Progressive Long-Context Ladder on Qwen3.8-27B (3K -> 6K -> 9K -> ceiling) ---
    tok = AutoTokenizer.from_pretrained(model_27b, use_fast=True)
    llm = _make_llm(
        model_27b,
        max_model_len=16384,
        max_num_batched_tokens=512,
        max_num_seqs=8,
        gpu_memory_utilization=0.95,
        gdn_state_dtype="bf16",
        cudagraph_reserve_mb=256,
        cache_pool_mode="unified",
        hybrid_cache_policy="end_only",
        scheduling_policy="decode_first",
    )
    _run_batch_timed(llm, ["Warmup:"], max_tokens=4)
    _flush_cache(llm)

    max_phys_tok = llm.max_single_request_tokens()
    base_unit = tok.encode(
        "Hybrid Gated DeltaNet and Full Gated Attention serving benchmark context block for RTX 4090 validation. "
    )
    ladder_targets = [t for t in (3072, 6144, 9216) if t + 16 <= max_phys_tok]
    near_ceiling = max(3072, (max_phys_tok - 256) // 256 * 256)
    if near_ceiling not in ladder_targets and near_ceiling + 16 <= max_phys_tok:
        ladder_targets.append(near_ceiling)

    ladder_rows = []
    for target_len in ladder_targets:
        reps = (target_len // len(base_unit)) + 2
        prompt_ids = (base_unit * reps)[:target_len]
        _flush_cache(llm)
        torch.cuda.reset_peak_memory_stats()
        m = _run_batch_timed(llm, [prompt_ids], max_tokens=16, ignore_eos=True)
        peak_mib = torch.cuda.max_memory_allocated() / 1024**2
        ladder_rows.append(dict(
            prompt_tokens=len(prompt_ids),
            gen_tokens=m["gen_tokens"],
            ttft_ms=m["ttft_p50_ms"],
            tpot_p50_ms=m["tpot_p50_ms"],
            wall_s=m["wall_s"],
            peak_alloc_mib=round(peak_mib, 1),
        ))

    _teardown(llm)

    print(f"\n  [Part 5B: Real GPU Progressive Long-Context Ladder on 27B (single-seq physical limit={max_phys_tok} tok)]")
    print(f"  {'Prompt Tok':>10} | {'Gen Tok':>7} | {'TTFT(ms)':>10} | {'TPOT P50(ms)':>12} | {'Wall(s)':>8} | {'Peak Alloc(MiB)':>15}")
    print("  " + "-" * 78)
    for r in ladder_rows:
        print(
            f"  {r['prompt_tokens']:>10} | {r['gen_tokens']:>7} | {r['ttft_ms']:>10.1f} | "
            f"{r['tpot_p50_ms']:>12.2f} | {r['wall_s']:>8.3f} | {r['peak_alloc_mib']:>15.1f}"
        )
    res["long_context_ladder_5b"] = {
        "max_single_request_tokens": max_phys_tok,
        "rows": ladder_rows,
    }
    return res


def main():
    parser = argparse.ArgumentParser(description="Step 7 End-to-End Hybrid Ablation Benchmark.")
    parser.add_argument("--suite", type=str, default="all", choices=["1", "2", "3", "4", "5", "5a", "all"])
    parser.add_argument("--model-08b", type=str, default="/home/public/ygx/models/Qwen3.5-0.8B")
    parser.add_argument("--model-27b", type=str, default="/home/public/ygx/models/Qwen3.8-27B-AWQ-INT4")
    parser.add_argument("--output-json", type=str, default="/tmp/bench_hybrid_results.json")
    args = parser.parse_args()

    all_results: dict = {}
    if args.suite != "5a" and torch.cuda.is_available():
        all_results["gpu"] = torch.cuda.get_device_name(0)
        all_results["vram_total_mib"] = round(torch.cuda.mem_get_info()[1] / 1024**2, 1)

    if args.suite in ("1", "all"):
        all_results["suite1"] = run_suite1_gdn_precision(args.model_08b, args.model_27b)
    if args.suite in ("2", "all"):
        all_results["suite2"] = run_suite2_unified_vs_static(args.model_27b)
    if args.suite in ("3", "all"):
        all_results["suite3"] = run_suite3_prefix_policies(args.model_27b)
    if args.suite in ("4", "all"):
        all_results["suite4"] = run_suite4_scheduling_and_cudagraph(args.model_27b)
    if args.suite in ("5", "5a", "all"):
        all_results["suite5"] = run_suite5_fragmentation_and_long_context(
            args.model_27b, cpu_only=(args.suite == "5a")
        )

    out_path = Path(args.output_json)
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Benchmark results saved to {out_path}")


if __name__ == "__main__":
    main()
