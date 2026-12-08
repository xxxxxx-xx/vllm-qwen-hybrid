import argparse
import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description="Verify real GPU hybrid prefix caching & GDN checkpoint recovery.")
    parser.add_argument("--model", type=str, required=True, help="Path to Qwen3.5 / Qwen3.8 model")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--gdn-state-dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--cache-pool-mode", type=str, default="unified", choices=["unified", "static"])
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    # Construct a >256-token shared system prefix so Block 0 (tokens 0..255) is a full block.
    shared_prefix_text = (
        "You are an expert AI infrastructure engineer specializing in GPU kernels, "
        "PagedAttention, hybrid linear attention (Gated DeltaNet), and LLM serving systems. "
    ) * 14
    prefix_ids = tokenizer.encode(shared_prefix_text)
    assert len(prefix_ids) >= 260, f"Expected prefix >= 260 tokens, got {len(prefix_ids)}"
    # Make shared prefix EXACTLY 256 tokens so chunk=256 lands cleanly on Block 0 boundary!
    prefix_256 = prefix_ids[:256]

    q1 = prefix_256 + tokenizer.encode("\nQuestion: Explain PagedAttention in one sentence.\nAnswer:")
    q2 = prefix_256 + tokenizer.encode("\nQuestion: Explain Gated DeltaNet in one sentence.\nAnswer:")

    # Run with max_num_batched_tokens=256 so q1's Prefill lands at 256 (creating Block 0 GDN checkpoint).
    llm = LLM(
        args.model,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=256,
        gpu_memory_utilization=args.gpu_memory_utilization,
        gdn_state_dtype=args.gdn_state_dtype,
        cache_pool_mode=args.cache_pool_mode,
        tensor_parallel_size=1,
    )
    mgr = llm.scheduler.block_manager
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    # Step 1: Cold run of q2 (baseline without prefix hit) -> flush cache -> then q1 followed by q2 (with prefix hit!)
    out_q2_cold = llm.generate([q2], sp, use_tqdm=False)[0]["token_ids"]
    # Evict all cold cache so q1 starts cold cleanly
    while mgr._evict_one_leaf():
        pass
    mgr.total_prefix_hits = 0
    mgr.total_cached_tokens_reused = 0

    out_q1 = llm.generate([q1], sp, use_tqdm=False)[0]
    stats_after_q1 = mgr.stats()
    out_q2_warm = llm.generate([q2], sp, use_tqdm=False)[0]
    stats_after_q2 = mgr.stats()
    mgr.verify_all_invariants()

    matched = sum(a == b for a, b in zip(out_q2_cold, out_q2_warm["token_ids"]))
    print("=" * 88)
    print(f"Hybrid Prefix Caching GPU Verification | model={args.model} | pool={args.cache_pool_mode}")
    print("-" * 88)
    print(f"  After Q1 (cold) : prefix_nodes={stats_after_q1['prefix_nodes']}, cached_gdn_slots={stats_after_q1['cached_gdn_slots']}, hits={stats_after_q1['total_prefix_hits']}")
    print(f"  After Q2 (warm) : hits={stats_after_q2['total_prefix_hits']}, reused_tokens={stats_after_q2['total_cached_tokens_reused']}")
    print(f"  Q2 cold vs warm : exact_tokens={matched}/{len(out_q2_cold)} ({matched/len(out_q2_cold)*100:.1f}%)")
    print(f"  Q2 warm text    : {out_q2_warm['text']!r}")
    print("=" * 88)

    assert stats_after_q2["total_prefix_hits"] >= 1, "Expected Q2 to hit Q1's GDN+KV prefix checkpoint!"
    assert stats_after_q2["total_cached_tokens_reused"] >= 256, "Expected >= 256 cached tokens reused!"
    assert matched == len(out_q2_cold), f"Warm prefix recovery diverged from cold run: {matched}/{len(out_q2_cold)}"
    print("[PASS] Real GPU hybrid prefix recovery (KV + CoW GDN state) matched cold run 100%!")


if __name__ == "__main__":
    main()
