import argparse
import time
import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams


PROMPTS = [
    "Explain how PagedAttention and Gated DeltaNet differ in KV/state memory scaling in 3 bullet points.",
    "用简洁的中文解释为什么混合线性注意力架构在长上下文推理中更省显存。",
    "Write a concise Python function implementing an O(1) LRU cache using OrderedDict.",
]


def main():
    parser = argparse.ArgumentParser(description="Smoke test & memory breakdown for Qwen3.8-27B W4A16 on RTX 4090.")
    parser.add_argument("--model", type=str, required=True, help="Path to Qwen3.8-27B W4A16 directory")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--cudagraph-reserve-mb", type=int, default=768)
    parser.add_argument("--gdn-state-dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--cache-pool-mode", type=str, default="unified", choices=["unified", "static"])
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--apply-chat-template", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    llm = LLM(
        args.model,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        cudagraph_reserve_mb=args.cudagraph_reserve_mb,
        gdn_state_dtype=args.gdn_state_dtype,
        cache_pool_mode=args.cache_pool_mode,
        tensor_parallel_size=1,
    )
    load_s = time.perf_counter() - t0

    mr = llm.model_runner
    cfg = mr.config
    free, total = torch.cuda.mem_get_info()
    total_used_mb = (total - free) / 1024**2

    print("\n" + "=" * 84)
    print(f"Qwen3.8-27B W4A16 Loaded in {load_s:.2f}s | GPU: {torch.cuda.get_device_name(0)} | pool={args.cache_pool_mode}")
    print("-" * 84)
    if getattr(mr, "unified_pool", None) is not None:
        pool_mb = mr.unified_pool.numel() / 1024**2
        weights_and_rt_mb = total_used_mb - pool_mb
        st = llm.scheduler.block_manager.stats()
        max_short_conc = st["usable_pages"] // (st["gdn_pages_per_slot"] + 1) if args.cache_pool_mode == "unified" else min(st["avail_gdn_slots"], st["avail_kv_pages"])
        max_long_kv_tok = (st["usable_pages"] - st["gdn_pages_per_slot"]) * cfg.kvcache_block_size if args.cache_pool_mode == "unified" else st["avail_kv_pages"] * cfg.kvcache_block_size
        print(f"  VRAM Total / Used / Free   : {total/1024**2:.0f} / {total_used_mb:.0f} / {free/1024**2:.0f} MiB")
        print(f"  Weights + Runtime + Graph  : ~{weights_and_rt_mb:.0f} MiB")
        print(f"  Unified Hybrid Pool ({args.gdn_state_dtype:>4}) : {pool_mb:.1f} MiB ({st['usable_pages']} usable pages + {st['gdn_pages_per_slot']} dummy, P={st['gdn_pages_per_slot']})")
        print(f"  Dynamic Capacity Envelope  : up to {max_short_conc} short concurrent seqs OR {max_long_kv_tok} single-seq KV tokens")
    else:
        kv_mb = mr.kv_cache.numel() * mr.kv_cache.element_size() / 1024**2
        weights_and_rt_mb = total_used_mb - kv_mb
        print(f"  VRAM Total / Used / Free   : {total/1024**2:.0f} / {total_used_mb:.0f} / {free/1024**2:.0f} MiB")
        print(f"  Weights + Runtime + Graph  : ~{weights_and_rt_mb:.0f} MiB")
        print(f"  Full KV Cache Pool (BF16)  : {kv_mb:.1f} MiB ({cfg.num_kvcache_blocks} blocks x {cfg.kvcache_block_size})")
    print("=" * 84)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    prompts = PROMPTS
    if args.apply_chat_template and getattr(tokenizer, "chat_template", None):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t1 = time.perf_counter()
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    elapsed = time.perf_counter() - t1
    gen_tokens = sum(len(o["token_ids"]) for o in outputs)

    for i, (p, o) in enumerate(zip(PROMPTS, outputs)):
        print(f"\n--- Prompt {i} ({len(o['token_ids'])} tokens) ---")
        print(f"Q: {p}")
        print(f"A: {o['text']}")

    print("\n" + "=" * 84)
    print(f"Generated {gen_tokens} tokens in {elapsed:.2f}s ({gen_tokens / elapsed:.2f} tok/s aggregate)")
    print("=" * 84)


if __name__ == "__main__":
    main()
