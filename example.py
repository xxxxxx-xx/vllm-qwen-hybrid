"""Quick-start example: running Qwen3.8-27B-AWQ-INT4 (or Qwen3.5-0.8B) on a single 24GB GPU."""

import argparse
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Run hybrid Qwen3.5 / Qwen3.8 inference.")
    parser.add_argument("--model", type=str, default="/path/to/Qwen3.8-27B-AWQ-INT4")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--gdn-state-dtype", type=str, default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--scheduling-policy", type=str, default="decode_first", choices=["prefill_first", "decode_first", "co_batch"])
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    llm = LLM(
        args.model,
        enforce_eager=args.enforce_eager,
        max_model_len=4096,
        max_num_batched_tokens=512,
        max_num_seqs=16,
        gpu_memory_utilization=0.95,
        gdn_state_dtype=args.gdn_state_dtype,
        cudagraph_reserve_mb=256,
        cache_pool_mode="unified",
        hybrid_cache_policy="adaptive_fork",
        scheduling_policy=args.scheduling_policy,
        tensor_parallel_size=1,
    )

    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    raw_prompts = [
        "Explain how Gated DeltaNet + Full Attention reduces KV cache memory in 3 bullet points.",
        "Write a concise Python function to check whether an integer is prime.",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in raw_prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for raw_p, output in zip(raw_prompts, outputs):
        print("\n" + "=" * 80)
        print(f"Prompt: {raw_p}")
        print("-" * 80)
        print(output["text"])
    llm.exit()


if __name__ == "__main__":
    main()
