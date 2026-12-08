import argparse
import gc
import sys
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from nanovllm import LLM, SamplingParams
from nanovllm.config import resolve_torch_dtype


DEFAULT_PROMPTS = [
    "Explain how PagedAttention reduces KV cache memory fragmentation in 3 concise sentences.",
    "Write a Python function to merge two sorted linked lists.",
    "用简洁的中文解释为什么大模型 Decode 阶段通常是显存带宽受限（Memory-bound）。",
    "Compute 17 * 23 + 19 step by step and give the final integer answer.",
]


def build_prompt_token_ids(tokenizer, prompts: list[str], apply_chat_template: bool) -> list[list[int]]:
    token_lists: list[list[int]] = []
    for text in prompts:
        if apply_chat_template and getattr(tokenizer, "chat_template", None):
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        else:
            token_ids = tokenizer.encode(text)
        token_lists.append(token_ids)
    return token_lists


def load_hf_model(model_path: str, dtype: torch.dtype):
    cfg = AutoConfig.from_pretrained(model_path)
    archs = getattr(cfg, "architectures", []) or []
    is_multimodal = any("ConditionalGeneration" in a or "ImageText" in a for a in archs)
    if is_multimodal:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=dtype,
            device_map="cuda",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map="cuda",
        )
    model.eval()
    return model


@torch.inference_mode()
def run_hf_reference(
    model_path: str,
    prompt_token_ids: list[list[int]],
    max_tokens: int,
    ignore_eos: bool,
    eos_token_id: int | None,
) -> tuple[list[torch.Tensor], list[list[int]]]:
    cfg = AutoConfig.from_pretrained(model_path)
    text_cfg = getattr(cfg, "text_config", cfg)
    raw_dtype = getattr(text_cfg, "dtype", None) or getattr(text_cfg, "torch_dtype", None)
    dtype = resolve_torch_dtype(raw_dtype)

    print(f"[HF] Loading reference model from {model_path} (dtype={dtype})...")
    model = load_hf_model(model_path, dtype)

    hf_logits: list[torch.Tensor] = []
    hf_completions: list[list[int]] = []

    for idx, ids in enumerate(prompt_token_ids):
        input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
        out = model(input_ids=input_ids, use_cache=False)
        hf_logits.append(out.logits[0, -1].float().cpu())

        gen_kwargs = dict(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=eos_token_id,
        )
        if ignore_eos:
            gen_kwargs["eos_token_id"] = None
        elif eos_token_id is not None:
            gen_kwargs["eos_token_id"] = eos_token_id

        gen_ids = model.generate(**gen_kwargs)[0, len(ids):].tolist()
        hf_completions.append(gen_ids)
        print(f"[HF] Prompt {idx}: prompt_len={len(ids)}, generated={len(gen_ids)} tokens")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return hf_logits, hf_completions


def run_nanovllm(
    model_path: str,
    prompt_token_ids: list[list[int]],
    max_tokens: int,
    ignore_eos: bool,
    enforce_eager: bool,
    max_model_len: int,
    max_num_batched_tokens: int,
    gpu_memory_utilization: float,
    cudagraph_reserve_mb: int,
    gdn_state_dtype: str,
    batched: bool,
) -> tuple[list[torch.Tensor], list[list[int]]]:
    mode = "Eager" if enforce_eager else "CUDA Graph"
    batch_mode = "batched" if batched else "single-seq"
    print(
        f"[Nano-vLLM] Loading model ({mode}, {batch_mode}, max_model_len={max_model_len}, "
        f"max_batched={max_num_batched_tokens}, gdn_state={gdn_state_dtype}, gpu_util={gpu_memory_utilization})..."
    )
    llm = LLM(
        model_path,
        enforce_eager=enforce_eager,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        cudagraph_reserve_mb=cudagraph_reserve_mb,
        gdn_state_dtype=gdn_state_dtype,
        tensor_parallel_size=1,
    )

    nano_logits = [llm.compute_prefill_logits(ids) for ids in prompt_token_ids]
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=ignore_eos)
    if batched:
        outputs = llm.generate(prompt_token_ids, sp, use_tqdm=False)
        nano_completions = [o["token_ids"] for o in outputs]
    else:
        nano_completions = [
            llm.generate([ids], sp, use_tqdm=False)[0]["token_ids"]
            for ids in prompt_token_ids
        ]
    return nano_logits, nano_completions


def compare_logits(hf_l: torch.Tensor, nano_l: torch.Tensor) -> dict:
    diff = (nano_l - hf_l).abs()
    max_abs = diff.max().item()
    rel_l2 = (torch.linalg.norm(nano_l - hf_l) / torch.linalg.norm(hf_l).clamp_min(1e-12)).item()
    cos_sim = F.cosine_similarity(hf_l.unsqueeze(0), nano_l.unsqueeze(0)).item()
    top1_match = int(hf_l.argmax().item() == nano_l.argmax().item())
    hf_top5 = set(hf_l.topk(5).indices.tolist())
    nano_top5 = set(nano_l.topk(5).indices.tolist())
    top5_overlap = len(hf_top5 & nano_top5) / 5.0
    p_hf = F.softmax(hf_l, dim=-1)
    log_p_hf = F.log_softmax(hf_l, dim=-1)
    log_p_nano = F.log_softmax(nano_l, dim=-1)
    kl = (p_hf * (log_p_hf - log_p_nano)).sum().clamp_min(0.0).item()
    return dict(
        max_abs=max_abs,
        rel_l2=rel_l2,
        cos_sim=cos_sim,
        top1_match=top1_match,
        top5_overlap=top5_overlap,
        kl=kl,
    )


def main():
    parser = argparse.ArgumentParser(description="Verify Nano-vLLM numerical alignment against HuggingFace transformers.")
    parser.add_argument("--model", type=str, required=True, help="Local path to model directory")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--cudagraph-reserve-mb", type=int, default=512)
    parser.add_argument("--gdn-state-dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--batched", action="store_true", help="Generate all prompts in one varlen batch")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--max-rel-l2", type=float, default=0.05)
    parser.add_argument("--max-kl", type=float, default=0.05)
    parser.add_argument("--min-token-match", type=float, default=0.95)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    prompt_token_ids = build_prompt_token_ids(tokenizer, DEFAULT_PROMPTS, args.apply_chat_template)

    hf_logits, hf_completions = run_hf_reference(
        args.model,
        prompt_token_ids,
        args.max_tokens,
        args.ignore_eos,
        tokenizer.eos_token_id,
    )
    nano_logits, nano_completions = run_nanovllm(
        args.model,
        prompt_token_ids,
        args.max_tokens,
        args.ignore_eos,
        args.enforce_eager,
        args.max_model_len,
        args.max_num_batched_tokens,
        args.gpu_memory_utilization,
        args.cudagraph_reserve_mb,
        args.gdn_state_dtype,
        args.batched,
    )

    print("\n" + "=" * 92)
    print(f"Alignment Report | model={args.model} | mode={'Eager' if args.enforce_eager else 'CUDA Graph'}")
    print("=" * 92)

    all_pass = True
    total_matched = 0
    total_tokens = 0
    worst_rel_l2 = 0.0
    worst_kl = 0.0

    for i, (hl, nl, hc, nc) in enumerate(zip(hf_logits, nano_logits, hf_completions, nano_completions)):
        m = compare_logits(hl, nl)
        worst_rel_l2 = max(worst_rel_l2, m["rel_l2"])
        worst_kl = max(worst_kl, m["kl"])

        min_len = min(len(hc), len(nc))
        max_len = max(len(hc), len(nc))
        matched = sum(1 for a, b in zip(hc[:min_len], nc[:min_len]) if a == b)
        first_diff = next((k for k in range(min_len) if hc[k] != nc[k]), None)
        if first_diff is None and len(hc) != len(nc):
            first_diff = min_len

        total_matched += matched
        total_tokens += max_len
        ratio = matched / max_len if max_len else 1.0

        print(
            f"[Prompt {i}] tokens={matched}/{max_len} ({ratio*100:.1f}%) | "
            f"rel_L2={m['rel_l2']:.5f} | max_abs={m['max_abs']:.4f} | "
            f"cos={m['cos_sim']:.6f} | KL={m['kl']:.6f} | "
            f"top1={'OK' if m['top1_match'] else 'DIFF'} | top5={m['top5_overlap']*100:.0f}%"
        )
        if first_diff is not None:
            hf_tok = hc[first_diff] if first_diff < len(hc) else None
            nano_tok = nc[first_diff] if first_diff < len(nc) else None
            print(f"    -> first divergence at step {first_diff}: HF={hf_tok} vs Nano={nano_tok}")

        if m["rel_l2"] > args.max_rel_l2 or m["kl"] > args.max_kl or ratio < args.min_token_match:
            all_pass = False

    overall_ratio = total_matched / total_tokens if total_tokens else 1.0
    print("-" * 92)
    print(
        f"Summary: exact_tokens={total_matched}/{total_tokens} ({overall_ratio*100:.1f}%) | "
        f"worst_rel_L2={worst_rel_l2:.5f} | worst_KL={worst_kl:.6f} | "
        f"status={'PASS' if all_pass else 'FAIL'}"
    )
    print("=" * 92)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
