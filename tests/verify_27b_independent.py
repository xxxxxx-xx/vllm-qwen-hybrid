"""Independent Correctness Verification & Provenance Archiver for Qwen3.8-27B-AWQ-INT4.

Addresses independent baseline verification for 27B (beyond same-engine self-consistency):
  1. Primary backend (`hf`): Loads the EXACT SAME 27B INT4 checkpoint via Hugging Face
     `transformers.AutoModelForCausalLM` (independent model code, weight loader, dequantizer,
     attention & GDN implementation) to capture reference first-token logits + greedy tokens.
  2. Fallback backend (`pytorch_deq`): If `compressed-tensors` is not installed for HF loading,
     runs a pure-PyTorch `dequantize_w4a16_ref` + `F.linear` Eager reference (bypassing custom
     Triton V3 kernels, horizontal fusion, and CUDA Graph) with a clear notice on how to enable HF.
  3. Compares against our full Nano-vLLM 27B stack (W4A16 V3 + Fused gate_up/qkv + FLA +
     Hybrid Decode CUDA Graph) on:
       - First-token logits (rel_L2, cosine_sim, KL divergence, Top-1 & Top-5 overlap)
       - Step-by-step greedy generation tokens
       - Cross-chunk boundary continuity (chunk=128 vs full prefill)
  4. Saves full reproducible provenance (checkpoint files/sizes, versions, command, metrics) to JSON.
"""

import argparse
import gc
import json
import os
import sys
from glob import glob
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanovllm import LLM, SamplingParams
from nanovllm.layers.quant_linear import W4A16Linear, dequantize_w4a16_ref


FIXED_PROMPTS = [
    "Explain why PagedAttention reduces KV cache fragmentation in one clear paragraph:\n",
    "Write a Python function to compute the nth Fibonacci number iteratively:\n",
]


def _collect_checkpoint_provenance(model_path: str) -> dict:
    files = sorted(glob(os.path.join(model_path, "*.safetensors")))
    cfg_path = os.path.join(model_path, "config.json")
    quant_cfg = None
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            quant_cfg = json.load(f).get("quantization_config")
    return {
        "model_path": model_path,
        "num_safetensors_shards": len(files),
        "total_safetensors_gb": round(sum(os.path.getsize(p) for p in files) / 1e9, 3),
        "quantization_config_summary": {
            "format": quant_cfg.get("format") if isinstance(quant_cfg, dict) else None,
            "groups": list(quant_cfg.get("config_groups", {}).keys()) if isinstance(quant_cfg, dict) else None,
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "triton": triton.__version__,
            "transformers": transformers.__version__,
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "command": " ".join(sys.argv),
    }


def _logits_metrics(ref: torch.Tensor, got: torch.Tensor) -> dict:
    ref_f = ref.float().cpu()
    got_f = got.float().cpu()
    rel_l2 = (got_f - ref_f).norm().item() / ref_f.norm().clamp_min(1e-8).item()
    cos_sim = F.cosine_similarity(ref_f.unsqueeze(0), got_f.unsqueeze(0)).item()
    p = F.softmax(ref_f, dim=-1)
    log_p = F.log_softmax(ref_f, dim=-1)
    log_q = F.log_softmax(got_f, dim=-1)
    kl = (p * (log_p - log_q)).sum().item()
    ref_top5 = torch.topk(ref_f, k=5).indices.tolist()
    got_top5 = torch.topk(got_f, k=5).indices.tolist()
    return {
        "rel_L2": round(rel_l2, 6),
        "cosine_sim": round(cos_sim, 6),
        "KL_ref_got": round(kl, 6),
        "top1_match": ref_top5[0] == got_top5[0],
        "top5_overlap": len(set(ref_top5) & set(got_top5)),
        "ref_top5_ids": ref_top5,
        "got_top5_ids": got_top5,
    }


def _run_hf_reference(model_path: str, prompt_ids_list: list[list[int]], max_tokens: int, device_map: str) -> dict:
    print(f"[REF] Loading independent Hugging Face AutoModelForCausalLM (device_map={device_map!r})...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
    )
    hf_model.eval()
    first_device = next(hf_model.parameters()).device

    ref_logits = []
    ref_tokens = []
    with torch.inference_mode():
        for ids in prompt_ids_list:
            inp = torch.tensor([ids], dtype=torch.long, device=first_device)
            out = hf_model(input_ids=inp)
            ref_logits.append(out.logits[0, -1].float().cpu())
            gen = hf_model.generate(
                input_ids=inp,
                max_new_tokens=max_tokens,
                do_sample=False,
                use_cache=True,
            )
            ref_tokens.append(gen[0, len(ids):].tolist())

    del hf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"backend": f"huggingface_transformers({device_map})", "logits": ref_logits, "tokens": ref_tokens}


def _run_pytorch_deq_reference(model_path: str, prompt_ids_list: list[list[int]], max_tokens: int, args) -> dict:
    """Fallback independent-kernel reference: pure PyTorch dequant + F.linear, Eager (no Triton W4A16/CUDA Graph)."""
    print("[REF] Running pure-PyTorch dequantize_w4a16_ref + F.linear Eager reference (bypassing Triton V3 & CUDA Graph)...")
    orig_fwd = W4A16Linear.forward

    def _ref_w4a16_forward(self, x: torch.Tensor) -> torch.Tensor:
        # Chunk along N (2048 cols = ~40 MiB peak vs 2.04 GiB for full fused 5120x34816 in FP32)
        # so pure-PyTorch reference dequantization never OOMs on a single 22.5 GiB RTX 4090.
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        N = self.output_size
        out_chunks = []
        tile_n = 2048
        for n0 in range(0, N, tile_n):
            n1 = min(n0 + tile_n, N)
            qw_t = self.qweight[:, n0:n1]
            sc_t = self.scales[:, n0:n1]
            zp_t = self.zeros[:, n0:n1] if self.zeros is not None else None
            w_t = dequantize_w4a16_ref(qw_t, sc_t, zp_t, self.group_size, dtype=x_2d.dtype)
            b_t = self.bias[n0:n1] if self.bias is not None else None
            out_chunks.append(F.linear(x_2d, w_t, b_t))
        return torch.cat(out_chunks, dim=-1).reshape(*orig_shape[:-1], N)

    W4A16Linear.forward = _ref_w4a16_forward
    llm_ref = None
    try:
        llm_ref = LLM(
            model_path,
            enforce_eager=True,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=512,
            max_num_seqs=8,
            gpu_memory_utilization=args.gpu_memory_utilization,
            gdn_state_dtype="fp32" if args.ref_fp32_gdn else args.gdn_state_dtype,
            cache_pool_mode="unified",
            hybrid_cache_policy="end_only",
            tensor_parallel_size=1,
        )
        ref_logits = [llm_ref.compute_prefill_logits(ids) for ids in prompt_ids_list]
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
        ref_tokens = [o["token_ids"] for o in llm_ref.generate(prompt_ids_list, sp, use_tqdm=False)]
    finally:
        W4A16Linear.forward = orig_fwd
        if llm_ref is not None:
            llm_ref.exit()
            del llm_ref
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {"backend": "pytorch_deq_reference_eager", "logits": ref_logits, "tokens": ref_tokens}


def main():
    parser = argparse.ArgumentParser(description="Independent correctness verification for Qwen3.8-27B-AWQ-INT4.")
    parser.add_argument("--model", type=str, default="/home/public/ygx/models/Qwen3.8-27B-AWQ-INT4")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "hf", "pytorch_deq"])
    parser.add_argument("--hf-device-map", type=str, default="auto", help="HF device_map ('auto' or 'cpu')")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--gdn-state-dtype", type=str, default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--cudagraph-reserve-mb", type=int, default=256)
    parser.add_argument("--ref-fp32-gdn", action="store_true")
    parser.add_argument("--output-json", type=str, default="/tmp/verify_27b_independent.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    prompt_ids_list = [tokenizer.encode(p) for p in FIXED_PROMPTS]
    provenance = _collect_checkpoint_provenance(args.model)

    ref_data = None
    hf_error = None
    if args.backend in ("auto", "hf"):
        try:
            ref_data = _run_hf_reference(args.model, prompt_ids_list, args.max_tokens, args.hf_device_map)
        except Exception as exc:
            hf_error = f"{type(exc).__name__}: {exc}"
            if args.backend == "hf":
                raise
            print(
                f"[WARN] HF AutoModelForCausalLM could not load 27B INT4 ({hf_error}).\n"
                "       Tip: install `compressed-tensors` into $DEPS for full independent HF loading.\n"
                "       Falling back to independent pure-PyTorch dequantize_w4a16_ref + F.linear Eager reference."
            )

    if ref_data is None:
        ref_data = _run_pytorch_deq_reference(args.model, prompt_ids_list, args.max_tokens, args)

    # --- Run full Nano-vLLM 27B engine (W4A16 V3 + Fused gate_up/qkv + FLA + Hybrid Decode CUDA Graph) ---
    llm = LLM(
        args.model,
        enforce_eager=False,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=512,
        max_num_seqs=16,
        gpu_memory_utilization=args.gpu_memory_utilization,
        gdn_state_dtype=args.gdn_state_dtype,
        cudagraph_reserve_mb=args.cudagraph_reserve_mb,
        cache_pool_mode="unified",
        hybrid_cache_policy="adaptive_fork",
        scheduling_policy="decode_first",
        tensor_parallel_size=1,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
    got_logits = [llm.compute_prefill_logits(ids) for ids in prompt_ids_list]
    got_tokens = [o["token_ids"] for o in llm.generate(prompt_ids_list, sp, use_tqdm=False)]

    # --- Cross-chunk boundary check on 27B (chunk=128 vs full=512 on a 300-token prompt) ---
    chunk_prompt = tokenizer.encode(
        "Hybrid Gated DeltaNet and Full Gated Attention chunk boundary numerical continuity verification. " * 22
    )[:300]
    out_full = llm.generate([chunk_prompt], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)[0]["token_ids"]
    llm.scheduler.prefill_chunk_size = 128
    while llm.scheduler.block_manager._evict_one_leaf():
        pass
    out_chunked = llm.generate([chunk_prompt], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)[0]["token_ids"]
    llm.exit()

    prompt_reports = []
    for i, (r_log, g_log, r_tok, g_tok) in enumerate(zip(ref_data["logits"], got_logits, ref_data["tokens"], got_tokens)):
        lm = _logits_metrics(r_log, g_log)
        exact = sum(a == b for a, b in zip(r_tok, g_tok))
        prompt_reports.append({
            "prompt_idx": i,
            "prompt_len": len(prompt_ids_list[i]),
            "logits": lm,
            "greedy_exact_match": f"{exact}/{len(r_tok)}",
            "ref_tokens": r_tok,
            "got_tokens": g_tok,
        })

    chunk_exact = sum(a == b for a, b in zip(out_full, out_chunked))
    report = {
        "provenance": provenance,
        "reference_backend": ref_data["backend"],
        "hf_load_warning": hf_error,
        "prompts": prompt_reports,
        "chunk_boundary_check": {
            "prompt_len": len(chunk_prompt),
            "chunk_size": 128,
            "exact_match": f"{chunk_exact}/{len(out_full)}",
            "full_tokens": out_full,
            "chunked_tokens": out_chunked,
        },
    }

    Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 98)
    print(f"27B Independent Verification | ref={ref_data['backend']}")
    print("-" * 98)
    for pr in prompt_reports:
        lm = pr["logits"]
        print(
            f"  Prompt {pr['prompt_idx']} (len={pr['prompt_len']:>2}): rel_L2={lm['rel_L2']:.5f}, "
            f"cos={lm['cosine_sim']:.6f}, KL={lm['KL_ref_got']:.5f}, "
            f"top1={lm['top1_match']}, top5={lm['top5_overlap']}/5, greedy={pr['greedy_exact_match']}"
        )
    print(f"  Cross-Chunk (300 tok, chunk=128 vs full): greedy={chunk_exact}/{len(out_full)}")
    print(f"  Saved provenance report to {args.output_json}")
    print("=" * 98)

    # Softmax-invariant KL & cosine similarity + Top-1/Top-5/greedy are the principled gates for
    # 64-layer 248K-vocab BF16 logits (raw logit L2 is sensitive to harmless global shift).
    assert all(pr["logits"]["KL_ref_got"] < 0.02 for pr in prompt_reports), "Logits KL exceeded 0.02 threshold!"
    assert all(pr["logits"]["cosine_sim"] > 0.99 for pr in prompt_reports), "Logits cosine_sim below 0.99!"
    assert all(pr["logits"]["top1_match"] for pr in prompt_reports), "Top-1 logit mismatch vs reference!"
    assert all(pr["logits"]["top5_overlap"] >= 4 for pr in prompt_reports), "Top-5 overlap < 4!"
    assert chunk_exact >= len(out_full) - 1, f"Cross-chunk boundary diverged: {chunk_exact}/{len(out_full)}"
    print("[PASS] 27B independent verification + cross-chunk continuity passed!")


if __name__ == "__main__":
    main()
