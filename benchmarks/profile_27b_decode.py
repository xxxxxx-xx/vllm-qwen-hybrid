"""GPU Kernel-Level Profiling for Qwen3.8-27B-AWQ-INT4 Hybrid Decode on RTX 4090.

Supports:
  1. Built-in PyTorch CUPTI CUDA profiler (default, zero CUDA version mismatch issues)
     grouping exact GPU kernel self-time into W4A16 Triton / 48L GDN / 16L Full Attn / Norm / Other.
  2. NVIDIA Nsight Systems (`--nsys-only`) via cudaProfilerStart/Stop + NVTX ranges:
       /usr/local/cuda-11.8/bin/nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
         --stats=true -o /tmp/qwen27b_decode_bs1 --force-overwrite=true \
         $PY benchmarks/profile_27b_decode.py --model ... --nsys-only
"""

import argparse
import time
import torch

from nanovllm import LLM, SamplingParams


def _categorize_kernel(name: str) -> str:
    low = name.lower()
    if "w4a16" in low:
        return "W4A16 Triton V2 (MLP + QKV/O/Z)"
    if "gated_delta" in low or "delta_rule" in low or "recurrent" in low or "conv1d" in low:
        return "48L Gated DeltaNet (FLA + Conv1d)"
    if "flash" in low or "fmha" in low or "store_kvcache" in low or "kvcache" in low:
        return "16L Full Attention (FlashAttn + KV)"
    if "rms" in low or "triton_red" in low or "triton_poi" in low or "rotary" in low or "silu" in low or "sigmoid" in low or "softplus" in low or "elementwise" in low:
        return "Norm / Gate / RoPE / Elementwise"
    if "gemm" in low or "gemv" in low or "cutlass" in low or "cublas" in low or "ampere" in low or "sm80" in low or "sm89" in low:
        return "Unquantized GEMM (LM Head / a,b)"
    return "Memcpy / Index / Other"


def main():
    parser = argparse.ArgumentParser(description="Profile Qwen3.8-27B-AWQ-INT4 Hybrid Decode kernels.")
    parser.add_argument("--model", type=str, default="/home/public/ygx/models/Qwen3.8-27B-AWQ-INT4")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--gdn-state-dtype", type=str, default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--cudagraph-reserve-mb", type=int, default=256)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--nsys-only", action="store_true", help="Use cudaProfilerStart/Stop for nsys instead of torch.profiler")
    args = parser.parse_args()

    llm = LLM(
        args.model,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=max(16, args.batch_size),
        gpu_memory_utilization=args.gpu_memory_utilization,
        gdn_state_dtype=args.gdn_state_dtype,
        cudagraph_reserve_mb=args.cudagraph_reserve_mb,
        cache_pool_mode="unified",
        hybrid_cache_policy="end_only",
        scheduling_policy="decode_first",
        tensor_parallel_size=1,
    )

    # Calculate total model weight bytes on GPU for effective HBM bandwidth estimate.
    param_bytes = sum(p.numel() * p.element_size() for p in llm.model_runner.model.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in llm.model_runner.model.buffers())
    model_weight_gb = (param_bytes + buf_bytes) / 1e9

    prompts = [f"Explain GPU memory hierarchy item #{i}:" for i in range(args.batch_size)]
    sp = SamplingParams(temperature=0.0, max_tokens=args.steps + 6, ignore_eos=True)
    for p in prompts:
        llm.add_request(p, sp)

    # Drain prefill + 3 warmup decode steps OUTSIDE profiling capture.
    warmup_decodes = 0
    while not llm.is_finished() and warmup_decodes < 3:
        _, num_tokens = llm.step_stream()
        if num_tokens < 0:
            warmup_decodes += 1
    torch.cuda.synchronize()

    if args.nsys_only:
        torch.cuda.cudart().cudaProfilerStart()
        t0 = time.perf_counter()
        for step_idx in range(args.steps):
            torch.cuda.nvtx.range_push(f"decode_step_{step_idx}")
            _, num_tokens = llm.step_stream()
            assert num_tokens == -args.batch_size
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        torch.cuda.cudart().cudaProfilerStop()
        avg_ms = dt * 1000.0 / args.steps
        print(
            f"[nsys] Captured {args.steps} decode steps (bs={args.batch_size}, eager={args.enforce_eager}): "
            f"avg_step={avg_ms:.2f} ms ({args.batch_size * 1000.0 / avg_ms:.2f} tok/s), "
            f"model_weights={model_weight_gb:.2f} GB, eff_model_BW={model_weight_gb / (avg_ms / 1e3):.1f} GB/s"
        )
    else:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            t0 = time.perf_counter()
            for _ in range(args.steps):
                _, num_tokens = llm.step_stream()
                assert num_tokens == -args.batch_size
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

        avg_wall_ms = dt * 1000.0 / args.steps
        events = prof.key_averages()
        bucket_us: dict[str, float] = {}
        bucket_calls: dict[str, int] = {}
        kernel_rows: list[tuple[float, int, str]] = []
        total_cuda_us = 0.0

        for ev in events:
            # Handle both PyTorch 2.6 `device_time_total` and legacy `cuda_time_total`
            cuda_us = getattr(ev, "self_device_time_total", None)
            if cuda_us is None:
                cuda_us = getattr(ev, "self_cuda_time_total", 0.0)
            if cuda_us <= 0:
                continue
            total_cuda_us += cuda_us
            cat = _categorize_kernel(ev.key)
            bucket_us[cat] = bucket_us.get(cat, 0.0) + cuda_us
            bucket_calls[cat] = bucket_calls.get(cat, 0) + ev.count
            kernel_rows.append((cuda_us, ev.count, ev.key))

        print("\n" + "=" * 104)
        print(
            f"27B Decode Kernel Breakdown | bs={args.batch_size} | eager={args.enforce_eager} | "
            f"steps={args.steps} | avg_wall={avg_wall_ms:.2f} ms | avg_gpu={total_cuda_us / args.steps / 1e3:.2f} ms"
        )
        print(
            f"Model Weights on GPU: {model_weight_gb:.2f} GB | "
            f"Effective Whole-Model Decode HBM BW: {model_weight_gb / (avg_wall_ms / 1e3):.1f} GB/s "
            f"(RTX 4090 peak = 1008 GB/s)"
        )
        print("-" * 104)
        print(f"{'Category':<38} | {'GPU ms/step':>11} | {'Share(%)':>8} | {'Calls/step':>10}")
        print("-" * 104)
        for cat, us in sorted(bucket_us.items(), key=lambda kv: -kv[1]):
            ms_per_step = us / args.steps / 1e3
            share = (us / max(total_cuda_us, 1e-9)) * 100.0
            calls_per_step = bucket_calls[cat] / args.steps
            print(f"{cat:<38} | {ms_per_step:>11.3f} | {share:>7.1f}% | {calls_per_step:>10.1f}")
        print("-" * 104)
        print("Top-10 Individual CUDA Kernels (per decode step):")
        for us, cnt, name in sorted(kernel_rows, key=lambda x: -x[0])[:10]:
            short = name if len(name) <= 58 else name[:55] + "..."
            print(
                f"  {us / args.steps / 1e3:>7.3f} ms ({us / max(total_cuda_us, 1e-9) * 100:5.1f}%) | "
                f"{cnt / args.steps:>6.1f} calls | {short}"
            )
        print("=" * 104)

    llm.exit()


if __name__ == "__main__":
    main()
