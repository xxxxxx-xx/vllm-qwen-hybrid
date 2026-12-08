# vllm-qwen-hybrid

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.6%2Bcu126-ee4c2c.svg">
  <img alt="Triton" src="https://img.shields.io/badge/Triton-3.2-76b900.svg">
  <img alt="GPU" src="https://img.shields.io/badge/Target-Single%20RTX%204090%20(22.5%20GiB)-76b900.svg">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green.svg">
</p>

**A lightweight, hackable hybrid LLM serving engine** built on top of [`nano-vllm`](https://github.com/GeeeekExplorer/nano-vllm) to serve **Qwen3.5 / Qwen3.8 3:1 hybrid architectures (48-layer Gated DeltaNet + 16-layer Full Gated Attention)** at **27B W4A16 scale on a single 22.5 GiB RTX 4090**.

Instead of treating linear-attention + full-attention hybrids as an afterthought, `vllm-qwen-hybrid` co-designs the **Triton W4A16 quantization kernel**, **boundary-compacting dual-ended physical page pool**, **`Adaptive-Fork` hybrid prefix cache**, **Hybrid Decode CUDA Graph**, and **fault-isolated FastAPI SSE server** around tight 24GB single-GPU constraints—directly targeting real production pain points reported in vLLM (`#45238`, `#54308`, `#61281`, `#65973`) and SGLang (`#26796`, `#49886`, `#50873`, `#52720`).

> Full 5-suite ablation tables, CUPTI kernel breakdowns, methodology caveats, and exact reproduction commands are documented in **[EXPERIMENTS.md](EXPERIMENTS.md)**.

---

## Architecture Overview

```mermaid
flowchart LR
    Client["HTTP / SSE Clients<br/>(HTTP 400 admission + disconnect abort<br/>+ fault isolation)"] --> Server["AsyncEngineService<br/>(nanovllm/server.py)"]
    Server --> Sched["Hybrid Scheduler<br/>(Adaptive-Fork + Fork-Barrier<br/>+ prefill_first / decode_first / co_batch<br/>+ Prefix-Affinity)"]
    Sched --> Pool["UnifiedHybridCacheManager<br/>Boundary-Compacting Dual-Ended Pool<br/>Left: KV Pages (min-heap) | Right: GDN Slots (max-heap)<br/>O(1) Leaf-First Atomic Co-Eviction"]
    Sched --> Runner["ModelRunner<br/>Hybrid Decode CUDA Graph<br/>(dummy_gdn_slot padding)"]
    Runner --> W4["Triton W4A16 V3 Kernel<br/>([K//8, N] Wave-Quantized + Fused gate_up/qkv)"]
    Runner --> GDN["48L Gated DeltaNet<br/>(Zero-Sync CPU-Metadata Prefill<br/>+ FLA chunk / fused_recurrent)"]
    Runner --> FA["16L Full Gated Attention<br/>(Partial RoPE 0.25 + Sigmoid Gate<br/>+ FlashAttn Paged KV)"]
```

---

## Key Engineering Highlights

1. **Exact 3:1 Hybrid Architecture (`Qwen3.5` / `Qwen3.8`)**
   - Supports 48-layer Gated DeltaNet (`fla-core` `chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule`) + 16-layer Full Gated Attention (`Partial RoPE 0.25`, `CenteredRMSNorm`, `sigmoid` output gate, `RMSNormGated`, paged FlashAttention) with multimodal/MTP weight skipping and prefix remapping.
   - Verified **256/256 (100.0%)** greedy token match vs Hugging Face on `Qwen3.5-0.8B` (`worst_KL=0.0016`) and **16/16 (100.0%)** cross-chunk continuity (`chunk=128 vs full`) + `KL <= 0.003` vs pure-PyTorch chunked-N dequantization reference on `Qwen3.8-27B-AWQ-INT4`.
   - **Zero-Sync GDN Prefill**: Pre-computed CPU metadata tuples (`cu_seqlens`, `state_indices`, `has_initial_state`) forwarded on `Context` eliminate 200+ `.tolist()`/`.any()` GPU→CPU sync stalls across 48 GDN layers (**`2.50×`** faster 27B Burst TTFT P50).

2. **Custom Triton W4A16 V3 Coalesced & Wave-Quantized Kernel**
   - Supports both `compressed-tensors` (`pack-quantized`, `group_size=32`, asymmetric) and `AutoAWQ` checkpoints with **`uint8` zero-points** (saving **`705 MiB`** VRAM on 27B vs `bf16` zeros).
   - Repacks weights offline into `[K // 8, N]` 128B coalesced layout, uses vectorized 32-element activation loads, algebraic factorization $\sum(q-z)sx = (\sum qx - z\sum x)s$, **128-SM wave-quantized Split-K**, fused Triton Split-K reduction (`SPLIT_K=1` for `N >= 16384`), and post-load horizontal weight fusion (`gate+up`, `q+k+v`).
   - Peaks at **`963.6 GB/s`** algorithmic effective bandwidth\* (**`3.90×`** cuBLAS BF16 on `MLP down 17408->5120`, `M=1`) and cuts whole-model decode kernel launches by **`25.3%`** (`2,843 -> 2,124`).

3. **Boundary-Compacting Dual-Ended Unified Physical Page Pool + $O(1)$ Atomic Co-Eviction**
   - Allocates one flat zero-copy `uint8` GPU pool shared between left-growing Full KV pages (`16 MiB/block`, min-heap) and right-growing GDN State slots (`80 MiB/slot` in `bf16`, max-heap), eliminating static cross-pool split waste (**vLLM `#45238`/`#61281`**).
   - Maintains an `OrderedDict` of cold leaves (`ref_count == 0 and not children`) for strict $O(1)$ atomic KV+GDN eviction (**SGLang `#26796`**), pin-first self-eviction protection, and bottom-up pruning of unrecoverable KV-only cold leaves (cutting 500-round chaos evictions by **`41.5%`** with `0%` hit loss).

4. **`Adaptive-Fork` Hybrid Prefix Caching & Workload-Selectable Scheduling**
   - Combines **in-flight peer prefix detection + Fork-Barrier** (solves **SGLang `#50873`** 0% concurrent hit rate), bounded CPU LRU frequency table, `</think>` semantic boundary hints (solves **SGLang `#52720`**), and GDN watermark protection.
   - Supports three selectable scheduling modes (`prefill_first`, interleaved `decode_first`, and dual-mode `co_batch` mixing Prefill+Decode in Eager while pure Decode replays Full CUDA Graph) plus anti-starvation **Prefix-Affinity** queue ordering.

5. **Hybrid Decode CUDA Graph & Production-Hardened Async SSE Serving**
   - Caps Decode CUDA Graph capture to reachable `max_gdn_slots` (`[1, 2, 4, 8, 11]` on 27B 4090) with dedicated rightmost `dummy_gdn_slot` padding and `@torch.compile(dynamic=True)` on RMSNorm/SwiGLU (**`6.14×`** `bs=1` speedup, **`160/160 (100.0%)`** exact match vs Eager).
   - Single-event-loop FastAPI/SSE server (`nanovllm/server.py`) with UTF-8-safe incremental BPE decoding, strict HTTP `400` admission control, decode KV-ceiling graceful truncation, fault-isolated `step_stream()` error broadcasting, guaranteed `stop()` cleanup, and zero-leak client-disconnect `abort()`.

---

## Verified Headline Results (Single RTX 4090, `22,564 MiB` Usable VRAM)

| Benchmark / Ablation (`Qwen3.8-27B-AWQ-INT4`) | Baseline | Ours | Improvement |
| :--- | :--- | :--- | :--- |
| **W4A16 V3 Kernel (`MLP down`, `M=1`, `G=32`)** | `214.2 us` (cuBLAS BF16) | **`55.0 us`** (`963.6 GB/s`\* alg. BW) | **`3.90×`** vs BF16 (`168×` vs Naive) |
| **Hybrid Decode CUDA Graph (`bs=1`, `160/160` exact)** | `194.34 ms` (`5.15 tok/s`) | **`31.63 ms`** (`31.61 tok/s`) | **`6.14×`** (GPU util `36.4% -> 91.5%`) |
| **GDN State Dtype (`bf16` vs `fp32`, `32/32` exact)** | `3` max slots (`160 MiB/slot`) | **`10` max slots** (`80 MiB/slot`) | **`3.33×`** slot capacity (`0` NaN/Inf) |
| **Dual-Ended Pool vs Static (8 short reqs)** | TTFT P95 `5,982 ms`, `30.0 tok/s` | **TTFT P95 `234.6 ms`**, **`87.9 tok/s`** | **`-96.1%`** TTFT P95, **`2.93×`** tok/s |
| **Mixed-Length Pool Util (1,000 steps, 58 pages)** | `static`: `3.99` conc, `58.5%` util | **`unified`**: **`7.23` conc, `91.4%` util** (`7.6%` pin rollback\*\*) | **`1.81×`** avg conc, **`+32.9%`** util |
| **Prefix Cache: 8 Concurrent Shared (`512` tok)** | `end_only`: `0%` hit, `24.6 tok/s` | **`adaptive_fork`**: `7/7` hit, `1` ckpt, **`55.2 tok/s`** | **`2.24×`** vs `end_only`, **`1.44×`** vs `fixed_align` |
| **Prefix Cache: Tight-VRAM Mixed (6 uniq + 4 shared)** | `fixed_align`: `18` ckpts, `14` evict, `12.03 s` | **`adaptive_fork`**: **`1` ckpt, `0` evict, `7.10 s`** | **`-94.4%`** ckpts, **`1.70×`** faster |
| **Zero-Sync 48L GDN Prefill (Suite 4 `prefill_first`)** | Burst TTFT P50 `2,174 ms`, P95 `3,562 ms` | **TTFT P50 `871 ms`, P95 `1,727 ms`** | **`2.50×`** P50 / **`2.06×`** P95 TTFT |
| **Burst Scheduling (`Max Decode Stall` / TPOT P95)** | `prefill_first`: `945 ms` Max Stall | **`co_batch`: `327 ms`** / `decode_first`: `360 ms` | **`2.89×`** lower Max Stall\*\*\* |

> \* Algorithmic effective bandwidth = `(weight_bytes + activation_bytes) / kernel_time`, not an `ncu` hardware DRAM counter.
> \*\* Our boundary-compacting dual-ended pool eliminates static cross-pool waste and mitigates—rather than strictly eliminates—cross-boundary pinning fragmentation (`7.60%` measured rollback rate under heavy 1,000-step mixed-length churn).
> \*\*\* Workload SLA trade-off: `co_batch` minimizes streaming Decode TPOT P95 (`326.7 ms`) & Max Stall (`327.2 ms`), whereas `prefill_first` / `decode_first` yield lower Burst TTFT P95 (`1,726.5` / `2,572.1 ms` vs `3,943.4 ms`). Choose by workload SLA.

---

## Repository Structure

```text
vllm-qwen-hybrid/
├── nanovllm/
│   ├── config.py                     # Hybrid GDN/KV, quantization, cache & scheduler config
│   ├── sampling_params.py            # Branchless greedy/temperature sampling parameters
│   ├── server.py                     # AsyncEngineService + FastAPI SSE (/v1/completions, /v1/chat/completions, /stats)
│   ├── engine/
│   │   ├── hybrid_cache_manager.py   # DualEndedPageAllocator + UnifiedHybridCacheManager (Adaptive-Fork, O(1) Co-eviction)
│   │   ├── scheduler.py              # prefill_first / decode_first / co_batch, Fork-Barrier, Prefix-Affinity, abort()
│   │   ├── model_runner.py           # Zero-copy unified_pool views, Hybrid Decode CUDA Graph, CoW GDN copy
│   │   ├── llm_engine.py             # Request admission validation, step() / step_stream(), live telemetry
│   │   └── sequence.py / block_manager.py
│   ├── layers/
│   │   ├── quant_linear.py           # Triton W4A16 V3 coalesced & wave-quantized kernels + horizontal weight fusion
│   │   ├── gated_deltanet.py         # 48L Gated DeltaNet (zero-sync prefill, mixed co-batch split, CUDA-Graph decode)
│   │   ├── attention.py              # Stride-aware store_kvcache_kernel + paged FlashAttention
│   │   ├── layernorm.py              # CenteredRMSNorm (@torch.compile(dynamic=True)) & RMSNormGated
│   │   └── rotary_embedding.py       # Partial RoPE (partial_rotary_factor=0.25)
│   ├── models/
│   │   ├── qwen3_5.py                # Qwen3.5 / Qwen3.8 3:1 hybrid architecture + post-load gate_up/qkv fusion
│   │   └── qwen3.py / __init__.py
│   └── utils/
│       ├── context.py                # Forward context (incl. mixed co-batch & zero-sync CPU GDN metadata)
│       └── loader.py                 # Safetensors loader with skip/remap & W4A16 routing
├── benchmarks/
│   ├── bench_hybrid.py               # 5-suite end-to-end ablation (precision, unified pool, 3-policy, scheduling, fragmentation/long-ctx)
│   └── profile_27b_decode.py         # Whole-model 27B CUPTI kernel breakdown & effective HBM BW profiler
├── tests/
│   ├── test_w4a16_kernel.py          # W4A16 V3 numerical accuracy, horizontal fusion & 4090 Roofline benchmark
│   ├── test_hybrid_cache_invariants.py     # Dual-ended capacity & 500-round chaos zero-leak test
│   ├── test_adaptive_fork_policies.py      # 3-policy logic & real-GPU equivalence + 20-cycle abort() stress test
│   ├── test_cobatch_and_affinity.py        # Co-Batching & Prefix-Affinity logic + real-GPU equivalence
│   ├── test_step6_cudagraph_and_server.py  # Eager vs CUDA Graph + 5-client mid-stream disconnect zero-leak
│   ├── test_admission_and_fault_recovery.py # Admission HTTP 400, decode ceiling truncation & SSE fault injection
│   ├── verify_hf.py                  # Qwen3-0.6B / Qwen3.5-0.8B vs Hugging Face reference verification
│   ├── verify_hybrid_prefix.py       # Real-GPU KV + CoW GDN prefix recovery verification
│   ├── verify_27b_independent.py     # 27B independent reference baseline + cross-chunk continuity + JSON provenance
│   └── smoke_27b.py                  # Single-4090 Qwen3.8-27B smoke test
├── example.py                        # Minimal Qwen3.8-27B quick-start script
├── EXPERIMENTS.md                    # Complete ablation tables, CUPTI breakdown & reproduction commands
└── pyproject.toml
```

---

## Installation

Tested on **Linux x86\_64**, **CUDA 12.6**, **Python 3.11**, and **NVIDIA RTX 4090 (SM89)**:

```bash
git clone https://github.com/xxxxxx-xx/vllm-qwen-hybrid.git
cd vllm-qwen-hybrid

# Core dependencies
pip install torch>=2.6.0 triton>=3.2.0 transformers>=5.0.0 safetensors xxhash einops tqdm

# Attention & Gated DeltaNet kernels
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install fla-core==0.6.0 --no-deps

# Online FastAPI SSE server & tests
pip install fastapi uvicorn pydantic httpx
```

Download the 27B W4A16 checkpoint (`cyankiwi/Qwen3.8-27B-AWQ-INT4`):

```bash
modelscope download --model cyankiwi/Qwen3.8-27B-AWQ-INT4 --local_dir /path/to/Qwen3.8-27B-AWQ-INT4
```

---

## Quick Start

### 1. Offline Inference (`example.py`)

```bash
python example.py --model /path/to/Qwen3.8-27B-AWQ-INT4 --max-tokens 128
```

### 2. Online OpenAI-Compatible FastAPI SSE Server

```bash
python -m nanovllm.server \
  --model /path/to/Qwen3.8-27B-AWQ-INT4 \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.95 --gdn-state-dtype bf16 \
  --cudagraph-reserve-mb 256 --hybrid-cache-policy adaptive_fork \
  --scheduling-policy decode_first
```

Stream completions or inspect live hybrid cache pool stats:

```bash
curl -N http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain PagedAttention in two sentences:", "max_tokens": 64, "stream": true}'

curl http://localhost:8000/stats
```

---

## Acknowledgements

Built upon the clean foundation of [`GeeeekExplorer/nano-vllm`](https://github.com/GeeeekExplorer/nano-vllm), with linear-attention kernels powered by [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) (`fla-core`) and paged full-attention powered by [`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention).
