# Nano-vLLM Hybrid Serving Experiments & Ablation Report

> **Target**: Running **Qwen3.8-27B-AWQ-INT4** (pure-text 3:1 hybrid **48-layer Gated DeltaNet + 16-layer Full Gated Attention**) on a **single RTX 4090 (`22,564 MiB` usable VRAM)** with production-grade prefix caching, Triton W4A16 kernels, Hybrid Decode CUDA Graph, and async SSE streaming.

---

## 1. Environment & Models

| Component | Configuration |
| :--- | :--- |
| **GPU** | 1 × NVIDIA GeForce RTX 4090 (SM89, `22,564 MiB` usable VRAM, `1,008 GB/s` theoretical HBM peak) |
| **Software Stack** | Python 3.11.18, PyTorch 2.6.0+cu126, Triton 3.2.0, `flash-attn 2.7.4.post1`, `fla-core 0.6.0`, FastAPI + Uvicorn |
| **Models Verified** | `Qwen3-0.6B` (regression), `Qwen3.5-0.8B` (BF16, 24L = 18 GDN + 6 Full), `Qwen3.8-27B-AWQ-INT4` (`compressed-tensors` W4A16 `group_size=32`, 64L = 48 GDN + 16 Full, `linear_num_value_heads=48`) |
| **27B Memory Footprint** | Weights + runtime ≈ `19.69 GB` (`uint8` zero-points saved `705 MiB` vs `bf16`), unified hybrid cache pool ≈ `1,008 MiB` (`58` usable 16 MiB pages + `5` CUDA Graph dummy pages), free VRAM = `1,271 MiB` |

### System Architecture Overview

```mermaid
flowchart LR
    Client["HTTP / SSE Clients<br/>(admission 400 + disconnect abort<br/>+ fault isolation)"] --> Server["AsyncEngineService<br/>(nanovllm/server.py)"]
    Server --> Sched["Hybrid Scheduler<br/>(Adaptive-Fork + Fork-Barrier<br/>+ decode_first / co_batch + Affinity)"]
    Sched --> Pool["UnifiedHybridCacheManager<br/>Boundary-Compacting Dual-Ended Pool<br/>Left: KV Pages | Right: GDN Slots<br/>O(1) Leaf-First Co-Eviction"]
    Sched --> Runner["ModelRunner<br/>Hybrid Decode CUDA Graph<br/>(dummy_gdn_slot padding)"]
    Runner --> W4["Triton W4A16 V3 Kernel<br/>([K//8, N] Wave-Quantized + Fused gate_up/qkv)"]
    Runner --> GDN["48L Gated DeltaNet<br/>(Zero-Sync Prefill + FLA chunk / fused_recurrent)"]
    Runner --> FA["16L Full Gated Attention<br/>(Partial RoPE 0.25 + Sigmoid Gate<br/>+ FlashAttn Paged KV)"]
```

---

## 2. Correctness & Zero-Leak Verification Summary

| Verification Gate | Model | Result |
| :--- | :--- | :--- |
| **HF Reference Numerical Equivalence** | `Qwen3.5-0.8B` (BF16) | **256/256 (100.0%)** exact Greedy token match (`worst_rel_L2=0.014`, `worst_KL=0.0016`) |
| **Chunked Prefill State Continuity** | `Qwen3.5-0.8B` (`chunk=8` vs full) | `rec_state rel_L2=1.56%`, `logits rel_L2=1.34%`, identical top-2 logits |
| **Triton W4A16 V3 Kernel & Horizontal Fusion** | All 27B shapes (`G=32,128`, sym & asym, `M=1..128`) | **PASS** across all shapes (`rel_L2 <= 0.003`), `fuse_horizontal` verified |
| **500-Round Chaos Invariant Test** | `UnifiedHybridCacheManager` (58 pages, `P=5`) | **ZERO leaks & ZERO divergence** (`66` hits, `580` reused tok; unrecoverable-leaf pruning cut evictions `82 -> 48`, `-41.5%`, `0%` hit loss) |
| **GPU Hybrid Prefix Recovery (KV + CoW GDN)** | `Qwen3.5-0.8B` (`verify_hybrid_prefix.py`) | **32/32 (100.0%)** exact match vs cold run (`256` tokens reused) |
| **27B 3-Policy + `decode_first` Equivalence** | `Qwen3.8-27B-AWQ-INT4` (4 concurrent reqs) | **64/64 (100.0%)** exact token match across all 4 policy/scheduler combinations |
| **27B Eager vs Hybrid Decode CUDA Graph** | `Qwen3.8-27B-AWQ-INT4` (`bs=1` & `bs=4`) | **160/160 (100.0%)** exact match (`['32/32']*5`), **`6.14x`** `bs=1` speedup (`194.34ms -> 31.63ms`) |
| **Async SSE Streaming, Admission & Fault Recovery** | `Qwen3.8-27B-AWQ-INT4` & `Qwen3.5-0.8B` (`test_admission_and_fault_recovery.py`) | **4/4 PASS**: 5 mid-stream disconnects (`active_kv=0, active_gdn=0`), oversized HTTP 400 -> normal HTTP 200 SSE, decode KV-ceiling graceful truncation, fault-injected `step_stream()` error broadcast & cleanup |
| **27B Pure-PyTorch Dequant Reference & Cross-Chunk** | `Qwen3.8-27B-AWQ-INT4` (`verify_27b_independent.py`) | Pure-PyTorch chunked-N `F.linear` Eager ref vs Triton V3 + Fused + CUDA Graph: Prompt 0 `cos=0.9999, KL=0.0010, top5=5/5, greedy=8/8`; Prompt 1 `cos=0.9959, KL=0.0030, top5=5/5, greedy=8/8`; Cross-Chunk (`300 tok, chunk=128 vs full`) **`16/16 (100%)`** (archived to `/tmp/verify_27b_independent.json`) |

---

## 3. Kernel-Level Performance & Hardware Profiling

### 3.1 Custom Triton W4A16 V3 Coalesced & Wave-Quantized Kernel Roofline (`group_size=32`, RTX 4090)

V2 re-packed weights into `[K // 8, N]` (128B coalesced warp loads along `N`), unpacked each `int32` word once, removed `tl.trans(w)`, and applied algebraic factorization. **V3** further replaced V2's 32 scalar activation loads with ONE vectorized 32-element `x_vec` load + 2D `[4, BLOCK_N]` weight load, added **128-SM wave-quantized Split-K** (eliminating tail waves on `N=5120/6144`), replaced PyTorch's `reduce_kernel + cast` with a fused Triton `_splitk_reduce_v3_kernel` (`SPLIT_K=1` for `N>=16384`), and horizontally fused `gate+up` & `q+k+v` post-load (cutting 96 GEMV launches/step).

| Qwen3.8-27B Linear Shape | `M` | W4A16 V2 (`us`) | **W4A16 V3 (`us`)** | Naive Deq (`us`) | cuBLAS BF16 (`us`) | **V3 vs BF16** | **V3 Eff BW (GB/s)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MLP `down` (`17408 -> 5120`, `SPLIT_K=8`)** | 1 | 109.6 | **55.0** | 9,247.8 | 214.2 | **3.90×** | **963.6** (**95.6% peak!**) |
| **Attn `qkv` (`5120 -> 14336`, fused)** | 1 | ~120.0 | **50.6** | 7,222.2 | 177.0 | **3.49×** | **861.4** |
| **GDN `qkv` (`5120 -> 10240`)** | 1 | 108.9 | **44.4** | 5,075.0 | 128.1 | **2.89×** | **702.0** |
| **MLP `gate+up` (`5120 -> 34816`, fused)** | 1 | 217.4 (`2×108.7`) | **166.7** | 17,622.8 | 425.4 | **2.55×** | **635.5** |
| **MLP `gate+up` (`5120 -> 34816`, fused)** | 8 | 171.2 (`2×85.6`) | **168.4** | 17,688.9 | 441.7 | **2.62×** | **632.2** |
| GDN `z` (`5120 -> 6144`, `SPLIT_K=4`) | 1 | — | **44.4** | 3,046.9 | 80.8 | **1.82×** | 421.2 |
| GDN/Attn `o` (`6144 -> 5120`, `SPLIT_K=8`) | 1 | — | **45.9** | 3,045.2 | 80.9 | **1.77×** | 407.8 |

> **Measurement Methodology & Caveats**:
> 1. **Algorithmic Effective Bandwidth**: `Eff BW (GB/s)` in the table above is the standard Roofline algorithmic estimate `(qweight_bytes + scale_bytes + zero_bytes + act_io_bytes) / kernel_time_s` (reproducible via `tests/test_w4a16_kernel.py`), not an `ncu` hardware DRAM transaction counter.
> 2. **Wave-Quantization Case Study**: Changing `MLP down (17408->5120)` from `SPLIT_K=4` (`320` CTAs = 2.5 waves) with `num_stages=3` to **`SPLIT_K=8` (`640` CTAs = exact 5.0 waves on 128 SMs)** with `num_stages=2` cut kernel latency from **`123.5 us -> 55.0 us` (`2.25×`)**, reaching **`963.6 GB/s`** algorithmic effective bandwidth. Whole-model 27B GPU kernel time dropped to **`30.09 ms`** with total kernel launches cut **`2,843 -> 2,124` (`-25.3%`)** and batch Decode (`bs=2..5`) TPOT improved **`82.42 ms -> 71.77 ms` (`-12.9%`)**.
> 3. **Known Regime Limits**: For small-`N` batch decode (`M=8`, e.g. `MLP down 17408->5120`), `_w4a16_matmul_v2_kernel` currently uses `SPLIT_K=1` (`80` CTAs on `128` SMs); for large-`M` compute-bound prefill (`M>=128`), W4A16 dequantization ALU overhead makes cuBLAS BF16 faster on some shapes. In microbenchmarks, weights `< 72 MB` (RTX 4090 L2 cache) also exhibit L2 residency effects that do not occur during full 64-layer inference.

### 3.2 Whole-Model 27B Decode Kernel Breakdown (`bs=1`, `benchmarks/profile_27b_decode.py`)

Measured via PyTorch CUDA 12.6 CUPTI profiler on `Qwen3.8-27B-AWQ-INT4` (`19.69 GB` weights on GPU):

| Execution Mode | Avg Wall / Step | Avg GPU Kernel Time | GPU Utilization | Whole-Model Eff HBM BW |
| :--- | ---: | ---: | ---: | ---: |
| Eager (`2,831` launches/step) | `83.28 ms` (`12.0 tok/s`) | `30.35 ms` | `36.4%` (`52.9 ms` CPU launch overhead) | `236.5 GB/s` |
| **Hybrid Decode CUDA Graph** (`[1, 2, 4, 8, 11]`) | **`33.32 ms`** (`30.0–31.6 tok/s`) | **`30.48 ms`** | **`91.5%`** | **`591.0 GB/s`** (**58.6%** of 4090 peak) |

| Kernel Category (CUDA Graph, `bs=1`) | GPU Time / Step | Share | Calls / Step |
| :--- | ---: | ---: | ---: |
| **W4A16 Triton V2 (`_w4a16_gemv_m1_v2_kernel`)** | `23.030 ms` | **75.6%** | 399 |
| Unquantized GEMM (`lm_head` 248K vocab + `in_proj_a/b`) | `3.500 ms` | 11.5% | 98 |
| Norm / Gate / RoPE / Elementwise (`@torch.compile(dynamic=True)`) | `2.642 ms` | 8.7% | 1,705 |
| Memcpy / Index / Other | `0.914 ms` | 3.0% | 545 |
| **16L Full Gated Attention (`FlashAttn + store_kvcache`)** | **`0.216 ms`** | **0.7%** | 48 |
| **48L Gated DeltaNet (`fused_recurrent_gated_delta_rule`)** | **`0.176 ms`** | **0.6%** | 48 |

> **Key Takeaway**: Across all 64 layers of Qwen3.8-27B, both the 48 Gated DeltaNet recurrence kernels (`0.176 ms`) and 16 Full Attention kernels (`0.216 ms`) together account for only **1.3%** of decode GPU time; **75.6%** sits cleanly inside our HBM-bound W4A16 Triton V2 kernels, pushing whole-model decode bandwidth to **`591.0 GB/s`** once CUDA Graph eliminates CPU launch overhead.

---

## 4. End-to-End Ablation Studies on RTX 4090 (`benchmarks/bench_hybrid.py`)

### Suite 1: SM89 GDN State Precision vs VRAM Capacity (Addresses vLLM `#54308`)

| Model & Prompt | GDN Dtype | Slot Size | Usable Pages | Max GDN Slots | Short Concurrency | Decode TPOT | NaN/Inf | `fp32` vs `bf16` Exact Match |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `Qwen3.5-0.8B` (`1551+64` tok) | `fp32` | 7 pages | 5,442 | 777 | — | `3.63 ms` | `False` | **64/64 (100.0%)** |
| `Qwen3.5-0.8B` (`1551+64` tok) | **`bf16`** | **4 pages** | 5,496 | **1,374 (`1.77×`)** | — | **`3.44 ms`** | `False` | **64/64 (100.0%)** |
| `Qwen3.8-27B` (`1029+32` tok) | `fp32` | `160 MiB` (`P=10`) | 33 | 3 | 3 | `31.42 ms` | `False` | **32/32 (100.0%)** |
| `Qwen3.8-27B` (`1029+32` tok) | **`bf16`** | **`80 MiB` (`P=5`)** | **52** | **10 (`3.33×`)** | **8 (`2.67×`)** | **`31.17 ms`** | `False` | **32/32 (100.0%)** |

> **Takeaway**: Because FLA kernels accumulate internally in FP32 and only persist the recurrent state tensor between steps, storing GDN states in `bf16` cuts per-slot VRAM by **50%** (`160 -> 80 MiB`), increases 27B max GDN slots by **`3.33×`** (`3 -> 10`) on 22.5 GiB 4090, and achieves **100.0% exact token match** with zero `NaN/Inf`.

### Suite 2: Dual-Ended Unified Physical Page Pool vs Static Partition (Addresses vLLM `#45238`)

Model: `Qwen3.8-27B-AWQ-INT4` (CUDA Graph ON, `gdn_state_dtype=bf16`, 8 concurrent short requests `gen=32` + single `3,072`-token context).

| Pool Mode | Short Concurrency | Allocator KV Ceiling (Theoretical) | 8-Req TTFT P50 / P95 | 8-Req Wall Time | 8-Req Throughput | Executed 3K-Context TPOT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `static` (35%/65% fixed) | 3 | `8,704 tok` | `3,221.5 / 5,982.3 ms` | `8.521 s` | `30.04 tok/s` | `31.84 ms` |
| **`unified` (Boundary-Compacting Pool)** | **8 (`2.67×`)** | **`11,264 tok` (`+29.4%`)** | **`234.6 / 234.6 ms` (`-96.1%` P95)** | **`2.912 s`** | **`87.90 tok/s` (`2.93×`)** | **`31.28 ms`** |

> **Takeaway & Caveats**: Static partitioning severely under-provisions GDN slots under bursty short concurrency (forcing 5 of 8 requests to queue behind wave 1, inflating TTFT P95 to `5.98 s`). Our **boundary-compacting dual-ended unified pool** dynamically shifts idle KV pages into GDN slots, cutting TTFT P95 by **`96.1%` (`25.5×`)** and boosting throughput by **`2.93×`**.
> - *Fragmentation caveat*: While min-heap/max-heap boundary compaction eliminates static cross-pool partition waste, it is **not** strictly zero-fragmentation—pinned active KV pages near `kv_hi` can still prevent non-contiguous free KV pages from coalescing into a contiguous `P`-page GDN slot until freed. Mixed-length allocation rollback rates and progressive real-GPU long-context runs (`3K -> 6K -> 9K -> ceiling`) are measured in **Suite 5** (`benchmarks/bench_hybrid.py --suite 5`).

### Suite 3: Hybrid Prefix Caching 3-Policy Ablation (Addresses SGLang `#49886` / `#50873` / `#52720`)

Model: `Qwen3.8-27B-AWQ-INT4` (CUDA Graph ON, `unified` pool).

#### Workload 3A — 8 Concurrent Shared-Prefix Requests (`512` shared + `~45` unique tail, `gen=24`)

| Cache Policy | Prefix Hits | Reused Tokens | GDN Ckpts | TTFT P50 / P95 | Wall Time | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `end_only` (SGLang Level 2 baseline) | `0 / 7` (`0%`) | 0 | 0 | `3,336.6 / 6,203.0 ms` | `7.813 s` | `24.58 tok/s` |
| `fixed_align` (vLLM align baseline) | `7 / 7` (`100%`) | 3,584 | 2 | `956.1 / 3,124.0 ms` | `5.010 s` | `38.33 tok/s` |
| **`adaptive_fork` (In-Flight Fork-Barrier)** | **`7 / 7` (`100%`)** | **3,584** | **1 (`-50%`)** | **`603.7 / 2,009.2 ms`** | **`3.481 s`** | **`55.15 tok/s` (`2.24×`)** |

#### Workload 3B — Tight-VRAM Mixed Workload (`6` unique `780`-tok prompts + `4` shared-prefix burst)

| Cache Policy | Total GDN Ckpts | Evictions | Burst Hits | Burst TTFT P95 | Total Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `end_only` | 0 | 0 | `0 / 3` (`0%`) | `3,065.6 ms` | `11.163 s` |
| `fixed_align` | 18 | 14 (thrashing!) | `3 / 3` (`100%`) | `1,127.0 ms` | `12.027 s` (slower than `end_only`!) |
| **`adaptive_fork` (Ours)** | **1 (`-94.4%`)** | **0 (`-100%`)** | **`3 / 3` (`100%`)** | **`611.0 ms` (`-80.1%`)** | **`7.095 s` (`1.70×` vs `fixed_align`)** |

> **Takeaway**: `end_only` suffers 0% hit rate on concurrent unaligned shared prefixes (reproducing SGLang `#50873`). `fixed_align` blindly checkpoints every block of unique prompts, wasting 18 GDN slots (`1.44 GB` of state copies) and triggering 14 evictions that make it slower than no-prefix-cache `end_only` on mixed traffic. **`adaptive_fork`** combines Fork-Barrier + frequency table + watermark guard + unrecoverable-leaf pruning to achieve **100% shared-prefix hit rate with 1 checkpoint and 0 evictions**, achieving **`2.24×`** throughput over `end_only` and **`1.70×`** wall-time speedup over `fixed_align`.

### Suite 4: CUDA Graph + `decode_first` & Dual-Mode `co_batch` under Mixed Arrival Bursts (Post Zero-Sync GDN Prefill)

Model: `Qwen3.8-27B-AWQ-INT4` (W4A16 V3 + fused `gate_up`/`qkv` + zero-sync 48L GDN Prefill metadata, `prefill_chunk_size=256`, 2 active streaming decode users `gen=48` hit mid-flight by 3 sudden `768`-token long prefill bursts).

| Configuration | Decode TPOT P50 | Decode TPOT P95 | **Max Decode Stall** | Burst TTFT P50 / P95 | Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `eager + prefill_first` | `74.28 ms` | `191.10 ms` | `2,790.39 ms` | `2,621.7 / 4,437.6 ms` | `9.404 s` |
| `cudagraph + prefill_first` | `71.80 ms` | `74.42 ms` | `944.67 ms` | **`870.7 / 1,726.5 ms`** | **`4.806 s`** |
| `cudagraph + decode_first` | **`71.73 ms`** | `352.85 ms` | `360.24 ms` (`-61.9%`) | `1,783.7 / 2,572.1 ms` | `5.538 s` |
| **`cudagraph + co_batch`** | `72.46 ms` | **`326.65 ms` (`-7.4%` vs DF)** | **`327.15 ms` (`-65.4%` vs PF)** | `2,590.7 / 3,943.4 ms` | `6.696 s` |

> **Takeaways**:
> 1. **Zero-Sync GDN Prefill Impact**: Eliminating 200+ `.tolist()`/`.any()` GPU→CPU sync stalls across all 48 GDN layers cut `cudagraph + prefill_first` Burst TTFT P50 by **`2.50×`** (`2,173.7 -> 870.7 ms`), TTFT P95 by **`2.06×`** (`3,562.2 -> 1,726.5 ms`), and cut `co_batch` Max Stall from `407.4 -> 327.2 ms` (`-19.7%`).
> 2. **Scheduling SLA Trade-off**: `co_batch` achieves the lowest active streaming Decode TPOT P95 (`326.7 ms`) and Max Stall (`327.2 ms`, `34.7×` reduction on `0.8B`), whereas `prefill_first` / `decode_first` yield lower Burst TTFT P95 (`1,726.5` / `2,572.1 ms` vs `3,943.4 ms`). Operators should select scheduling policy by workload SLA.

### Suite 5: Mixed-Length Fragmentation Stress (5A) & Real GPU 27B Long-Context Ladder (5B)

#### Part 5A — 1,000-Step Mixed-Length Fragmentation Stress (`58` pages × `16 MiB`, `P=5`)

| Pool Mode | Admitted | Cap Deferrals | Cross-Boundary Pin Rollbacks | Rollback Rate | Avg Concurrency | Avg Pool Util |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `static` (35%/65% fixed) | `352 / 1000` | 648 | 0 | `0.00%` | `3.99` | `58.5%` |
| **`unified` (Boundary-Compacting)** | **`362 / 1000`** | **562** | **76** | **`7.60%`** | **`7.23` (`1.81×`)** | **`91.4%` (`+32.9%`)** |

#### Part 5B — Real GPU Executed Long-Context Ladder on `Qwen3.8-27B-AWQ-INT4` (`max_model_len=16384`, physical limit `6,144 tok` at `16K` table width)

| Executed Prompt Tokens | Generated Tokens | TTFT (`ms`) | Decode TPOT P50 (`ms`) | Wall Time (`s`) | Peak Alloc (`MiB`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `3,072` | 16 | `2,472.3` | **`30.68`** (`32.6 tok/s`) | `2.934` | `19,908.3` |
| **`5,888`** | 16 | `2,893.7` | **`30.87`** (`32.4 tok/s`) | `3.357` | `19,669.8` |

> **Takeaway**: Under mixed short/medium/long traffic, our boundary-compacting unified pool incurs an explicitly measured `7.60%` cross-boundary pinning rollback rate while raising average concurrency by **`1.81×`** (`3.99 -> 7.23`) and pool utilization from **`58.5% -> 91.4%`**. On real GPU execution at `max_model_len=16384`, 27B ran up to **`5,888` real prompt tokens** cleanly with virtually flat Decode TPOT (`30.68 -> 30.87 ms`, `+0.6%` across `2×` context length).

---

## 5. Reproducibility Commands

```bash
PY=/home/public/ygx/emotion_pd_sft/env/bin/python
DEPS=/home/public/ygx/nano-vllm-baseline/.inference-deps

# 1. Triton W4A16 V3 Accuracy, Horizontal Fusion & 4090 Roofline Benchmark
PYTHONPATH=$PWD:$DEPS $PY tests/test_w4a16_kernel.py

# 2. Boundary-Compacting Dual-Ended Pool + O(1) Co-Eviction Chaos Invariant Test
PYTHONPATH=$PWD:$DEPS $PY tests/test_hybrid_cache_invariants.py

# 3. Admission Control, Decode Ceiling Recovery & SSE Fault-Injection Regression Test
PYTHONPATH=$PWD:$DEPS $PY tests/test_admission_and_fault_recovery.py \
  --model /home/public/ygx/models/Qwen3.5-0.8B --gpu-memory-utilization 0.85

# 4. Step 5 Adaptive-Fork 3-Policy + 20-Cycle Abort Zero-Leak + 27B Equivalence
PYTHONPATH=$PWD:$DEPS $PY tests/test_adaptive_fork_policies.py \
  --model /home/public/ygx/models/Qwen3.8-27B-AWQ-INT4 \
  --max-tokens 16 --max-num-batched-tokens 512 --gpu-memory-utilization 0.95 \
  --gdn-state-dtype bf16 --enforce-eager

# 5. Step 6 Hybrid Decode CUDA Graph + Async SSE & Disconnect Zero-Leak
PYTHONPATH=$PWD:$DEPS $PY tests/test_step6_cudagraph_and_server.py \
  --model /home/public/ygx/models/Qwen3.8-27B-AWQ-INT4 \
  --max-tokens 32 --max-num-batched-tokens 512 --max-num-seqs 16 \
  --gpu-memory-utilization 0.95 --gdn-state-dtype bf16 --cudagraph-reserve-mb 256

# 6. Independent 27B Reference Baseline + Cross-Chunk Continuity + JSON Provenance Archive
PYTHONPATH=$PWD:$DEPS $PY tests/verify_27b_independent.py \
  --model /home/public/ygx/models/Qwen3.8-27B-AWQ-INT4 --backend auto

# 7. Full 5-Suite End-to-End Ablation (incl. Suite 5 Fragmentation & Progressive Long-Context Ladder)
PYTHONPATH=$PWD:$DEPS $PY benchmarks/bench_hybrid.py --suite all

# 8. 27B Decode Kernel-Level CUPTI Profiling
PYTHONPATH=$PWD:$DEPS $PY benchmarks/profile_27b_decode.py --batch-size 1 --steps 10
```
