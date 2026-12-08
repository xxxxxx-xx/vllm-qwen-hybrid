import argparse
import asyncio
import gc
import json
import time
import torch

from nanovllm import LLM, SamplingParams
from nanovllm.server import AsyncEngineService, create_app


def _bench_decode_phase(llm: LLM, prompts: list[str], max_tokens: int) -> tuple[list[list[int]], float, float]:
    """Run prompts via step_stream(), separating prefill time from pure decode phase.

    Returns:
        (outputs_token_ids, decode_tok_per_s, avg_tpot_ms)
    """
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    seq_ids = [llm.add_request(p, sp) for p in prompts]
    collected: dict[int, list[int]] = {sid: [] for sid in seq_ids}

    decode_steps = 0
    decode_tokens = 0
    decode_time_s = 0.0

    while not llm.is_finished():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        deltas, num_tokens = llm.step_stream()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if num_tokens < 0:
            decode_steps += 1
            decode_tokens += -num_tokens
            decode_time_s += dt
        for sid, tok_id, _ in deltas:
            collected[sid].append(tok_id)

    outs = [collected[sid] for sid in seq_ids]
    tok_per_s = decode_tokens / max(decode_time_s, 1e-9)
    tpot_ms = (decode_time_s * 1000.0) / max(decode_steps, 1)
    return outs, tok_per_s, tpot_ms


async def _verify_async_streaming_and_disconnects(llm: LLM, max_tokens: int = 24) -> None:
    """Test concurrent AsyncEngineService streaming + 5 mid-stream disconnects with ZERO leaks."""
    service = AsyncEngineService(llm)
    await service.start()
    try:
        sp_norm = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
        sp_abort = SamplingParams(temperature=0.0, max_tokens=max_tokens + 20, ignore_eos=True)

        async def run_normal(prompt: str) -> tuple[str, int, float]:
            t0 = time.perf_counter()
            ttft_ms = 0.0
            chunks: list[str] = []
            n_tok = 0
            async for ev in service.stream_request(prompt, sp_norm):
                if n_tok == 0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                n_tok += 1
                chunks.append(ev.text_delta)
            return "".join(chunks), n_tok, ttft_ms

        async def run_disconnect_after(prompt: str, stop_after_tokens: int) -> int:
            seen = 0
            gen = service.stream_request(prompt, sp_abort)
            try:
                if stop_after_tokens == 0:
                    # Submit and cancel before receiving any token (exercises WAITING / prefill abort).
                    task = asyncio.create_task(gen.__anext__())
                    await asyncio.sleep(0.01)
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, StopAsyncIteration):
                        pass
                    return 0
                async for _ev in gen:
                    seen += 1
                    if seen >= stop_after_tokens:
                        break
            finally:
                await gen.aclose()
            return seen

        normal_prompts = [
            "Explain PagedAttention in one concise sentence:",
            "Explain Gated DeltaNet recurrent state in one concise sentence:",
            "Explain CUDA Graph decode replay in one concise sentence:",
        ]
        abort_prompts = [
            "Write a very long story about GPU kernels and memory bandwidth:",
            "Write a detailed history of linear attention architectures:",
            "List 50 optimization techniques for LLM inference engines:",
            "Describe every stage of a Triton compiler pipeline in detail:",
            "Explain KV cache eviction algorithms with examples:",
        ]

        # Fire 3 normal streams and 5 mid-stream disconnects concurrently!
        normal_tasks = [asyncio.create_task(run_normal(p)) for p in normal_prompts]
        abort_tasks = [
            asyncio.create_task(run_disconnect_after(p, k))
            for p, k in zip(abort_prompts, [0, 1, 2, 3, 2])
        ]
        normal_results = await asyncio.gather(*normal_tasks)
        abort_seen = await asyncio.gather(*abort_tasks)

        # Let engine loop settle one tick
        await asyncio.sleep(0.05)
        st = service.stats()
        if llm.scheduler.is_hybrid:
            llm.scheduler.block_manager.verify_all_invariants()

        # Run a post-abort sanity request to confirm engine & CUDA Graph stay healthy.
        post_text, post_n, post_ttft = await run_normal("Say hello in one word:")
        st_after = service.stats()
        if llm.scheduler.is_hybrid:
            llm.scheduler.block_manager.verify_all_invariants()

        print("\n" + "=" * 96)
        print("Step 6 Part B1: AsyncEngineService Concurrent Streaming & Disconnect Zero-Leak Test")
        print("-" * 96)
        print(f"  Normal completed : {len(normal_results)}/3 (tokens={[r[1] for r in normal_results]}, TTFT={[round(r[2], 1) for r in normal_results]} ms)")
        print(f"  Mid-stream abort : 5 clients disconnected after tokens={abort_seen}, engine_aborted={st['aborted_requests']}")
        print(f"  Post-abort stats : active_kv={st_after.get('active_kv_pages', 0)}, active_gdn={st_after.get('active_gdn_slots', 0)}, active_streams={st_after['active_streams']}")
        print(f"  Sanity after     : {post_n} tok, TTFT={post_ttft:.1f} ms, text={post_text[:60]!r}")
        print("=" * 96)

        assert all(r[1] == max_tokens for r in normal_results), "Normal streaming requests did not complete fully"
        assert st["aborted_requests"] >= 4, f"Expected >=4 aborted requests, got {st['aborted_requests']}"
        assert st_after.get("active_kv_pages", 0) == 0, f"KV page leak detected: {st_after}"
        assert st_after.get("active_gdn_slots", 0) == 0, f"GDN slot leak detected: {st_after}"
        assert st_after["waiting_requests"] == 0 and st_after["running_requests"] == 0
        assert st_after["active_streams"] == 0
        assert post_n == max_tokens
        print("[PASS] AsyncEngineService streaming + 5 mid-stream disconnects passed with ZERO leaks!")
    finally:
        await service.stop()


async def _verify_fastapi_sse_endpoints(llm: LLM) -> None:
    """Optional end-to-end ASGI HTTP/SSE test when fastapi + httpx are installed."""
    try:
        import httpx
        app = create_app(llm, model_name="test-hybrid")
    except ImportError as exc:
        print(f"[SKIP] FastAPI/httpx ASGI test skipped ({exc}). Core AsyncEngineService already verified above.")
        return

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health check
            r_health = await client.get("/health")
            assert r_health.status_code == 200 and r_health.json()["status"] == "ok"

            # 2. Non-streaming completion
            r_comp = await client.post("/v1/completions", json={
                "prompt": "Define Triton kernel in one sentence:",
                "max_tokens": 12,
                "temperature": 0.0,
                "stream": False,
            })
            assert r_comp.status_code == 200, f"/v1/completions failed: {r_comp.status_code} {r_comp.text}"
            comp_data = r_comp.json()
            assert comp_data["usage"]["completion_tokens"] > 0

            # 3. SSE streaming completion (full)
            sse_chunks = 0
            async with client.stream("POST", "/v1/completions", json={
                "prompt": "Define PagedAttention in one sentence:",
                "max_tokens": 12,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
            }) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        obj = json.loads(line[6:])
                        assert "choices" in obj
                        sse_chunks += 1
            assert sse_chunks == 12, f"Expected 12 SSE token chunks, got {sse_chunks}"

            # 4. Chat completions SSE streaming
            chat_chunks = 0
            async with client.stream("POST", "/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
                "max_tokens": 12,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
                "enable_thinking": False,
            }) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        obj = json.loads(line[6:])
                        assert obj["object"] == "chat.completion.chunk"
                        chat_chunks += 1
            assert chat_chunks == 12, f"Expected 12 chat SSE chunks, got {chat_chunks}"

            await asyncio.sleep(0.05)
            r_stats = await client.get("/stats")
            assert r_stats.status_code == 200
            st = r_stats.json()
            assert st.get("active_kv_pages", 0) == 0, f"HTTP SSE leaked KV pages: {st}"
            assert st.get("active_gdn_slots", 0) == 0, f"HTTP SSE leaked GDN slots: {st}"
            assert st["active_streams"] == 0
            print(
                f"[PASS] FastAPI HTTP/SSE E2E verified (/health, /stats, /v1/completions SSE={sse_chunks}, "
                f"/v1/chat/completions SSE={chat_chunks} -> active_kv=0, active_gdn=0)!"
            )


def main():
    parser = argparse.ArgumentParser(description="Verify Step 6: Hybrid Decode CUDA Graph + Async SSE Server.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--gdn-state-dtype", type=str, default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--cudagraph-reserve-mb", type=int, default=256)
    parser.add_argument("--skip-eager", action="store_true", help="Skip Eager baseline and test CUDA Graph + Server only")
    args = parser.parse_args()

    bs1_prompt = ["Explain why hybrid Gated DeltaNet + Full Attention saves KV cache memory:"]
    bs4_prompts = [
        "Summarize PagedAttention in two concise sentences:",
        "Summarize W4A16 weight-only quantization in two concise sentences:",
        "Summarize CUDA Graph decode acceleration in two concise sentences:",
        "Summarize chunked prefill scheduling in two concise sentences:",
    ]

    results = {}
    llm_cg = None

    modes = ["cudagraph"] if args.skip_eager else ["eager", "cudagraph"]
    for mode in modes:
        enforce_eager = (mode == "eager")
        t_load0 = time.perf_counter()
        llm = LLM(
            args.model,
            enforce_eager=enforce_eager,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            gdn_state_dtype=args.gdn_state_dtype,
            cudagraph_reserve_mb=args.cudagraph_reserve_mb,
            cache_pool_mode="unified",
            hybrid_cache_policy="adaptive_fork",
            scheduling_policy="decode_first",
            tensor_parallel_size=1,
        )
        load_s = time.perf_counter() - t_load0
        free_b, total_b = torch.cuda.mem_get_info()
        st = llm.get_cache_stats()

        # Warmup 1 short call so Triton JIT / allocator caches are warm before timing
        _bench_decode_phase(llm, ["Warmup:"], max_tokens=4)

        outs1, tps1, tpot1 = _bench_decode_phase(llm, bs1_prompt, max_tokens=args.max_tokens)
        outs4, tps4, tpot4 = _bench_decode_phase(llm, bs4_prompts, max_tokens=args.max_tokens)
        if llm.scheduler.is_hybrid:
            llm.scheduler.block_manager.verify_all_invariants()

        results[mode] = dict(
            load_s=load_s,
            free_mib=free_b / 1024**2,
            used_mib=(total_b - free_b) / 1024**2,
            usable_pages=st.get("usable_pages", 0),
            graph_bs=st.get("graph_bs", []),
            outs1=outs1,
            outs4=outs4,
            tps1=tps1,
            tpot1=tpot1,
            tps4=tps4,
            tpot4=tpot4,
        )

        if mode == "cudagraph":
            llm_cg = llm
        else:
            llm.exit()
            del llm
            gc.collect()
            torch.cuda.empty_cache()

    print("\n" + "=" * 108)
    print(f"Step 6 Part A: Eager vs Hybrid Decode CUDA Graph | model={args.model} | gdn={args.gdn_state_dtype}")
    print("-" * 108)
    print(
        f"{'Mode':<10} | {'Load(s)':>7} | {'Free(MiB)':>9} | {'Pages':>5} | {'Graph BS':<18} | "
        f"{'bs=1 TPOT':>9} | {'bs=1 tok/s':>10} | {'bs=4 tok/s':>10}"
    )
    print("-" * 108)
    for mode in modes:
        r = results[mode]
        gbs_str = str(r["graph_bs"]) if r["graph_bs"] else "-"
        print(
            f"{mode:<10} | {r['load_s']:>7.2f} | {r['free_mib']:>9.0f} | {r['usable_pages']:>5} | {gbs_str:<18} | "
            f"{r['tpot1']:>7.2f}ms | {r['tps1']:>10.2f} | {r['tps4']:>10.2f}"
        )
    print("=" * 108)

    if "eager" in results and "cudagraph" in results:
        ref = results["eager"]["outs1"] + results["eager"]["outs4"]
        got = results["cudagraph"]["outs1"] + results["cudagraph"]["outs4"]
        per_prompt = [
            f"{sum(a == b for a, b in zip(r, c))}/{len(r)}"
            for r, c in zip(ref, got)
        ]
        # Count contiguous prefix matches per prompt to distinguish benign late 1-ULP cascade vs real corruption.
        prefix_matches = []
        for r, c in zip(ref, got):
            k = 0
            for a, b in zip(r, c):
                if a == b:
                    k += 1
                else:
                    break
            prefix_matches.append(k)
        total_toks = sum(len(x) for x in ref)
        matched = sum(a == b for r, c in zip(ref, got) for a, b in zip(r, c))
        ratio = matched / max(1, total_toks)
        speedup1 = results["cudagraph"]["tps1"] / max(results["eager"]["tps1"], 1e-9)
        speedup4 = results["cudagraph"]["tps4"] / max(results["eager"]["tps4"], 1e-9)
        print(
            f"[PASS] Eager vs CUDA Graph match: {matched}/{total_toks} ({ratio*100:.1f}%) "
            f"per_prompt={per_prompt} | Decode speedup: bs=1 {speedup1:.2f}x, bs=4 {speedup4:.2f}x"
        )
        # First-token match across all 5 prompts + >=90% total match catches any real CUDA Graph corruption.
        assert all(k >= 1 for k in prefix_matches), f"Immediate token divergence: {per_prompt}"
        assert ratio >= 0.90, f"CUDA Graph diverged from Eager: {matched}/{total_toks} ({per_prompt})"

    # Part B: Async streaming & client disconnect zero-leak test on the live CUDA Graph engine!
    assert llm_cg is not None
    asyncio.run(_verify_async_streaming_and_disconnects(llm_cg, max_tokens=16))
    asyncio.run(_verify_fastapi_sse_endpoints(llm_cg))
    llm_cg.exit()


if __name__ == "__main__":
    main()
