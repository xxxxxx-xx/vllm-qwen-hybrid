"""Regression tests for Round 1 hardening:
  1. Oversized prompt exceeding physical pool capacity -> rejected cleanly, next normal request succeeds.
  2. Prompt fits but decode hits physical KV ceiling -> graceful truncation (no scheduler AssertionError).
  3. Fault-injected step_stream() exception in AsyncEngineService -> clients receive error event (no hang),
     all resources released, stop() runs cleanup cleanly, subsequent normal request still succeeds.
  4. Optional --model real GPU + FastAPI HTTP 400 admission rejection -> normal follow-up HTTP 200.
"""

import argparse
import asyncio
import json
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.server import AsyncEngineService, create_app


def _make_small_scheduler(usable_pages: int = 8, block_size: int = 4, P: int = 5) -> Scheduler:
    Sequence.block_size = block_size
    cfg = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=64,
        prefill_chunk_size=None,
        scheduling_policy="decode_first",
        prefix_affinity_scheduling=False,
        eos=999999,
        kvcache_block_size=block_size,
        total_hybrid_pages=usable_pages,
        gdn_pages_per_slot=P,
        cache_pool_mode="unified",
        hybrid_cache_policy="end_only",
        align_checkpoint_interval=1,
        watermark_min_gdn_slots=0,
        boundary_token_ids=(),
        num_kvcache_blocks=-1,
    )
    return Scheduler(cfg)


def test_scheduler_oversized_prompt_then_normal():
    """Oversized prompt exceeding pool capacity must NOT trigger assert; next normal request must succeed."""
    # usable_pages=8, P=5 -> max single-seq KV pages = 3 (= 12 tokens)
    sched = _make_small_scheduler(usable_pages=8, block_size=4, P=5)
    mgr = sched.block_manager

    oversized = Sequence(list(range(1, 21)), SamplingParams(temperature=0.0, max_tokens=2))  # 5 KV pages > 3!
    normal = Sequence(list(range(100, 106)), SamplingParams(temperature=0.0, max_tokens=2))  # 2 KV pages <= 3!
    sched.add(oversized)
    sched.add(normal)

    terminated_all = []
    completed_ids = []
    while not sched.is_finished():
        seqs, is_p = sched.schedule()
        terminated_all.extend(sched.pop_terminated())
        if not seqs:
            continue
        _, fin = sched.postprocess(seqs, [7] * len(seqs), is_p)
        if fin:
            completed_ids.extend(s.seq_id for s in fin)
            sched.release_finished(fin)
        mgr.verify_all_invariants()

    assert len(terminated_all) == 1
    assert terminated_all[0][0].seq_id == oversized.seq_id
    assert terminated_all[0][1] == "capacity_exceeded"
    assert normal.seq_id in completed_ids
    assert normal.num_completion_tokens == 2
    assert len(mgr.allocator.used_kv_pages) - mgr.cached_kv_pages == 0
    assert len(mgr.allocator.used_gdn_slots) - mgr.cached_gdn_slots == 0
    print("[PASS] Test 1: Oversized prompt cleanly rejected ('capacity_exceeded'), next normal request succeeded!")


def test_scheduler_decode_hits_physical_kv_ceiling():
    """Prompt fits, decode runs out of KV pages -> graceful 'length' finish without assertion crash."""
    # usable_pages=7, P=5 -> max single-seq KV pages = 2 (= 8 tokens total)
    sched = _make_small_scheduler(usable_pages=7, block_size=4, P=5)
    mgr = sched.block_manager

    # Prompt of 7 tokens fits in 2 KV pages; max_tokens=10 will need a 3rd page at token #9!
    growing = Sequence(list(range(1, 8)), SamplingParams(temperature=0.0, max_tokens=10))
    sched.add(growing)

    terminated = []
    while not sched.is_finished():
        seqs, is_p = sched.schedule()
        terminated.extend(sched.pop_terminated())
        if not seqs:
            continue
        _, fin = sched.postprocess(seqs, [42] * len(seqs), is_p)
        if fin:
            sched.release_finished(fin)
        mgr.verify_all_invariants()

    assert len(terminated) == 1
    assert terminated[0][0].seq_id == growing.seq_id
    assert terminated[0][1] == "length"
    # Prompt=7 tok -> Prefill emits tok #1 (len=8, still inside page 1) -> Decode runs tok #8 & emits tok #2 (len=9)
    # -> next Decode step sees len%4==1, needs 3rd KV page (>2 page ceiling) -> gracefully terminates with 'length'!
    assert growing.num_completion_tokens == 2

    # Follow-up normal request must succeed cleanly with zero leaks.
    followup = Sequence(list(range(50, 54)), SamplingParams(temperature=0.0, max_tokens=2))
    sched.add(followup)
    while not sched.is_finished():
        seqs, is_p = sched.schedule()
        assert not sched.pop_terminated()
        _, fin = sched.postprocess(seqs, [42] * len(seqs), is_p)
        if fin:
            sched.release_finished(fin)
        mgr.verify_all_invariants()

    assert followup.num_completion_tokens == 2
    assert len(mgr.allocator.used_kv_pages) - mgr.cached_kv_pages == 0
    assert len(mgr.allocator.used_gdn_slots) - mgr.cached_gdn_slots == 0
    print("[PASS] Test 2: Decode hitting physical KV ceiling truncated gracefully + follow-up request succeeded!")


def test_sse_step_stream_fault_injection_and_recovery():
    """Fault-inject step_stream() exception: clients must receive error event (no hang) & stop() must clean up."""

    class _DummyTokenizer:
        def encode(self, text: str) -> list[int]:
            return [ord(c) for c in text] or [1]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(max(32, min(126, i))) for i in ids)

    class _FaultyEngine:
        def __init__(self):
            self.scheduler = _make_small_scheduler(usable_pages=16, block_size=4, P=5)
            self.tokenizer = _DummyTokenizer()
            self.fail_next_step = True

        def add_request(self, prompt, sp):
            if isinstance(prompt, str):
                prompt = self.tokenizer.encode(prompt)
            seq = Sequence(prompt, sp)
            self.scheduler.add(seq)
            return seq.seq_id

        def abort_request(self, seq_id: int) -> bool:
            return self.scheduler.abort(seq_id)

        def is_finished(self) -> bool:
            return self.scheduler.is_finished()

        def step_stream(self):
            if self.fail_next_step:
                self.fail_next_step = False
                raise RuntimeError("injected CUDA OOM fault")
            seqs, is_p = self.scheduler.schedule()
            term = self.scheduler.pop_terminated()
            deltas = [(s.seq_id, -1, r) for s, r in term]
            if not seqs:
                return deltas, 0
            prev = [s.num_completion_tokens for s in seqs]
            _, fin = self.scheduler.postprocess(seqs, [65] * len(seqs), is_p)
            fin_ids = {s.seq_id for s in fin}
            for s, p in zip(seqs, prev):
                if s.num_completion_tokens > p:
                    deltas.append((s.seq_id, s.last_token, "length" if s.seq_id in fin_ids else None))
            if fin:
                self.scheduler.release_finished(fin)
            return deltas, len(seqs)

        def get_cache_stats(self):
            st = self.scheduler.block_manager.stats()
            st["active_kv_pages"] = st["used_kv_pages"] - st["cached_kv_pages"]
            st["active_gdn_slots"] = st["used_gdn_slots"] - st["cached_gdn_slots"]
            st["waiting_requests"] = len(self.scheduler.waiting)
            st["running_requests"] = len(self.scheduler.running)
            return st

    async def _run():
        engine = _FaultyEngine()
        service = AsyncEngineService(engine)
        await service.start()

        sp = SamplingParams(temperature=0.0, max_tokens=4)

        async def consume(prompt: str):
            events = []
            async for ev in service.stream_request(prompt, sp):
                events.append(ev)
            return events

        # 1. Two concurrent streams hit the injected step_stream() fault -> BOTH must receive error & terminate!
        e1, e2 = await asyncio.wait_for(
            asyncio.gather(consume("hello"), consume("world")),
            timeout=2.0,
        )
        assert any(ev.error is not None and "injected CUDA OOM fault" in ev.error for ev in e1)
        assert any(ev.error is not None and "injected CUDA OOM fault" in ev.error for ev in e2)
        st_fault = service.stats()
        assert st_fault["active_streams"] == 0
        assert st_fault["waiting_requests"] == 0 and st_fault["running_requests"] == 0
        assert st_fault["active_kv_pages"] == 0 and st_fault["active_gdn_slots"] == 0
        engine.scheduler.block_manager.verify_all_invariants()

        # 2. Server loop stays alive: subsequent normal request succeeds!
        e3 = await asyncio.wait_for(consume("ok"), timeout=2.0)
        assert len(e3) == 4 and all(ev.error is None for ev in e3)

        # 3. Clean stop() does not re-raise and leaves zero leaks.
        await service.stop()
        engine.scheduler.block_manager.verify_all_invariants()

    asyncio.run(_run())
    print("[PASS] Test 3: Fault-injected step_stream() notified all SSE clients, cleaned resources, and recovered!")


def run_gpu_admission_e2e(args):
    """Real GPU admission validation + FastAPI HTTP 400 oversized -> follow-up HTTP 200 verification."""
    import httpx
    from nanovllm import LLM

    llm = LLM(
        args.model,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=512,
        max_num_seqs=16,
        gpu_memory_utilization=args.gpu_memory_utilization,
        gdn_state_dtype=args.gdn_state_dtype,
        cudagraph_reserve_mb=256,
        cache_pool_mode="unified",
        hybrid_cache_policy="adaptive_fork",
        scheduling_policy="decode_first",
        tensor_parallel_size=1,
    )
    try:
        # 1. Engine-level admission checks
        for bad_prompt, bad_max in [
            ([], 4),
            ([1] * args.max_model_len, 4),
            ([1] * (args.max_model_len - 2), 10),
        ]:
            raised = False
            try:
                llm.add_request(bad_prompt, SamplingParams(temperature=0.0, max_tokens=bad_max))
            except ValueError:
                raised = True
            assert raised, f"Expected ValueError for len={len(bad_prompt)}, max_tokens={bad_max}"

        # 2. FastAPI HTTP 400 on oversized request -> immediately followed by normal HTTP 200 SSE!
        app = create_app(llm, model_name="admission-test")

        async def _http_check():
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    huge_prompt = "token " * (args.max_model_len + 50)
                    r_bad = await client.post("/v1/completions", json={
                        "prompt": huge_prompt,
                        "max_tokens": 16,
                        "stream": True,
                    })
                    assert r_bad.status_code == 400, f"Expected HTTP 400 for oversized prompt, got {r_bad.status_code}"

                    # Immediately send a normal streaming request and confirm HTTP 200 + 0 leaks!
                    chunks = 0
                    async with client.stream("POST", "/v1/completions", json={
                        "prompt": "Explain PagedAttention in one short sentence:",
                        "max_tokens": 12,
                        "temperature": 0.0,
                        "stream": True,
                        "ignore_eos": True,
                    }) as r_ok:
                        assert r_ok.status_code == 200
                        async for line in r_ok.aiter_lines():
                            if line.startswith("data: ") and line != "data: [DONE]":
                                obj = json.loads(line[6:])
                                assert "choices" in obj
                                chunks += 1
                    assert chunks == 12
                    st = (await client.get("/stats")).json()
                    assert st["active_kv_pages"] == 0 and st["active_gdn_slots"] == 0
                    assert st["active_streams"] == 0

        asyncio.run(_http_check())
        llm.scheduler.block_manager.verify_all_invariants()
        print(f"[PASS] Test 4: Real GPU ({args.model}) HTTP 400 oversized rejection -> normal HTTP 200 SSE verified!")
    finally:
        llm.exit()


def main():
    parser = argparse.ArgumentParser(description="Verify admission control, OOM recovery, and SSE fault isolation.")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--gdn-state-dtype", type=str, default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    test_scheduler_oversized_prompt_then_normal()
    test_scheduler_decode_hits_physical_kv_ceiling()
    test_sse_step_stream_fault_injection_and_recovery()
    if args.model:
        run_gpu_admission_e2e(args)


if __name__ == "__main__":
    main()
