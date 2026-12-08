"""Lightweight Async Streaming HTTP/SSE Server for Nano-vLLM (Hybrid Qwen3.5 / Qwen3.8).

Features:
  - Single-loop AsyncEngineService driving `LLMEngine.step_stream()` with zero lock contention.
  - OpenAI-compatible `/v1/completions` and `/v1/chat/completions` (SSE `stream=true` & JSON).
  - UTF-8-safe incremental BPE token decoding (no split multi-byte Chinese replacement chars).
  - Live `/stats` endpoint exposing unified hybrid cache telemetry & active/cached page counts.
  - Client disconnect -> immediate `engine.abort_request(seq_id)` zero-leak guarantee.
"""

import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

from nanovllm import LLM, SamplingParams
from nanovllm.engine.llm_engine import LLMEngine


@dataclass(slots=True)
class StreamTokenEvent:
    token_id: int
    text_delta: str
    finish_reason: str | None
    timestamp: float
    error: str | None = None


class AsyncEngineService:
    """Coroutine-safe async wrapper around LLMEngine for concurrent streaming & safe cancellation."""

    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self._queues: dict[int, asyncio.Queue[StreamTokenEvent | None]] = {}
        self._generated_ids: dict[int, list[int]] = {}
        self._prev_text: dict[int, str] = {}
        self._wake_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._loop_task: asyncio.Task | None = None

        self.total_requests = 0
        self.completed_requests = 0
        self.aborted_requests = 0
        self.failed_requests = 0
        self._last_error: str | None = None

    async def start(self) -> None:
        if self._loop_task is not None and not self._loop_task.done():
            return
        self._stop_event.clear()
        self._loop_task = asyncio.create_task(self._run_loop(), name="nanovllm-engine-loop")

    async def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        try:
            if self._loop_task is not None:
                try:
                    await self._loop_task
                except (asyncio.CancelledError, Exception):
                    pass
                finally:
                    self._loop_task = None
        finally:
            # Always clean up all remaining active streams & GPU cache pages even if _loop_task faulted.
            for seq_id in list(self._queues.keys()):
                self.abort(seq_id)

    def submit(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams,
    ) -> tuple[int, asyncio.Queue[StreamTokenEvent | None]]:
        seq_id = self.engine.add_request(prompt, sampling_params)
        q: asyncio.Queue[StreamTokenEvent | None] = asyncio.Queue()
        self._queues[seq_id] = q
        self._generated_ids[seq_id] = []
        self._prev_text[seq_id] = ""
        self.total_requests += 1
        self._wake_event.set()
        return seq_id, q

    def abort(self, seq_id: int) -> bool:
        """Immediately cancel an in-flight request (WAITING / mid-chunked / RUNNING) with zero leaks."""
        aborted = self.engine.abort_request(seq_id)
        q = self._queues.pop(seq_id, None)
        self._generated_ids.pop(seq_id, None)
        self._prev_text.pop(seq_id, None)
        if aborted:
            self.aborted_requests += 1
        if q is not None:
            q.put_nowait(None)
        return aborted

    def _decode_delta(self, seq_id: int, token_id: int, is_final: bool) -> str:
        gen_ids = self._generated_ids[seq_id]
        gen_ids.append(token_id)
        full_text = self.engine.tokenizer.decode(gen_ids, skip_special_tokens=True)
        prev = self._prev_text[seq_id]
        # Avoid flushing incomplete multi-byte UTF-8 replacement character before completion.
        if not is_final and full_text.endswith("\ufffd"):
            return ""
        delta = full_text[len(prev):]
        self._prev_text[seq_id] = full_text
        return delta

    def _fail_all_active(self, err_msg: str) -> None:
        """Broadcast error + end sentinel to every in-flight client and release all engine resources."""
        now = time.perf_counter()
        self._last_error = err_msg
        active_ids = list(self._queues.keys())
        for seq_id in active_ids:
            self.engine.abort_request(seq_id)
            q = self._queues.pop(seq_id, None)
            self._generated_ids.pop(seq_id, None)
            self._prev_text.pop(seq_id, None)
            self.failed_requests += 1
            if q is not None:
                q.put_nowait(StreamTokenEvent(-1, "", "error", now, error=err_msg))
                q.put_nowait(None)
        # Also abort any orphan sequences still sitting in scheduler queues.
        for queue in (list(self.engine.scheduler.waiting), list(self.engine.scheduler.running)):
            for seq in queue:
                self.engine.abort_request(seq.seq_id)

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self.engine.is_finished():
                self._wake_event.clear()
                if self._stop_event.is_set():
                    break
                if self.engine.is_finished():
                    await self._wake_event.wait()
                continue

            try:
                deltas, _ = self.engine.step_stream()
            except Exception as exc:
                self._fail_all_active(f"{type(exc).__name__}: {exc}")
                await asyncio.sleep(0)
                continue

            now = time.perf_counter()
            for seq_id, tok_id, finish_reason in deltas:
                q = self._queues.get(seq_id)
                if q is None:
                    continue
                is_final = finish_reason is not None
                if tok_id < 0:
                    err = "Request exceeded physical cache capacity" if finish_reason == "capacity_exceeded" else None
                    q.put_nowait(StreamTokenEvent(-1, "", finish_reason, now, error=err))
                else:
                    text_delta = self._decode_delta(seq_id, tok_id, is_final)
                    q.put_nowait(StreamTokenEvent(tok_id, text_delta, finish_reason, now))
                if is_final:
                    self._queues.pop(seq_id, None)
                    self._generated_ids.pop(seq_id, None)
                    self._prev_text.pop(seq_id, None)
                    if finish_reason == "capacity_exceeded":
                        self.failed_requests += 1
                    else:
                        self.completed_requests += 1
                    q.put_nowait(None)

            # Yield to the event loop every step so HTTP connects, /stats, and client disconnects run immediately.
            await asyncio.sleep(0)

    async def stream_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams,
        is_disconnected_fn=None,
    ) -> AsyncIterator[StreamTokenEvent]:
        """Yield StreamTokenEvent items and guarantee abort() on cancel/disconnect/exception."""
        if self._loop_task is None or self._loop_task.done():
            raise RuntimeError("Engine background loop is not running.")
        seq_id, q = self.submit(prompt, sampling_params)
        finished_normally = False
        try:
            while True:
                if is_disconnected_fn is not None and await is_disconnected_fn():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    if self._loop_task is None or self._loop_task.done():
                        raise RuntimeError(self._last_error or "Engine background loop terminated unexpectedly.")
                    continue
                if event is None:
                    finished_normally = True
                    break
                yield event
                if event.finish_reason is not None or event.error is not None:
                    finished_normally = True
                    break
        finally:
            if not finished_normally and seq_id in self._queues:
                self.abort(seq_id)

    def stats(self) -> dict[str, Any]:
        st = self.engine.get_cache_stats()
        st.update({
            "total_requests": self.total_requests,
            "completed_requests": self.completed_requests,
            "aborted_requests": self.aborted_requests,
            "failed_requests": self.failed_requests,
            "active_streams": len(self._queues),
            "last_error": self._last_error,
        })
        return st


def create_app(engine: LLMEngine, model_name: str | None = None):
    """Build a FastAPI application serving OpenAI-compatible SSE endpoints over `engine`."""
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import JSONResponse, StreamingResponse
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError(
            "FastAPI and pydantic are required for HTTP serving. Install with: "
            "pip install fastapi uvicorn pydantic"
        ) from exc

    service = AsyncEngineService(engine)
    served_model = model_name or getattr(engine.scheduler, "model_name", "nano-vllm")

    class CompletionRequest(BaseModel):
        model: str | None = None
        prompt: str
        max_tokens: int = Field(default=64, ge=1, le=8192)
        temperature: float = Field(default=0.0, ge=0.0, le=2.0)
        stream: bool = False
        ignore_eos: bool = False

    class ChatMessage(BaseModel):
        role: str
        content: str

    class ChatCompletionRequest(BaseModel):
        model: str | None = None
        messages: list[ChatMessage]
        max_tokens: int = Field(default=64, ge=1, le=8192)
        temperature: float = Field(default=0.0, ge=0.0, le=2.0)
        stream: bool = False
        ignore_eos: bool = False
        enable_thinking: bool | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await service.start()
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(title="Nano-vLLM Hybrid Serving", lifespan=lifespan)
    app.state.service = service
    app.state.engine = engine

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        return service.stats()

    def _format_chat_prompt(req: ChatCompletionRequest) -> str:
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        tokenizer = engine.tokenizer
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if req.enable_thinking is not None:
                kwargs["enable_thinking"] = req.enable_thinking
            try:
                return tokenizer.apply_chat_template(msgs, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                return tokenizer.apply_chat_template(msgs, **kwargs)
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"

    def _encode_and_validate(prompt_text: str, sp: SamplingParams) -> list[int]:
        prompt_ids = engine.tokenizer.encode(prompt_text)
        try:
            engine.validate_request(prompt_ids, sp)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return prompt_ids

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, request: Request):
        sp = SamplingParams(
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            ignore_eos=req.ignore_eos,
        )
        prompt_ids = _encode_and_validate(req.prompt, sp)
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        t0 = time.perf_counter()

        if req.stream:
            async def event_gen():
                async for ev in service.stream_request(prompt_ids, sp, request.is_disconnected):
                    if ev.error is not None:
                        yield f"data: {json.dumps({'error': {'message': ev.error}}, ensure_ascii=False)}\n\n"
                        break
                    payload = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": req.model or served_model,
                        "choices": [{
                            "index": 0,
                            "text": ev.text_delta,
                            "finish_reason": ev.finish_reason,
                        }],
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_gen(), media_type="text/event-stream")

        chunks: list[str] = []
        finish_reason = None
        first_token_t = None
        n_tokens = 0
        async for ev in service.stream_request(prompt_ids, sp, request.is_disconnected):
            if ev.error is not None:
                raise HTTPException(status_code=500, detail=ev.error)
            if ev.token_id >= 0:
                if first_token_t is None:
                    first_token_t = ev.timestamp
                n_tokens += 1
                chunks.append(ev.text_delta)
            finish_reason = ev.finish_reason

        t_end = time.perf_counter()
        ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else 0.0
        tpot_ms = (((t_end - first_token_t) * 1000.0) / max(1, n_tokens - 1)) if (first_token_t and n_tokens > 1) else 0.0
        return JSONResponse({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": req.model or served_model,
            "choices": [{
                "index": 0,
                "text": "".join(chunks),
                "finish_reason": finish_reason,
            }],
            "usage": {"completion_tokens": n_tokens},
            "metrics": {
                "ttft_ms": round(ttft_ms, 2),
                "tpot_ms": round(tpot_ms, 2),
                "total_ms": round((t_end - t0) * 1000.0, 2),
            },
        })

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        prompt = _format_chat_prompt(req)
        sp = SamplingParams(
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            ignore_eos=req.ignore_eos,
        )
        prompt_ids = _encode_and_validate(prompt, sp)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        t0 = time.perf_counter()

        if req.stream:
            async def event_gen():
                async for ev in service.stream_request(prompt_ids, sp, request.is_disconnected):
                    if ev.error is not None:
                        yield f"data: {json.dumps({'error': {'message': ev.error}}, ensure_ascii=False)}\n\n"
                        break
                    payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model or served_model,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": ev.text_delta} if ev.text_delta else {},
                            "finish_reason": ev.finish_reason,
                        }],
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_gen(), media_type="text/event-stream")

        chunks: list[str] = []
        finish_reason = None
        first_token_t = None
        n_tokens = 0
        async for ev in service.stream_request(prompt_ids, sp, request.is_disconnected):
            if ev.error is not None:
                raise HTTPException(status_code=500, detail=ev.error)
            if ev.token_id >= 0:
                if first_token_t is None:
                    first_token_t = ev.timestamp
                n_tokens += 1
                chunks.append(ev.text_delta)
            finish_reason = ev.finish_reason

        t_end = time.perf_counter()
        ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else 0.0
        tpot_ms = (((t_end - first_token_t) * 1000.0) / max(1, n_tokens - 1)) if (first_token_t and n_tokens > 1) else 0.0
        return JSONResponse({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model or served_model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "".join(chunks)},
                "finish_reason": finish_reason,
            }],
            "usage": {"completion_tokens": n_tokens},
            "metrics": {
                "ttft_ms": round(ttft_ms, 2),
                "tpot_ms": round(tpot_ms, 2),
                "total_ms": round((t_end - t0) * 1000.0, 2),
            },
        })

    return app


def main():
    parser = argparse.ArgumentParser(description="Run Nano-vLLM Async SSE HTTP Server.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--gdn-state-dtype", type=str, default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--cudagraph-reserve-mb", type=int, default=256)
    parser.add_argument("--cache-pool-mode", type=str, default="unified", choices=["unified", "static"])
    parser.add_argument("--hybrid-cache-policy", type=str, default="adaptive_fork", choices=["end_only", "fixed_align", "adaptive_fork"])
    parser.add_argument("--scheduling-policy", type=str, default="co_batch", choices=["prefill_first", "decode_first", "co_batch"])
    parser.add_argument("--prefix-affinity", action="store_true", default=True)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    import uvicorn

    engine = LLM(
        args.model,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        gdn_state_dtype=args.gdn_state_dtype,
        cudagraph_reserve_mb=args.cudagraph_reserve_mb,
        cache_pool_mode=args.cache_pool_mode,
        hybrid_cache_policy=args.hybrid_cache_policy,
        scheduling_policy=args.scheduling_policy,
        prefix_affinity_scheduling=args.prefix_affinity,
        tensor_parallel_size=1,
    )
    app = create_app(engine, model_name=args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
