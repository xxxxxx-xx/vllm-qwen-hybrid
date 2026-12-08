import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.config = config
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        if not hasattr(self, "model_runner") or self.model_runner is None:
            return
        atexit.unregister(self.exit)
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()
        self.ps.clear()

    def max_single_request_tokens(self) -> int:
        """Maximum total tokens (prompt + completion) a single request can physically occupy."""
        block_size = self.config.kvcache_block_size
        if self.scheduler.is_hybrid:
            alloc = self.scheduler.block_manager.allocator
            max_kv_pages = alloc.static_kv_limit if alloc.mode == "static" else (alloc.usable_pages - alloc.P)
        else:
            max_kv_pages = len(self.scheduler.block_manager.blocks)
        return min(self.config.max_model_len, max_kv_pages * block_size)

    def validate_request(self, prompt: list[int], sampling_params: SamplingParams) -> None:
        """Fail fast at admission before an un-runnable request can enter Scheduler queues."""
        prompt_len = len(prompt)
        if prompt_len <= 0:
            raise ValueError("Prompt must contain at least 1 token.")
        if sampling_params.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {sampling_params.max_tokens}.")
        if prompt_len >= self.config.max_model_len:
            raise ValueError(
                f"Prompt length ({prompt_len}) must be strictly less than max_model_len ({self.config.max_model_len})."
            )
        total_len = prompt_len + sampling_params.max_tokens
        if total_len > self.config.max_model_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_tokens ({sampling_params.max_tokens}) = {total_len} "
                f"exceeds max_model_len ({self.config.max_model_len})."
            )
        max_phys_tokens = self.max_single_request_tokens()
        block_size = self.config.kvcache_block_size
        need_blocks = (total_len + block_size - 1) // block_size
        max_blocks = max_phys_tokens // block_size
        if need_blocks > max_blocks:
            raise ValueError(
                f"Request requires {need_blocks} KV pages ({total_len} tokens), exceeding single-sequence "
                f"physical cache pool capacity of {max_blocks} pages ({max_phys_tokens} tokens)."
            )

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> int:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        self.validate_request(prompt, sampling_params)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def abort_request(self, seq_id: int) -> bool:
        return self.scheduler.abort(seq_id)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        terminated = self.scheduler.pop_terminated()
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq, _ in terminated]
        if not seqs:
            return outputs, 0
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        gdn_copies, finished_seqs = self.scheduler.postprocess(seqs, token_ids, is_prefill)
        if gdn_copies:
            self.model_runner.call("copy_gdn_states", gdn_copies)
        if finished_seqs:
            self.scheduler.release_finished(finished_seqs)
        outputs.extend((seq.seq_id, seq.completion_token_ids) for seq in finished_seqs)
        return outputs, num_tokens

    def step_stream(self):
        """Run one scheduler step and return per-sequence token deltas for low-latency SSE streaming.

        Returns:
            deltas: list of (seq_id, new_token_id_or_-1, finish_reason_or_None)
            num_tokens: >0 for prefill tokens processed, <0 for decode batch size, 0 if only rejections
        """
        seqs, is_prefill = self.scheduler.schedule()
        terminated = self.scheduler.pop_terminated()
        deltas: list[tuple[int, int, str | None]] = [
            (seq.seq_id, -1, reason) for seq, reason in terminated
        ]
        if not seqs:
            return deltas, 0
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        prev_comp_lens = [seq.num_completion_tokens for seq in seqs]
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        gdn_copies, finished_seqs = self.scheduler.postprocess(seqs, token_ids, is_prefill)
        if gdn_copies:
            self.model_runner.call("copy_gdn_states", gdn_copies)
        finished_ids = {seq.seq_id for seq in finished_seqs}
        for seq, prev_len in zip(seqs, prev_comp_lens):
            if seq.num_completion_tokens > prev_len:
                new_tok = seq.last_token
                finish_reason = None
                if seq.seq_id in finished_ids:
                    if not seq.ignore_eos and new_tok == self.scheduler.eos:
                        finish_reason = "stop"
                    else:
                        finish_reason = "length"
                deltas.append((seq.seq_id, new_tok, finish_reason))
        if finished_seqs:
            self.scheduler.release_finished(finished_seqs)
        return deltas, num_tokens

    def get_cache_stats(self) -> dict:
        """Return live scheduler + hybrid cache pool telemetry for /stats and zero-leak checks."""
        base = {
            "waiting_requests": len(self.scheduler.waiting),
            "running_requests": len(self.scheduler.running),
            "enforce_eager": self.model_runner.enforce_eager,
            "graph_bs": list(getattr(self.model_runner, "graph_bs", [])),
        }
        if self.scheduler.is_hybrid:
            st = self.scheduler.block_manager.stats()
            st["active_kv_pages"] = st["used_kv_pages"] - st["cached_kv_pages"]
            st["active_gdn_slots"] = st["used_gdn_slots"] - st["cached_gdn_slots"]
            base.update(st)
        else:
            bm = self.scheduler.block_manager
            base.update({
                "pool_mode": "kv_only",
                "used_kv_pages": len(bm.used_block_ids),
                "free_kv_pages": len(bm.free_block_ids),
            })
        return base

    def is_finished(self):
        return self.scheduler.is_finished()

    def compute_prefill_logits(self, prompt: str | list[int]):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        return self.model_runner.call("forward_prefill_logits", prompt)

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
