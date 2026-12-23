"""vLLM V1 ``AsyncLLM`` adapter matching Goldsplit's engine worker, streaming, and teacher contracts.

Translates Goldsplit's SGLang-shaped engine options into ``AsyncEngineArgs`` while
passing native vLLM Kimi K3.1 / V1 options through untouched. Exposes the exact
surface consumed by ``goldsplit.eval.engine_worker``, ``goldsplit.eval.oci_request_loop``,
``goldsplit.eval.phase_latency``, and ``goldsplit.eval.oci_session_worker``:
``.loop``, ``.tokenizer_manager`` (``.tokenizer`` and ``async flush_cache()``),
``async_generate(...)``, sync ``generate(...)``, and ``shutdown()``.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import os
import time
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from goldsplit.seams import SEEDED_SAMPLING_ENV

# Worker plumbing with no engine effect. Every other key reaches AsyncEngineArgs, which refuses
# an SGLang-only option loudly instead of booting a different engine than the sealed one.
_PLUMBING_KWARGS = frozenset({"custom_sigquit_handler", "log_level"})

# One-to-one SGLang -> vLLM AsyncEngineArgs renames (native vLLM key wins if both set).
_SGLANG_TO_VLLM_RENAMES: tuple[tuple[str, str], ...] = (
    ("model_path", "model"),
    ("tp_size", "tensor_parallel_size"),
    ("dp_size", "data_parallel_size"),
    ("mem_fraction_static", "gpu_memory_utilization"),
    ("disable_cuda_graph", "enforce_eager"),
    ("max_running_requests", "max_num_seqs"),
    ("context_length", "max_model_len"),
    ("page_size", "block_size"),
    ("dcp_size", "decode_context_parallel_size"),
    ("random_seed", "seed"),
    ("moe_runner_backend", "moe_backend"),
)

_CUDAGRAPH_COMPILATION_KEYS = frozenset({
    "cudagraph_capture_sizes",
    "cudagraph_copy_inputs",
    "cudagraph_decoder_replay",
    "cudagraph_mm_encoder",
    "cudagraph_mode",
    "cudagraph_num_of_warmups",
    "cudagraph_specialize_lora",
    "decode_cudagraph_capture_request_sizes",
    "decoder_replay_cudagraph_capture_sizes",
    "full_cuda_graph",
    "max_cudagraph_capture_size",
    "max_decode_cudagraph_capture_requests",
    "max_decode_cudagraph_capture_tokens",
    "max_prefill_cudagraph_capture_tokens",
    "prefill_cudagraph_capture_token_sizes",
    "use_breakable_cudagraph",
})


def eager_audit_vllm_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Force eager mode on vLLM kwargs without triggering Kimi K3.1 specialized-decode conflicts.

    ``specialized_decode/runtime/__init__.py`` raises ``ValueError`` when
    ``additional_config["decode_backend"] == "latency_specialized"`` is paired
    with ``enforce_eager=True`` (no FULL decode CUDA graphs). Strip
    ``decode_backend`` and CUDA-graph capture keys from ``compilation_config``
    so untimed eager Audit A and graph-off Pristine T start cleanly.
    """
    kwargs["enforce_eager"] = True
    kwargs["disable_cuda_graph"] = True
    for key, drop in (("additional_config", {"decode_backend"}), ("compilation_config", _CUDAGRAPH_COMPILATION_KEYS)):
        if isinstance(kwargs.get(key), Mapping):
            kwargs[key] = {k: v for k, v in kwargs[key].items() if k not in drop}
            if not kwargs[key]:
                del kwargs[key]
    kwargs.pop("cudagraph_capture_sizes", None)
    kwargs.pop("max_cudagraph_capture_size", None)
    return kwargs


def translate_engine_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Translate Goldsplit/SGLang engine kwargs into native vLLM ``AsyncEngineArgs`` kwargs."""
    raw = dict(kwargs)
    out: dict[str, Any] = {}

    for src, dst in _SGLANG_TO_VLLM_RENAMES:
        if src in raw and dst not in raw:
            val = raw[src]
            if val is not None:
                out[dst] = val

    if "max_num_batched_tokens" not in raw:
        batched = raw.get("chunked_prefill_size")
        if batched is None:
            batched = raw.get("max_prefill_tokens")
        if batched is not None:
            out["max_num_batched_tokens"] = int(batched)

    if "ep_size" in raw and "enable_expert_parallel" not in raw:
        if int(raw["ep_size"] or 0) > 1:
            out["enable_expert_parallel"] = True

    if "disable_radix_cache" in raw and "enable_prefix_caching" not in raw:
        out["enable_prefix_caching"] = not bool(raw["disable_radix_cache"])

    renamed_sources = {src for src, _ in _SGLANG_TO_VLLM_RENAMES} | {
        "chunked_prefill_size",
        "max_prefill_tokens",
        "ep_size",
        "disable_radix_cache",
    }

    for key, value in raw.items():
        if key in _PLUMBING_KWARGS or key in renamed_sources:
            continue
        if key == "attention_backend" and isinstance(value, str) and value != value.upper():
            # vLLM names backends in upper case (FLASH_ATTN); a lower-case name is SGLang's.
            raise ValueError(f"attention_backend {value!r} is an SGLang backend name, not vLLM's")
        if value is not None:
            out[key] = value

    return out


def _coerce_structured_vllm_configs(vllm_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Construct vLLM config dataclasses from plain JSON dicts before ``AsyncEngineArgs``."""
    coerced = dict(vllm_kwargs)
    if isinstance(coerced.get("compilation_config"), Mapping):
        from vllm.config.compilation import CompilationConfig

        coerced["compilation_config"] = CompilationConfig(**coerced["compilation_config"])
    if isinstance(coerced.get("attention_config"), Mapping):
        from vllm.config.attention import AttentionConfig

        coerced["attention_config"] = AttentionConfig(**coerced["attention_config"])
    if isinstance(coerced.get("kv_transfer_config"), Mapping):
        from vllm.config.kv_transfer import KVTransferConfig

        coerced["kv_transfer_config"] = KVTransferConfig(**coerced["kv_transfer_config"])
    if isinstance(coerced.get("override_generation_config"), Mapping):
        # Sealed float-free (decimal strings); vLLM wants numbers, while non-numeric HF strings stay strings.
        gen_cfg: dict[str, Any] = {}
        for key, value in coerced["override_generation_config"].items():
            if isinstance(value, str):
                try:
                    parsed = int(value) if key == "top_k" else float(value)
                except ValueError:
                    gen_cfg[key] = value
                else:
                    if not math.isfinite(parsed):
                        raise ValueError(f"override_generation_config[{key!r}] must be finite, got {value!r}")
                    gen_cfg[key] = parsed
            else:
                gen_cfg[key] = value
        coerced["override_generation_config"] = gen_cfg
    return coerced


def _extract_output_top_logprobs(
    logprobs: Any, top_k: int
) -> list[list[tuple[float, int]]]:
    """Project vLLM's flat ``CompletionOutput.logprobs`` (every logprob request sets ``flat_logprobs``) onto
    ``[(logprob, token_id), ...]`` per position."""
    if not logprobs or top_k <= 0:
        return []
    starts = logprobs.start_indices
    ends = logprobs.end_indices
    tids = logprobs.token_ids
    lps = logprobs.logprobs
    rows: list[list[tuple[float, int]]] = []
    for pos in range(len(logprobs)):
        begin, end = int(starts[pos]), int(ends[pos])
        if begin >= end:
            rows.append([])
            continue
        # Column 0 is the sampled token; columns 1..top_k are the top-k alternatives.
        topk_start = begin + 1 if end - begin > 1 else begin
        rows.append(
            [(float(lps[j]), int(tids[j])) for j in range(topk_start, min(end, topk_start + top_k))]
        )
    return rows


def _extract_prompt_logprobs(
    prompt_logprobs: Any, want_top: int
) -> tuple[list[list[Any]], list[list[list[Any]]]]:
    """Project vLLM's flat ``RequestOutput.prompt_logprobs`` (the teacher sets ``flat_logprobs``) into Goldsplit
    teacher format.

    Returns ``(input_token_logprobs, input_top_logprobs)`` for every scored
    prompt position (positions after ``prompt_logprob_start``).
    """
    targets: list[list[Any]] = []
    tops: list[list[list[Any]]] = []
    if prompt_logprobs is None:
        return targets, tops
    starts = prompt_logprobs.start_indices
    ends = prompt_logprobs.end_indices
    tids = prompt_logprobs.token_ids
    lps = prompt_logprobs.logprobs
    for pos in range(len(prompt_logprobs)):
        begin, end = int(starts[pos]), int(ends[pos])
        if begin >= end:
            continue
        targets.append([float(lps[begin]), int(tids[begin]), None])
        tops.append([[float(lps[j]), int(tids[j]), None] for j in range(begin + 1, min(end, begin + 1 + want_top))])
    return targets, tops


def _extract_support_logprobs(
    scores: Any, support: list[int], expected_rows: int
) -> list[list[list[Any]]]:
    """Project vLLM ``prompt_token_id_logprobs`` array onto Goldsplit's ``input_token_ids_logprobs``."""
    if not support:
        return [[] for _ in range(expected_rows)]
    if scores is None:
        raise RuntimeError("vLLM omitted prompt_token_id_logprobs for requested support tokens")
    rows = scores.tolist() if hasattr(scores, "tolist") else list(scores)
    return [
        [[float(val), int(tid), None] for tid, val in zip(support, row, strict=True)]
        for row in rows
    ]


class VllmTokenizerManager:
    """Expose Goldsplit's ``.tokenizer`` and ``async flush_cache()`` contract over ``AsyncLLM``."""

    def __init__(self, engine: Any, tokenizer: Any = None) -> None:
        self._engine = engine
        self._tokenizer = tokenizer

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            getter = getattr(self._engine, "get_tokenizer", None)
            if callable(getter):
                self._tokenizer = getter()
            else:
                self._tokenizer = getattr(self._engine, "tokenizer", None)
        return self._tokenizer

    async def flush_cache(self, *, timeout_s: float = 5.0, interval_s: float = 0.05) -> SimpleNamespace:
        # The host KV offload tier is a prefix cache too; a flush that leaves it warm is no flush.
        # Async offload connectors (e.g. SimpleCPUOffloadConnector) can transiently refuse a reset
        # while trailing GPU->CPU stores drain, so retry briefly before failing loudly.
        deadline = time.monotonic() + timeout_s
        while True:
            ok = bool(await self._engine.reset_prefix_cache(reset_connector=True))
            if ok or time.monotonic() >= deadline:
                return SimpleNamespace(success=ok)
            await asyncio.sleep(interval_s)


class VllmEngineAdapter:
    """Adapt vLLM V1 ``AsyncLLM`` to Goldsplit's engine worker and reference contracts."""

    def __init__(
        self,
        engine: Any,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        owns_loop: bool = False,
        tokenizer: Any = None,
        sampling_params_cls: Any = None,
        tokens_prompt_cls: Any = None,
        output_kind_cumulative: Any = None,
    ) -> None:
        self._engine = engine
        self._owns_loop = owns_loop or loop is None
        self.loop = asyncio.new_event_loop() if loop is None else loop
        self.tokenizer_manager = VllmTokenizerManager(engine, tokenizer=tokenizer)
        self._req_counter = itertools.count(1)
        self._sampling_params_cls = sampling_params_cls
        self._tokens_prompt_cls = tokens_prompt_cls
        self._output_kind_cumulative = output_kind_cumulative
        self._served_sampling_params: dict[str, Any] | None = None
        self._closed = False

    @classmethod
    def from_engine_kwargs(cls, kwargs: Mapping[str, Any]) -> "VllmEngineAdapter":
        """Construct ``AsyncLLM`` from translated Goldsplit engine kwargs."""
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        vllm_kwargs = _coerce_structured_vllm_configs(translate_engine_kwargs(kwargs))
        sampling = vllm_kwargs.get("override_generation_config") or {}
        if isinstance(vllm_kwargs.get("model"), str) and not {"top_p", "top_k"} <= sampling.keys():
            gen_path = Path(vllm_kwargs["model"]) / "generation_config.json"
            if gen_path.is_file():
                sampling = {**json.loads(gen_path.read_text(encoding="utf-8")), **sampling}
        top_p = sampling.get("top_p")
        seeded = os.environ.get(SEEDED_SAMPLING_ENV) == "1"
        teacher_entropy = os.environ.get("GOLDSPLIT_TEACHER_ENTROPY") == "1"
        top_k = sampling.get("top_k")
        if teacher_entropy and top_k is not None:
            if type(top_k) is not int or top_k < -1:
                raise ValueError("sealed top_k must be an integer >= -1")
            os.environ["GOLDSPLIT_TEACHER_TOP_K"] = str(top_k)
        else:
            os.environ.pop("GOLDSPLIT_TEACHER_TOP_K", None)
        if (seeded or teacher_entropy) and top_p is not None:
            # The teacher's entropy and seeded pick score the nucleus the replay sampled from, and a seeded engine
            # serves no other (goldsplit.integrations.vllm_seeded, which requires it); spawned workers inherit this.
            if (isinstance(top_p, bool) or not isinstance(top_p, (int, float))
                    or not math.isfinite(top_p) or not 0.0 < float(top_p) <= 1.0):
                raise ValueError(f"sealed top_p {top_p!r} is outside (0, 1]")
            top_p = float(top_p)
        if seeded or (top_p is not None and top_p < 1.0 and teacher_entropy):
            os.environ["GOLDSPLIT_TEACHER_TOP_P"] = repr(1.0 if top_p is None else top_p)
        else:
            os.environ.pop("GOLDSPLIT_TEACHER_TOP_P", None)
        engine_args = AsyncEngineArgs(**vllm_kwargs)
        engine = AsyncLLM.from_engine_args(engine_args)
        return cls(engine, loop=asyncio.new_event_loop(), owns_loop=True)

    def _vllm_types(self) -> tuple[Any, Any, Any]:
        sp_cls = self._sampling_params_cls
        tp_cls = self._tokens_prompt_cls
        cumulative = self._output_kind_cumulative
        if sp_cls is None:
            from vllm.sampling_params import RequestOutputKind, SamplingParams

            sp_cls = self._sampling_params_cls = SamplingParams
            if cumulative is None:
                cumulative = self._output_kind_cumulative = RequestOutputKind.CUMULATIVE
        if tp_cls is None:
            from vllm.inputs.llm import TokensPrompt

            tp_cls = self._tokens_prompt_cls = TokensPrompt
        return sp_cls, tp_cls, cumulative

    def _normalize_prompts(
        self,
        prompt: str | list[str] | None,
        input_ids: list[int] | list[list[int]] | None,
    ) -> tuple[list[Any], list[int | None], bool]:
        _, tp_cls, _ = self._vllm_types()
        if input_ids is not None:
            if not isinstance(input_ids, (list, tuple)):
                raise TypeError("input_ids must be a list of ints or list of token-ID lists")
            single = not input_ids or isinstance(input_ids[0], int)
            rows = [list(input_ids)] if single else [list(row) for row in input_ids]
            prompts = [tp_cls(prompt_token_ids=row) for row in rows]
            return prompts, [len(row) for row in rows], single
        if prompt is None:
            raise ValueError("either prompt or input_ids must be supplied")
        if isinstance(prompt, str):
            return [prompt], [None], True
        return list(prompt), [None] * len(prompt), False

    def _build_gen_sampling_params(
        self, sp: Mapping[str, Any], *, return_logprob: bool, top_k: int
    ) -> Any:
        sp_cls, _, cumulative = self._vllm_types()
        max_tokens = int(sp.get("max_new_tokens", sp.get("max_tokens", 16)))
        params: dict[str, Any] = {
            "temperature": float(sp.get("temperature", 0.0)),
            "max_tokens": max(1, max_tokens),
            "ignore_eos": bool(sp.get("ignore_eos", False)),
            "detokenize": False,
        }
        if cumulative is not None:
            params["output_kind"] = cumulative
        seed = sp.get("sampling_seed", sp.get("seed"))
        if seed is not None:
            params["seed"] = int(seed)
        if return_logprob and top_k > 0:
            params["logprobs"] = int(top_k)
            params["flat_logprobs"] = True
        # A request that leaves these unset gets the served model's defaults, as vLLM's OpenAI
        # server applies them (generation_config.json under the sealed override_generation_config).
        # Cache once per adapter: get_diff_sampling_param() re-reads generation_config.json from disk.
        served = self._served_sampling_params
        if served is None:
            served = self._served_sampling_params = dict(self._engine.model_config.get_diff_sampling_param())
        for opt in ("top_p", "top_k", "min_p", "repetition_penalty", "stream_interval"):
            value = sp.get(opt, served.get(opt))
            if value is not None:
                params[opt] = value
        return sp_cls(**params)

    def _format_gen_row(
        self,
        index: int,
        out: Any,
        *,
        fallback_prompt_len: int | None,
        return_logprob: bool,
        top_k: int,
    ) -> dict[str, Any] | None:
        if not out.outputs:
            return None
        comp = out.outputs[0]
        # Share vLLM's live list until the last chunk, as SGLang does: copying every open reply on every step took the
        # whole event loop near 400k held tokens, and the stream fell from 7,200 to 100 tok/s for good (2026-12-23).
        ids = list(comp.token_ids) if out.finished else comp.token_ids
        if not ids and not out.finished:
            return None
        prompt_token_ids = getattr(out, "prompt_token_ids", None)
        prompt_tokens = len(prompt_token_ids) if prompt_token_ids is not None else (fallback_prompt_len or 0)
        cached = getattr(out, "num_cached_tokens", None)
        cached_tokens = int(cached) if type(cached) is int and cached >= 0 else 0
        finish = None
        if out.finished:
            reason = getattr(comp, "finish_reason", None) or "length"
            finish = {"type": str(reason)}
        meta_info: dict[str, Any] = {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": len(ids),
            "finish_reason": finish,
            "cached_tokens": cached_tokens,
        }
        if return_logprob and top_k > 0:
            meta_info["output_top_logprobs"] = _extract_output_top_logprobs(comp.logprobs, top_k)
        return {"index": index, "output_ids": ids, "meta_info": meta_info}

    async def async_generate(
        self,
        *,
        prompt: str | list[str] | None = None,
        input_ids: list[int] | list[list[int]] | None = None,
        sampling_params: Mapping[str, Any] | list[Mapping[str, Any]] | None = None,
        return_logprob: bool = False,
        logprob_start_len: int | list[int] = -1,
        top_logprobs_num: int | list[int] = 0,
        stream: bool = False,
        routed_dp_rank: int | None = None,
        **extra: Any,
    ) -> Any:
        """Run streaming or non-streaming generation matching ``phase_latency.generate_outputs``."""
        del logprob_start_len, extra
        prompts, prompt_lens, single = self._normalize_prompts(prompt, input_ids)
        count = len(prompts)
        sp_list = (
            list(sampling_params)
            if isinstance(sampling_params, list)
            else [sampling_params or {}] * count
        )
        top_ks = (
            list(top_logprobs_num)
            if isinstance(top_logprobs_num, list)
            else [int(top_logprobs_num)] * count
        )
        vllm_sps = [
            self._build_gen_sampling_params(sp, return_logprob=return_logprob, top_k=tk)
            for sp, tk in zip(sp_list, top_ks, strict=True)
        ]
        gen_extra = {"data_parallel_rank": routed_dp_rank} if routed_dp_rank is not None else {}

        if stream:
            return self._stream_batch(prompts, prompt_lens, vllm_sps, top_ks, return_logprob, gen_extra)

        async def run_one(index: int) -> dict[str, Any]:
            req_id = f"goldsplit-gen-{next(self._req_counter)}"
            final_row: dict[str, Any] | None = None
            async for out in self._engine.generate(
                prompts[index], vllm_sps[index], req_id, **gen_extra
            ):
                row = self._format_gen_row(
                    index,
                    out,
                    fallback_prompt_len=prompt_lens[index],
                    return_logprob=return_logprob,
                    top_k=top_ks[index],
                )
                if row is not None:
                    final_row = row
            if final_row is None:
                raise RuntimeError(f"vLLM generate returned no outputs for prompt index {index}")
            return final_row

        rows = await asyncio.gather(*(run_one(i) for i in range(count)))
        return rows[0] if single else list(rows)

    async def _stream_batch(
        self,
        prompts: list[Any],
        prompt_lens: list[int | None],
        vllm_sps: list[Any],
        top_ks: list[int],
        return_logprob: bool,
        gen_extra: dict[str, Any],
    ) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        async def pump(index: int) -> None:
            req_id = f"goldsplit-stream-{next(self._req_counter)}"
            try:
                async for out in self._engine.generate(
                    prompts[index], vllm_sps[index], req_id, **gen_extra
                ):
                    row = self._format_gen_row(
                        index,
                        out,
                        fallback_prompt_len=prompt_lens[index],
                        return_logprob=return_logprob,
                        top_k=top_ks[index],
                    )
                    if row is not None:
                        await queue.put(("row", row))
                await queue.put(("done", index))
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001 - propagate exact failure to consumer
                await queue.put(("error", exc))

        tasks = [asyncio.create_task(pump(i)) for i in range(len(prompts))]
        remaining = len(tasks)
        try:
            while remaining > 0:
                kind, payload = await queue.get()
                if kind == "row":
                    yield payload
                elif kind == "done":
                    remaining -= 1
                elif kind == "error":
                    raise payload
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def generate(
        self,
        *,
        prompt: str | list[str] | None = None,
        input_ids: list[int] | list[list[int]] | None = None,
        sampling_params: Mapping[str, Any] | list[Mapping[str, Any]] | None = None,
        return_logprob: bool = False,
        logprob_start_len: int | list[int] = -1,
        top_logprobs_num: int | list[int] = 0,
        token_ids_logprob: list[int] | list[list[int]] | None = None,
        **extra: Any,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Run synchronous teacher scoring matching ``oci_session_worker._reference_role_evidence``."""
        del extra
        prompts, prompt_lens, single = self._normalize_prompts(prompt, input_ids)
        count = len(prompts)
        sp_list = (
            list(sampling_params)
            if isinstance(sampling_params, list)
            else [sampling_params or {}] * count
        )
        starts = (
            [int(x) for x in logprob_start_len]
            if isinstance(logprob_start_len, list)
            else [int(logprob_start_len)] * count
        )
        top_ks = (
            [int(x) for x in top_logprobs_num]
            if isinstance(top_logprobs_num, list)
            else [int(top_logprobs_num)] * count
        )
        if token_ids_logprob is None:
            supports: list[list[int]] = [[] for _ in range(count)]
        elif single and (not token_ids_logprob or isinstance(token_ids_logprob[0], int)):
            supports = [[int(t) for t in token_ids_logprob]]
        else:
            supports = [[int(t) for t in row] for row in token_ids_logprob]

        sp_cls, _, _ = self._vllm_types()

        async def run_all() -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            # Run sequentially in request order so prefix-sorted reference prompts
            # deterministically reuse prefix-cache blocks from earlier prompts.
            for i in range(count):
                sp = sp_list[i]
                start = max(0, starts[i])
                want_top = max(0, top_ks[i])
                support = supports[i]
                raw_max = int(sp.get("max_new_tokens", sp.get("max_tokens", 1)))
                params: dict[str, Any] = {
                    "temperature": float(sp.get("temperature", 0.0)),
                    "max_tokens": max(1, raw_max),
                    "ignore_eos": bool(sp.get("ignore_eos", True)),
                    "detokenize": False,
                }
                seed = sp.get("sampling_seed", sp.get("seed"))
                if seed is not None:
                    params["seed"] = int(seed)
                if return_logprob:
                    params["prompt_logprobs"] = want_top
                    params["prompt_logprob_start"] = start
                    params["flat_logprobs"] = True
                    # Explicit False overrides vLLM's default prompt_logprobs skip so
                    # cached prefix blocks before prompt_logprob_start are reused.
                    params["skip_reading_prefix_cache"] = False
                    if support:
                        plen = prompt_lens[i]
                        if plen is None:
                            tok = self.tokenizer_manager.tokenizer
                            plen = len(tok.encode(prompts[i]))
                        row_count = max(0, plen - 1 - start)
                        if row_count > 0:
                            import numpy as np

                            params["prompt_logprob_token_ids"] = np.broadcast_to(
                                np.asarray(support, dtype=np.int32)[None, :], (row_count, len(support))).copy()

                req_id = f"goldsplit-ref-{next(self._req_counter)}"
                final_out = None
                async for out in self._engine.generate(prompts[i], sp_cls(**params), req_id):
                    final_out = out
                if final_out is None:
                    raise RuntimeError(f"vLLM teacher generate returned no output for prompt {i}")
                prompt_token_ids = getattr(final_out, "prompt_token_ids", None)
                plen_obs = (
                    len(prompt_token_ids)
                    if prompt_token_ids is not None
                    else (prompt_lens[i] or 0)
                )
                cached = getattr(final_out, "num_cached_tokens", None)
                cached_tokens = int(cached) if type(cached) is int and cached >= 0 else 0
                targets, top_entries = _extract_prompt_logprobs(
                    getattr(final_out, "prompt_logprobs", None), want_top
                )
                support_entries = _extract_support_logprobs(
                    getattr(final_out, "prompt_token_id_logprobs", None),
                    support,
                    len(targets),
                )
                comp = final_out.outputs[0] if final_out.outputs else None
                out_ids = [int(t) for t in comp.token_ids] if comp is not None else []
                results.append({
                    "output_ids": out_ids,
                    "meta_info": {
                        "prompt_tokens": int(plen_obs),
                        "completion_tokens": len(out_ids),
                        "cached_tokens": cached_tokens,
                        "finish_reason": {"type": str(getattr(comp, "finish_reason", None) or "length")},
                        "input_token_logprobs": targets,
                        "input_top_logprobs": top_entries,
                        "input_token_ids_logprobs": support_entries,
                    },
                })
            return results

        rows = self.loop.run_until_complete(run_all())
        return rows[0] if single else rows

    def shutdown(self) -> None:
        """Shut down the underlying ``AsyncLLM`` and close the owned event loop."""
        if self._closed:
            return
        self._closed = True
        try:
            self._engine.shutdown()
        finally:
            if self._owns_loop and not self.loop.is_running() and not self.loop.is_closed():
                pending = [t for t in asyncio.all_tasks(self.loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    self.loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                self.loop.run_until_complete(self.loop.shutdown_asyncgens())
                self.loop.run_until_complete(asyncio.sleep(0))
                self.loop.close()
