"""Seeded sampling under DSpark on vLLM, and the teacher's recomputation of it.

An arena whose sealed engine sets ``GOLDSPLIT_SEEDED_SAMPLING=1`` serves every sampled token as the request's seeded
pick: the token stock vLLM samples without speculation, ``gumbel_sample`` over the request's processed logits (the
served temperature, then its top-p nucleus) with noise ``murmur3(seed, position, token)``, position being that of the
last token fed (``sample/gumbel.py``). Under DSpark stock drafts with noise salted away from the target's and mixed
with the draft step, accepts by a block ratio test on a Philox uniform and resamples a residual, so its text is a fair
sample but no function of the seed (``spec_decode/rejection_sampler_utils.py``).

Here the draft draws the target's own noise (no salt, no step mix: the draft of position ``p + 1`` and the target row
fed position ``p`` hash the same key), a drafted token is accepted when it is the target's pick, and the pick is
served at the first mismatch and as the bonus. Verification runs eagerly after the captured forward
(``model_runner.sample``); the draft step is captured whole, so its hooks are in place at import, before capture, and
launch only kernels over the speculator's persistent seed and position buffers.

Pristine T reports the same pick for each scored prompt row in the place of its argmax (top logprob column one):
``apply_top_k_top_p`` at the sealed top-p (``GOLDSPLIT_TEACHER_TOP_P``) on an FP32 copy of its logits, then
``gumbel_sample`` with the request's seed at the row's position. Engine and teacher call the same two image
functions. The nucleus is row-local, but the image's Triton top-p takes a split-row pipeline at 64 rows or fewer and
the monolithic kernel above, which round their partial sums differently, and the split pipeline keeps the
lowest-index copies of a duplicated boundary probability: a boundary token within rounding of the top-p mass may be
kept on one side and dropped on the other. Such a flip moves the pick only when the boundary token wins the draw,
and is counted with the engine's decode and the teacher's prefill logit drift in stock's ``pick_mismatch`` envelope.

``install`` runs from ``goldsplit.bootstrap`` once each module of ``goldsplit.seams.SEEDED_MODULES`` has loaded. A hook
site the image lacks, an engine option that would change the served draw (watermarks, synthetic or FLy
acceptance), or a sampled request the teacher cannot recompute raises with its cause; nothing falls back to stock.
"""

from __future__ import annotations

import functools
import os
from importlib import import_module as _module

import torch

TOP_P_ENV = "GOLDSPLIT_TEACHER_TOP_P"
# Rows the teacher masks and draws at a time: an FP32 [256, 163840] copy is 168 MB.
_SLICE = 256
_STATE: dict[str, object] = {"fp64": None, "warmup": None}


def _site(module, name: str):
    value = getattr(module, name, None)
    if value is None:
        raise RuntimeError(f"seeded sampling: {module.__name__}.{name} is missing from this vLLM image")
    return value


def _top_p() -> float:
    """The sealed top-p, which ``VllmEngineAdapter.from_engine_kwargs`` exports to every seeded engine's workers."""
    value = os.environ.get(TOP_P_ENV)
    if value is None:
        raise RuntimeError(f"seeded sampling: {TOP_P_ENV} is unset; the engine adapter exports the sealed top_p")
    return float(value)


def accept(picks: torch.Tensor, drafts: torch.Tensor, cu_num_logits: torch.Tensor, width: int):
    """``(sampled [requests, width], num_sampled [requests])`` from each logits row's pick.

    Request ``r`` owns rows ``cu_num_logits[r]:cu_num_logits[r + 1]``; row ``j`` was fed ``drafts`` at that row and
    picks the next token, so draft ``j + 1`` is accepted while it equals row ``j``'s pick. The first row that is not
    matched (a mismatch, a ``-1`` placeholder, or the last row) serves its pick. No host synchronization."""
    if picks.shape[0] == 0:
        return (torch.zeros((cu_num_logits.shape[0] - 1, width), dtype=torch.int64, device=picks.device),
                torch.zeros((cu_num_logits.shape[0] - 1,), dtype=torch.int32, device=picks.device))
    rows = torch.arange(picks.shape[0], device=picks.device)
    cu = cu_num_logits.to(torch.int64)
    request = torch.searchsorted(cu[1:], rows, right=True)
    column = rows - cu[request]
    following = torch.cat((drafts[1:].to(torch.int64), drafts.new_full((1,), -1, dtype=torch.int64)))
    matched = (following == picks) & (rows + 1 < cu[1:][request])
    # Starts at each request's row count, which its unmatched last row never exceeds; a request with no rows (a
    # non-final chunk of a mixed step) serves 0, not width + 1 past ``sampled`` (audit 2026-12-11).
    count = torch.add(cu[1:], cu[:-1], alpha=-1)
    count = count.scatter_reduce(0, request, torch.where(matched, width, column + 1), "amin")
    sampled = torch.zeros((cu.shape[0] - 1, width), dtype=torch.int64, device=picks.device)
    sampled[request, column] = picks.to(torch.int64)
    return sampled, count.to(torch.int32)


def check_request(params, vocab_size: int) -> None:
    """Refuse a sampled request whose served draw the teacher could not recompute from its seed.

    The engine stages its own fixed warmup set before it serves anything (``model_runner._dummy_sampler_run``,
    ``warmup._warmup_kernels``); refusing it ended every boot at the profile run (8x B300, 2026-12-11)."""
    if _STATE["warmup"] is None:
        _STATE["warmup"] = _site(_module("vllm.sampling_params"), "SamplingParams").for_sampler_warmup()
    if params.temperature == 0.0 or params == _STATE["warmup"]:
        return
    top_p = _top_p()
    if (params.seed is None or params.temperature != 1.0 or params.top_p != top_p or params.min_p
            or 0 < params.top_k < vocab_size or params.presence_penalty or params.frequency_penalty
            or params.repetition_penalty != 1.0 or params.logit_bias or params.allowed_token_ids
            or params.bad_words or params.min_tokens
            or getattr(params, "_bad_words_token_ids", None)
            or getattr(params, "structured_outputs", None)
            or getattr(params, "thinking_token_budget", None)
            or getattr(params, "watermarking", None)
            or getattr(params, "repetition_detection", None)
            or getattr(params, "trace_decode_token_ids", None)):
        raise RuntimeError(
            f"seeded sampling serves temperature 1 at the sealed top_p {top_p!r} from a request's seed, "
            "with no other logits processing")


def _sampler(module) -> None:
    """Record the Gumbel precision the teacher draws at, and refuse requests it could not recompute."""
    cls = _site(module, "Sampler")
    stock_init, stock_add = cls.__init__, cls.add_request

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        _STATE["fp64"] = bool(self.use_fp64_gumbel)

    def add_request(self, req_idx, sampling_params):
        check_request(sampling_params, self.sampling_states.vocab_size)
        return stock_add(self, req_idx, sampling_params)

    cls.__init__, cls.add_request = __init__, add_request


def _verify(module) -> None:
    """Verify drafts against the target's seeded pick in place of rejection sampling."""
    cls = _site(module, "RejectionSampler")
    _site(cls, "_verify")
    sample = _site(_module("vllm.v1.worker.gpu.sample.gumbel"), "gumbel_sample")
    stock_init = cls.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        if self.watermark_key is not None or self.synthetic_conditional_rates is not None or self.fly_window_size:
            raise RuntimeError("seeded sampling verifies by the seeded pick: no watermark, synthetic or FLy acceptance")

    def _seeded_verify(self, logits, draft_logits, draft_sampled, pos, cu_num_logits, idx_mapping, idx_mapping_np,
                       expanded_idx_mapping, expanded_local_pos, seq_lens_upper_bound_np):
        del draft_logits
        processed = self.sampler.apply_sampling_params(
            logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, draft_sampled, expanded_local_pos,
            seq_lens_upper_bound_np)
        states = self.sampler.sampling_states
        picks = sample(processed, expanded_idx_mapping, states.temperature.gpu, states.seeds.gpu, pos,
                       apply_temperature=False, is_drafting=False, use_fp64=self.sampler.use_fp64_gumbel)
        sampled, num_sampled = accept(picks, draft_sampled, cu_num_logits, self.num_speculative_steps + 1)
        if self.sampler.trace_replay_state is not None:
            self.sampler.trace_replay_state.apply_trace_to_verified(
                sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping)
        return processed, sampled, num_sampled

    cls.__init__, cls._verify = __init__, _seeded_verify


def _draft(module) -> None:
    """DSpark's own draft loop draws the target's noise: its draws key by the target's key, and the draft logits
    cache it would write goes unread by the seeded verify."""
    stock = _site(module, "gumbel_sample")

    def gumbel_sample(logits, expanded_idx_mapping, temperature, seed, pos, apply_temperature, is_drafting,
                      **kwargs):
        if is_drafting:
            kwargs = {key: kwargs[key] for key in ("use_fp64", "bias") if key in kwargs}
        return stock(logits, expanded_idx_mapping, temperature, seed, pos, apply_temperature=apply_temperature,
                     is_drafting=False, **kwargs)

    module.gumbel_sample = gumbel_sample


def _request_seed(seed, step):
    return seed


def _draft_fused(module) -> None:
    """Kimi's fused Markov kernels draw the target's noise. Both keys are module globals read when a kernel is
    launched or compiled: the salt is a constexpr argument, and the step mix a jit function the kernels resolve
    from this module, so a rebound one changes every dependent kernel's cache key and no unseeded compile is reused."""
    _site(module, "spec_step_seed")
    if getattr(module, "_DRAFT_NOISE_SALT", None) is None:
        raise RuntimeError(f"seeded sampling: {module.__name__}._DRAFT_NOISE_SALT is missing from this vLLM image")
    triton = _site(_module("vllm.triton_utils"), "triton")
    module._DRAFT_NOISE_SALT = 0
    module.spec_step_seed = triton.jit(_request_seed)


def teacher_picks(logits: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor):
    """``(pick, its logprob)`` per row: the image's top-p mask and Gumbel draw at temperature 1."""
    mask = _site(_module("vllm.v1.sample.ops.topk_topp_sampler"), "apply_top_k_top_p")
    sample = _site(_module("vllm.v1.worker.gpu.sample.gumbel"), "gumbel_sample")
    if _STATE["fp64"] is None:
        raise RuntimeError("seeded teacher: no sampler recorded its Gumbel precision")
    top_p = _top_p()
    picks, values = [], []
    for lo in range(0, logits.shape[0], _SLICE):
        raw = logits[lo:lo + _SLICE]
        rows = raw.shape[0]
        keys = raw.to(torch.float32, copy=True)
        lse = torch.logsumexp(keys, dim=-1)
        if top_p < 1.0:
            keys = mask(keys, None, torch.full((rows,), top_p, dtype=torch.float32, device=raw.device),
                        has_topp_only_rows=True)
        pick = sample(keys, torch.arange(rows, device=raw.device), torch.ones(rows, device=raw.device),
                      seeds[lo:lo + rows], positions[lo:lo + rows], apply_temperature=False, is_drafting=False,
                      use_fp64=_STATE["fp64"])
        picks.append(pick)
        values.append(raw.float().gather(1, pick[:, None]).squeeze(1) - lse)
    return torch.cat(picks), torch.cat(values)


def _teacher(_runner) -> None:
    """Report each scored prompt row's seeded pick as its top logprob; a request without a seed keeps its argmax.

    The prompt logprob worker hands every scheduled row of the batch to ``compute_topk_scores`` in order, so a
    row's request and position (``input_batch.positions``) are staged before and consumed by a cursor."""
    module = _module("vllm.v1.worker.gpu.sample.prompt_logprob")
    worker = _site(module, "PromptLogprobsWorker")
    stock_add, stock_compute = _site(worker, "add_request"), _site(worker, "compute_prompt_logprobs")
    stock_remove, stock_topk = _site(worker, "remove_request"), _site(module, "compute_topk_scores")
    rows: list = []

    def add_request(self, req_id, req_idx, sampling_params):
        stock_add(self, req_id, req_idx, sampling_params)
        self.__dict__.setdefault("_goldsplit_seeds", {})[int(req_idx)] = sampling_params.seed
        self.__dict__.setdefault("_goldsplit_rows", {})[req_id] = int(req_idx)

    # The runner frees the request's req_idx beside this call (model_runner.py:1297-1307); a recycled index kept the
    # previous request's seed (audit 2026-12-11).
    def remove_request(self, req_id):
        stock_remove(self, req_id)
        idx = getattr(self, "_goldsplit_rows", {}).pop(req_id, None)
        if idx is not None:
            self._goldsplit_seeds.pop(idx, None)

    def compute_prompt_logprobs(self, logits_fn, hidden_states, input_batch, *args, **kwargs):
        seeds = getattr(self, "_goldsplit_seeds", {})
        idx = [int(i) for i in input_batch.idx_mapping_np]
        if any(seeds.get(i) is not None and self.uses_prompt_logprobs[i] for i in idx):
            starts = torch.as_tensor(input_batch.query_start_loc_np[:len(idx) + 1], dtype=torch.int64)
            counts, total = starts.diff(), int(input_batch.num_tokens)
            if int(starts[-1]) != total:
                raise RuntimeError("seeded teacher rows differ from the batch's scheduled tokens")
            device = hidden_states.device
            seeded = torch.tensor([seeds.get(i) is not None for i in idx]).repeat_interleave(counts)
            values = torch.tensor([seeds.get(i) or 0 for i in idx], dtype=torch.int64).repeat_interleave(counts)
            rows[:] = [values.to(device), input_batch.positions[:total].to(torch.int64), seeded.to(device), 0]
        try:
            result = stock_compute(self, logits_fn, hidden_states, input_batch, *args, **kwargs)
            if rows and rows[3] not in (0, rows[0].shape[0]):
                raise RuntimeError("seeded teacher rows differ from the scored prompt logprob rows")
            return result
        finally:
            rows.clear()

    # wraps: the entropy hook (column two) reads its own marker through this one, so it never stacks twice.
    @functools.wraps(stock_topk)
    def compute_topk_scores(logits, num_logprobs, sampled_token_ids, *args, **kwargs):
        result = stock_topk(logits, num_logprobs, sampled_token_ids, *args, **kwargs)
        if not rows:
            return result
        if num_logprobs < 1 or kwargs.get("logits_mode"):
            raise RuntimeError("the seeded teacher reports its pick as a top logprob")
        count, lo = logits.shape[0], rows[3]
        rows[3] += count
        seeds, positions, seeded = (rows[column][lo:lo + count] for column in range(3))
        pick, value = teacher_picks(logits, seeds, positions)
        ids, lps = result.logprob_token_ids, result.logprobs
        ids[:, 1] = torch.where(seeded, pick.to(ids.dtype), ids[:, 1])
        lps[:, 1] = torch.where(seeded, value.to(lps.dtype), lps[:, 1])
        return result

    worker.add_request, worker.remove_request = add_request, remove_request
    worker.compute_prompt_logprobs = compute_prompt_logprobs
    module.compute_topk_scores = compute_topk_scores


_INSTALL = {
    "vllm.v1.worker.gpu.sample.sampler": _sampler,
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler": _verify,
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator": _draft,
    "vllm.models.kimi_k3.nvidia.specialized_decode.drafter.markov": _draft_fused,
    # The prompt logprob module is the entropy hook's import target; the runner imports it first.
    "vllm.v1.worker.gpu.model_runner": _teacher,
}


def install(module) -> None:
    if not getattr(module, "_goldsplit_seeded", False):
        _INSTALL[module.__name__](module)
        module._goldsplit_seeded = True
