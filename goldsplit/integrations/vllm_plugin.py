"""vLLM V1 general plugin, model-node binder, and teacher entropy hook.

Written against the vLLM installed in ``vllm/vllm-openai:kimi-k31-cbadf19``
(vLLM commit cbadf192e, V2 model runner). Selected via ``VLLM_PLUGINS=goldsplit``
under the ``vllm.general_plugins`` entry-point group, ``register()`` runs in the
driver, ``VLLM::EngineCore`` and every ``VLLM::Worker_TP*`` process and is a
fast no-op unless ``GOLDSPLIT_ACTIVE=1``, ``GOLDSPLIT_SEAM_RECEIPT_DIR`` is set, or
``GOLDSPLIT_TEACHER_ENTROPY=1``.

vLLM splits the scheduler (``EngineCore``) and model workers across processes,
and ``load_plugins_by_group`` swallows import errors, so top-level imports stay
stdlib-only. Any bundle load or slot binding failure under ``GOLDSPLIT_ACTIVE=1``
writes its receipt and propagates loudly rather than falling back to stock. The
``engine`` slot names SGLang objects and is refused at bundle load.

Kimi K3.1's ``specialized_decode`` (``vllm/models/kimi_k3/nvidia``) runs its
captured decode steps without the decoder modules; a bound node either keeps its
module call inside the hybrid step or makes the specialized plan decline
(``reconcile_specialized_decode``).
"""

from __future__ import annotations

import contextvars
import functools
import importlib
import importlib.abc
import importlib.machinery
import logging
import os
import re
import sys
from typing import Any, Callable

logger = logging.getLogger("goldsplit.integrations.vllm_plugin")

_STOCK_LOAD = "_goldsplit_vllm_stock_load_model"
_LIVE_PROJECTION = contextvars.ContextVar("goldsplit_live_projection", default=False)
_ENGINE = {"starting": None}  # None until ``_hold_audit_until_started``
_ENTROPY_WRAPPED = "_goldsplit_vllm_entropy_wrapped"
_SD_WRAPPED = "_goldsplit_vllm_sd_wrapped"
_ENTROPY_TARGETS = frozenset({
    "vllm.v1.worker.cpu.logprob",
    "vllm.v1.worker.gpu.sample.logprob",
    "vllm.v1.worker.gpu.sample.prompt_logprob",
})
_ATTN_RE = re.compile(r"model\.layers\.(\d+)\.self_attn(?:\.|\Z)")
# Kimi K3's MoE layer registers its KimiMoE as ``block_sparse_moe`` (the checkpoint's
# name) and aliases it as ``mlp`` (nvidia/model.py:1065-1074); both name one module.
_MLP_RE = re.compile(r"model\.layers\.(\d+)\.(?:mlp|block_sparse_moe)(?:\.(\w+)|\Z)")
# The two children of a MoE node that TpSharedMoe calls as modules (runtime/hybrid.py:560-566).
_TPMOE_CALLED = frozenset({"experts", "routed_output_transform"})
_DENSE_ROUTED = "_goldsplit_vllm_bound_dense"
_LAYER_RE = re.compile(r"model\.layers\.(\d+)\Z")
_LAYER_INDEX_RE = re.compile(r"model\.layers\.(\d+)(?=\.|\Z)")
# The drafter projects its rows with its own logits processor (``Qwen4ExpMTP.logits_processor``), inside the draft
# graph; the target's ``logits_processor`` runs in ``GPUModelRunner.sample``. One name would bind the wrong one.
_DRAFT_HEAD = "model.mtp.logits_processor"
_MARKOV = "vllm.models.kimi_k3.nvidia.specialized_decode.drafter.markov"


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _bundle_slot_roles(bundle: str) -> tuple[bool, bool]:
    """Return ``(has_node_slots, has_scheduler_slots)`` from TOML without importing candidate code."""
    from goldsplit.manifest import load_manifest
    from goldsplit.seams import ENGINE_OBJECT, WEIGHTS, scheduler_address

    manifest = load_manifest(bundle)
    unbound = [op.slot for op in manifest.ops if op.slot.split(".")[0] in (ENGINE_OBJECT, WEIGHTS)]
    if unbound:
        # SGLang scheduler objects and SGLang's checkpoint reader; on vLLM they
        # would bind nothing while the bundle counted them bound.
        raise RuntimeError(f"slot {unbound[0]!r} has no vLLM binding")
    has_node = any(not scheduler_address(op.slot) for op in manifest.ops)
    has_sched = any(scheduler_address(op.slot) for op in manifest.ops)
    return has_node, has_sched


def _record_load_failure(bundle: str, exc: BaseException) -> None:
    """Persist a candidate load_failed receipt before aborting startup."""
    from goldsplit import receipts

    payload: dict[str, Any] = {
        "bundle": bundle,
        "error_type": type(exc).__name__,
        "reason": str(exc)[:512],
    }
    if receipts.validator_runtime_failure(payload["error_type"], payload["reason"]):
        payload["failure_owner"] = "validator_runtime"
    receipts.write("load_failed", payload)


def _active_bundle_roles() -> tuple[bool, bool]:
    """``_bundle_slot_roles`` of ``GOLDSPLIT_BUNDLE_PATH``; a missing path or bad manifest is receipted and raised."""
    bundle = os.environ.get("GOLDSPLIT_BUNDLE_PATH", "").strip()
    try:
        if not bundle:
            raise RuntimeError("GOLDSPLIT_ACTIVE=1 without GOLDSPLIT_BUNDLE_PATH")
        return _bundle_slot_roles(bundle)
    except Exception as exc:  # noqa: BLE001 - fail closed with receipt
        _record_load_failure(bundle, exc)
        raise


def _load_bundle_for_role(role: str) -> bool:
    """Load the candidate bundle only into the process role that executes its slots.

    Pure model-node bundles load only in ``VllmWorker-*`` (one ``active`` receipt
    per TP rank); pure scheduler bundles load only in ``VLLM::EngineCore``.
    Returns True if this process loaded (or already holds) slots for ``role``.
    """
    from goldsplit import seam

    if seam._IS_DRIVER or not _truthy(os.environ.get("GOLDSPLIT_ACTIVE")):
        return False
    has_node, has_sched = _active_bundle_roles()
    if not (has_node if role == "worker" else has_sched):
        return False
    # vLLM imports none of the seam table's watched modules, so seam.activate() never runs here and the
    # sealed tree's goldsplit_c_<digest> package stayed unimportable (first GPU candidate boot, 2026-12-11).
    if not seam._install_materialized_namespace() and _truthy(os.environ.get("GOLDSPLIT_RELEASE_REQUIRED")):
        seam._release_abort("materialized namespace did not reopen")
    # Kimi's fused drafter imports its Markov module on the first draft step, after this load. Where its importer
    # is loaded, import it now so its seeded hook and seal precede candidate code (audit 2026-12-11): its body is
    # constants and triton.jit definitions over modules the runner has already imported (gumbel, draft_logits).
    if f"{_MARKOV.rpartition('.')[0]}.model" in sys.modules:
        importlib.import_module(_MARKOV)
    seam.load_candidate_bundle()
    return True


def _fp32_neg_entropy(logits, top_p: float = 1.0, top_k: int = 0) -> object:
    """Expected original log probability under the served top-k then top-p distribution."""
    import torch

    n = logits.shape[0]
    ent = torch.empty(n, dtype=torch.float32, device=logits.device)
    for lo in range(0, n, 256):
        hi = min(lo + 256, n)
        lp = torch.log_softmax(logits[lo:hi].float(), dim=-1)
        use_k = 0 < top_k < lp.shape[-1]
        if top_p >= 1.0 and not use_k:
            ent[lo:hi] = -torch.where(lp > -80.0, lp.exp() * lp, 0.0).sum(dim=-1)
            continue
        lp = lp.sort(dim=-1, descending=True).values
        # vLLM keeps ties at the kth logit and renormalizes before the nucleus cutoff.
        p = (lp.masked_fill(lp < lp[:, top_k-1:top_k], -torch.inf).softmax(-1)
             if use_k else lp.exp())
        keep = (p.cumsum(dim=-1) - p) < top_p
        keep[:, 0] = True
        ent[lo:hi] = -torch.where(keep & (lp > -80.0), p * lp, 0.0).sum(dim=-1) / torch.where(keep, p, 0.0).sum(dim=-1)
    return -ent.clamp_min(0.0)


def _wrap_compute_topk_scores(orig: Callable[..., Any]) -> Callable[..., Any]:
    """Replace top-k slot 2 with ``(token_id=0, -H(p_t))`` when ORE3 entropy is armed."""
    if getattr(orig, _ENTROPY_WRAPPED, False):
        return orig

    @functools.wraps(orig)
    def wrapped(
        logits,
        num_logprobs: int,
        sampled_token_ids,
        *args,
        max_per_req_token_ids: int = 0,
        logits_mode: bool = False,
        **kwargs,
    ):
        result = orig(
            logits,
            num_logprobs,
            sampled_token_ids,
            *args,
            max_per_req_token_ids=max_per_req_token_ids,
            logits_mode=logits_mode,
            **kwargs,
        )
        if (
            os.environ.get("GOLDSPLIT_TEACHER_ENTROPY") == "1"
            and num_logprobs == 2
            and not logits_mode
            and max_per_req_token_ids == 0
            and result.logprobs.shape[1] >= 3
        ):
            neg_ent = _fp32_neg_entropy(logits, float(os.environ.get("GOLDSPLIT_TEACHER_TOP_P", "1")),
                                       int(os.environ.get("GOLDSPLIT_TEACHER_TOP_K", "0")))
            out_ids = result.logprob_token_ids.clone()
            out_lps = result.logprobs.clone()
            out_ids[:, 2] = 0
            out_lps[:, 2] = neg_ent.to(out_lps.dtype)
            return type(result)(
                logprob_token_ids=out_ids,
                logprobs=out_lps,
                selected_token_ranks=result.selected_token_ranks,
                cu_num_generated_tokens=result.cu_num_generated_tokens,
                cu_num_generated_tokens_tensor=result.cu_num_generated_tokens_tensor,
            )
        return result

    setattr(wrapped, _ENTROPY_WRAPPED, True)
    return wrapped


def _patch_entropy_module(mod: object) -> None:
    orig = getattr(mod, "compute_topk_scores", None)
    if orig is not None:
        mod.compute_topk_scores = _wrap_compute_topk_scores(orig)


class _EntropyPostImportFinder(importlib.abc.MetaPathFinder):
    """Wrap vLLM logprob modules as workers import them lazily."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _ENTROPY_TARGETS or os.environ.get("GOLDSPLIT_TEACHER_ENTROPY") != "1":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _patch_entropy_module(module)

        spec.loader.exec_module = exec_module
        return spec


def _install_teacher_entropy_hooks() -> None:
    """Install the ORE3 Shannon-entropy hook on available and future vLLM logprob modules."""
    for name in sorted(_ENTROPY_TARGETS):
        mod = sys.modules.get(name)
        if mod is None:
            try:
                mod = importlib.import_module(name)
            except Exception:  # noqa: BLE001 - CPU builds lack GPU/triton modules and vice versa
                continue
        _patch_entropy_module(mod)
    if not any(isinstance(f, _EntropyPostImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _EntropyPostImportFinder())


def _fp8_values(raw, *, scale: float):
    """Per-tensor FP8 MLA rows: E4M3 bytes times the layer's k scale, as the image dequantizes them."""
    import torch

    return raw.view(torch.float8_e4m3fn).float() * scale


def _index_pages(raw, *, page: int):
    """Indexer key pages as values; a page holds every token's key, then every token's scale.

    FP8 keys take 128 B plus an FP32 scale a token. MXFP4 keys (``indexer_kv_dtype=mxfp4``)
    take 64 B of E2M1 pairs plus four UE8M0 bytes (``ops/dsa_indexer_mxfp4.py:103-114``),
    decoded with the image's own ``dequantize_mxfp4_e8m0`` (``mxfp4_utils.py:251``).
    """
    raw = raw.reshape(raw.shape[0], -1)
    if raw.shape[1] == page * 132:
        from goldsplit.integrations.sglang_dsa_state import _index_values

        return _index_values(raw, page=page, head=128)
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequantize_mxfp4_e8m0

    keys, scales = raw[:, : page * 64].reshape(-1, page, 64), raw[:, page * 64 :].reshape(-1, page, 4)
    return dequantize_mxfp4_e8m0(keys, scales, torch.float32)


def _state_rows(module, *, gdn=None) -> list[tuple]:
    """Engine-owned state rows an eager call of ``module`` may write, as ``(buffer, index, graded format)``.

    ``index`` is a tuple of row tensors for ``buffer[index]``: the image's caches
    are block-strided views (``KVCacheLayout.BLHNC`` packs every layer's pages
    into one block row), so a token row is addressed as (block, offset) and never
    through a flattened view. Mamba-family layers (KDA) keep per-slot state pages
    in a ``kv_cache`` tuple (conv, recurrent and any ReplaySSM rings,
    ``mamba/abstract.py``) at the metadata's state indices, plus the RecoverSSM
    verify records the post-sample commit reads; MLA layers write
    ``slot_mapping[layer_name]``; DSA indexer caches write whole pages at their
    metadata's ``slot_mapping``. A cache of another format raises rather than
    leaving written state ungraded.
    """
    import torch

    caches = [m for m in module.modules()
              if isinstance(getattr(m, "kv_cache", None), tuple)
              or (torch.is_tensor(getattr(m, "kv_cache", None)) and m.kv_cache.numel())]
    if not caches:
        return []
    from functools import partial
    from goldsplit.integrations.vllm_cache_audit import _kv_heads, _qsa_index

    from vllm.forward_context import get_forward_context, is_forward_context_available

    from goldsplit.integrations.sglang_dsa_state import _mla_values

    context = get_forward_context() if is_forward_context_available() else None
    metadata = getattr(context, "attn_metadata", None)
    if metadata is None:  # profile and dummy runs write no cache
        return []
    if not isinstance(metadata, dict):
        raise RuntimeError(f"{type(metadata).__name__} attention metadata is not audited")

    def live(index):
        index = index.reshape(-1).long()
        return index[index >= 0].unique()  # padding slots are -1 and are not written

    rows: list[tuple] = []
    for m in caches:
        cache = m.kv_cache
        if isinstance(cache, tuple):
            md = metadata.get(getattr(m, "prefix", None))
            if md is None:
                continue
            found = [v for k, v in vars(md).items() if "state_indices" in k and torch.is_tensor(v)]
            checkpoint = getattr(md, "checkpoint", None)
            if checkpoint is not None:
                found.append(checkpoint.state_indices)
            if not found:
                continue
            index = (live(torch.cat([t.reshape(-1) for t in found])),)
            rows += [(state, index, state.dtype) for state in cache if state.numel()]
            if gdn is not None and getattr(m, "recoverssm_records", None) is None:
                from goldsplit.integrations.vllm_gdn_audit import supports

                if supports(cache, md):
                    gdn[id(cache[1])] = (md, int(getattr(getattr(m, "cache_config", None), "mamba_block_size", 0) or 0))
            records = getattr(m, "recoverssm_records", None)
            if records is not None and getattr(md, "num_spec_decodes", 0):
                rows += [(t, (torch.arange(t.shape[0], device=t.device),), t.dtype)
                         for t in (records.correction, records.key_gate)]
        elif getattr(m, "layer_name", None) is not None:
            slots = (context.slot_mapping or {}).get(m.layer_name)
            if slots is None:
                continue
            kind = getattr(m, "kv_cache_dtype", "auto")
            if getattr(m, "hisparse_cache", None) is not None:
                raise RuntimeError(f"{m.layer_name}: unrecognized attention cache layout")
            if cache.dim() == 3:
                if kind == "fp8_ds_mla":
                    held = partial(_mla_values, latent=m.kv_lora_rank, rope=m.qk_rope_head_dim)
                elif kind in ("fp8", "fp8_e4m3") and cache.shape[-1] == m.kv_lora_rank + m.qk_rope_head_dim:
                    # FLASHINFER_MLA_SPARSE (SM10x, fp8) and the dense DSpark draft keep "fp8"
                    # (mla_attention.py:384-400, dense_draft.py:28-35): concat_and_cache_mla
                    # rows that the readers descale by _k_scale_float (flashinfer_mla_sparse.py:969).
                    held = partial(_fp8_values, scale=m._k_scale_float)
                elif kind in ("auto", "bfloat16"):
                    held = cache.dtype
                else:
                    raise RuntimeError(f"{m.layer_name}: a {kind} cache is not audited")
                slots = live(slots)
                rows.append((cache, (slots // cache.shape[1], slots % cache.shape[1]), held))
            elif _kv_heads(m, cache):
                if kind in ("auto", "bfloat16"):
                    held = cache.dtype
                elif (kind in ("fp8", "fp8_e4m3")
                        and getattr(m, "_v_scale_float", m._k_scale_float) == m._k_scale_float):
                    held = partial(_fp8_values, scale=m._k_scale_float)
                else:
                    raise RuntimeError(f"{m.layer_name}: a {kind} cache is not audited")
                slots = live(slots)
                # View as [block, token, head, width] so (block, offset) reads and index_put_ mutate cache in place.
                rows.append((cache.transpose(1, 2), (slots // cache.shape[2], slots % cache.shape[2]), held))
            else:
                raise RuntimeError(f"{m.layer_name}: unrecognized attention cache layout")
        else:
            md = metadata.get(getattr(m, "prefix", None))
            if md is None:
                continue
            if _qsa_index(m, cache):
                # Both QSA tables expose physical state rows, including wraparound and padding.
                slots = live(md.slot_mapping)
                rows.append((cache, (slots // cache.shape[1], slots % cache.shape[1]), cache.dtype))
                continue
            # 132 B a token for FP8 keys, 68 B for MXFP4 (dsa_cache.py:64-69, head 128).
            if cache.dim() != 3 or cache.dtype != torch.uint8 or cache.shape[-1] not in (132, 68):
                raise RuntimeError(f"{m.prefix}: unrecognized indexer cache layout")
            held = partial(_index_pages, page=cache.shape[1])
            rows.append((cache, ((live(md.slot_mapping) // cache.shape[1]).unique(),), held))
    return rows


def _row_pieces(buffer, index: tuple) -> list[tuple]:
    """Split a row index into budgeted runs, keeping an individual row intact."""
    from goldsplit.integrations.sglang_nodes import _PIECE

    width = max(1, buffer[tuple(i[:1] for i in index)].numel())
    step = max(1, _PIECE // width)
    return [tuple(i[s : s + step] for i in index) for s in range(0, index[0].numel(), step)]


def _track_projection():
    """Exclude the dummy sampler and warmup steps from eager projection coverage."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from goldsplit.integrations.vllm_cache_audit import _WARMUP

    original = GPUModelRunner.sample
    if getattr(original, "_goldsplit_live", False):
        return

    @functools.wraps(original)
    def sample(self, hidden_states, input_batch, *args, **kwargs):
        live = any(not _WARMUP.fullmatch(rid) for rid in input_batch.req_ids)
        token = _LIVE_PROJECTION.set(live)
        try:
            return original(self, hidden_states, input_batch, *args, **kwargs)
        finally:
            _LIVE_PROJECTION.reset(token)

    sample._goldsplit_live = True
    GPUModelRunner.sample = sample


def _hold_audit_until_started():
    """Grade no node call until vLLM's own start-up steps are over.

    The last one runs ``max_num_seqs`` copies of a padding row, so one row's rounding
    filled a whole window and failed three bundles on calls no client is served
    (``model.layers.40``, 2026-12-28 and 2026-12-30). Every rank leaves
    ``compile_or_warm_up_model`` before the first request. Ranks meet that request on
    different steps, so switching on it would split their audit draws.
    """
    if _ENGINE["starting"] is not None:  # the target loaded before the drafter
        return
    from vllm.v1.worker.gpu_worker import Worker

    original = Worker.compile_or_warm_up_model

    @functools.wraps(original)
    def compile_or_warm_up_model(self):
        times = original(self)
        _ENGINE["starting"] = False
        return times

    Worker.compile_or_warm_up_model = compile_or_warm_up_model
    _ENGINE["starting"] = True


def make_vllm_node_dispatcher(
    slot: str,
    module,
    stock: Callable[..., object],
    sealed: list[tuple],
    *,
    registry=None,
    node_name: str | None = None,
) -> Callable[..., object]:
    """Build the Dynamo- and CUDA-graph-safe replacement ``forward`` for one vLLM node."""
    import torch

    from goldsplit import audit as _audit
    from goldsplit import receipts as _receipts
    from goldsplit.dispatch import _dynamo_compiling, _flashinfer_tuning, _in_cuda_graph
    from goldsplit.integrations.sglang_dsa_state import state_values
    from goldsplit.integrations.sglang_nodes import (
        _ROW_BAR,
        _call_facts,
        _descriptor,
        _grade,
        _host_piece,
        _once,
        _rebound,
        _row_errors,
        _tensors,
    )
    from goldsplit.registry import REGISTRY

    reg = REGISTRY if registry is None else registry
    prepared: dict[int, object] = {}
    resolved: dict[tuple, object] = {}
    _miss = object()
    reported = False
    node_key = node_name or slot
    stock_history = {}
    tensor_cls = torch.Tensor
    invoking_get = _receipts._INVOKING.get
    invoke_fn = _receipts.invoke
    completed_fn = _receipts.completed
    audit_state = _audit._state
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", _dynamo_compiling)
    modules = sys.modules

    @torch.compiler.disable  # graph-break Dynamo here so stock is never silently compiled around a candidate
    @functools.wraps(stock)
    def dispatched(*args, **kwargs):
        nonlocal reported
        if invoking_get() or is_compiling() or not reg.active:
            return stock(*args, **kwargs)
        if slot == "logits_processor" and not _LIVE_PROJECTION.get():
            return stock(*args, **kwargs)
        if "flashinfer.autotuner" in modules and _flashinfer_tuning():
            return stock(*args, **kwargs)
        in_graph = _in_cuda_graph()
        expected = twin = None
        if not in_graph and audit_state["rate"] != 0.0 and not _ENGINE["starting"] and _audit.sampled(node_key):
            changed = _rebound(sealed)
            if changed is not None:
                failure = RuntimeError(
                    f"a method inside node {slot!r} was rebound after binding ({changed})"
                )
                _receipts.failed(slot, failure, phase="entry")
                raise failure
            handed = _once(_tensors((args, kwargs), []))
            before = [t.clone() for t in handed]
            # A GDN verification can leave updates in scratch pages. In a
            # fully sampled audit both stock calls have their own prior state.
            gdn, replay = {}, {}
            rows = _state_rows(module, gdn=gdn)
            if gdn and audit_state["rate"] == 1.0 and kwargs.get("positions") is not None:
                from goldsplit.integrations.vllm_gdn_audit import SpeculativeStates

                for buffer, index, _ in rows:
                    if (info := gdn.get(id(buffer))) is not None:
                        md, block = info
                        replay[id(buffer)] = SpeculativeStates(buffer, md, kwargs["positions"],
                                                               stock_history.setdefault(id(buffer), {}), index[0],
                                                               block_size=block)
            pieces = [_row_pieces(buffer, index) for buffer, index, _ in rows]
            # More than one piece waits on the host (sglang_nodes._references).
            saved = [[buffer[p] if len(ps) < 2 else _host_piece(buffer[p]) for p in ps]
                     for (buffer, _, _), ps in zip(rows, pieces)]

            def run_stock_ref(keep):
                try:
                    for state in replay.values():
                        state.seed()
                    out = _audit.capture_reference(
                        slot, lambda: _once(_tensors(stock(*args, **kwargs), [], fields=True))
                    )
                    return None if out is None else keep(out)
                finally:
                    for tensor, held in zip(handed, before):
                        if not torch.equal(tensor, held):
                            tensor.copy_(held)
                    for (buffer, _, _), ps, parts in zip(rows, pieces, saved):
                        for p, part in zip(ps, parts):
                            buffer.index_put_(p, part.to(buffer.device))

            def graded(outputs):
                """Row errors of a result and of the live state rows against stock's."""
                if len(outputs) != len(expected[0]):
                    raise ValueError("the result does not have stock's tensor structure")
                found = [_row_errors(a.detach(), e, 0) for a, e in zip(outputs, expected[0])]
                for (buffer, _, held), ps, answer in zip(rows, pieces, expected[1]):
                    state = replay.get(id(buffer))
                    parts, bound = [], []
                    for p, e in zip(ps, answer):
                        keep, bkeep = (None, ()) if state is None else state.graded_rows(p[0])
                        if keep is None:
                            parts.append(_row_errors(state_values(buffer[p], held), e.to(buffer.device), 0))
                        elif keep:
                            sub = (p[0][keep], *p[1:])
                            parts.append(_row_errors(state_values(buffer[sub], held), e[keep].to(buffer.device), 0))
                        if bkeep:
                            sub = (p[0][bkeep], *p[1:])
                            bound.append(_row_errors(state_values(buffer[sub], held).flatten(0, 1),
                                                     e[bkeep].to(buffer.device).flatten(0, 1), 0))
                    found.append(torch.cat(parts) if parts else torch.empty(0))
                    if state is not None:
                        found.append(torch.cat(bound) if bound else torch.empty(0))
                return found

            expected = run_stock_ref(lambda out: (
                [t.detach().clone() for t in out],
                [[_host_piece(state_values(buffer[p], held)) for p in ps]
                 for (buffer, _, held), ps in zip(rows, pieces)],
            ))
            if expected is not None:
                for (buffer, index, _), answer in zip(rows, expected[1]):
                    state = replay.get(id(buffer))
                    if state is not None:
                        state.remember(index[0], answer)
                try:
                    twin = run_stock_ref(graded)
                except ValueError:
                    _audit.compare_error(slot)
                    logger.exception("vllm node audit: stock disagrees with itself: node=%s", node_key)
        a0 = args[0] if args else None
        if isinstance(a0, tensor_cls) and a0.ndim and a0.is_floating_point():
            key = (in_graph, a0.dtype, a0.shape[-1], (a0.device.index or 0) if a0.is_cuda else None)
        else:
            facts = _call_facts(module, args, kwargs)
            if facts is None:
                return stock(*args, **kwargs)
            key = (in_graph, *facts)
        hit = resolved.get(key, _miss)
        if hit is _miss:
            impl = reg.select(slot, _descriptor(key[1:], in_graph)).impl
            if impl is None:
                hit = None
            else:
                target = prepared.get(id(impl), _miss)
                if target is _miss:
                    target = prepared[id(impl)] = (
                        invoke_fn(slot, impl.prepare, module, phase="prepare")
                        if impl.prepare is not None
                        else module
                    )
                hit = (impl.entry, target)
            resolved[key] = hit
        if hit is None:
            return stock(*args, **kwargs)
        entry, target = hit
        result = invoke_fn(slot, entry, target, *args, kwargs=kwargs or None)
        if expected is not None and twin is not None:
            try:
                actual = graded(_once(_tensors(result, [], fields=True)))
                grade = _grade(slot, id(module), actual, twin, node_name=node_key)
                if grade is not None and grade[0] < _ROW_BAR and not reported:
                    logger.error(
                        "vllm node audit mismatch: node=%s tensor_position=%d passing_fraction=%.6f",
                        node_key,
                        grade[1],
                        grade[0],
                    )
                    reported = True
            except ValueError:
                _audit.compare_error(slot)
                logger.exception("vllm node audit comparison failed: node=%s", node_key)
        completed_fn(slot, in_graph=in_graph)
        return result

    return dispatched


def _route_bound_dense(hybrid: object, bound: list) -> None:
    """Send bound dense MLPs through their module call inside the hybrid step.

    Stock's ``run_dense`` reads the projections directly; ``run_stock_moe`` is the SP
    module call the eager decoder layer makes for the same layer.
    """
    mod = sys.modules[type(hybrid).__module__]
    stock = mod.run_dense
    held = getattr(stock, _DENSE_ROUTED, None)
    if held is None:
        held = []

        @functools.wraps(stock)
        def run_dense(mlp, x):
            return mod.run_stock_moe(mlp, x) if any(mlp is m for m in held) else stock(mlp, x)

        setattr(run_dense, _DENSE_ROUTED, held)
        mod.run_dense = run_dense
    held.extend(m for m in bound if all(m is not h for h in held))


def reconcile_specialized_decode(model: object, bound_names: list[str]) -> None:
    """Keep Kimi K3.1 ``specialized_decode`` from bypassing bound candidate modules.

    The hybrid step (TP attention groups, EP MoE) runs each decoder layer's parts
    itself: a layer without a ``HybridAttention`` entry calls ``layer.self_attn``,
    and a MoE layer without a ``TpSharedMoe`` entry calls ``layer.mlp`` on its SP
    shard (``run_moe`` -> ``run_stock_moe``). Popping the bound layers' entries
    keeps their module calls inside the captured graph while the other layers stay
    specialized. ``TpSharedMoe`` calls a MoE node's ``experts`` and
    ``routed_output_transform`` as modules, so a node bound under those keeps it
    (unless its fold path is set), and a bound dense MLP is routed through the SP
    module call; the identity control on every ``mlp`` ran 13% under stock while a
    bound dense MLP declined the plan (B300 Kimi K3.1, 2026-12-11). A whole MoE ``mlp``
    cannot keep it: ``TpSharedMoe.run`` takes the group's rows and all-reduces a
    column-split shared expert, not ``mlp.forward``'s row shard, so it pays the module
    path (identity 58.2 against stock 63.6 tok/s per user, 8x B300, 2026-12-11). Anything else a
    bound module would be bypassed by (the root, a whole decoder layer, a child of a
    dense MLP, any other module, or a non-hybrid decode)
    makes ``plan`` decline every step instead: the forward then runs the stock
    module loop, and ``decode.normalize`` applies the final norm that
    ``needs_norm_in_logits = False`` moved out of ``compute_logits``. Setting
    ``specialized_decode`` to None would skip that norm. Wraps
    ``build_specialized_decode`` because ``KimiK3ModelState`` builds it after
    ``BaseModelLoader.load_model`` returns.

    The specialized DSpark drafter's forward (``drafter/model.py:334-392``), installed
    while the drafter loads, calls each draft layer's ``mlp`` but runs the layer, its
    norms and, under DCP, its attention itself; any other bound draft module clears it,
    so the stock ``K3DSparkModel.forward`` runs (``drafter/model.py:72-82``).
    """
    if not bound_names:
        return
    backbone = getattr(model, "model", None)
    if getattr(backbone, "specialized_forward", None) is not None and any(
        _MLP_RE.match(name) is None for name in bound_names
    ):
        backbone.specialized_forward = None
    lm = model.get_language_model() if hasattr(model, "get_language_model") else model
    attn_layers = {
        int(m.group(1)) for name in bound_names if (m := _ATTN_RE.match(name)) is not None
    }
    mlp_bound: dict[int, set[str | None]] = {}
    for name in bound_names:
        if (m := _MLP_RE.match(name)) is not None:
            mlp_bound.setdefault(int(m.group(1)), set()).add(m.group(2))
    disable_all = any(
        name == "model"
        or _LAYER_RE.match(name) is not None
        or (_ATTN_RE.match(name) is None and _MLP_RE.match(name) is None)
        for name in bound_names
    )

    def _apply(target) -> None:
        sd = getattr(target, "specialized_decode", None)
        if sd is None:
            return
        hybrid = getattr(sd, "hybrid", None)
        layers = {layer.layer_idx: layer for layer in sd.layers}
        dense = [i for i in mlp_bound if not layers[i].is_moe_layer]
        # A dense layer's MLP runs as run_dense: its projections, never mlp.forward.
        if disable_all or hybrid is None or any(mlp_bound[i] != {None} for i in dense):
            sd.plan = lambda positions, intermediate_tensors: None
            # The TP decode embeds 1..PREPARED_MAX rows with its own gather.
            sd.embed_input_ids = sd.backbone.embed_input_ids
            return
        if dense:
            _route_bound_dense(hybrid, [layers[i].mlp for i in dense])
        for idx in attn_layers:
            sd.attention.pop(idx, None)
        for idx, children in mlp_bound.items():
            shared = hybrid.tpmoe.get(idx)
            if shared is not None and (
                not children <= _TPMOE_CALLED or getattr(shared, "fold", None) is not None
            ):
                hybrid.tpmoe.pop(idx)

    _apply(lm)
    builder = getattr(lm, "build_specialized_decode", None)
    if callable(builder) and not getattr(builder, _SD_WRAPPED, False):
        @functools.wraps(builder)
        def wrapped_build(*args, **kwargs):
            result = builder(*args, **kwargs)
            _apply(lm)
            return result

        setattr(wrapped_build, _SD_WRAPPED, True)
        lm.build_specialized_decode = wrapped_build


def bind_vllm_model(
    model,
    model_config=None,
    *,
    registry=None,
    draft: bool = False,
) -> list[str]:
    """Bind every registered model-node slot onto a loaded vLLM ``nn.Module``."""
    import torch

    from goldsplit import receipts as _receipts
    from goldsplit.integrations.sglang_nodes import _seal, node_pattern
    from goldsplit.registry import REGISTRY
    from goldsplit.seams import scheduler_address

    reg = REGISTRY if registry is None else registry
    named = dict(model.named_modules(remove_duplicate=False))
    if not draft and "logits_processor" in reg.slots():
        # A multimodal wrapper keeps the LM projection beside the decoder, outside model.layers.
        if "logits_processor" not in named and "language_model.logits_processor" in named:
            named["logits_processor"] = named["language_model.logits_processor"]
        _track_projection()
    body = getattr(model, "model", None)
    if "model" not in named and isinstance(body, torch.nn.Module):
        named.update(body.named_modules(prefix="model", remove_duplicate=False))
    if "model" not in named and hasattr(model, "get_language_model"):
        lm = model.get_language_model()
        lm_body = getattr(lm, "model", None)
        if isinstance(lm_body, torch.nn.Module):
            named.update(lm_body.named_modules(prefix="model", remove_duplicate=False))
    # TransformersForCausalLM wraps HF model under ``model.model`` (e.g. SmolLM2-135M).
    if "model.layers.0" not in named and "model.model.layers.0" in named:
        inner = named.get("model.model")
        if isinstance(inner, torch.nn.Module):
            named.update(inner.named_modules(prefix="model", remove_duplicate=False))

    if draft and "logits_processor" in named:
        named[_DRAFT_HEAD] = named["logits_processor"]

    # ``model_config`` is the target's for the drafter too (dspark/utils.py:99-131). DSpark
    # names draft layer k by the target's depth plus k (dspark_mla.py:97-112), the slot
    # address, and its module list holds it as ``model.layers.<k>``.
    hf_config = getattr(model_config, "hf_config", None) if model_config is not None else None
    depth = getattr(getattr(hf_config, "text_config", hf_config), "num_hidden_layers", None)
    depth = depth if isinstance(depth, int) and depth > 0 else None

    def draft_layer(name: str) -> int | None:
        found = _LAYER_INDEX_RE.match(name)
        return None if found is None or depth is None or int(found[1]) < depth else int(found[1]) - depth

    bound: dict[str, str] = {}
    slots = [
        slot
        for slot in sorted(reg.slots())
        if not scheduler_address(slot) and (slot == _DRAFT_HEAD or draft_layer(slot) is not None) == draft
    ]
    for slot in slots:
        k = draft_layer(slot)
        pattern = node_pattern(slot if k is None else _LAYER_INDEX_RE.sub(f"model.layers.{k}", slot, 1))
        names = [name for name in named if pattern.match(name)]
        names = [n for i, n in enumerate(names) if all(named[m] is not named[n] for m in names[:i])]
        error = None
        if not names:
            error = f"node slot {slot!r} names no module of the served vLLM model"
        for name in names:
            clash = next(
                (
                    other
                    for other in bound
                    if named[other] is named[name]
                    or other.startswith(name + ".")
                    or name.startswith(other + ".")
                ),
                None,
            )
            if clash is not None:
                error = f"node {name!r} of {slot!r} overlaps node {clash!r} of {bound[clash]!r}"
                break
            bound[name] = slot
        if error is not None:
            failure = RuntimeError(error)
            _receipts.failed(slot, failure, phase="prepare")
            raise failure

    seals: dict[str, list[tuple]] = {name: [] for name in bound}
    for name, slot in bound.items():
        mod = named[name]
        k = draft_layer(slot)
        node_label = name if k is None else _LAYER_INDEX_RE.sub(f"model.layers.{depth + k}", name, 1)
        mod.forward = make_vllm_node_dispatcher(
            slot,
            mod,
            mod.forward,
            seals[name],
            registry=reg,
            node_name=node_label,
        )
    for name in bound:
        seals[name].extend(_seal(named[name]))
    bound_names = sorted(bound)
    reconcile_specialized_decode(model, bound_names)
    return bound_names


def _install_model_loader_hook() -> None:
    """Wrap ``BaseModelLoader.load_model`` so workers load and bind candidate node slots."""
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    if _STOCK_LOAD in BaseModelLoader.__dict__:
        return
    stock_load = BaseModelLoader.load_model

    @functools.wraps(stock_load)
    def load_model(self, vllm_config, model_config, prefix: str = ""):
        model = stock_load(self, vllm_config, model_config, prefix=prefix)
        if _truthy(os.environ.get("GOLDSPLIT_ACTIVE")):
            from goldsplit.integrations import vllm_cache_audit

            _active_bundle_roles()  # receipts a missing or malformed bundle before the manifest read below
            if vllm_cache_audit.wanted(os.environ["GOLDSPLIT_BUNDLE_PATH"].strip()):
                vllm_cache_audit.install()
            _hold_audit_until_started()
        if not _load_bundle_for_role("worker"):
            return model
        from goldsplit.registry import REGISTRY

        primary_cfg = getattr(vllm_config, "model_config", None)
        is_draft = (
            primary_cfg is not None and model_config is not primary_cfg
        ) or ("draft" in (prefix or "").lower())
        bind_vllm_model(model, primary_cfg or model_config, registry=REGISTRY, draft=is_draft)
        return model

    setattr(BaseModelLoader, _STOCK_LOAD, stock_load)
    BaseModelLoader.load_model = load_model


def register() -> None:
    """Entry-point target invoked by ``vllm.plugins.load_general_plugins()`` in every process."""
    active = _truthy(os.environ.get("GOLDSPLIT_ACTIVE"))
    receipt_dir = os.environ.get("GOLDSPLIT_SEAM_RECEIPT_DIR", "").strip()
    teacher_entropy = os.environ.get("GOLDSPLIT_TEACHER_ENTROPY", "").strip() == "1"
    if not (active or receipt_dir or teacher_entropy):
        return
    if teacher_entropy:
        _install_teacher_entropy_hooks()
    if active or receipt_dir:
        try:
            from goldsplit.integrations.vllm_scheduler import _install_scheduler_cls_hook

            _install_model_loader_hook()
            _install_scheduler_cls_hook()
        except Exception as exc:  # noqa: BLE001 - never silently fall back to stock
            if active:
                _record_load_failure(os.environ.get("GOLDSPLIT_BUNDLE_PATH", "").strip(), exc)
                raise
            logger.exception("goldsplit vllm_plugin hook installation failed")
            raise
