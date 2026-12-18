"""Check the KV behind every prefix a vLLM ``tree_cache`` bundle serves, in each TP worker.

The bundle's ``KVCacheManager`` runs in the EngineCore and hands out block ids; the bytes
live in the workers. Each worker wraps the V2 runner's request bookkeeping
(``v1/worker/gpu/model_runner.py:1945-1957``). Before ``finish_requests`` drops any row it
records, for every block its requests' own forward passes completed, the pair (digest of
the token prefix through it, hash of what this rank holds for it). After
``update_requests`` (block appends, zeroing and copy-on-write applied, nothing yet read by
the forward) it requires every block a new or resumed request is served, by the GPU
prefix cache or loaded from the host tier, to hash to a recorded pair for that prefix.
The check is on content, so a host round trip that brings the bytes back passes.

A unit is ``cache_hit_alignment_tokens`` (where hits land). For a DCP-sharded group a
rank holds the unit's tokens its slot kernel maps to it (``block_table.py:404-420``):
rows of every drawn MLA cache and per-token key and scale bytes of every drawn indexer
page. The DSpark drafter's group is replicated (DCP 1): every token, each of the rank's
KV heads; a hit leaves units below its window unread and unchecked. A Mamba-family
group (KDA) holds one state page per block, the state after the request's last token
in that block (``attention/backends/utils.py:1331-1391``): the
state the served prefix ends on must be present and recorded. ``_LAYERS`` layers per
group and layout are drawn once per rank, as SGLang draws them (``sglang_cache.py``).

In the audit role every checked request folds one ``matched_ratio`` unit into the slot's
receipts on this rank; in a timed role (unless ``GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY=1``
skips the check, as on SGLang) a mismatch published on the device stops the engine.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import partial

from goldsplit.integrations.sglang_cache import _CELLS, _LAYERS, _MODULI, _SAMPLE, ADDRESS, CONTENT_AUDIT_ONLY_ENV, _powers

_STOCK = "_goldsplit_vllm_cache_audit"
# The worker's own warmup requests (warmup.py:276, 319, 462, 683; their callers' prefixes), e.g. 2026-12-11's
# ``_context_warmup_0_`` served 66,560 tokens of a never-computed context. A served request cannot match: the engine
# suffixes every client id with ``-`` and 8 random characters (input_processor.py:374-392). All of them run before the
# worker reports ready (gpu_worker.py:1138-1149), so the exemption ends at the first served request (audit 2026-12-11).
_WARMUP = re.compile(r"_[a-z0-9_]*warmup_(?:\d+|decode|prefill_\d+)_")


def wanted(bundle: str) -> bool:
    """Whether this worker checks the cache: the bundle serves ``tree_cache`` and the content check is on."""
    from goldsplit import audit
    from goldsplit.manifest import load_manifest

    if not any(op.slot == ADDRESS for op in load_manifest(bundle).ops):
        return False
    return os.environ.get(CONTENT_AUDIT_ONLY_ENV) != "1" or audit._rate() > 0


def install() -> None:
    """Wrap ``GPUModelRunner.finish_requests`` (record) and ``update_requests`` (check) once per process."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if _STOCK in GPUModelRunner.__dict__:
        return
    finish, update = GPUModelRunner.finish_requests, GPUModelRunner.update_requests

    def finish_requests(self, scheduler_output):
        _audit(self).record(scheduler_output)
        return finish(self, scheduler_output)

    def update_requests(self, scheduler_output):
        update(self, scheduler_output)
        _audit(self).check(scheduler_output)

    setattr(GPUModelRunner, _STOCK, (finish, update))
    GPUModelRunner.finish_requests, GPUModelRunner.update_requests = finish_requests, update_requests


def _audit(runner) -> "CacheAudit":
    audit = runner.__dict__.get(_STOCK)
    if audit is None:
        audit = runner.__dict__[_STOCK] = CacheAudit(runner)
    return audit


def _refuse(message: str):
    from goldsplit import receipts

    failure = RuntimeError(f"{ADDRESS}: {message}")
    receipts.failed(ADDRESS, failure, phase="entry")
    raise failure


@dataclass
class _Group:
    block: int  # tokens per block on this rank
    sharded: bool
    state: bool  # one Mamba-family state page per block
    tensors: list = field(default_factory=list)  # (tensor, kind) drawn on this rank
    reads_from: object = None  # request length -> first token a hit's forward reads (the image's hit_start_block)
    ring: bool = False


@dataclass
class _Req:
    row: int
    blocks: list  # block ids per group, as the worker's block table holds them
    prefill: int = 0
    tokens: int = 0  # tokens digested so far
    sums: list = field(default_factory=lambda: [0] * len(_MODULI))
    ends: list = field(default_factory=list)  # digest at each unit end
    last: int = 0  # digest at ``tokens``
    units: int = 0  # units recorded or served
    state_at: int = 0  # token count whose state is recorded or served
    step: tuple = (0, 0)  # (computed before, scheduled) of the request's last scheduled step
    checkpoints: dict | None = None


def _kv_heads(module, cache):
    if cache.dim() != 4 or cache.shape[1] != getattr(module, "num_kv_heads", -1):
        return False
    if type(module).__name__ == "Qwen4ExpQSAAttention":
        return cache.shape[3] == 2 * module.head_dim
    return hasattr(module, "head_size") and cache.shape[3] == module.head_size + getattr(module, "head_size_v", 0)


def _qsa_index(module, cache):
    return (type(module).__name__ in ("QSARawKeyCache", "QSACompressedKeyCache")
            and cache.dim() == 4 and cache.shape[2:] == (1, module.head_size) and cache.dtype == module.dtype)


class CacheAudit:
    """One rank's record of which prefix each block it saw computed holds."""

    def __init__(self, runner) -> None:
        import torch

        from vllm.model_executor.layers.mamba.abstract import get_kv_cache_checkpoint_alignment
        from vllm.v1.core.kv_cache_utils import is_mamba_group

        from goldsplit import audit

        self.torch, self.runner = torch, runner
        config = runner.vllm_config
        self.checkpoint = dict(hash_block_size=config.cache_config.hash_block_size,
                               checkpoint_alignment=get_kv_cache_checkpoint_alignment(config),
                               cache_hit_alignment_tokens=config.cache_config.cache_hit_alignment_tokens,
                               num_hash_lookahead_tokens=config.num_hash_lookahead_tokens)
        self.unit = config.cache_config.cache_hit_alignment_tokens
        self.dcp, self.rank, self.interleave = runner.dcp_size, runner.dcp_rank, runner.cp_interleave
        spec = config.speculative_config
        self.lag = 1 + (spec.num_speculative_tokens if spec is not None else 0)
        self.audited = audit._rate() > 0
        self.device = runner.device
        seed = int.from_bytes(os.urandom(8), "little") >> 1
        self.draws = torch.Generator().manual_seed(seed)
        context = config.compilation_config.static_forward_context
        self.groups: list[_Group] = []
        unfamiliar: dict[tuple, list] = {}
        # A packed row binds kernel page j of block b at b * stride + j (worker/utils.py:401-441): Kimi's 64-token
        # indexer pages sit 4,608 apart, not 20, which read the wrong bytes on the 2026-12-11 audit boot.
        strides = {n: ag.kernel_block_stride for groups in runner.attn_groups for ag in groups for n in ag.layer_names}
        for g in runner.kv_cache_config.kv_cache_groups:
            # A DSpark drafter's DFlash sliding window backs only the blocks a draft reads: a hit for an L-token
            # request leaves those wholly below L - reach null (single_type_kv_cache_manager.py:1572-1578, 1604).
            group = _Group(g.block_size, g.dcp_sharded, is_mamba_group(g))
            if hasattr(g.manager_cls, "hit_start_block"):
                group.reads_from = partial(g.manager_cls.hit_start_block, g.manager_config, block_size=1)
            elif g.manager_cls.__name__ == "CircularBufferManager" and not g.manager_cls.prefix_cacheable(g.manager_config):
                # The raw compressor ring owns a fresh block per request. Only complete groups can be reused.
                if not all(type(context[n]).__name__ == "QSARawKeyCache"
                           and self.unit % context[n].compress_ratio == 0 for n in g.layer_names):
                    raise RuntimeError(f"{ADDRESS}: unknown circular cache")
                group.ring = True
                self.groups.append(group)
                continue
            elif not group.state and g.manager_cls.__name__ != "FullAttentionManager":
                raise RuntimeError(f"{ADDRESS}: unknown prefix manager {g.manager_cls}")
            if not group.state and (group.block * (self.dcp if group.sharded else 1) % self.unit
                                    or self.unit % (self.interleave * (self.dcp if group.sharded else 1))):
                raise RuntimeError(f"{ADDRESS}: a {g.block_size}-token group does not tile "
                                   f"{self.unit}-token hits on this DCP layout")
            kinds: dict[str, list] = {}
            for name in g.layer_names:
                held = self._layout(context[name], group.state)
                if held is None:  # gathered so one boot names every layer the check cannot read
                    cache = getattr(context[name], "kv_cache", None)
                    found = re.match(r"(.*?\.)(\d+)(\..*)$", name) or re.match(r"()()(.*)$", name)
                    key = (f"{type(cache).__name__}{tuple(getattr(cache, 'shape', ()))}", found[1], found[3])
                    unfamiliar.setdefault(key, []).append(found[2])
                for tensor, kind in held or ():
                    kinds.setdefault(kind, []).append((tensor, kind, strides.get(name, 0)))
            for rows in kinds.values():
                picks = torch.randperm(len(rows), generator=self.draws)[:_LAYERS].tolist()
                group.tensors += [rows[i] for i in sorted(picks)]
            self.groups.append(group)
        if unfamiliar:
            # The 2026-12-11 Kimi boot refused layer 93 alone (the drafter's 4-dim cache); one refusal now lists all.
            rows = [f"  {layout} at {head}{'{' + ','.join(ids) + '}' if any(ids) else ''}{tail}"
                    for (layout, head, tail), ids in unfamiliar.items()]
            more = f"\n  ... and {len(rows) - 6} more" if len(rows) > 6 else ""
            raise RuntimeError(f"{ADDRESS}: unrecognized cache layout for the content check:\n"
                               + "\n".join(rows[:6]) + more)
        count = runner.max_model_len + 2
        self.powers = [_powers(b, p, count).numpy() for p, b in _MODULI]
        self.inverses = [_powers(pow(b, -1, p), p, count).numpy() for p, b in _MODULI]
        self.mix = torch.randint(1, _MODULI[1][0], (len(_MODULI), 2), generator=self.draws).tolist()
        self.weights: dict[tuple, object] = {}
        self.table = torch.zeros(_CELLS, dtype=torch.bool, device=self.device)
        self.bad = torch.zeros((), dtype=torch.int32, device=self.device)
        cuda = self.device.type == "cuda"
        self.flag = torch.zeros((), dtype=torch.int32, pin_memory=cuda)
        self.event = torch.cuda.Event() if cuda else None
        self.reqs: dict[str, _Req] = {}
        self.serving = False

    def _layout(self, module, state):
        """The tensors one layer holds and their layout, or None for an unfamiliar one (refused, not skipped).

        Token caches are held as ``[block, head, token, width]`` (``kv_cache_interface.py:299-315``): MLA's squeezed
        ``[B, N, C]`` (``mla_attention.py:860-862``) gains its one head back; a GQA layer, like the DSpark drafter's
        layer 93 refused on 2026-12-11, keeps its rank's KV heads with each token's K then V in the width."""
        torch = self.torch
        cache = getattr(module, "kv_cache", None)
        if isinstance(cache, tuple) and state:
            return [(t, "state") for t in cache if t.numel()]
        if torch.is_tensor(cache) and cache.dim() == 3 and not state:
            if cache.dtype == torch.uint8 and cache.shape[-1] in (68, 132):
                return [(cache, "index")]
            if cache.shape[-1] == getattr(module, "kv_lora_rank", -1) + getattr(module, "qk_rope_head_dim", 0):
                return [(cache.unsqueeze(1), "mla")]
        if torch.is_tensor(cache) and not state:
            if _kv_heads(module, cache):
                return [(cache, "kv")]
            if _qsa_index(module, cache) and type(module).__name__ == "QSACompressedKeyCache":
                if self.unit % module.compress_ratio or self.dcp != 1:
                    raise RuntimeError(f"{ADDRESS}: unsupported compressed index alignment")
                return [(cache.transpose(1, 2), ("compressed", module.compress_ratio))]
        return None

    # Digests: sum_j (t_j + 1) * b**(k-1-j) mod p over the first k tokens, kept as a running sum.
    def _extend(self, req: _Req, tokens) -> None:
        import numpy as np

        tokens = np.asarray(tokens, dtype=np.int64) + 1
        start, end = req.tokens, req.tokens + len(tokens)
        if not len(tokens):
            return
        digests = 0
        for i, (prime, _) in enumerate(_MODULI):
            sums = (np.cumsum(tokens % prime * self.inverses[i][start:end] % prime) + req.sums[i]) % prime
            req.sums[i] = int(sums[-1])
            digests = digests * (1 << 31) + sums * self.powers[i][start:end] % prime
        req.ends += digests[self.unit - 1 - start % self.unit :: self.unit].tolist()
        req.last, req.tokens = int(digests[-1]), end

    def _digest(self, req: _Req, count: int) -> int:
        return req.last if count == req.tokens else req.ends[count // self.unit - 1]

    def _words(self, rows):
        torch = self.torch
        rows = rows.contiguous().view(torch.uint8).reshape(rows.shape[0], -1)
        return rows.view(torch.int32) if rows.shape[1] % 4 == 0 else rows.to(torch.int32)

    def _content(self, gi: int, blocks: list[list[int]], units: list[int]):
        """Hash of each unit's bytes on this rank in group ``gi``: ``blocks[i]`` holds unit ``units[i]``."""
        torch, group = self.torch, self.groups[gi]
        prime = _MODULI[0][0]
        total = torch.zeros(len(units), dtype=torch.int64, device=self.device)
        if group.state:
            index = torch.tensor(blocks, dtype=torch.int64, device=self.device)
        else:
            span = group.block * (self.dcp if group.sharded else 1)
            pos = torch.tensor(units, dtype=torch.int64)[:, None] * self.unit + torch.arange(self.unit)
            off = pos % span
            if group.sharded:
                pos = pos[(off // self.interleave % self.dcp) == self.rank].reshape(len(units), -1)
                off = pos % span
                off = off // (self.interleave * self.dcp) * self.interleave + off % self.interleave
            # A unit lies in one block (checked at construction); the slot is the kernel's (block_table.py:421-428).
            slots = (torch.tensor(blocks, dtype=torch.int64)[:, :1] * group.block + off).to(self.device)
        for n, (tensor, kind, stride) in enumerate(group.tensors):
            if kind == "state":
                words = self._words(tensor[index])
            elif isinstance(kind, tuple):
                # A complete group of logical tokens owns one compressed key.
                ratio, page = kind[1], tensor.shape[2]
                col = slots[:, ::ratio] % group.block // ratio
                block = slots[:, ::ratio] // group.block
                at = block * (stride or group.block // ratio // page) + col // page
                words = self._words(tensor[at, :, col % page])
            else:  # the kernel page of each slot: block b's page j is b * stride + j (stride 0: pages contiguous)
                page = tensor.shape[1 if kind == "index" else 2]
                at_page = slots // group.block * (stride or group.block // page) + slots % group.block // page
                if kind != "index":  # every head this rank holds for each of the unit's tokens
                    words = self._words(tensor[at_page, :, slots % page])
                else:  # page-major: every token's key, then every token's scale (dsa_indexer_mxfp4.py:103-114)
                    row = tensor.shape[2]
                    o = (slots % page)[..., None]
                    at = torch.cat((o * (row - 4) + torch.arange(row - 4, device=self.device),
                                    page * (row - 4) + o * 4 + torch.arange(4, device=self.device)), -1)
                    words = self._words(tensor[at_page[..., None], at // row, at % row])
            words = words.reshape(len(units), -1).to(torch.int64)
            key = (gi, n, words.shape[1])
            if key not in self.weights:
                self.weights[key] = torch.randint(1, prime, (words.shape[1],), generator=self.draws).to(self.device)
            total += words.mul_(self.weights[key]).remainder_(prime).sum(1).remainder_(prime)
        return total.remainder_(prime)

    def _cells(self, gi: int, digests: list[int], content):
        d = self.torch.tensor([(x * 64 + gi) % (1 << 63) for x in digests], dtype=self.torch.int64, device=self.device)
        return [(d % p * a % p + content * b % p) % p % _CELLS for (p, _), (a, b) in zip(_MODULI, self.mix)]

    def _units(self, req: _Req, gi: int, units: list[int]):
        """Each unit's block in group ``gi``, or None for a null or missing block."""
        group = self.groups[gi]
        span = group.block * (self.dcp if group.sharded else 1)
        out = []
        for u in units:
            col = u * self.unit // span
            block = req.blocks[gi][col] if col < len(req.blocks[gi]) else 0
            out.append([block] if block else None)
        return out

    def _pairs(self, req: _Req, upto: int, state: int, *, record: bool = False):
        """(group, digest, block row, unit) for units ``req`` holds below ``upto`` and its state after
        ``state`` tokens, where not yet recorded or served."""
        pairs = []
        units = list(range(req.units, upto // self.unit))
        for gi, group in enumerate(self.groups):
            if group.ring:
                continue
            if group.state:
                if state > req.state_at:
                    # A multi-token speculative decode step (DSpark + ReplaySSM) that overshoots a
                    # mamba_block_size boundary writes the boundary state into the completed block
                    # via kda_recoverssm_commit; record it so prefix hits on that boundary match.
                    if record and req.state_at > 0 and state - req.state_at <= self.lag:
                        start_col = req.state_at // group.block
                        end_col = (state - 1) // group.block
                        for col in range(start_col, end_col):
                            boundary = (col + 1) * group.block
                            if boundary % self.unit == 0 and req.state_at < boundary < state:
                                blk = req.blocks[gi][col] if col < len(req.blocks[gi]) else 0
                                pairs.append((gi, self._digest(req, boundary), [blk] if blk else None, 0))
                    col = (state - 1) // group.block
                    block = req.blocks[gi][col] if col < len(req.blocks[gi]) else 0
                    pairs.append((gi, self._digest(req, state), [block] if block else None, 0))
                continue
            for u, row in zip(units, self._units(req, gi, units)):
                pairs.append((gi, req.ends[u], row, u))
        return pairs

    def _checkpoint_pairs(self, req: _Req, count: int):
        """The prefill checkpoint state the last step exported mid-chunk, located by the image's own rule
        (``mamba/checkpoint.py:18-55``), which the scheduler and the KDA metadata builder share."""
        start, scheduled = req.step
        if req.checkpoints is not None:
            return [(gi, self._digest(req, start + offset), [page], 0)
                    for gi, (offset, page) in req.checkpoints.items() if offset and start + offset <= count]
        from vllm.model_executor.layers.mamba.checkpoint import compute_mamba_prefill_checkpoints

        pairs = []
        for gi, group in enumerate(self.groups):
            if not group.state or not scheduled or self.checkpoint["checkpoint_alignment"] is None:
                continue
            (offset,), (col,) = compute_mamba_prefill_checkpoints(
                [start + scheduled], [scheduled], mamba_block_size=group.block, **self.checkpoint)
            if offset and start + offset <= count:
                block = req.blocks[gi][col] if col < len(req.blocks[gi]) else 0
                pairs.append((gi, self._digest(req, start + offset), [block] if block else None, 0))
        return pairs

    def _hash(self, pairs):
        """Cells of each ``(group, digest, row, unit)`` with a row, per group, in one gather each."""
        out = []
        for gi in range(len(self.groups)):
            mine = [p for p in pairs if p[0] == gi and p[2] is not None]
            if mine:
                content = self._content(gi, [p[2] for p in mine], [p[3] for p in mine])
                out.append(self._cells(gi, [p[1] for p in mine], content))
        return out

    def record(self, scheduler_output) -> None:
        """Record what each live request computed, exact on the device, before any row is dropped."""
        self.poll()
        states = self.runner.req_states
        live = [(rid, req) for rid, req in self.reqs.items() if states.req_id_to_index.get(rid) == req.row]
        if live:
            torch = self.torch
            rows = torch.tensor([req.row for _, req in live], device=self.device)
            done = states.num_computed_tokens.gpu[rows].tolist()
            leaving = scheduler_output.finished_req_ids | set(scheduler_output.preempted_req_ids or ())
            pairs = []
            for (rid, req), count in zip(live, done):
                if count > req.tokens:
                    self._extend(req, states.all_token_ids.gpu[req.row, req.tokens:count].tolist())
                # Live siblings can already read complete prompt pages. Only the generated tail lags behind
                # speculation. The last prompt token is recomputed for logits on a full prefix hit.
                prompt = min(count, max(0, req.prefill - 1))
                upto = count if rid in leaving else max(prompt, count - self.lag)
                pairs += [p for p in self._pairs(req, upto, count, record=True) + self._checkpoint_pairs(req, count)
                          if p[2] is not None]
                req.step = (0, 0)
                if req.checkpoints is not None:
                    req.checkpoints = {}
                req.units, req.state_at = max(req.units, upto // self.unit), max(req.state_at, count)
            for cells in self._hash(pairs):
                for c in cells:
                    self.table[c] = True
        finished = scheduler_output.finished_req_ids | set(scheduler_output.preempted_req_ids or ())
        for rid in finished:
            self.reqs.pop(rid, None)
        if finished and not self.reqs and self.serving:
            # No live requests remain (end of window / pre-flush / shutdown): wait for any trailing verdict.
            self.poll(block=True)

    def check(self, scheduler_output) -> None:
        """Every block a request is served before its first forward must hold a recorded pair for its prefix."""
        from goldsplit import audit

        states, cached = self.runner.req_states, scheduler_output.scheduled_cached_reqs
        scheduled = scheduler_output.num_scheduled_tokens
        for rid, new, computed in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens):
            req = self.reqs.get(rid)
            if req is not None:
                req.step = (computed, scheduled.get(rid, 0))
                for blocks, more in zip(req.blocks, new or ()):
                    blocks.extend(more)
        for new in scheduler_output.scheduled_new_reqs:
            if _WARMUP.fullmatch(new.req_id):  # the engine's synthetic steps, neither recorded nor checked
                if self.serving:
                    _refuse(f"request {new.req_id} carries an engine warmup id after serving began")
                continue
            self.serving = True
            if new.lora_request is not None or new.mm_features:
                raise RuntimeError(f"{ADDRESS}: LoRA and multimodal prefixes are not digested by the content check")
            served = new.num_computed_tokens
            if served % self.unit:
                _refuse(f"it served {served} tokens, off the {self.unit}-token hit grid")
            req = self.reqs[new.req_id] = _Req(states.req_id_to_index[new.req_id], [list(b) for b in new.block_ids],
                                               prefill=len(new.prefill_token_ids), step=(served, scheduled.get(new.req_id, 0)))
            self._extend(req, new.prefill_token_ids[:served])
            # A unit no forward of this request reads (below a drafter window) holds nothing to check, null or not.
            for gi, group in enumerate(self.groups):
                if group.ring:
                    blocks = req.blocks[gi]
                    if len(blocks) != 1 or not blocks[0] or any(
                            other is not req and blocks == other.blocks[gi] for other in self.reqs.values()):
                        _refuse("missing or shared circular state")
            reads = [g.reads_from(len(new.prefill_token_ids)) if g.reads_from else 0 for g in self.groups]
            pairs = [p for p in self._pairs(req, served, served)
                     if self.groups[p[0]].state or (p[3] + 1) * self.unit > reads[p[0]]]
            req.units, req.state_at = served // self.unit, served
            missing = sum(p[2] is None for p in pairs)
            attention = [p for p in pairs if not self.groups[p[0]].state]
            if len(attention) > _SAMPLE:
                keep = self.torch.randperm(len(attention), generator=self.draws)[:_SAMPLE].tolist()
                pairs = [p for p in pairs if self.groups[p[0]].state] + [attention[i] for i in sorted(keep)]
            found = [self.table[c0] & self.table[c1] for c0, c1 in self._hash(pairs)]
            ok = self.torch.cat(found) if found else self.torch.ones(0, dtype=self.torch.bool, device=self.device)
            if self.audited:
                total = len(pairs)
                matched = int(ok.sum()) if total else 0
                audit.record_fraction(ADDRESS, matched / total if total else 1.0, 1.0, "matched_ratio")
            elif missing:
                _refuse("it served a prefix whose recurrent state block is missing")
            else:
                self.bad.bitwise_or_((~ok).any().to(self.torch.int32))
        if hasattr(scheduler_output, "mamba_prefill_checkpoints"):
            # New schedulers allocate the state destination, which need not be the request's live page.
            checkpoints = scheduler_output.mamba_prefill_checkpoints or {}
            for rid in scheduled:
                if rid in self.reqs:
                    self.reqs[rid].checkpoints = {gi: values[rid] for gi, values in checkpoints.items()
                                                  if rid in values}
        if not self.audited and self.event is not None:
            self.flag.copy_(self.bad, non_blocking=True)
            self.event.record()

    def poll(self, *, block: bool = False) -> None:
        """Refuse on a mismatch the device has published; only ``block=True`` waits for it."""
        if self.audited:
            return
        if self.event is None:
            code = int(self.bad)
        elif block:
            self.event.synchronize()
            code = int(self.flag)
        elif self.event.query():
            code = int(self.flag)
        else:
            return
        if code:
            _refuse("it served a block that does not hold the KV this rank computed for its prefix")
