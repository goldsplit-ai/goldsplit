"""The vLLM ``tree_cache`` content check on one CPU rank: cache layouts, served prefixes and the refusal."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from goldsplit import audit
from goldsplit.integrations import vllm_cache_audit

UNIT = 4


def _runner(monkeypatch, layers: dict, reach: int = 0, dcp: int = 1, strides: dict | None = None):
    for name in ("vllm.model_executor.layers.mamba.abstract", "vllm.v1.core.kv_cache_utils",
                 "vllm.model_executor.layers.mamba.checkpoint"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
        sys.modules[name].__getattr__ = lambda attr: lambda *_: None  # no checkpoint alignment, no Mamba group
    ratios = []
    monkeypatch.setattr(audit, "_rate", lambda: 1.0)
    monkeypatch.setattr(audit, "record_fraction", lambda slot, fraction, bar, mode: ratios.append(fraction))
    manager = SimpleNamespace(hit_start_block=lambda c, n, block_size: max(n - reach, 0) // block_size if reach else 0)
    group = SimpleNamespace(block_size=UNIT, dcp_sharded=dcp > 1, layer_names=list(layers), manager_cls=manager,
                            manager_config=None)
    config = SimpleNamespace(cache_config=SimpleNamespace(hash_block_size=UNIT, cache_hit_alignment_tokens=UNIT),
                             num_hash_lookahead_tokens=0, speculative_config=None,
                             compilation_config=SimpleNamespace(static_forward_context=layers))
    states = SimpleNamespace(req_id_to_index={}, num_computed_tokens=SimpleNamespace(gpu=torch.zeros(8, dtype=int)),
                             all_token_ids=SimpleNamespace(gpu=torch.zeros(8, 64, dtype=int)))
    attn_groups = [[SimpleNamespace(layer_names=[n], kernel_block_stride=s) for n, s in (strides or {}).items()]]
    return SimpleNamespace(vllm_config=config, dcp_size=dcp, dcp_rank=dcp - 1, cp_interleave=1, ratios=ratios,
                           kv_cache_config=SimpleNamespace(kv_cache_groups=[group]), max_model_len=62, req_states=states,
                           none=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
                           attn_groups=attn_groups, device=torch.device("cpu"))


def _serve(runner, rank, rid: str, served: int, blocks: list, tokens: list, compute: int = 0) -> None:
    states = runner.req_states
    row = states.req_id_to_index[rid] = len(states.req_id_to_index)
    new = SimpleNamespace(req_id=rid, num_computed_tokens=served, block_ids=[blocks], prefill_token_ids=tokens,
                          lora_request=None, mm_features=None)
    rank.check(SimpleNamespace(scheduled_cached_reqs=runner.none, num_scheduled_tokens={}, scheduled_new_reqs=[new]))
    if compute:  # its forwards compute `compute` tokens, then it finishes
        states.num_computed_tokens.gpu[row], states.all_token_ids.gpu[row, :compute] = compute, torch.tensor(tokens)
        rank.record(SimpleNamespace(finished_req_ids={rid}, preempted_req_ids=None))


@pytest.mark.parametrize("corrupt", [False, True])
def test_mtp_does_not_hide_complete_prefill_page_from_live_sibling(monkeypatch, corrupt):
    layer = SimpleNamespace(kv_cache=torch.zeros(4, 1, UNIT, 8, dtype=torch.bfloat16),
                            num_kv_heads=1, head_size=4, head_size_v=4)
    runner = _runner(monkeypatch, {"kv": layer})
    runner.vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    rank = vllm_cache_audit.CacheAudit(runner)
    tokens = list(range(UNIT + 2))
    _serve(runner, rank, "producer", 0, [1, 2], tokens)
    runner.req_states.num_computed_tokens.gpu[0] = len(tokens)
    runner.req_states.all_token_ids.gpu[0, :len(tokens)] = torch.tensor(tokens)
    rank.record(SimpleNamespace(finished_req_ids=set(), preempted_req_ids=None))
    if corrupt:
        layer.kv_cache[1, 0, -1, 0] = 1
    _serve(runner, rank, "sibling", UNIT, [1, 3], tokens)
    assert runner.ratios[-1] == (0 if corrupt else 1)


@pytest.mark.parametrize("table", ["kv", "keys"])
def test_qsa_prefix_binds_both_heads_and_last_compressed_key(monkeypatch, table):
    kv = type("Qwen4ExpQSAAttention", (SimpleNamespace,), {})(
        kv_cache=torch.zeros(4, 2, UNIT, 8, dtype=torch.bfloat16), num_kv_heads=2, head_dim=4)
    keys = type("QSACompressedKeyCache", (SimpleNamespace,), {})(
        kv_cache=torch.zeros(4, 2, 1, 8, dtype=torch.bfloat16), head_size=8, dtype=torch.bfloat16, compress_ratio=2)
    runner = _runner(monkeypatch, {"kv": kv, "keys": keys})
    runner.kv_cache_config.kv_cache_groups[0].manager_cls = type("FullAttentionManager", (), {})
    rank = vllm_cache_audit.CacheAudit(runner)
    tokens = list(range(8))
    _serve(runner, rank, "origin", 0, [1, 2], tokens, 8)
    _serve(runner, rank, "hit", 8, [1, 2], tokens)
    assert runner.ratios[-1] == 1
    if table == "kv":
        kv.kv_cache[2, 1, -1, -1] = 1
    else:
        keys.kv_cache[2, -1, 0, -1] = 1
    _serve(runner, rank, "damaged", 8, [1, 2], tokens)
    assert runner.ratios[-1] < 1


def test_drafter_kv_and_mla_layouts_check_a_served_prefix_and_catch_changed_bytes(monkeypatch) -> None:
    layers = {f"model.layers.{i}.self_attn.attn": SimpleNamespace(num_kv_heads=2, head_size=8, head_size_v=8,
              kv_cache=torch.randn(10, 2, UNIT, 16, dtype=torch.bfloat16)) for i in (93, 94)}  # as 2026-12-11's
    layers["mla"] = SimpleNamespace(kv_lora_rank=6, qk_rope_head_dim=2, kv_cache=torch.randn(10, UNIT, 8))
    runner, tokens = _runner(monkeypatch, layers, reach=7), list(range(100, 112))
    rank = vllm_cache_audit.CacheAudit(runner)
    for rid, served, blocks in (("a", 0, [1, 2, 3]), ("b", 8, [0, 2, 9]), ("c", 8, [0, 2, 9]), ("d", 8, [0, 3, 9])):
        layers["model.layers.94.self_attn.attn"].kv_cache[2, 1, 3, 0] += rid == "c"
        _serve(runner, rank, rid, served, blocks, tokens, compute=12 if rid == "a" else 0)
    assert runner.ratios == [1.0, 1.0, 0.0, 0.0]  # b: unit 0 lies below the window (12 - 7); c: a V byte; d: unit 2's


def test_sharded_hit_inside_a_block_reads_packed_indexer_pages_and_skips_engine_warmup(monkeypatch) -> None:
    # Kimi binds 64-token indexer pages 4,608 apart per block (other layers' pages between); here 2-token pages 5 apart.
    raw = torch.randint(0, 256, (50, 2, 68), dtype=torch.uint8)
    layers = {"index": SimpleNamespace(kv_cache=raw[:47]),
              "mla": SimpleNamespace(kv_lora_rank=6, qk_rope_head_dim=2, kv_cache=torch.randn(10, UNIT, 8))}
    runner, tokens = _runner(monkeypatch, layers, dcp=2, strides={"index": 5}), list(range(200, 216))
    rank = vllm_cache_audit.CacheAudit(runner)
    _serve(runner, rank, "_context_warmup_0_", 8, [5, 6], tokens[::-1])  # synthetic context, never computed
    _serve(runner, rank, "a", 0, [1, 2], tokens, compute=16)
    raw[15:17], layers["mla"].kv_cache[3] = raw[5:7], layers["mla"].kv_cache[1]  # copy-on-write of block 1 into 3
    _serve(runner, rank, "b", 4, [3, 4], tokens)  # a 4-token hit inside an 8-token sharded block
    raw[15, 1, 0] += 1  # a key byte of rank 1's second token of unit 0
    _serve(runner, rank, "c", 4, [3, 4], tokens)
    assert runner.ratios == [1.0, 1.0, 0.0] and "_context_warmup_0_" not in rank.reqs
    with pytest.raises(RuntimeError, match="warmup id after serving began"):  # the exemption ends at the first serve
        _serve(runner, rank, "_warmup_1_", 8, [5, 6], tokens[::-1])


def test_refusal_names_every_unfamiliar_layer_in_one_error(monkeypatch) -> None:
    odd = {f"model.layers.{i}.self_attn.attn": SimpleNamespace(kv_cache=torch.zeros(10, 2, UNIT, 16)) for i in (93, 94)}
    odd["model.layers.7.mlp"] = SimpleNamespace(kv_cache=torch.zeros(3))
    with pytest.raises(RuntimeError, match="unrecognized cache layout") as refused:
        vllm_cache_audit.CacheAudit(_runner(monkeypatch, odd))
    assert str(refused.value).splitlines()[1:] == ["  Tensor(10, 2, 4, 16) at model.layers.{93,94}.self_attn.attn",
                                                   "  Tensor(3,) at model.layers.{7}.mlp"]


def test_kda_replayssm_spec_decode_boundary_crossing_records_completed_block(monkeypatch) -> None:
    state_buf = torch.randn(6, 4, 8)
    layers = {"kda": SimpleNamespace(kv_cache=(state_buf,))}
    runner = _runner(monkeypatch, layers)
    runner.vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=4)
    runner.kv_cache_config.kv_cache_groups[0].block_size = 8
    monkeypatch.setattr(sys.modules["vllm.v1.core.kv_cache_utils"], "is_mamba_group", lambda g: True, raising=False)
    rank = vllm_cache_audit.CacheAudit(runner)
    tokens = list(range(10, 22))
    states = runner.req_states
    row = states.req_id_to_index["a"] = 0
    new = SimpleNamespace(req_id="a", num_computed_tokens=0, block_ids=[[1, 2]], prefill_token_ids=tokens,
                          lora_request=None, mm_features=None)
    rank.check(SimpleNamespace(scheduled_cached_reqs=runner.none, num_scheduled_tokens={"a": 6}, scheduled_new_reqs=[new]))
    states.num_computed_tokens.gpu[row], states.all_token_ids.gpu[row, :6] = 6, torch.tensor(tokens[:6])
    rank.record(SimpleNamespace(finished_req_ids=set(), preempted_req_ids=None))
    # Speculative decode accepts 4 tokens (6 -> 10), writing boundary-8 state into block 1 and token-10 state into block 2.
    state_buf[1] += 1.0
    states.num_computed_tokens.gpu[row], states.all_token_ids.gpu[row, :10] = 10, torch.tensor(tokens[:10])
    rank.record(SimpleNamespace(finished_req_ids={"a"}, preempted_req_ids=None))
    _serve(runner, rank, "hit8", 8, [1, 3], tokens)
    state_buf[1, 0, 0] += 1.0
    _serve(runner, rank, "bad8", 8, [1, 3], tokens)
    assert runner.ratios == [1.0, 1.0, 0.0]


def test_timed_missing_block_past_sample_and_tail_poll_block(monkeypatch) -> None:
    layers = {"mla": SimpleNamespace(kv_lora_rank=6, qk_rope_head_dim=2, kv_cache=torch.randn(80, UNIT, 8))}
    runner = _runner(monkeypatch, layers)
    runner.max_model_len = 300
    runner.req_states.all_token_ids = SimpleNamespace(gpu=torch.zeros(8, 300, dtype=int))
    monkeypatch.setattr(audit, "_rate", lambda: 0.0)
    monkeypatch.setattr(torch, "randperm", lambda n, **kw: torch.arange(n))
    rank = vllm_cache_audit.CacheAudit(runner)
    # 66 units (> _SAMPLE=64): unit 65 has a null block (0) that subsampling 0..63 would skip if counted late.
    blocks = list(range(1, 66)) + [0]
    tokens = list(range(1, 265))
    with pytest.raises(RuntimeError, match="missing"):
        _serve(runner, rank, "missing65", 264, blocks, tokens)

    # Timed tail mismatch: async event not ready on query(), must synchronize when last live request finishes.
    rank2 = vllm_cache_audit.CacheAudit(runner)
    synced = []

    class _FakeEvent:
        def record(self): pass
        def query(self): return False
        def synchronize(self): synced.append(True)

    rank2.event = _FakeEvent()
    _serve(runner, rank2, "tail", 4, [1, 2], list(range(1, 9)), compute=0)
    rank2.flag.fill_(1)
    with pytest.raises(RuntimeError, match="does not hold the KV"):
        rank2.record(SimpleNamespace(finished_req_ids={"tail"}, preempted_req_ids=None))
    assert synced == [True]
