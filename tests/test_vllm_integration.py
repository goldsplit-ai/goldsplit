"""Contract and unit tests for the vLLM V1 backend without requiring vLLM installed."""

from __future__ import annotations

import asyncio
import math
import sys
from collections import deque
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import torch

from goldsplit import compat, receipts
from goldsplit.eval import engine_worker, phase_latency, reference_execution
from goldsplit.eval.oci_session_protocol import BatchRequest, decode_message
from goldsplit.integrations.vllm_engine import (
    VllmEngineAdapter,
    eager_audit_vllm_kwargs,
    translate_engine_kwargs,
)
from goldsplit.integrations.vllm_plugin import (
    _wrap_compute_topk_scores,
    bind_vllm_model,
    reconcile_specialized_decode,
)
from goldsplit.integrations.vllm_scheduler import make_goldsplit_scheduler_class
from goldsplit.registry import Eligibility, KernelImpl, KernelRegistry


class _FakeFlatLogprobs:
    """Minimal FlatLogprobs surface matching vllm.logprobs.FlatLogprobs."""

    def __init__(self, rows: list[list[tuple[int, float]]]) -> None:
        self.start_indices: list[int] = []
        self.end_indices: list[int] = []
        self.token_ids: list[int] = []
        self.logprobs: list[float] = []
        cursor = 0
        for row in rows:
            self.start_indices.append(cursor)
            for tid, lp in row:
                self.token_ids.append(tid)
                self.logprobs.append(lp)
                cursor += 1
            self.end_indices.append(cursor)

    def __len__(self) -> int:
        return len(self.start_indices)


@dataclass
class _FakeSamplingParams:
    temperature: float = 0.0
    max_tokens: int = 16
    ignore_eos: bool = False
    detokenize: bool = True
    output_kind: object = None
    seed: int | None = None
    logprobs: int | None = None
    flat_logprobs: bool = False
    prompt_logprobs: int | None = None
    prompt_logprob_start: int | None = None
    prompt_logprob_token_ids: object = None
    skip_reading_prefix_cache: bool | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    stream_interval: int | None = None


def _fake_tokens_prompt(*, prompt_token_ids: list[int]) -> dict[str, list[int]]:
    return {"prompt_token_ids": list(prompt_token_ids)}


def test_translate_and_eager_audit_kwargs() -> None:
    raw = {
        "model_path": "/models/kimi-k3.1",
        "dtype": "bfloat16",
        "tp_size": 8,
        "dp_size": 1,
        "ep_size": 8,
        "dcp_size": 8,
        "mem_fraction_static": 0.95,
        "disable_cuda_graph": False,
        "max_running_requests": 64,
        "context_length": 1048576,
        "page_size": 64,
        "chunked_prefill_size": 16384,
        "random_seed": 7,
        "disable_radix_cache": False,
        "log_level": "error",
        "custom_sigquit_handler": object(),
        "enable_ep_weight_filter": True,
        "load_format": "fastsafetensors",
        "dcp_comm_backend": "a2a",
        "model_loader_extra_config": {"enable_multithread_load": True},
        "use_replayssm": True,
        "prefill_schedule_interval": 8,
        "mamba_ssm_cache_dtype": "float32",
        "speculative_config": {"method": "dspark", "num_speculative_tokens": 4},
        "kv_transfer_config": {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        "additional_config": {"decode_backend": "latency_specialized", "extra_flag": 1},
        "attention_config": {"backend": "FLASH_ATTN"},
        "scheduler_cls": "goldsplit.integrations.vllm_scheduler.GoldsplitVllmAsyncScheduler",
    }
    translated = translate_engine_kwargs(raw)
    assert translated["model"] == "/models/kimi-k3.1"
    assert translated["tensor_parallel_size"] == 8
    assert translated["data_parallel_size"] == 1
    assert translated["enable_expert_parallel"] is True
    assert translated["decode_context_parallel_size"] == 8
    assert translated["gpu_memory_utilization"] == 0.95
    assert translated["enforce_eager"] is False
    assert translated["max_num_seqs"] == 64
    assert translated["max_model_len"] == 1048576
    assert translated["block_size"] == 64
    assert translated["max_num_batched_tokens"] == 16384
    assert translated["seed"] == 7
    assert translated["enable_prefix_caching"] is True
    assert translated["enable_ep_weight_filter"] is True
    assert translated["load_format"] == "fastsafetensors"
    assert translated["dcp_comm_backend"] == "a2a"
    assert translated["model_loader_extra_config"] == {"enable_multithread_load": True}
    assert translated["use_replayssm"] is True
    assert translated["prefill_schedule_interval"] == 8
    assert translated["mamba_ssm_cache_dtype"] == "float32"
    assert translated["speculative_config"] == {"method": "dspark", "num_speculative_tokens": 4}
    assert translated["scheduler_cls"].endswith("GoldsplitVllmAsyncScheduler")
    assert "log_level" not in translated
    assert "attention_backend" not in translated
    assert "custom_sigquit_handler" not in translated

    # Native vLLM keys win over SGLang aliases and uppercase attention_backend passes through.
    override = translate_engine_kwargs({
        "model_path": "/old",
        "model": "/new",
        "ep_size": 1,
        "attention_backend": "FLASH_ATTN",
    })
    assert override["model"] == "/new"
    assert "enable_expert_parallel" not in override
    assert override["attention_backend"] == "FLASH_ATTN"
    # An SGLang-only option reaches AsyncEngineArgs (which refuses it); an SGLang backend name refuses here.
    assert translate_engine_kwargs({"enable_hierarchical_cache": True}) == {"enable_hierarchical_cache": True}
    with pytest.raises(ValueError, match="SGLang backend name"):
        translate_engine_kwargs({"attention_backend": "flashinfer"})

    # Eager audit cleanup drops decode_backend and cudagraph flags without mutating caller dict.
    eager = eager_audit_vllm_kwargs(dict(raw))
    assert eager["enforce_eager"] is True
    assert eager["disable_cuda_graph"] is True
    assert eager["additional_config"] == {"extra_flag": 1}
    assert eager["compilation_config"] == {"mode": 0}
    only_sd = eager_audit_vllm_kwargs({
        "additional_config": {"decode_backend": "latency_specialized"},
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [8, 16]},
    })
    assert "additional_config" not in only_sd
    assert "compilation_config" not in only_sd


def test_async_generate_phase_latency_and_flush(monkeypatch) -> None:
    seen_calls: list[tuple[object, _FakeSamplingParams, str]] = []
    flushed = {"count": 0}

    class _FakeAsyncLLM:
        model_config = SimpleNamespace(get_diff_sampling_param=lambda: {"top_p": 0.95, "temperature": 0.3})

        def get_tokenizer(self):
            return SimpleNamespace(encode=lambda s: [1, 2, 3], vocab_size=100)

        async def reset_prefix_cache(self, reset_connector: bool = False) -> bool:
            assert reset_connector is True
            flushed["count"] += 1
            return True

        async def generate(self, prompt, sp, req_id, **kwargs):
            seen_calls.append((prompt, sp, req_id))
            toks = prompt["prompt_token_ids"]
            base = toks[0] * 10
            for step in range(1, sp.max_tokens + 1):
                await asyncio.sleep(0)
                yield SimpleNamespace(
                    prompt_token_ids=toks,
                    num_cached_tokens=len(toks) - 1 if base == 20 else 0,
                    finished=(step == sp.max_tokens),
                    outputs=[
                        SimpleNamespace(
                            token_ids=[base + k for k in range(step)],
                            finish_reason="length" if step == sp.max_tokens else None,
                            logprobs=None,
                        )
                    ],
                )

        def shutdown(self) -> None:
            pass

    monkeypatch.setenv("GOLDSPLIT_SEEDED_SAMPLING", "1")
    adapter = VllmEngineAdapter(
        _FakeAsyncLLM(),
        sampling_params_cls=_FakeSamplingParams,
        tokens_prompt_cls=_fake_tokens_prompt,
        output_kind_cumulative="CUMULATIVE",
    )
    req = BatchRequest(
        session_id="1" * 32,
        launch_digest="a" * 64,
        request_id="2" * 32,
        nonce="3" * 32,
        batch_index=0,
        prompts=(),
        input_ids=((1, 4, 5), (2, 4, 5, 6)),
        max_new_tokens=3,
        temperature=1.0,
        top_logprobs_num=0,
        measure_phase_latency=True,
    )
    ticks = iter([0.1 * i for i in range(1, 40)])
    clock = phase_latency.HostTokenClock(req, lambda: next(ticks), 0.0)
    boundaries: list[dict] = []

    async def emit(frame: bytes) -> None:
        msg = decode_message(frame[8:], max_bytes=1 << 20)
        boundaries.append(msg)
        clock.observe(msg)

    async def run():
        outputs = await phase_latency.generate_outputs(adapter, req, emit)
        flush_res = await adapter.tokenizer_manager.flush_cache()
        non_stream = await adapter.async_generate(
            input_ids=[[1, 4, 5]],
            sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True},
            stream=False,
        )
        return outputs, flush_res, non_stream

    outputs, flush_res, non_stream = adapter.loop.run_until_complete(run())
    # The served model's sampling defaults fill what a request leaves unset; its temperature stays the request's.
    assert {(sp.top_p, sp.temperature) for _, sp, _ in seen_calls} == {(0.95, 1.0), (0.95, 0.0)}
    evidence = phase_latency.engine_outputs(outputs, request=req)
    spans = clock.finish(evidence, completed=10.0)

    assert len(evidence.prompts) == 2
    assert evidence.prompts[0].output_ids == (10, 11, 12)
    assert evidence.prompts[1].output_ids == (20, 21, 22)
    assert evidence.prompts[0].prompt_tokens == 3
    assert evidence.prompts[1].prompt_tokens == 4
    assert all(first < last for first, last in spans)
    assert any(m.get("boundary") == "last" and m.get("cached_tokens") == 3 for m in boundaries)
    assert all(sp.detokenize is False and sp.seed is not None for _, sp, _ in seen_calls[:2])
    assert flush_res.success is True and flushed["count"] == 1
    assert isinstance(non_stream, list) and non_stream[0]["output_ids"] == [10, 11]
    adapter.shutdown()


def test_teacher_generate_reference_role_evidence_and_entropy_hook(monkeypatch) -> None:
    captured_sps: list[_FakeSamplingParams] = []

    class _FakeTeacherLLM:
        def get_tokenizer(self):
            return SimpleNamespace(encode=lambda s: [1, 2], vocab_size=16)

        async def generate(self, prompt, sp, req_id, **kwargs):
            captured_sps.append(sp)
            # 2 unscored prefix tokens + 2 scored response tokens; include token_id=0 collision.
            flat = _FakeFlatLogprobs([
                [],
                [],
                [(0, -0.25), (0, -0.25), (0, -0.75)],
                [(7, -1.50), (3, -0.40), (0, -1.20)],
            ])
            support_scores = [[-0.25, -2.0, -3.0], [-4.0, -0.40, -1.50]]
            yield SimpleNamespace(
                prompt_token_ids=prompt["prompt_token_ids"],
                num_cached_tokens=1,
                finished=True,
                prompt_logprobs=flat,
                prompt_token_id_logprobs=support_scores,
                outputs=[SimpleNamespace(token_ids=[5], finish_reason="length")],
            )

        def shutdown(self) -> None:
            pass

    adapter = VllmEngineAdapter(
        _FakeTeacherLLM(),
        sampling_params_cls=_FakeSamplingParams,
        tokens_prompt_cls=_fake_tokens_prompt,
    )
    role = SimpleNamespace(
        output_ids=(0, 7),
        seed=None,
    )
    ev = reference_execution._execute_roles(
        adapter,
        [[11, 12]],
        [role],
        vocab_size=16,
    )
    assert len(ev) == 1
    tokens = ev[0].tokens
    assert len(tokens) == 2
    assert math.isclose(tokens[0].target_logprob, -0.25, rel_tol=1e-6)
    assert tokens[0].true_argmax_token_id == 0
    assert math.isclose(tokens[0].teacher_entropy, 0.75, rel_tol=1e-6)
    assert math.isclose(tokens[1].target_logprob, -1.50, rel_tol=1e-6)
    assert tokens[1].true_argmax_token_id == 3
    assert math.isclose(tokens[1].teacher_entropy, 1.20, rel_tol=1e-6)
    sp = captured_sps[0]
    assert sp.max_tokens == 1
    assert sp.prompt_logprobs == 2
    assert sp.prompt_logprob_start == 1
    assert sp.skip_reading_prefix_cache is False
    assert sp.flat_logprobs is True
    adapter.shutdown()


def test_teacher_entropy_compute_topk_hook(monkeypatch) -> None:
    @dataclass
    class _FakeLogprobsTensors:
        logprob_token_ids: torch.Tensor
        logprobs: torch.Tensor
        selected_token_ranks: torch.Tensor
        cu_num_generated_tokens: object = None
        cu_num_generated_tokens_tensor: object = None

    def stock_topk(logits, num_logprobs, sampled_token_ids, **kwargs):
        lp = torch.log_softmax(logits.float(), dim=-1)
        topk = torch.topk(lp, num_logprobs, dim=-1)
        sampled_lp = lp.gather(-1, sampled_token_ids[:, None])
        ids = torch.cat((sampled_token_ids[:, None], topk.indices), dim=1)
        vals = torch.cat((sampled_lp, topk.values), dim=1)
        return _FakeLogprobsTensors(ids, vals, torch.ones_like(sampled_token_ids))

    wrapped = _wrap_compute_topk_scores(stock_topk)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
    sampled = torch.tensor([1, 2])

    monkeypatch.setenv("GOLDSPLIT_TEACHER_ENTROPY", "1")
    out = wrapped(logits, 2, sampled)
    expected_p = torch.softmax(logits, dim=-1)
    expected_h = -(expected_p * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
    assert out.logprob_token_ids[:, 2].tolist() == [0, 0]
    assert torch.allclose(-out.logprobs[:, 2], expected_h, atol=1e-5)
    # top_p 1 keeps the full-vocabulary entropy bit for bit.
    lp = torch.log_softmax(logits, dim=-1)
    monkeypatch.setenv("GOLDSPLIT_TEACHER_TOP_P", "1.0")
    full = -(-torch.where(lp > -80.0, lp.exp() * lp, 0.0).sum(dim=-1)).clamp_min(0.0)
    assert torch.equal(wrapped(logits, 2, sampled).logprobs[:, 2], full)
    # top_p 0.5: row 0 keeps its top token alone; the uniform row keeps two of four.
    monkeypatch.setenv("GOLDSPLIT_TEACHER_TOP_P", "0.5")
    nucleus = -wrapped(logits, 2, sampled).logprobs[:, 2]
    assert torch.allclose(nucleus, torch.stack((-lp[0, 0], torch.tensor(math.log(4.0)))), atol=1e-6)

    monkeypatch.delenv("GOLDSPLIT_TEACHER_TOP_P", raising=False)
    monkeypatch.delenv("GOLDSPLIT_TEACHER_ENTROPY", raising=False)
    plain = wrapped(logits, 2, sampled)
    assert plain.logprob_token_ids[0, 2].item() == 1


def test_specialized_decode_reconciliation_and_node_bind(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))

    class _DummyBlock(torch.nn.Module):
        def forward(self, x):
            return x + 1.0

    hybrid_mod = ModuleType("goldsplit_test_hybrid")
    hybrid_mod.run_dense = lambda mlp, x: ("dense", x)
    hybrid_mod.run_stock_moe = lambda module, x: ("module", module, x)
    monkeypatch.setitem(sys.modules, hybrid_mod.__name__, hybrid_mod)
    _Hybrid = type("_Hybrid", (), {"__module__": hybrid_mod.__name__})

    class _DummyLayer(torch.nn.Module):
        def __init__(self, idx: int, *, is_moe: bool) -> None:
            super().__init__()
            self.layer_idx = idx
            self.is_moe_layer = is_moe
            self.self_attn = _DummyBlock()
            self.mlp = _DummyBlock()

    class _DummyBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([
                _DummyLayer(0, is_moe=False),
                _DummyLayer(1, is_moe=True),
                _DummyLayer(2, is_moe=True),
            ])

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _DummyBackbone()
            self.specialized_decode = None
            self.needs_norm_in_logits = True

        def build_specialized_decode(self) -> None:
            hybrid = _Hybrid()
            hybrid.tpmoe = {1: "t1", 2: "t2"}
            self.specialized_decode = SimpleNamespace(
                hybrid=hybrid,
                layers=tuple(self.model.layers),
                attention={0: "a0", 1: "a1", 2: "a2"},
                backbone=SimpleNamespace(embed_input_ids="stock-embed"),
                plan=lambda positions, intermediate_tensors: "step",
                embed_input_ids="prepared-embed",
            )
            self.needs_norm_in_logits = False

    # Deferred build_specialized_decode pops bound self_attn index 1 only.
    m1 = _DummyModel()
    reconcile_specialized_decode(m1, ["model.layers.1.self_attn"])
    m1.build_specialized_decode()
    assert set(m1.specialized_decode.attention) == {0, 2}
    assert m1.specialized_decode.plan(None, None) == "step"

    # TpSharedMoe calls a MoE node's experts as a module: a node bound there keeps it unless the fold path is
    # set; the whole mlp, or a child TpSharedMoe bypasses, leaves it and keeps layer.mlp in the step.
    m2 = _DummyModel()
    m2.build_specialized_decode()
    m2.specialized_decode.hybrid.tpmoe[2] = SimpleNamespace(fold=object())
    reconcile_specialized_decode(m2, ["model.layers.1.mlp.experts", "model.layers.2.mlp.experts"])
    assert set(m2.specialized_decode.hybrid.tpmoe) == {1}
    reconcile_specialized_decode(m2, ["model.layers.1.mlp.gate"])
    assert set(m2.specialized_decode.hybrid.tpmoe) == set()
    # A bound dense mlp stays in the step through its module call; an unbound one keeps run_dense.
    reconcile_specialized_decode(m2, ["model.layers.0.mlp"])
    reconcile_specialized_decode(m2, ["model.layers.0.mlp"])
    assert m2.specialized_decode.plan(None, None) == "step"
    dense = m2.model.layers[0].mlp
    assert hybrid_mod.run_dense(dense, 1.0) == ("module", dense, 1.0)
    assert hybrid_mod.run_dense(m2.model.layers[1].mlp, 1.0) == ("dense", 1.0)
    # A bound child of a dense mlp runs as projections in the step: the plan declines, the norm stays in forward.
    reconcile_specialized_decode(m2, ["model.layers.0.mlp.down_proj"])
    assert m2.specialized_decode.plan(None, None) is None
    assert m2.specialized_decode.embed_input_ids == "stock-embed"
    assert m2.needs_norm_in_logits is False

    # Binding root "model" declines every specialized step.
    m3 = _DummyModel()
    m3.build_specialized_decode()
    reconcile_specialized_decode(m3, ["model"])
    assert m3.specialized_decode.plan(None, None) is None and m3.needs_norm_in_logits is False

    # Full node bind executes candidate and emits completed receipt; missing slot raises loudly.
    m4 = _DummyModel()
    reg = KernelRegistry()
    calls: list[int] = []

    def candidate_mlp(module, x):
        calls.append(1)
        return module.forward(x) * 2.0

    reg.register(
        KernelImpl(
            slot="model.layers.*.mlp",
            bundle_id="test",
            entry=candidate_mlp,
            eligibility=Eligibility(),
        )
    )
    reg.enable()
    bound = bind_vllm_model(m4, registry=reg)
    assert bound == ["model.layers.0.mlp", "model.layers.1.mlp", "model.layers.2.mlp"]
    out = m4.model.layers[1].mlp(torch.ones(2, 4))
    assert calls == [1]
    assert torch.allclose(out, torch.full((2, 4), 4.0))
    assert any(r["slot"] == "model.layers.*.mlp" for r in receipts.collect(tmp_path, "completed"))

    bad_reg = KernelRegistry()
    bad_reg.register(
        KernelImpl(
            slot="model.layers.*.does_not_exist",
            bundle_id="bad",
            entry=candidate_mlp,
            eligibility=Eligibility(),
        )
    )
    bad_reg.enable()
    with pytest.raises(RuntimeError, match="names no module"):
        bind_vllm_model(_DummyModel(), registry=bad_reg)
    assert any(
        r["slot"] == "model.layers.*.does_not_exist" for r in receipts.collect(tmp_path, "failed")
    )

    # Audited node call runs two stock references to measure stock self-noise (not hardcoded zeros).
    from goldsplit import audit as _audit

    monkeypatch.setenv("GOLDSPLIT_SLOT_AUDIT", "1.0")
    monkeypatch.setenv("GOLDSPLIT_SLOT_AUDIT_SEED", "42")
    monkeypatch.setitem(_audit._state, "rate", None)
    monkeypatch.setitem(_audit._state, "rng", None)
    monkeypatch.setattr(_audit, "_first_block", {})
    monkeypatch.setattr(_audit, "_stats", {})
    stock_calls = {"n": 0}

    class _NoisyMLP(torch.nn.Module):
        def forward(self, x):
            stock_calls["n"] += 1
            # Slight deterministic jitter between calls to exercise non-zero twin noise.
            return x + (0.001 if stock_calls["n"] % 2 else 0.0)

    class _AuditModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layer = torch.nn.Module()
            layer.mlp = _NoisyMLP()
            body = torch.nn.Module()
            body.layers = torch.nn.ModuleList([layer])
            self.model = body

    audit_model = _AuditModel()
    audit_reg = KernelRegistry()
    audit_reg.register(
        KernelImpl(
            slot="model.layers.*.mlp",
            bundle_id="audit-test",
            entry=lambda mod, x: mod.forward(x),
            eligibility=Eligibility(),
        )
    )
    audit_reg.enable()
    bind_vllm_model(audit_model, registry=audit_reg)
    audit_model.model.layers[0].mlp(torch.ones(256, 4))
    # 2 stock reference passes (ref1 + ref2 twin) + 1 candidate pass calling stock = 3 calls.
    assert stock_calls["n"] == 3
    assert any(r["slot"] == "model.layers.*.mlp" for r in receipts.collect(tmp_path, "audit"))

    # Scheduler hook fails loudly (writing load_failed) when GOLDSPLIT_ACTIVE=1 lacks bundle path.
    from goldsplit.integrations.vllm_scheduler import _install_scheduler_cls_hook

    fake_sched_cfg_mod = ModuleType("vllm.config.scheduler")

    class _FakeSchedulerConfig:
        def get_scheduler_cls(self):
            return object

    fake_sched_cfg_mod.SchedulerConfig = _FakeSchedulerConfig
    monkeypatch.setitem(sys.modules, "vllm.config.scheduler", fake_sched_cfg_mod)
    _install_scheduler_cls_hook()
    monkeypatch.setenv("GOLDSPLIT_ACTIVE", "1")
    monkeypatch.setenv("GOLDSPLIT_BUNDLE_PATH", "")
    with pytest.raises(RuntimeError, match="GOLDSPLIT_ACTIVE=1 without GOLDSPLIT_BUNDLE_PATH"):
        _FakeSchedulerConfig().get_scheduler_cls()
    assert receipts.collect(tmp_path, "load_failed")


def test_goldsplit_vllm_scheduler_tree_cache_and_queue_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))

    class _FakeKVCacheManager:
        def __init__(self) -> None:
            self.block_pool = object()
            self.coordinator = object()

        def get_computed_blocks(self, request, max_cache_hit_length=None):
            return ([], 0, 0)

        def allocate_slots(self, *args, **kwargs):
            return []

        def free(self, *args, **kwargs):
            return None

        def reset_prefix_cache(self):
            return True

    class _FakeScheduler:
        def __init__(self) -> None:
            self.kv_cache_manager = _FakeKVCacheManager()
            self.waiting = deque([
                SimpleNamespace(request_id="r0", num_prompt_tokens=100, num_computed_tokens=0, max_tokens=999),
                SimpleNamespace(request_id="r1", num_prompt_tokens=20, num_computed_tokens=0, max_tokens=1),
            ])

        def schedule(self):
            return SimpleNamespace(total_num_scheduled_tokens=16)

    reg = KernelRegistry()
    kv_hits: list[int] = []
    seen_views: list[tuple] = []

    def cache_entry(stock_cache):
        class _Sub(type(stock_cache)):
            def get_computed_blocks(self, request, max_cache_hit_length=None):
                kv_hits.append(1)
                return ([], 8, 0)

        return _Sub

    def order_entry(view):
        seen_views.append(view)
        # Shortest remaining prefill first (never sees max_tokens=999 vs 1).
        return [1, 0]

    reg.register(KernelImpl("tree_cache", "b", cache_entry, eligibility=Eligibility()))
    reg.register(KernelImpl("queue_order", "b", order_entry, eligibility=Eligibility()))
    reg.enable()

    monkeypatch.setattr(
        "goldsplit.integrations.vllm_plugin._load_bundle_for_role", lambda role: role == "scheduler"
    )
    monkeypatch.setattr("goldsplit.registry.REGISTRY", reg)

    SchedCls = make_goldsplit_scheduler_class(_FakeScheduler)
    sched = SchedCls()
    req_ok = SimpleNamespace(get_max_cache_hit_length=lambda bound=None: 16)
    _, hit, _ = sched.kv_cache_manager.get_computed_blocks(req_ok)
    assert hit == 8 and kv_hits == [1]

    # Over-claiming cached tokens beyond request limit fails closed with receipt.
    req_short = SimpleNamespace(get_max_cache_hit_length=lambda bound=None: 4)
    with pytest.raises(RuntimeError, match="beyond limit"):
        sched.kv_cache_manager.get_computed_blocks(req_short)

    # Queue order reorders waiting queue and never exposes max_tokens.
    sched.schedule()
    assert [r.request_id for r in sched.waiting] == ["r1", "r0"]
    assert seen_views == [((100, 0, 0), (20, 0, 0))]


def test_build_session_environment_and_vllm_checks(monkeypatch) -> None:
    sgl_env = engine_worker.build_session_environment(
        active=False,
        bundle_path="",
        receipt_dir="",
        audit_policy=None,
        install_seams=True,
    )
    assert sgl_env["SGLANG_PLUGINS"] == "goldsplit"
    assert "VLLM_PLUGINS" not in sgl_env

    vllm_env = engine_worker.build_session_environment(
        active=True,
        bundle_path="/bundle",
        receipt_dir="/tmp/r",
        audit_policy=None,
        install_seams=True,
        engine_env={"GOLDSPLIT_ENGINE_BACKEND": "vllm"},
    )
    assert vllm_env["VLLM_PLUGINS"] == "goldsplit"
    assert vllm_env["SGLANG_PLUGINS"] == ""
    assert vllm_env["GOLDSPLIT_CUTE_SEED"] == "/goldsplit/runtime-cache/xdg/goldsplit-cute"
    assert "GOLDSPLIT_CUTE_SEED" not in sgl_env

    # Pristine T reference mode (install_seams=False) still enables VLLM_PLUGINS for entropy.
    monkeypatch.setenv("GOLDSPLIT_TEACHER_ENTROPY", "1")
    ref_env = engine_worker.build_session_environment(
        active=False,
        bundle_path="",
        receipt_dir="",
        audit_policy=None,
        install_seams=False,
        engine_env={"GOLDSPLIT_ENGINE_BACKEND": "vllm"},
    )
    assert ref_env["VLLM_PLUGINS"] == "goldsplit"

    # Unknown backend fails loudly (never silently falls back to SGLang).
    with pytest.raises(ValueError, match="unsupported GOLDSPLIT_ENGINE_BACKEND"):
        engine_worker.build_session_environment(
            active=False,
            bundle_path="",
            receipt_dir="",
            audit_policy=None,
            install_seams=True,
            engine_env={"GOLDSPLIT_ENGINE_BACKEND": "tensorrt"},
        )

    # run_vllm_checks degrades gracefully when vllm is not installed.
    monkeypatch.setitem(sys.modules, "vllm", None)
    absent = compat.run_vllm_checks()
    assert len(absent) == 1 and absent[0].name == "import vllm" and not absent[0].ok

    # run_vllm_checks passes with complete fake vLLM surface and catches pin mismatch.
    fake_mods: dict[str, ModuleType] = {}

    def add_mod(name: str, **attrs: object) -> None:
        m = ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        fake_mods[name] = m

    add_mod("vllm", __version__="0.35.0")
    add_mod("vllm.plugins", load_general_plugins=lambda: None)
    add_mod(
        "vllm.model_executor.model_loader.base_loader",
        BaseModelLoader=type("BaseModelLoader", (), {"load_model": lambda self: None}),
    )
    add_mod(
        "vllm.v1.engine.async_llm",
        AsyncLLM=type("AsyncLLM", (), {"generate": lambda self: None, "reset_prefix_cache": lambda self: None}),
    )
    add_mod("vllm.v1.core.sched.scheduler", Scheduler=type("Scheduler", (), {}))
    add_mod("vllm.v1.core.sched.async_scheduler", AsyncScheduler=type("AsyncScheduler", (), {}))
    add_mod(
        "vllm.v1.core.kv_cache_manager",
        KVCacheManager=type("KVCacheManager", (), {"get_computed_blocks": lambda self: None}),
    )
    add_mod("vllm.model_executor.model_loader.ep_weight_filter")
    add_mod(
        "vllm.sampling_params",
        SamplingParams=type(
            "SamplingParams",
            (),
            {"__struct_fields__": ("prompt_logprob_start", "prompt_logprob_token_ids")},
        ),
    )
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    ok_checks = compat.run_vllm_checks("0.35.0")
    assert all(c.ok for c in ok_checks), [(c.name, c.ok, c.detail) for c in ok_checks]
    bad_pin = compat.run_vllm_checks("0.36.0")
    assert any(not c.ok and "DIFFERS" in c.detail for c in bad_pin)


def test_seeded_accept_serves_the_pick_at_the_first_miss() -> None:
    from goldsplit.integrations.vllm_seeded import accept

    # Rows: a five-row verify (drafts 1, 2 match; 3 does not), a five-row one that matches throughout (bonus),
    # a prefill row, and a verify whose second draft is a -1 placeholder.
    picks = torch.tensor([11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 41, 42, 43])
    drafts = torch.tensor([10, 11, 12, 99, 14, 20, 21, 22, 23, 24, 30, 40, 41, -1], dtype=torch.int32)
    sampled, num = accept(picks, drafts, torch.tensor([0, 5, 10, 11, 14], dtype=torch.int32), 5)
    assert num.tolist() == [3, 5, 1, 2] and num.dtype == torch.int32
    assert [row[:n] for row, n in zip(sampled.tolist(), num.tolist())] == [
        [11, 12, 13], [21, 22, 23, 24, 25], [31], [41, 42]]
    sampled, num = accept(picks[:5], drafts[:5], torch.tensor([0, 0, 5, 5], dtype=torch.int32), 5)
    assert num.tolist() == [0, 3, 0] and sampled[1, :3].tolist() == [11, 12, 13]  # rowless chunks serve 0 (12-11)


def test_seeded_vllm_engine_and_teacher_share_the_pick(monkeypatch) -> None:
    from goldsplit import bootstrap
    from goldsplit.eval.oci_session_protocol import EngineSessionConfig
    from goldsplit.integrations import vllm_seeded

    calls = []

    def gumbel_sample(logits, idx, temperature, seed, pos, apply_temperature, is_drafting, use_fp64=False, **kw):
        calls.append((is_drafting, sorted(kw)))
        token = torch.arange(logits.shape[-1], dtype=torch.float64)
        picks = []
        for row in range(logits.shape[0]):
            req, key = int(idx[row]), logits[row].double()
            if float(temperature[req]):
                u = torch.frac(torch.sin(int(seed[req]) % 1000003 + int(pos[row]) * 12.9898 + token * 78.233) * 43758.5)
                key = key - torch.log(-torch.log(u.clamp(1e-12, 1 - 1e-12)))
            picks.append(int(key.argmax()))
        return torch.tensor(picks)

    def apply_top_k_top_p(logits, k, p, has_topp_only_rows=True):  # vLLM's sort-based nucleus
        values, order = logits.sort(dim=-1)
        drop = values.softmax(-1).cumsum(-1) <= 1 - p[:, None]
        drop[:, -1] = False
        return logits.scatter_(-1, order, values.masked_fill(drop, float("-inf")))

    def fake(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    fake("vllm.v1.worker.gpu.sample.gumbel", gumbel_sample=gumbel_sample)
    fake("vllm.v1.sample.ops.topk_topp_sampler", apply_top_k_top_p=apply_top_k_top_p)
    fake("vllm.triton_utils", triton=SimpleNamespace(jit=lambda fn: ("jit", fn)))
    monkeypatch.setenv(vllm_seeded.TOP_P_ENV, "0.8")  # the nucleus decides the third seeded row's pick

    class Sampler:
        def __init__(self, use_fp64_gumbel=False):
            self.use_fp64_gumbel, self.sampling_states = use_fp64_gumbel, SimpleNamespace(vocab_size=64)

        def add_request(self, req_idx, sampling_params):
            return req_idx

    params = dict(temperature=1.0, seed=7, top_p=0.8, top_k=0, min_p=0.0, presence_penalty=0.0,
                  frequency_penalty=0.0, repetition_penalty=1.0, logit_bias=None, allowed_token_ids=None,
                  bad_words=None, min_tokens=0)
    warmup = {**params, "temperature": 0.9, "top_p": 0.9, "top_k": 50, "seed": None, "min_tokens": 2}
    fake("vllm.sampling_params", SamplingParams=SimpleNamespace(for_sampler_warmup=lambda: SimpleNamespace(**warmup)))
    monkeypatch.setitem(vllm_seeded._STATE, "warmup", None)
    vllm_seeded.install(fake("vllm.v1.worker.gpu.sample.sampler", Sampler=Sampler))
    assert Sampler().add_request(3, SimpleNamespace(**params)) == 3
    assert Sampler().add_request(8, SimpleNamespace(**warmup)) == 8  # the engine's own kernel warmup set
    assert Sampler().add_request(4, SimpleNamespace(**{**params, "temperature": 0.0, "seed": None})) == 4
    for bad in ({"seed": None}, {"temperature": 0.7}, {"top_p": 1.0}, {"top_k": 20}, {"repetition_penalty": 1.1}):
        with pytest.raises(RuntimeError, match="seeded sampling serves temperature 1"):
            Sampler().add_request(5, SimpleNamespace(**{**params, **bad}))
    monkeypatch.delenv(vllm_seeded.TOP_P_ENV)
    with pytest.raises(RuntimeError, match="is unset"):
        Sampler().add_request(6, SimpleNamespace(**params))
    monkeypatch.setenv(vllm_seeded.TOP_P_ENV, "0.8")

    class RejectionSampler:
        def __init__(self, sampler, watermark_key=None):
            self.sampler, self.watermark_key, self.num_speculative_steps = sampler, watermark_key, 4
            self.synthetic_conditional_rates, self.fly_window_size = None, 0

        def _verify(self, *args):
            raise AssertionError("stock rejection sampling ran")

    vllm_seeded.install(fake("vllm.v1.worker.gpu.spec_decode.rejection_sampler", RejectionSampler=RejectionSampler))
    seeds, top_p = torch.tensor([2**62 + 5, 9]), torch.full((10,), 0.8)
    states = SimpleNamespace(temperature=SimpleNamespace(gpu=torch.ones(2)), seeds=SimpleNamespace(gpu=seeds))
    sampler = SimpleNamespace(sampling_states=states, use_fp64_gumbel=False, trace_replay_state=None,
                              apply_sampling_params=lambda logits, *a: apply_top_k_top_p(logits.float().clone(), None,
                                                                                            top_p[:logits.shape[0]]))
    logits = torch.randn(10, 64, generator=torch.Generator().manual_seed(3)) * 3
    expanded, pos = torch.tensor([0] * 5 + [1] * 5), torch.tensor([100, 101, 102, 103, 104, 200, 201, 202, 203, 204])
    picks = gumbel_sample(apply_top_k_top_p(logits.clone(), None, top_p), expanded, torch.ones(2), seeds, pos, False, False)
    drafts = torch.cat((torch.tensor([1]), picks[:2], picks[2:3] + 1, picks[3:4], torch.tensor([1]), picks[5:9]))
    _, sampled, num = RejectionSampler(sampler)._verify(
        logits, None, drafts, pos, torch.tensor([0, 5, 10]), None, None, expanded, None, None)
    assert num.tolist() == [3, 5] and sampled[0, :3].tolist() == picks[:3].tolist()
    assert sampled[1].tolist() == picks[5:].tolist()
    with pytest.raises(RuntimeError, match="no watermark"):
        RejectionSampler(sampler, watermark_key=1)

    class PromptLogprobsWorker:
        uses_prompt_logprobs = [True, True]

        def add_request(self, req_id, req_idx, sampling_params):
            pass

        remove_request = lambda self, req_id: None  # noqa: E731

        def compute_prompt_logprobs(self, logits_fn, hidden_states, input_batch):  # two chunks, as the image's
            return [prompt.compute_topk_scores(logits_fn(hidden_states[lo:hi]), 1, torch.zeros(hi - lo, dtype=torch.long))
                    for lo, hi in ((0, 3), (3, 10))]

    def compute_topk_scores(rows, num_logprobs, sampled, **kwargs):
        lp = torch.log_softmax(rows.float(), dim=-1)
        top = lp.topk(num_logprobs, dim=-1)
        return SimpleNamespace(logprob_token_ids=torch.cat((sampled[:, None], top.indices), 1),
                               logprobs=torch.cat((lp.gather(1, sampled[:, None]), top.values), 1))

    prompt = fake("vllm.v1.worker.gpu.sample.prompt_logprob", PromptLogprobsWorker=PromptLogprobsWorker,
                  compute_topk_scores=compute_topk_scores)
    vllm_seeded.install(fake("vllm.v1.worker.gpu.model_runner"))
    worker = PromptLogprobsWorker()
    worker.add_request("seeded", 0, SimpleNamespace(seed=int(seeds[0])))
    worker.add_request("plain", 1, SimpleNamespace(seed=None))
    batch = SimpleNamespace(idx_mapping_np=[0, 1], query_start_loc_np=[0, 5, 10], num_tokens=10, positions=pos)
    teacher = torch.cat([out.logprob_token_ids[:, 1] for out in worker.compute_prompt_logprobs(lambda h: h, logits, batch)])
    # The teacher's pick at the request's seed and positions is the token the engine served; no seed keeps the argmax.
    assert teacher[:5].tolist() == picks[:5].tolist() and teacher[5:].tolist() == logits[5:].argmax(-1).tolist()
    worker.remove_request("seeded")  # its req_idx, recycled without a new seed, keeps the argmax (audit 2026-12-11)
    teacher = torch.cat([out.logprob_token_ids[:, 1] for out in worker.compute_prompt_logprobs(lambda h: h, logits, batch)])
    assert teacher.tolist() == logits.argmax(-1).tolist()

    module = fake("vllm.v1.worker.gpu.spec_decode.dspark.speculator", gumbel_sample=gumbel_sample)
    vllm_seeded.install(module)
    calls.clear()
    module.gumbel_sample(logits[:1], torch.tensor([0]), torch.ones(1), seeds, pos[:1], True, True,
                         logits_cache=logits, logits_cache_col=torch.tensor(2), use_fp64=False, bias=None)
    assert calls == [(False, ["bias"])]  # the draft draws at the target's key
    markov = fake("vllm.models.kimi_k3.nvidia.specialized_decode.drafter.markov", _DRAFT_NOISE_SALT=1 << 30,
                  spec_step_seed=object())
    vllm_seeded.install(markov)
    assert markov._DRAFT_NOISE_SALT == 0 and markov.spec_step_seed == ("jit", vllm_seeded._request_seed)
    with pytest.raises(RuntimeError, match="missing from this vLLM image"):
        vllm_seeded.install(fake("vllm.v1.worker.gpu.spec_decode.rejection_sampler"))

    # Installed only under the sealed switch, which vLLM arenas may now seal.
    monkeypatch.setenv("GOLDSPLIT_SEEDED_SAMPLING", "1")
    assert bootstrap._install_seeded in bootstrap._hooks("vllm.v1.worker.gpu.spec_decode.rejection_sampler")
    monkeypatch.delenv("GOLDSPLIT_SEEDED_SAMPLING")
    assert bootstrap._install_seeded not in bootstrap._hooks("vllm.v1.worker.gpu.spec_decode.rejection_sampler")
    EngineSessionConfig("/goldsplit/input/model", "bfloat16", False, "fa4", False, 0.9, "error", 8, 1, "auto", False,
                        engine_env={"GOLDSPLIT_ENGINE_BACKEND": "vllm", "GOLDSPLIT_SEEDED_SAMPLING": "1"})
