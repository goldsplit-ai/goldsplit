"""vLLM node dispatch live switches, engine adapter hardening, seeded edge cases, and operator checks."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from goldsplit import receipts
from goldsplit.eval.oci_session_protocol import EngineSessionConfig
from goldsplit.eval.resident_audit_authority import _audit_engine_config
from goldsplit.integrations import vllm_seeded
from goldsplit.integrations.vllm_engine import VllmEngineAdapter, _coerce_structured_vllm_configs
from goldsplit.integrations.vllm_plugin import _fp32_neg_entropy, _state_rows, bind_vllm_model
from goldsplit.registry import Eligibility, KernelImpl, KernelRegistry


def test_projection_requires_live_sample_and_restores_gate(tmp_path, monkeypatch):
    class Runner:
        def sample(self, hidden_states, input_batch):
            return model.language_model.logits_processor(hidden_states)

    runner = Runner()
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner", SimpleNamespace(GPUModelRunner=Runner))
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))
    monkeypatch.setattr(receipts, "_CALLS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.ModuleDict({"language_model": torch.nn.ModuleDict({"logits_processor": torch.nn.Identity()})})
    reg = KernelRegistry()
    reg.register(KernelImpl("logits_processor", "control", lambda module, x: module.forward(x) + 1,
                            eligibility=Eligibility()))
    reg.enable()
    bind_vllm_model(model, registry=reg)
    x = torch.zeros((1, 2))
    assert runner.sample(x, SimpleNamespace(req_ids=["_context_warmup_0_"])).equal(x)
    assert not receipts.collect(tmp_path, "completed")
    assert runner.sample(x, SimpleNamespace(req_ids=["client-4a912cd4"])).equal(x + 1)
    assert model.language_model.logits_processor(x).equal(x)
    row, = receipts.collect(tmp_path, "completed")
    assert row["calls"] == 1 and not row["captured"]


def test_draft_head_binds_on_the_drafter_and_leaves_the_target_head_stock(tmp_path, monkeypatch):
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))
    monkeypatch.setattr(receipts, "_CALLS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    target, drafter = (torch.nn.ModuleDict({"model": torch.nn.ModuleDict({"layers": torch.nn.ModuleList()}),
                                            "logits_processor": torch.nn.Identity()}) for _ in range(2))
    reg = KernelRegistry()
    reg.register(KernelImpl("model.mtp.logits_processor", "control", lambda module, x: module.forward(x) + 1,
                            eligibility=Eligibility()))
    reg.enable()
    assert bind_vllm_model(target, registry=reg) == []
    assert bind_vllm_model(drafter, registry=reg, draft=True) == ["model.mtp.logits_processor"]
    x = torch.zeros((1, 2))
    assert target.logits_processor(x).equal(x) and drafter.logits_processor(x).equal(x + 1)
    row, = receipts.collect(tmp_path, "completed")
    assert row["slot"] == "model.mtp.logits_processor"
    with pytest.raises(RuntimeError, match="names no module"):
        bind_vllm_model(torch.nn.ModuleDict({"model": torch.nn.Identity()}), registry=reg, draft=True)


def test_node_dispatcher_rereads_every_live_switch_per_call(tmp_path, monkeypatch) -> None:
    tuner = SimpleNamespace(is_tuning_mode=False)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner",
                        SimpleNamespace(AutoTuner=SimpleNamespace(get=lambda: tuner)))
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path / "a"))
    monkeypatch.setattr(receipts, "_CALLS", {})
    layers = torch.nn.ModuleList([torch.nn.ModuleDict({"mlp": torch.nn.Identity()})])
    model = torch.nn.ModuleDict({"model": torch.nn.ModuleDict({"layers": layers})})
    reg, modes = KernelRegistry(), []
    reg.register(KernelImpl(slot="model.layers.*.mlp", bundle_id="t", eligibility=Eligibility(),
                            entry=lambda module, x: module.forward(x) * 2.0))
    monkeypatch.setattr(reg, "select", lambda s, d, f=reg.select: modes.append(d["graph_mode"]) or f(s, d))
    reg.enable()
    bind_vllm_model(model, registry=reg)
    mlp, x = layers[0].mlp, torch.ones(2, 4)
    assert [float(mlp(x)[0, 0]) for _ in range(2)] == [2.0, 2.0]
    assert [r["calls"] for r in receipts.collect(tmp_path / "a", "completed")] == [1]
    tuner.is_tuning_mode = True
    assert float(mlp(x)[0, 0]) == 1.0
    tuner.is_tuning_mode, capturing[0] = False, True
    assert float(mlp(x)[0, 0]) == 2.0 and modes == ["eager", "cuda_graph"]
    assert receipts.collect(tmp_path / "a", "completed")[0]["captured"] is True
    capturing[0] = False
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path / "b"))
    assert float(mlp(x)[0, 0]) == 2.0
    assert [r["slot"] for r in receipts.collect(tmp_path / "b", "completed")] == ["model.layers.*.mlp"]
    reg.disable()
    assert float(mlp(x)[0, 0]) == 1.0


def test_audit_grades_routed_output_in_a_slotted_moe_record(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from goldsplit import audit

    @dataclass(slots=True)
    class Result:
        routed: torch.Tensor
        shared: torch.Tensor

    class Moe(torch.nn.Module):
        def forward(self, x):
            return Result(x.clone(), x.clone())

    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))
    monkeypatch.setenv("GOLDSPLIT_SLOT_AUDIT", "1")
    monkeypatch.setitem(audit._state, "rate", None)
    monkeypatch.setattr(audit, "_first_block", {})
    monkeypatch.setattr(audit, "_stats", {})
    layers = torch.nn.ModuleList([torch.nn.ModuleDict({"mlp": Moe()})])
    model = torch.nn.ModuleDict({"model": torch.nn.ModuleDict({"layers": layers})})
    reg = KernelRegistry()
    reg.register(KernelImpl(slot="model.layers.*.mlp", bundle_id="wrong", eligibility=Eligibility(),
                            entry=lambda mod, x: Result(2*x, x.clone())))
    reg.enable()
    bind_vllm_model(model, registry=reg)
    layers[0].mlp(torch.ones(256, 4))
    row, = receipts.collect(tmp_path, "audit")
    assert row["violations"] and not row["compare_errors"] and not row["baseline_refused"]


def test_audit_grades_target_and_draft_only_after_the_engine_warmed_up(tmp_path, monkeypatch):
    from goldsplit import audit, registry
    from goldsplit.integrations import sglang_nodes, vllm_cache_audit, vllm_plugin

    class Loader:
        def load_model(self, vllm_config, model_config, prefix=""):
            layers = torch.nn.ModuleList([torch.nn.Identity()])
            return torch.nn.ModuleDict({"model": torch.nn.ModuleDict({"layers": layers})})

    class Worker:
        def compile_or_warm_up_model(self):
            return serve()

    def serve():
        return [float(model.model.layers[0](torch.ones(256, 4))[0, 0]) for model in models]

    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.base_loader", SimpleNamespace(BaseModelLoader=Loader))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", SimpleNamespace(Worker=Worker))
    for name, value in (("ACTIVE", "1"), ("BUNDLE_PATH", "b"), ("SLOT_AUDIT", "1"), ("SEAM_RECEIPT_DIR", str(tmp_path))):
        monkeypatch.setenv(f"GOLDSPLIT_{name}", value)
    monkeypatch.setitem(audit._state, "rate", None)
    monkeypatch.setitem(vllm_plugin._ENGINE, "starting", None)
    for owner, field in ((audit, "_first_block"), (audit, "_stats"), (receipts, "_CALLS"),
                         (sglang_nodes, "_pooled"), (sglang_nodes, "_noise")):
        monkeypatch.setattr(owner, field, {})
    monkeypatch.setattr(vllm_plugin, "_active_bundle_roles", lambda: None)
    monkeypatch.setattr(vllm_plugin, "_load_bundle_for_role", lambda role: True)
    monkeypatch.setattr(vllm_cache_audit, "wanted", lambda bundle: False)
    reg = KernelRegistry()
    for slot in ("model.layers.*", "model.layers.1"):  # the target's one layer, then the drafter's
        reg.register(KernelImpl(slot, "wrong", lambda module, x: 2 * x, eligibility=Eligibility()))
    reg.enable()
    monkeypatch.setattr(registry, "REGISTRY", reg)
    vllm_plugin._install_model_loader_hook()
    target, draft = (SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=1)) for _ in range(2))
    models = [Loader().load_model(SimpleNamespace(model_config=target), config) for config in (target, draft)]
    assert serve() == Worker().compile_or_warm_up_model() == [2.0, 2.0]
    assert not receipts.collect(tmp_path, "audit")
    assert serve() == [2.0, 2.0]
    assert {row["slot"]: row["violations"] for row in receipts.collect(tmp_path, "audit")} == {
        "model.layers.*": 1, "model.layers.1": 1}


def test_vllm_engine_caches_sampling_defaults_retries_flush_and_validates_top_p(tmp_path, monkeypatch) -> None:
    diff_calls = {"n": 0}
    flush_outcomes = iter([False, False, True, False, False])

    class _Engine:
        model_config = SimpleNamespace(
            get_diff_sampling_param=lambda: diff_calls.__setitem__("n", diff_calls["n"] + 1) or {"top_p": 0.95}
        )

        async def reset_prefix_cache(self, reset_connector: bool = False) -> bool:
            assert reset_connector is True
            return next(flush_outcomes, False)

        async def generate(self, prompt, sp, req_id, **kwargs):
            yield SimpleNamespace(prompt_token_ids=[1, 2], num_cached_tokens=0, finished=True,
                                  outputs=[SimpleNamespace(token_ids=[3], finish_reason="length", logprobs=None)])

        def shutdown(self) -> None:
            pass

    adapter = VllmEngineAdapter(
        _Engine(),
        sampling_params_cls=lambda **kw: SimpleNamespace(**kw),
        tokens_prompt_cls=lambda **kw: kw,
        output_kind_cumulative="CUMULATIVE",
    )

    async def run():
        await adapter.async_generate(input_ids=[[1, 2]], sampling_params={"temperature": 1.0, "max_new_tokens": 1})
        await adapter.async_generate(input_ids=[[1, 2]], sampling_params={"temperature": 1.0, "max_new_tokens": 1})
        ok = await adapter.tokenizer_manager.flush_cache(timeout_s=0.5, interval_s=0.001)
        fail = await adapter.tokenizer_manager.flush_cache(timeout_s=0.005, interval_s=0.001)
        return ok, fail

    ok, fail = adapter.loop.run_until_complete(run())
    assert diff_calls["n"] == 1 and ok.success is True and fail.success is False
    adapter.shutdown()

    # Non-numeric strings pass through override_generation_config; nan/inf raise loudly.
    coerced = _coerce_structured_vllm_configs(
        {"override_generation_config": {"top_p": "0.95", "top_k": "20", "tag": "kimi"}}
    )
    assert coerced["override_generation_config"] == {"top_p": 0.95, "top_k": 20, "tag": "kimi"}
    assert type(coerced["override_generation_config"]["top_k"]) is int
    with pytest.raises(ValueError, match="finite"):
        _coerce_structured_vllm_configs({"override_generation_config": {"top_p": "nan"}})

    # from_engine_kwargs reads generation_config.json fallback, rejects bool top_p, and clears stale env.
    (tmp_path / "generation_config.json").write_text(json.dumps({"top_p": 0.9}), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", SimpleNamespace(AsyncEngineArgs=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm",
                        SimpleNamespace(AsyncLLM=SimpleNamespace(from_engine_args=lambda args: _Engine())))
    monkeypatch.setenv("GOLDSPLIT_SEEDED_SAMPLING", "1")
    ad1 = VllmEngineAdapter.from_engine_kwargs({"model_path": str(tmp_path)})
    assert sys.modules and ad1 and float(os.environ["GOLDSPLIT_TEACHER_TOP_P"]) == 0.9
    ad1.shutdown()
    with pytest.raises(ValueError, match="outside"):
        VllmEngineAdapter.from_engine_kwargs({"model_path": str(tmp_path), "override_generation_config": {"top_p": True}})
    monkeypatch.delenv("GOLDSPLIT_SEEDED_SAMPLING")
    monkeypatch.setenv("GOLDSPLIT_TEACHER_ENTROPY", "1")
    teacher = VllmEngineAdapter.from_engine_kwargs(
        {"model_path": str(tmp_path), "override_generation_config": {"top_k": "20"}})
    assert os.environ["GOLDSPLIT_TEACHER_TOP_K"] == "20"
    teacher.shutdown()
    monkeypatch.delenv("GOLDSPLIT_TEACHER_ENTROPY", raising=False)
    ad2 = VllmEngineAdapter.from_engine_kwargs({"model_path": str(tmp_path)})
    assert "GOLDSPLIT_TEACHER_TOP_P" not in os.environ
    assert "GOLDSPLIT_TEACHER_TOP_K" not in os.environ
    ad2.shutdown()


def test_entropy_nan_guard_4d_gqa_state_rows_seeded_edge_cases_and_config_caps(tmp_path, monkeypatch) -> None:
    # _fp32_neg_entropy stays finite when masked logits are -inf at top_p < 1.0.
    logits = torch.tensor([[1.0, 0.5, float("-inf"), float("-inf")]])
    ent = _fp32_neg_entropy(logits, top_p=0.95)
    assert math.isfinite(float(ent[0])) and float(ent[0]) <= 0.0
    logits = torch.tensor([[0.50, 0.25, 0.15, 0.10], [0.40, 0.25, 0.25, 0.10]]).log()
    scored = _fp32_neg_entropy(logits, top_p=0.60, top_k=2)
    assert scored.tolist() == pytest.approx([math.log(.50), (.40*math.log(.40)+.25*math.log(.25))/.65])
    assert float(_fp32_neg_entropy(logits, top_k=1)[0]) == pytest.approx(math.log(.50))

    # _state_rows reads and restores 4D GQA draft cache [block, head, token, width] in place.
    buf = torch.zeros(3, 2, 4, 8, dtype=torch.bfloat16)
    attn = torch.nn.Module()
    attn.layer_name, attn.kv_cache, attn.kv_cache_dtype = "draft.93", buf, "bfloat16"
    attn.num_kv_heads, attn.head_size, attn.head_size_v = 2, 4, 4
    ctx = SimpleNamespace(attn_metadata={}, slot_mapping={"draft.93": torch.tensor([5, -1])})
    fc_mod = ModuleType("vllm.forward_context")
    fc_mod.is_forward_context_available = lambda: True
    fc_mod.get_forward_context = lambda: ctx
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fc_mod)
    ((view, idx, held),) = _state_rows(attn)
    assert held == torch.bfloat16
    view.index_put_(idx, torch.ones(1, 2, 8, dtype=torch.bfloat16))
    assert float(buf[1, 0, 1, 0]) == 1.0 and float(buf[1, 1, 1, 7]) == 1.0

    # Empty picks in accept() and extra logit-mutating SamplingParams fields in check_request().
    sampled, num = vllm_seeded.accept(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32),
                                      torch.zeros(3, dtype=torch.int32), 5)
    assert sampled.shape == (2, 5) and num.tolist() == [0, 0]
    monkeypatch.setenv(vllm_seeded.TOP_P_ENV, "0.95")
    monkeypatch.setitem(vllm_seeded._STATE, "warmup", SimpleNamespace(temperature=0.5))
    base = dict(seed=7, temperature=1.0, top_p=0.95, min_p=0.0, top_k=0, presence_penalty=0.0,
                frequency_penalty=0.0, repetition_penalty=1.0, logit_bias=None, allowed_token_ids=None,
                bad_words=None, min_tokens=0)
    vllm_seeded.check_request(SimpleNamespace(**base), 100)
    for bad_field in ("_bad_words_token_ids", "structured_outputs", "thinking_token_budget",
                      "watermarking", "repetition_detection", "trace_decode_token_ids"):
        with pytest.raises(RuntimeError, match="no other logits processing"):
            vllm_seeded.check_request(SimpleNamespace(**base, **{bad_field: [1]}), 100)

    # resident_audit_authority caps cpu_bytes_to_use too.
    cfg = EngineSessionConfig("/goldsplit/input/model", "bfloat16", False, "fa4", False, 0.9, "error", 8, 1, "auto", False,
                              engine_kwargs={"kv_transfer_config": {"kv_connector": "SimpleCPUOffloadConnector",
                                             "kv_connector_extra_config": {"cpu_bytes_to_use": 900 * 10**9}}})
    assert _audit_engine_config(cfg).engine_kwargs["kv_transfer_config"]["kv_connector_extra_config"]["cpu_bytes_to_use"] == 8 * 10**9

    # render_operator rejects pause_load without load_sessions and replay_max_work_seconds > 7200.
    spec = importlib.util.spec_from_file_location("render_operator", Path(__file__).parents[1] / "scripts/arena/render_operator.py")
    ro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ro)
    base_op = {
        "schema": "goldsplit-arena-operator-v1", "arena_id": "a", "slug": "s", "model_profile_key": "m",
        "tensor_parallel_size": 8, "tokens_per_prompt": 100, "replay_load": 24, "tokenizer_asset": "tok",
        "owner": "o", "model_in_ram": False, "audit_control_delta_digests": [],
        "node": {"name": "n", "architecture": "sm103", "topology_class": "t",
                 "scheduler_starts": [0], "helper_starts": [1], "client_cpus": {"0,1,2,3,4,5,6,7": [2]}},
    }
    p0 = tmp_path / "op0.json"
    p0.write_text(json.dumps(base_op), encoding="utf-8")
    assert ro.load_operator(p0)["arena_id"] == "a"
    p1 = tmp_path / "op1.json"
    p1.write_text(json.dumps({**base_op, "pause_load": True, "pause_order": "x"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="pause_load is sealed"):
        ro.load_operator(p1)
    p2 = tmp_path / "op2.json"
    p2.write_text(json.dumps({**base_op, "replay_max_work_seconds": 7201}), encoding="utf-8")
    with pytest.raises(SystemExit, match="7200"):
        ro.load_operator(p2)

    # The key that opens an arena to weights or to SGLang's own files names the one target the prompt authority registers.
    for target in ("engine_weights", "engine_files"):
        p0.write_text(json.dumps({**base_op, "target": target}), encoding="utf-8")
        assert ro.load_operator(p0)["target"] == target
    p2.write_text(json.dumps({**base_op, "target": "weights"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="target is engine_files or engine_weights"):
        ro.load_operator(p2)
