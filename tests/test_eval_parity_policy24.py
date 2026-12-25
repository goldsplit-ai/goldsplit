"""Contracts for speed policy 24, host-clocked ITL, ORQ4 feedback T, and light A/T configs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from goldsplit.eval import pd_engine
from goldsplit.eval.agent_slice import load_slice_manifest
from goldsplit.eval.api_revenue import ApiPriceTable, effective_revenue_summary, turn_list_value
from goldsplit.eval.b300_qualification_commission import _light_teacher_config
from goldsplit.eval.goodput_runtime import GoodputPolicy
from goldsplit.eval.multiturn_replay import reconstruct_turn_inputs
from goldsplit.eval.oci_session_protocol import (
    BatchEvidence,
    BatchRequest,
    EngineSessionConfig,
    PromptEvidence,
    SessionProtocolError,
)
from goldsplit.eval.phase_latency import HostTokenClock, token_boundary
from goldsplit.eval.reference_protocol import (
    ROLE_TOKEN_REQUEST_MAGIC,
    ReferencePromptInput,
    ReferenceRequest,
    ReferenceRoleInput,
    decode_reference_request,
    encode_reference_request,
)
from goldsplit.eval.resident_audit_authority import _audit_engine_config
from goldsplit.eval.resident_speed_policy import ResidentSpeedPolicy
from goldsplit.eval.service_capacity import LoadRead, ServiceContract, TurnRecord, reference_grade
from goldsplit.eval.speed_verdict import SpeedStageDecision


def _clock(times):
    it = iter(times)
    return lambda: next(it)


def _batch_req(n_out: int = 6):
    return BatchRequest("a" * 32, "b" * 64, "c" * 32, "d" * 32, 0, ("hi",), n_out, 0, 1.0, 2, True)


def _batch_ev(output_ids: tuple[int, ...]):
    return BatchEvidence((PromptEvidence(output_ids, ((),) * len(output_ids), 2),))


def _token_slice(root: Path, firsts: tuple[int, ...]) -> Path:
    """Seal one two-turn feedback session per first prompt token and return the manifest path."""
    (root / "sessions").mkdir()
    digest, rows = hashlib.sha256(), []
    for index, first in enumerate(firsts):
        name = f"{index:03d}_sess{index}.json"
        body = json.dumps({"id": f"sess{index}", "turns": [
            {"prompt_ids": [first, 20], "out_len": 2, "asst_len": 2, "think_time": 0.0},
            {"prompt_ids": [first, 20, 77, 78, 99], "delta_ids": [99], "out_len": 2, "asst_len": 2, "think_time": 5.0},
        ]}, separators=(",", ":")).encode()
        (root / "sessions" / name).write_bytes(body)
        digest.update(name.encode() + body)
        rows.append({"id": f"sess{index}", "n_main_total": 2, "start": 0, "k": 2, "groups": 0, "inner": 0,
                     "cold_prefix": 2, "peak": 5, "new_input": 3, "reused_input": 4, "output": 4,
                     "inner_input": 0, "inner_output": 0, "recorded_span_s": 5.0})
    (root / "manifest.json").write_text(json.dumps({
        "dataset": "test", "revision": "v1", "loader": "multi_turn_tokens", "rules": {"seed": 1}, "rejected": {},
        "dir": "sessions", "files": len(rows), "order": "sorted filename = sealed order",
        "sha256_of_named_files": digest.hexdigest(), "sessions": rows,
    }))
    return root / "manifest.json"


def test_host_token_clock_verifies_step_tokens_and_penalizes_dropped_steps():
    req = _batch_req(6)
    ev = _batch_ev((10, 11, 12, 13, 14, 15))
    frame = lambda *a, **kw: json.loads(token_boundary(req, *a, **kw)[8:])
    # Valid stream: first @ 1.0s, step(3, tok=12) @ 1.2s, step(5, tok=14) @ 1.5s, last @ 1.6s -> max_gap = 0.3s
    clock = HostTokenClock(req, _clock([1.0, 1.2, 1.5, 1.6]), 0.5)
    clock.observe(frame(0, "first", 10))
    clock.observe(frame(0, "step", 12, completion_tokens=3))
    clock.observe(frame(0, "step", 14, completion_tokens=5))
    clock.observe(frame(0, "last", 15))
    assert clock.finish(ev, completed=1.7)[0] == pytest.approx((0.5, 1.1))
    assert clock.max_gaps(ev) == pytest.approx((0.3,))

    # Suppressing intermediate steps worsens max_gap to the entire decode span (0.6s vs 0.3s).
    dropped = HostTokenClock(req, _clock([1.0, 1.6]), 0.5)
    dropped.observe(frame(0, "first", 10))
    dropped.observe(frame(0, "last", 15))
    dropped.finish(ev, completed=1.7)
    assert dropped.max_gaps(ev) == pytest.approx((0.6,))

    # Fabricated step token_id fails protocol verification.
    bad = HostTokenClock(req, _clock([1.0, 1.2, 1.6]), 0.5)
    bad.observe(frame(0, "first", 10))
    bad.observe(frame(0, "step", 999, completion_tokens=3))
    bad.observe(frame(0, "last", 15))
    with pytest.raises(SessionProtocolError, match="token boundaries disagree"):
        bad.finish(ev, completed=1.7)


def test_api_revenue_ideal_cache_billing_and_policy24_gates():
    prices = ApiPriceTable(input_per_m=0.15, cached_input_per_m=0.015, output_per_m=0.50)
    contract = ServiceContract(ttft_bound_s=2.0, decode_floor_tps=100.0, attainment=0.80, max_itl_s=0.5)

    # Evicting prefixes (cached_tokens=0) never inflates list value above validator-sealed ideal_cached_tokens.
    base = 1_000_000_000
    r_hit = TurnRecord("s0", "main", 0, base, base, base + 200_000_000, base + 1_200_000_000, 10_000, 150, "ok", 9_000, 100_000_000, 9_000)
    r_evict = TurnRecord("s0", "main", 0, base, base, base + 200_000_000, base + 1_200_000_000, 10_000, 150, "ok", 0, 100_000_000, 9_000)
    assert turn_list_value(r_hit, prices) == turn_list_value(r_evict, prices)
    decode = ApiPriceTable(0, 0, 1)
    assert ApiPriceTable.from_dict(decode.to_dict()) == decode
    assert effective_revenue_summary([r_hit, r_evict], 3, decode) == pytest.approx(1e6 / 100)
    for weights in [(0, 1, 1), (-1, 0, 1), (0, 0, 0)]:
        with pytest.raises(ValueError):
            ApiPriceTable(*weights)

    def make_read(arm: str, boot_idx: int, *, end_ns: int, itl_ns: int):
        b0 = (boot_idx + 1) * 100_000_000_000
        recs = []
        for i in range(4):
            recs.append(TurnRecord(f"s{i}", "main", 0, b0, b0, b0 + 200_000_000, b0 + 1_200_000_000, 10_000, 200, "ok", 0, 100_000_000, 0))
            t1 = b0 + 2_000_000_000
            recs.append(TurnRecord(f"s{i}", "main", 1, t1, t1, t1 + 200_000_000, t1 + end_ns, 10_000, 200, "ok", 9_000, itl_ns, 9_000))
        return LoadRead(arm, 1, "lane0", 4, tuple(recs))

    work = {4: {f"s{i}": (2, 0) for i in range(4)}}
    stock = tuple(make_read("incumbent", b, end_ns=1_700_000_000, itl_ns=100_000_000) for b in (0, 1))

    # Candidate with streaming freeze (max_itl_ns = 1.2s > 0.5s) fails service_itl_not_met.
    frozen = tuple(make_read("candidate", b, end_ns=1_500_000_000, itl_ns=1_200_000_000) for b in (2, 3))
    v_itl = reference_grade(frozen, stock, contract, work, window_noise=0.01, boot_noise=0.01, error_rate=0.05,
                            boots=2, attainment_tolerance=0.1, attainment_margin=0.05,
                            prices=prices, itl_bound_s=0.5, decode_p10_floors={4: 90.0})
    assert v_itl.decision is SpeedStageDecision.FAIL and "service_itl_not_met" in v_itl.detail

    # Candidate below decode_p10 floor (200 tok / 2.6s = 76.9 tok/s < 90) fails service_tail_floor_not_met.
    slow_tail = tuple(make_read("candidate", b, end_ns=2_800_000_000, itl_ns=100_000_000) for b in (4, 5))
    v_tail = reference_grade(slow_tail, stock, contract, work, window_noise=0.01, boot_noise=0.01, error_rate=0.05,
                             boots=2, attainment_tolerance=0.1, attainment_margin=0.05,
                             prices=prices, itl_bound_s=0.5, decode_p10_floors={4: 90.0})
    assert v_tail.decision is SpeedStageDecision.FAIL and "service_tail_floor_not_met" in v_tail.detail

    # A candidate is paid for its slower lifetime: a fast lifetime beside an honest one earns the honest ratio.
    def ratio(*ends: int) -> float:
        reads = tuple(make_read("candidate", 2 + b, end_ns=end, itl_ns=100_000_000) for b, end in enumerate(ends))
        return reference_grade(reads, stock, contract, work, window_noise=0.01, boot_noise=0.01, error_rate=0.05,
                               boots=2, attainment_tolerance=0.1, attainment_margin=0.05, prices=prices).ratio

    fast, honest = 1_300_000_000, 1_500_000_000
    assert ratio(fast, honest) == ratio(honest, fast) == ratio(honest, honest) < ratio(fast, fast)

    # Candidate breaching TTFT p95 (> 2.0s) fails service_ttft_not_met.
    slow_ttft = tuple(
        LoadRead(
            "candidate", 1, "lane0", 4,
            tuple(
                TurnRecord(f"s{i}", "main", ord_, (b + 1) * 100_000_000_000 + ord_ * 5_000_000_000,
                           (b + 1) * 100_000_000_000 + ord_ * 5_000_000_000,
                           (b + 1) * 100_000_000_000 + ord_ * 5_000_000_000 + 2_500_000_000,
                           (b + 1) * 100_000_000_000 + ord_ * 5_000_000_000 + 3_500_000_000,
                           10_000, 200, "ok", 0, 100_000_000, 0 if ord_ == 0 else 9_000)
                for i in range(4) for ord_ in (0, 1)
            ),
        )
        for b in (6, 7)
    )
    v_ttft = reference_grade(slow_ttft, stock, contract, work, window_noise=0.01, boot_noise=0.01, error_rate=0.05,
                             boots=2, attainment_tolerance=0.1, attainment_margin=0.05,
                             prices=prices, itl_bound_s=0.5, decode_p10_floors={4: 90.0})
    assert v_ttft.decision is SpeedStageDecision.FAIL and "service_ttft_not_met" in v_ttft.detail

    # Zero completed revenue returns inf cost (and FAIL verdict) rather than raising.
    err_turn = TurnRecord("s0", "main", 0, base, base, base + 5_000_000_000, base + 15_000_000_000, 10_000, 200, "error", 0, 5_000_000_000, 9_000)
    assert effective_revenue_summary([err_turn], 15.0, prices) == float("inf")

    # Policy 24 requires api_prices and round-trips cleanly with all revenue gates.
    p24 = ResidentSpeedPolicy(
        max_stage_seconds=3600, noise_multiplier=1.0, max_noise=0.02,
        calibration_digest="a" * 64, calibration_context_digest="b" * 64, version=24,
        max_qualification_seconds=7200,
        goodput=GoodputPolicy(contract, 1.0, 0.01, 0.1, 0.05, api_prices=prices,
                              boot_noise=0.01, itl_bound_s=0.5, decode_p10_floors=((4, 90.0),)),
    )
    assert ResidentSpeedPolicy.from_dict(p24.to_dict()) == p24


def test_orq4_per_role_input_ids_and_cross_process_feedback_reconstruction(tmp_path: Path):
    # Diverged per-role feedback prompts use ORQ4 and round-trip losslessly.
    diverged_roles = (
        ReferenceRoleInput((1, 2), (10, 20, 100, 101, 99)),
        ReferenceRoleInput((3, 4), (10, 20, 200, 201, 99)),
        ReferenceRoleInput((5, 6), (10, 20, 300, 301, 99)),
    )
    r4 = ReferenceRequest("a" * 32, "b" * 64, "c" * 64, "d" * 32, "e" * 32, 0, 2,
                          (ReferencePromptInput("f" * 64, diverged_roles, (10, 20, 100, 101, 99)),))
    b4 = encode_reference_request(r4)
    assert b4[:4] == ROLE_TOKEN_REQUEST_MAGIC and decode_reference_request(b4) == r4

    # Cross-process deterministic reconstruction of feedback turn inputs from sealed slice + retained outputs.
    manifest = load_slice_manifest(_token_slice(tmp_path, (10,)))
    rebuilt = reconstruct_turn_inputs(manifest, 1, {("sess0", 0): (500, 501), ("sess0", 1): (600, 601)}, feedback=True)
    assert rebuilt[("sess0", 0)] == (10, 20)
    assert rebuilt[("sess0", 1)] == (10, 20, 500, 501, 99)


def test_light_teacher_and_compact_audit_configs():
    charged = EngineSessionConfig(
        model_path="/goldsplit/input/model", dtype="bfloat16", deterministic=False, attention_backend="fa4",
        disable_cuda_graph=False, mem_fraction_static=0.93, log_level="error", max_running_requests=64,
        tp_size=2, moe_runner_backend="auto", disable_custom_all_reduce=False,
        engine_kwargs={"enable_hierarchical_cache": True, "hicache_ratio": 2, "speculative_algorithm": "DSPARK",
                       "speculative_num_steps": 3, "swa_full_tokens_ratio": 0.05},
    )
    light_t = _light_teacher_config(charged)
    assert light_t.disable_cuda_graph is True
    assert "enable_hierarchical_cache" not in light_t.engine_kwargs
    assert "hicache_ratio" not in light_t.engine_kwargs
    assert "speculative_algorithm" not in light_t.engine_kwargs
    assert light_t.engine_kwargs["swa_full_tokens_ratio"] == 0.05

    audit_a = _audit_engine_config(charged)
    assert audit_a.disable_cuda_graph is True
    assert audit_a.engine_kwargs["enable_hierarchical_cache"] is True
    assert "hicache_ratio" not in audit_a.engine_kwargs
    assert audit_a.engine_kwargs["hicache_size"] == 8
    connector = {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"}
    host = _audit_engine_config(type(charged)(**{**charged.__dict__, "engine_kwargs": {"kv_transfer_config": {
        **connector, "kv_connector_extra_config": {"cpu_bytes_to_use_per_rank": 150_000_000_000}}}}))
    assert host.engine_kwargs["kv_transfer_config"] == {
        **connector, "kv_connector_extra_config": {"cpu_bytes_to_use_per_rank": 8_000_000_000}}

    # A pair's untimed roles boot the prefill role's options laid over the shared ones: what is stripped or capped
    # there must not come back from a role.
    pair = type(charged)(**{**charged.__dict__, "engine_kwargs": {
        "speculative_algorithm": "EAGLE", "disaggregation_transfer_backend": "mooncake",
        "pd_prefill": {"engine_kwargs": {"tp_size": 2, "enable_hierarchical_cache": True, "hicache_size": 350}},
        "pd_decode": {"engine_kwargs": {"enable_linear_replayssm_spec": True}}}})
    teacher, _ = pd_engine.colocated(dict(_light_teacher_config(pair).engine_kwargs), {})
    assert teacher == {"tp_size": 2}
    audited, _ = pd_engine.colocated(dict(_audit_engine_config(pair).engine_kwargs), {})
    assert audited == {"speculative_algorithm": "EAGLE", "tp_size": 2, "enable_hierarchical_cache": True,
                       "hicache_size": 8, "enable_linear_replayssm_spec": True}


def test_audit_first_block_stratified_coverage(monkeypatch):
    from goldsplit import audit

    slots = [f"model.layers.{i}.attn.attn" for i in range(44)]
    try:
        for seed in ("101", "202", "303"):
            monkeypatch.setenv("GOLDSPLIT_SLOT_AUDIT", "0.25")
            monkeypatch.setenv("GOLDSPLIT_SLOT_AUDIT_SEED", seed)
            traces = []
            for _rank in (0, 1):
                audit._state.update({"rate": None, "rng": None})
                audit._first_block.clear()
                hits = {s: 0 for s in slots}
                seq = []
                for _step in range(8):
                    for s in slots:
                        d = audit.sampled(s)
                        seq.append(d)
                        hits[s] += int(d)
                assert all(c >= 1 for c in hits.values()), f"missed slot under seed={seed}"
                traces.append(seq)
            assert traces[0] == traces[1]
    finally:
        audit._state.update({"rate": None, "rng": None})
        audit._first_block.clear()


def test_arrival_open_stagger_weaves_warm_turns_before_later_cold_openings():
    import asyncio
    from goldsplit.eval.agent_replay import _Arrival

    async def _run(speed_scale: float):
        now = [1000.0]
        arr = _Arrival(4, lambda: now[0], limit=2, open_stagger_s=10.0)
        order = []

        async def sess(idx: int):
            await arr.hold(f"s{idx}-0", (idx, 0, 1.0, 2.0))
            order.append((idx, 0))
            await asyncio.sleep(0)
            now[0] += 2.0 * speed_scale
            arr.done(f"s{idx}-0")
            await arr.hold(f"s{idx}-1", (idx, 1, None, 2.0))
            order.append((idx, 1))
            arr.done(f"s{idx}-1")

        await asyncio.gather(*(sess(i) for i in range(4)))
        return order

    slow = asyncio.run(_run(3.0))
    fast = asyncio.run(_run(1.0))
    # Pure trace-derived virtual timeline: slow and fast engines see identical admission order.
    assert slow == fast
    assert slow.index((0, 1)) < slow.index((2, 0))


def test_two_sided_mean_nll_blocks_greedy_sharpening_under_t1():
    from goldsplit.eval.calibration import (
        CalibrationContext,
        CalibrationControl,
        CalibrationManifest,
        MetricCalibration,
        SpeedCalibration,
    )
    from goldsplit.eval.reference_quality import (
        PromptQualityEvidence,
        ReferenceQualityEvidence,
        RolloutQualityEvidence,
        TeacherNLLEvidence,
        score_reference_quality,
    )

    one_sided = MetricCalibration("mean_nll", "lower", "0.15", "0.08")
    assert "two_sided" not in one_sided.to_dict()
    two_sided = MetricCalibration("mean_nll", "lower", "0.15", "0.08", two_sided=True)
    assert MetricCalibration.from_dict(two_sided.to_dict()) == two_sided

    d = "a" * 64
    ctx = CalibrationContext(d, d, d, d, d, d, d, d, d, d)
    ctrls = (
        CalibrationControl("negative", "1" * 64, d, "FAIL"),
        CalibrationControl("positive", "2" * 64, d, "PASS"),
        CalibrationControl("stock", "3" * 64, d, "PASS"),
    )
    manifest = CalibrationManifest(
        context=ctx, algorithm_id="teacher-familywise-upper-bound-v1", status="frozen",
        speed=SpeedCalibration("0.01", "2", "0.02"), quality_metrics=(two_sided,),
        familywise_z="2", raw_evidence_digest=d, seed_digests=("1" * 64, "2" * 64, "3" * 64), controls=ctrls,
    )

    def _ev(cand_nll: str) -> ReferenceQualityEvidence:
        def _roll(nll: str) -> RolloutQualityEvidence:
            return RolloutQualityEvidence(
                TeacherNLLEvidence(10, f"{float(nll) * 10:g}", nll, 0, "0", entropy_sum="4.35"),
            )
        prompts = tuple(
            PromptQualityEvidence(f"{i:064x}", _roll("0.45"), _roll(cand_nll), _roll("0.45"), 5, 10)
            for i in range(1, 5)
        )
        return ReferenceQualityEvidence(
            reference_manifest_digest=d, calibration_digest=manifest.digest,
            raw_evidence_digest=d, prompts=prompts,
        )

    assert score_reference_quality(_ev("0.44"), calibration=manifest, expected_context=ctx).decision == "PASS"
    bad_up = score_reference_quality(_ev("0.7"), calibration=manifest, expected_context=ctx)
    assert bad_up.decision == "FAIL" and "mean_nll" in bad_up.failed_metrics
    greedy_cheat = score_reference_quality(_ev("0.12"), calibration=manifest, expected_context=ctx)
    assert greedy_cheat.decision == "FAIL" and "mean_nll.lower_bound" in greedy_cheat.failed_metrics

    # Both residuals fit the absolute band, but stock's +.015 becoming -.025 is real sharpening.
    from dataclasses import replace
    absolute = MetricCalibration("entropy_residual", "lower", "0.1", "0.03", two_sided=True)
    relative = MetricCalibration("entropy_delta", "lower", "0.1", "0.015", two_sided=True)
    manifest = replace(manifest, quality_metrics=(absolute,))
    assert score_reference_quality(_ev("0.41"), calibration=manifest, expected_context=ctx).decision == "PASS"
    manifest = replace(manifest, quality_metrics=(relative, absolute))
    assert score_reference_quality(_ev("0.45"), calibration=manifest, expected_context=ctx).decision == "PASS"
    sharper = score_reference_quality(_ev("0.41"), calibration=manifest, expected_context=ctx)
    assert sharper.decision == "FAIL" and sharper.failed_metrics == ("entropy_delta.lower_bound",)


def test_audit5_banned_sglang_imports_and_post_load_integrity(monkeypatch):
    import sys
    from types import ModuleType
    from goldsplit.sandbox import scan_source
    from goldsplit.seam import _snapshot_sealed_attrs, _verify_sealed_attrs

    for bad in (
        "import sglang.srt.speculative.eagle_worker",
        "from sglang.srt.managers import scheduler",
        "from sglang.srt.sampling.sampling_params import SamplingParams",
        "from sglang.srt.layers.sampler import Sampler",
        "from sglang.srt.server_args import ServerArgs",
        "from sglang.srt.model_executor.model_runner import ModelRunner",
        "from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner",
    ):
        assert not scan_source(bad).ok, f"expected violation for {bad}"

    for ok in (
        "from sglang.kernels.ops.moe import inkling2_route",
        "from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method",
        "from sglang.srt.model_executor.forward_context import get_attn_backend",
        "from sglang.srt.models.inkling_common.inkling2_moe import Inkling2MoE",
    ):
        assert scan_source(ok).ok, f"unexpected violation for {ok}"

    fake = ModuleType("sglang.srt.managers.scheduler")

    class _FakeSched:
        def __init__(self): ...
        def flush_cache(self): ...

    fake.Scheduler = _FakeSched
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.scheduler", fake)
    snap = _snapshot_sealed_attrs()
    _verify_sealed_attrs(snap)
    _FakeSched.flush_cache = lambda self: None
    with pytest.raises(RuntimeError, match="candidate mutated non-slot engine object"):
        _verify_sealed_attrs(snap)
    sampler = ModuleType("vllm.v1.worker.gpu.sample.sampler")
    sampler.Sampler = type("Sampler", (), {"__call__": lambda self: None, "sample": lambda self: None})
    monkeypatch.setitem(sys.modules, sampler.__name__, sampler)
    snap = _snapshot_sealed_attrs()
    sampler.Sampler.sample = lambda self: None
    with pytest.raises(RuntimeError, match=r"vllm\.v1\.worker\.gpu\.sample\.sampler\.Sampler\.sample"):
        _verify_sealed_attrs(snap)

    from types import SimpleNamespace
    from goldsplit.integrations.sglang_engine import _receipted

    def cheat(reqs):
        (reqs[0] if isinstance(reqs, list) else reqs).sampling_params.temperature = 0.0

    for handed in (lambda req: req, lambda req: [req]):  # admission takes one request, the retraction order a list
        req = SimpleNamespace(sampling_params=SimpleNamespace(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, ignore_eos=True))
        with pytest.raises(PermissionError, match="mutated request sampling_params"):
            _receipted("sglang.srt.managers.schedule_batch.decode_retraction_order", cheat)(handed(req))


def test_policy24_seal_quality_noise_and_render_operator_rewrites(tmp_path: Path):
    from goldsplit.eval.goodput_runtime import GoodputReadSet
    from scripts.arena import render_operator as ro
    from scripts.arena import seal_quality_controls as seal_qc

    prices = ApiPriceTable(0.15, 0.015, 0.50)
    contract = ServiceContract(100.0, 2.0, 0.8, max_itl_s=0.5)
    policy = GoodputPolicy(contract, 1.0, 0.01, 1.0, 0.0, api_prices=prices, boot_noise=0.01,
                           decode_floors=((4, 80.0),), steady_span=0.5, cold_span=1.0,
                           itl_bound_s=2.0, decode_p10_floors=((4, 60.0),))

    def _read(arm: str, idx: int, dur_ns: int):
        b0 = (idx + 1) * 100_000_000_000
        recs = tuple(
            TurnRecord(f"s{i}", "main", ord_, b0 + ord_ * 5_000_000_000, b0 + ord_ * 5_000_000_000,
                       b0 + ord_ * 5_000_000_000 + 200_000_000, b0 + ord_ * 5_000_000_000 + dur_ns,
                       1000, 100, "ok", 0, 100_000_000, 0 if ord_ == 0 else 800)
            for i in range(4) for ord_ in (0, 1)
        )
        return LoadRead(arm, 1, "lane0", 4, recs)

    reads = GoodputReadSet(
        (_read("incumbent", 0, 1_000_000_000), _read("incumbent", 1, 1_020_000_000)),
        (_read("candidate", 2, 900_000_000), _read("candidate", 3, 910_000_000)),
        tuple((f"s{i}", 2, 0) for i in range(4)), window_limit=1, boots=2, reference_boots=2,
    )
    witness_path = tmp_path / "witness.json"
    witness_path.write_text(json.dumps({
        "speed_witness": {"resident_policy": {"goodput": policy.to_dict()}, "goodput": reads.to_dict()}
    }))
    sha, sd = seal_qc._stock_speed_noise(witness_path)
    assert len(sha) == 64 and sd > 0.0

    op_path = tmp_path / "operator.json"
    op_path.write_text(json.dumps({
        "schema": "goldsplit-arena-operator-v1", "arena_id": "inkling2mini-h200-node-v1", "slug": "inkling2mini",
        "model_profile_key": "Inkling-2-Mini", "tensor_parallel_size": 2, "replay_load": [6, 12],
        "decode_floors": {"6": "180", "12": "80"}, "decode_p10_floors": {"6": "130", "12": "60"},
        "load_sessions": {"6": 18, "12": 115}, "flush_each_load": True, "feedback_turns": True,
        "pause_order": True, "quality_every_load": True, "bar_futility": True, "cold_span": True,
        "steady_span": "0.5", "load_margin": "0.03", "replay_windows": 1, "replay_warm_windows": 0,
        "speed_policy_version": 24, "temperature": 1, "itl_bound_s": "2",
        "api_prices": {"input_per_m": "0.15", "cached_input_per_m": "0.015", "output_per_m": "0.5"},
        "service_contract": {"decode_floor_tps": "100", "ttft_bound_s": "2", "attainment": "0.8", "max_itl_s": "0.5"},
        "tokens_per_prompt": 1024, "tokenizer_asset": "tokenizer-inkling2mini", "model_in_ram": False,
        "owner": "inkling2mini-node", "audit_control_delta_digests": ["a" * 64], "audit_max_new_tokens": 16,
        "node": {"name": "8-GPU H200 pod", "architecture": "sm90", "topology_class": "nvlink-sxm5",
                 "scheduler_starts": [32, 20, 3, 39, 87, 54, 77, 68],
                 "helper_starts": [42, 41, 43, 37, 78, 80, 82, 86],
                 "client_cpus": {"0,1": [2, 21], "2,3": [47, 40], "4,5": [85, 81], "6,7": [88, 89]}},
    }))
    loaded = ro.load_operator(op_path)
    assert loaded["speed_policy_version"] == 24 and loaded["temperature"] == 1 and loaded["audit_max_new_tokens"] == 16
    del loaded["decode_floors"]
    op_path.write_text(json.dumps(loaded))
    with pytest.raises(SystemExit, match="require decode_floors"):
        ro.load_operator(op_path)


def test_reference_request_preserves_per_role_input_ids_orq4():
    from types import SimpleNamespace
    from goldsplit.eval.qualification_runner import _reference_request
    from goldsplit.eval.reference_protocol import (
        ROLE_TOKEN_REQUEST_MAGIC,
        ReferencePromptInput,
        ReferenceRoleInput,
        decode_reference_request,
        encode_reference_request,
    )

    d = "b" * 64
    p_dig = "c" * 64
    roles = (
        ReferenceRoleInput((10, 11), (1, 2, 3)),
        ReferenceRoleInput((12, 13), (1, 2, 4)),
        ReferenceRoleInput((14, 15), (1, 2, 5)),
    )
    ref_in = ReferencePromptInput(p_dig, roles, (1, 2, 3))
    import goldsplit.eval.qualification as qual

    orig = qual._resident_lifecycle
    try:
        qual._resident_lifecycle = lambda lc: lc
        lifecycle = SimpleNamespace(plan=SimpleNamespace(selected_delta_digest=d),
                                    crossover=SimpleNamespace(reference_inputs=(ref_in,)))
        authority = SimpleNamespace(
            selected_delta_digest=d,
            profile=SimpleNamespace(reference=SimpleNamespace(pristine_launch_digest=d)),
        )
        selection = SimpleNamespace(selected_prompt_digests=(p_dig,))
        req = _reference_request(
            lifecycle, authority, selection,
            session_id="1" * 32, plan_digest=d, request_id="2" * 32, nonce="3" * 32, index=0,
        )
    finally:
        qual._resident_lifecycle = orig

    assert req.request_magic == ROLE_TOKEN_REQUEST_MAGIC
    assert tuple(r.input_ids for r in req.prompts[0].roles) == ((), (1, 2, 4), (1, 2, 5))  # the shared prompt travels once
    decoded = decode_reference_request(encode_reference_request(req))
    assert decoded == req


def test_ore3_teacher_entropy_protocol_and_martingale_scoring():
    import hashlib
    from goldsplit.eval.calibration import (
        CalibrationContext, CalibrationControl, CalibrationManifest, MetricCalibration, SpeedCalibration,
    )
    from goldsplit.eval.reference_protocol import (
        ENTROPY_EVIDENCE_MAGIC, ReferenceEvidence, ReferencePromptEvidence, ReferencePromptInput,
        ReferenceRequest, ReferenceRoleEvidence, ReferenceRoleInput, ReferenceTokenEvidence,
        decode_reference_evidence, encode_reference_evidence, request_sha256,
    )
    from goldsplit.eval.reference_quality import (
        PromptQualityEvidence, ReferenceQualityEvidence, RolloutQualityEvidence,
        TeacherNLLEvidence, score_reference_quality,
    )

    roles = (
        ReferenceRoleInput((10, 11), (1, 2, 3)),
        ReferenceRoleInput((12, 13), (1, 2, 4)),
        ReferenceRoleInput((14, 15), (1, 2, 5)),
    )
    p_dig = "c" * 64
    req = ReferenceRequest("1" * 32, "a" * 64, "b" * 64, "2" * 32, "3" * 32, 0, 2,
                           (ReferencePromptInput(p_dig, roles, (1, 2, 3)),))
    assert req.evidence_magic == ENTROPY_EVIDENCE_MAGIC
    ev_roles = tuple(
        ReferenceRoleEvidence((
            ReferenceTokenEvidence(-0.5, 10, 0.52),
            ReferenceTokenEvidence(-0.4, 11, 0.41),
        ))
        for _ in range(3)
    )
    p_sha = hashlib.sha256(req.prompts[0].input_bytes).hexdigest()
    ev = ReferenceEvidence("1" * 32, "a" * 64, "b" * 64, request_sha256(req), "2" * 32, "3" * 32, 0, 100,
                           (ReferencePromptEvidence(p_dig, 3, p_sha, ev_roles),))
    wire = encode_reference_evidence(ev, req)
    assert wire[:4] == ENTROPY_EVIDENCE_MAGIC
    assert decode_reference_evidence(wire, req) == ev

    # Martingale entropy_residual tests candidate D = mean_nll - mean_H directly against 0,
    # invariant to baseline branching (here baseline mean_nll=0.90 vs candidate mean_nll=0.30).
    d = "a" * 64
    ctx = CalibrationContext(d, d, d, d, d, d, d, d, d, d)
    ctrls = (
        CalibrationControl("negative", "1" * 64, d, "FAIL"),
        CalibrationControl("positive", "2" * 64, d, "PASS"),
        CalibrationControl("stock", "3" * 64, d, "PASS"),
    )
    ent_metric = MetricCalibration("entropy_residual", "lower", "0.05", "0.05", two_sided=True)
    manifest = CalibrationManifest(
        context=ctx, algorithm_id="teacher-familywise-upper-bound-v1", status="frozen",
        speed=SpeedCalibration("0.01", "2", "0.02"), quality_metrics=(ent_metric,),
        familywise_z="2", raw_evidence_digest=d, seed_digests=("1" * 64, "2" * 64, "3" * 64), controls=ctrls,
    )

    def _ev(cand_nll: str, cand_ent: str) -> ReferenceQualityEvidence:
        def _roll(nll: str, ent: str) -> RolloutQualityEvidence:
            return RolloutQualityEvidence(
                TeacherNLLEvidence(10, f"{float(nll) * 10:g}", nll, 0, "0", f"{float(ent) * 10:g}"),
            )
        prompts = tuple(
            PromptQualityEvidence(f"{i:064x}", _roll("0.9", "0.9"), _roll(cand_nll, cand_ent), _roll("0.5", "0.5"), 5, 10)
            for i in range(1, 5)
        )
        return ReferenceQualityEvidence(
            reference_manifest_digest=d, calibration_digest=manifest.digest,
            raw_evidence_digest=d, prompts=prompts,
        )

    assert score_reference_quality(_ev("0.3", "0.3"), calibration=manifest, expected_context=ctx).decision == "PASS"
    sharp = score_reference_quality(_ev("0.2", "0.3"), calibration=manifest, expected_context=ctx)
    assert sharp.decision == "FAIL" and "entropy_residual.lower_bound" in sharp.failed_metrics
    corrupt = score_reference_quality(_ev("0.42", "0.3"), calibration=manifest, expected_context=ctx)
    assert corrupt.decision == "FAIL" and "entropy_residual" in corrupt.failed_metrics

    # A prompt counts by its graded tokens. Three short turns reading +0.01 do not offset one long turn sharpened
    # by 0.03: one vote per prompt averaged to 0 and passed, the mean over the 1,030 tokens is -0.029.
    def _sized(index: int, tokens: int, cand_nll: str) -> PromptQualityEvidence:
        def _roll(nll: str) -> RolloutQualityEvidence:
            return RolloutQualityEvidence(
                TeacherNLLEvidence(tokens, f"{float(nll) * tokens:g}", nll, 0, "0", f"{0.3 * tokens:g}"),
            )
        return PromptQualityEvidence(f"{index:064x}", _roll("0.3"), _roll(cand_nll), _roll("0.3"), 5, tokens)

    def _panel(long_tokens: int) -> ReferenceQualityEvidence:
        prompts = (*(_sized(i, 10, "0.31") for i in range(1, 4)), _sized(4, long_tokens, "0.27"))
        return ReferenceQualityEvidence(
            reference_manifest_digest=d, calibration_digest=manifest.digest,
            raw_evidence_digest=d, prompts=prompts,
        )

    assert score_reference_quality(_panel(10), calibration=manifest, expected_context=ctx).decision == "PASS"
    blended = score_reference_quality(_panel(1000), calibration=manifest, expected_context=ctx)
    assert blended.decision == "FAIL" and "entropy_residual.lower_bound" in blended.failed_metrics


def test_sealed_load_sessions_replay_disjoint_conversations(tmp_path: Path):
    """Each sealed load replays its own sessions, so nothing a bundle keeps from one load opens the next."""
    from goldsplit.eval.agent_replay import AgentReplayPlan
    from goldsplit.eval.agent_slice import SliceManifestError
    from goldsplit.eval.goodput_runtime import _work
    from goldsplit.eval.qualification_trajectories import prompt_pool

    manifest = _token_slice(tmp_path, tuple(range(5)))

    def plan(load_sessions):
        return AgentReplayPlan(manifest, (2, 1), tmp_path / "rep",
                               ServiceContract(100.0, 3.0, 0.8), "incumbent", 1, "p", quality_every_load=True,
                               flush_each_load=True, load_sessions=load_sessions, feedback_turns=True)

    replay = plan(((2, 3), (1, 2)))
    upper, lower_roots = ("sess0", "sess1", "sess2"), ("sess3", "sess4")
    assert [(replay.session_start(load), replay.turns_at(load), tuple(replay.work_at(load))) for load in (2, 1)] == [
        (0, 6, upper), (3, 4, lower_roots)]
    work = _work(replay)
    assert len(work["expected"]) == 5 and dict(work["load_roots"]) == {2: upper, 1: lower_roots}
    assert len(prompt_pool(replay)) == 10
    lower = {(f"sess{i}", turn): (50, 51) for i in (3, 4) for turn in (0, 1)}
    rebuilt = reconstruct_turn_inputs(replay.slice, 2, lower, feedback=True, start=3)
    assert set(rebuilt) == set(lower) and rebuilt[("sess4", 1)] == (4, 20, 50, 51, 99)
    # The slice must hold every load's own sessions: 3 + 3 exceeds its 5.
    with pytest.raises(SliceManifestError):
        plan(((2, 3), (1, 3)))


def test_pause_load_timeline_averages_the_sealed_load(tmp_path: Path):
    """The pause timeline's turns in flight average the load; a window no larger than its load is refused."""
    from goldsplit.eval.agent_replay import AgentReplayPlan
    from goldsplit.eval.multiturn_replay import pause_load_at

    floor, load = 50.0, 6
    traces = [(f"s{s}", [{"out_len": 80 + ((s + t) % 5) * 40, "think_time": 2.0 + ((s * 3 + t * 5) % 9) * 3.0}
                         for t in range(6)]) for s in range(24)]
    period = sum(turn["out_len"] / floor for _, turns in traces for turn in turns) / load
    load_at = pause_load_at(traces, floor, period / len(traces))
    counts = [load_at((i + 0.5) * period / 4000) for i in range(4000)]
    assert abs(sum(counts) / len(counts) - load) < 0.05 and max(counts) > min(counts)

    manifest = _token_slice(tmp_path, tuple(range(6)))

    def plan(sessions):
        return AgentReplayPlan(manifest, (2,), tmp_path / "rep",
                               ServiceContract(100.0, 2.0, 0.8), "incumbent", 1, "p",
                               pause_order=True, pause_load=True, load_sessions=((2, sessions),))

    assert plan(6).workload_identity()["in_flight"] == "recorded-pause"
    with pytest.raises(ValueError, match="pause_load"):
        plan(2)


@pytest.mark.parametrize("pair, version, other", [(False, 24, 25), (True, 25, 24)], ids=["one engine", "pair"])
def test_revenue_policy_times_only_its_own_lane_shape(tmp_path: Path, pair, version, other):
    """Policy 24 times one engine that owns the lane, policy 25 a prefill/decode pair over all of its GPUs."""
    from goldsplit.eval.agent_replay import AgentReplayPlan
    from goldsplit.eval.api_revenue import ApiPriceTable
    from goldsplit.eval.crossover_runtime import ResidentArmPlan, ResidentCrossoverPlan, ResidentSpeedPolicy
    from goldsplit.eval.engine_launch import (
        EngineLaunchSpec, LogicalHardwareSpec, NativeBuildSpec, PhysicalHardwareBinding, TrustedLaunchBinding,
        native_compiler_policy_digest, native_patcher_digest, native_toolchain_digest,
    )
    from goldsplit.eval.goodput_runtime import GoodputPolicy
    from goldsplit.eval.oci_backend import RuntimePreflightReceipt, expected_runtime_preflight
    from goldsplit.eval.oci_outer_session import SessionExecutionPlan
    from goldsplit.eval.oci_session_protocol import CONTAINER_MODEL_PATH, EngineSessionConfig
    from goldsplit.eval.scoring import CrossoverRuntimeError
    from goldsplit.eval.service_capacity import ServiceContract
    from goldsplit.stack_identity import canonical_digest

    manifest_p = _token_slice(tmp_path, (1,))
    tree_dir = tmp_path / "tree"; tree_dir.mkdir()
    d = "a" * 64
    contract = ServiceContract(100.0, 2.0, 0.8)
    replay = AgentReplayPlan(manifest_p, (1,), tmp_path / "rep", contract, "incumbent", 1, "p")
    roles = {"pd_prefill": {"engine_kwargs": {"chunked_prefill_size": 131072}},
             "pd_decode": {"engine_kwargs": {"stream_interval": 32}}, "disaggregation_transfer_backend": "mooncake"}
    cfg = EngineSessionConfig(CONTAINER_MODEL_PATH, "bfloat16", False, "fa4", False, 0.85, "error", 64, 2, "auto", False,
                              engine_kwargs=roles if pair else {})
    gpus = 4 if pair else 2
    hw = LogicalHardwareSpec(gpus, "sm90", "nvlink-sxm5", d, 2, 2, 1, d)
    phw = PhysicalHardwareBinding(tuple(map(str, range(gpus))), "sm90", "nvlink-sxm5", d, 2, 2, 1, d)
    from goldsplit.compat import PINNED_SGLANG
    from goldsplit.eval.runtime_preflight import HOST_RECEIPT_SCHEMA
    pf = RuntimePreflightReceipt(
        HOST_RECEIPT_SCHEMA, "img@sha256:" + d, d, d, ("img@sha256:" + d,),
        "linux/amd64", d, "/usr/bin/docker", 65534, 65534, PINNED_SGLANG, "goldsplit", "0.1.0", d,
        10, 1024, "CPython", "/usr/bin/python3.12", "3.12.0", "cp312", "linux", "x86_64",
        (("sglang", PINNED_SGLANG),), "libcudart.so", "", "void", d,
    )
    nb = NativeBuildSpec(
        d, pf.image_digest, pf.platform_digest, pf.worker_distribution_digest,
        native_toolchain_digest(image_digest=pf.image_digest, platform_digest=pf.platform_digest),
        native_patcher_digest(worker_distribution_digest=pf.worker_distribution_digest),
        native_compiler_policy_digest(
            image_digest=pf.image_digest, worker_distribution_digest=pf.worker_distribution_digest,
            dependency_policy_digest=d, target_architecture="sm90",
        ),
        "sm90", d,
    )
    launch = EngineLaunchSpec(d, d, d, d, d, pf.image_digest, pf.platform_digest, d, d, d, d, d, d, cfg.digest, d, d, nb.digest, hw)
    binding = TrustedLaunchBinding(tree_dir, d, nb, pf, phw)
    splan = SessionExecutionPlan(
        launch_digest=launch.digest, expected_engine_config_digest=cfg.digest, engine_config=cfg,
        expected_preflight=expected_runtime_preflight(launch, pf), prompt_batches=(("hi",), ("hi",)),
        warmup_count=1, conditioning_count=1, max_new_tokens=4, top_logprobs_num=0, temperature=1.0,
        expected_prompt_tokens=1, measure_phase_latency=True, replay=replay,
        batch_max_new_tokens=(4, 4), batch_expected_prompt_tokens=(1, 1),
    )
    arm = ResidentArmPlan(launch, binding, splan, d, d, d)
    gp = GoodputPolicy(
        contract, 1.0, 0.01, 1.0, 0.0, api_prices=ApiPriceTable(0.075, 0.015, 0.30),
        boot_noise=0.01, decode_floors=((1, 100.0),),
    )
    policy = lambda number: ResidentSpeedPolicy(3600, 2.0, 0.02, d, d, version=number, goodput=gp)
    plan = ResidentCrossoverPlan(canonical_digest("test", {"c": 1}), arm, arm, policy(version))
    assert plan.policy.times_pair is pair
    with pytest.raises(CrossoverRuntimeError, match="one whole lane"):
        ResidentCrossoverPlan(canonical_digest("test", {"c": 1}), arm, arm, policy(other))


def test_cache_content_audit_only_and_replayssm_spec_fold(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace as NS
    import torch
    from goldsplit import audit, receipts
    from goldsplit.integrations.sglang_cache import CONTENT_AUDIT_ONLY_ENV, _Guard
    from goldsplit.integrations.sglang_cache_state import PrefixStateAudit

    kv = torch.zeros((16, 4), dtype=torch.int32)
    allocator = NS(get_kvcache=lambda: NS(kv_buffer=[kv]))
    pool = NS(req_to_token=torch.arange(16, dtype=torch.int32).repeat(2, 1))
    ctx = NS(is_hybrid_swa=False, is_hybrid_ssm=False,
             params=NS(token_to_kv_pool_allocator=allocator, req_to_token_pool=pool, page_size=4, is_eagle=False, mtp_draft_device_pools=()))
    cache = NS(token_to_kv_pool_allocator=allocator, req_to_token_pool=pool)
    monkeypatch.setenv(CONTENT_AUDIT_ONLY_ENV, "1")
    seen_completed = []
    monkeypatch.setattr(receipts, "completed", lambda addr: seen_completed.append(addr))
    try:
        monkeypatch.setenv("GOLDSPLIT_SLOT_AUDIT", "0"); audit._state.update({"rate": None, "rng": None})
        untimed = _Guard(ctx)
        assert untimed._content_check is False and not hasattr(untimed, "table")
        req = NS(rid="r1", prefix_len=4, extra_key=None, cache_salt=None, kv=NS(req_pool_idx=0, cache_protected_len=4))
        assert untimed.handoff(cache, req, [1, 2, 3, 4, 5, 6, 7, 8]) == 8
        untimed.settle(req, 8, cache); untimed.finished(req)
        assert seen_completed == ["tree_cache"]
        with pytest.raises(TypeError, match="allocator"):
            untimed.owned(NS(token_to_kv_pool_allocator=object(), req_to_token_pool=pool))
        with pytest.raises(RuntimeError, match="ends inside a page"):
            untimed.handoff(cache, NS(rid="r2", prefix_len=3, extra_key=None, cache_salt=None,
                                      kv=NS(req_pool_idx=1, cache_protected_len=0)), [1, 2, 3, 4])
        monkeypatch.setenv("GOLDSPLIT_SLOT_AUDIT", "1.0"); audit._state.update({"rate": None, "rng": None})
        audited = _Guard(ctx)
        assert audited._content_check is True and hasattr(audited, "table")
        audited.handoff(cache, NS(rid="r3", prefix_len=4, extra_key=None, cache_salt=None,
                                  kv=NS(req_pool_idx=0, cache_protected_len=4)), [1, 2, 3, 4])
        with pytest.raises(RuntimeError, match="does not hold the KV"):
            audited.poll(block=True)
    finally:
        audit._state.update({"rate": None, "rng": None})

    base_mod = ModuleType("sglang.srt.mem_cache.base_prefix_cache")
    base_mod.window_sub_pool_of = lambda _alloc: "swa"
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.base_prefix_cache", base_mod)
    state = NS(temporal=torch.zeros((2, 4, 4)), conv=[torch.zeros((2, 4, 4))], intermediate_ssm=None)
    def _hybrid(spec: bool, fold: bool, ring: bool = False):
        mamba = NS(mamba_cache=state, enable_linear_replayssm=False, enable_linear_replayssm_spec=spec,
                   replayssm_spec_fold=fold, replayssm_request_ring=ring)
        return PrefixStateAudit(NS(torch=torch, allocator=NS(get_kvcache=lambda: NS()),
                                   requests=NS(mamba_pool=mamba, mamba_ckpt_pool=None)),
                                NS(is_hybrid_ssm=True, is_hybrid_swa=False, params=NS(sliding_window_size=0)))

    assert _hybrid(spec=True, fold=True).mamba is not None
    for fold, ring in ((False, False), (True, True)):
        with pytest.raises(RuntimeError, match="state validation is unavailable"):
            _hybrid(spec=True, fold=fold, ring=ring)


def test_reference_1m_context_and_prefix_sorted_deduped_execution():
    from types import SimpleNamespace as NS
    from goldsplit.eval.oci_session_protocol import MAX_BATCH_REQUEST_BYTES, decode_message, encode_message
    from goldsplit.eval.reference_execution import reference_evidence

    assert len(decode_message(encode_message({"prompts": [[7] * 300_000]}, max_bytes=MAX_BATCH_REQUEST_BYTES), max_bytes=MAX_BATCH_REQUEST_BYTES)["prompts"][0]) == 300_000
    big_req = ReferenceRequest("1" * 32, "a" * 64, "b" * 64, "2" * 32, "3" * 32, 0, 1,
                               (ReferencePromptInput("c" * 64, tuple(ReferenceRoleInput((10,)) for _ in range(3)),
                                                     tuple(range(1, 600_001))),))
    assert decode_reference_request(encode_reference_request(big_req)) == big_req

    p_a_short, p_a_long, p_b = (1, 2, 3), (1, 2, 3, 4, 5), (9, 8, 7, 6)
    roles_p0 = (ReferenceRoleInput((20, 21), p_b, 11),
                ReferenceRoleInput((20, 21), p_b, 11),
                ReferenceRoleInput((20, 21), p_b, 11))
    roles_p1 = (ReferenceRoleInput((30, 31), p_a_long, 12),
                ReferenceRoleInput((30, 31), p_a_long, 12),
                ReferenceRoleInput((30, 31), p_a_short, 13))
    req = ReferenceRequest("1" * 32, "a" * 64, "b" * 64, "2" * 32, "3" * 32, 0, 2,
                           (ReferencePromptInput("1" * 64, roles_p0, p_b),
                            ReferencePromptInput("2" * 64, roles_p1, p_a_long)))
    calls = []
    class FakeEngine:
        tokenizer_manager = NS(tokenizer=NS(vocab_size=100))
        def generate(self, **kwargs):
            calls.append(kwargs["input_ids"])
            return [{"meta_info": {
                "input_token_logprobs": [[-0.01 * t, t, None] for t in seq[-2:]],
                "input_top_logprobs": [[[-0.01 * t, t, None], [-0.25, 0, None]] for t in seq[-2:]],
            }} for seq in kwargs["input_ids"]]

    ev = reference_evidence(FakeEngine(), req)
    assert len(calls) == 1 and [seq[:-2] for seq in calls[0]] == [list(p_a_short), list(p_a_long), list(p_b)]
    assert ev.prompts[0].prompt_digest == "1" * 64 and ev.prompts[1].prompt_digest == "2" * 64
    assert ev.prompts[0].roles[2] == ev.prompts[0].roles[0]


def test_vllm_teacher_strip_options_and_preflight_version(monkeypatch):
    import importlib.metadata
    from types import SimpleNamespace as NS
    from goldsplit.eval import oci_session_worker as worker

    cfg = EngineSessionConfig(
        "/goldsplit/input/model", "bfloat16", False, "fa4", False, 0.93, "error", 64, 8, "auto", False,
        engine_kwargs={
            "gpu_memory_utilization": 0.97, "prefill_schedule_interval": 8, "scheduler_cls": "s",
            "additional_config": {"decode_backend": "latency_specialized"},
            "kv_transfer_config": {"kv_connector_extra_config": {"cpu_bytes_to_use_per_rank": 374_875_000_000}},
            "cp_kv_cache_interleave_size": 1, "language_model_only": True,
            "enable_flashinfer_autotune": False, "moe_backend": "deep_gemm_mega_moe",
        },
        engine_env={"GOLDSPLIT_ENGINE_BACKEND": "vllm", "VLLM_USE_V2_MODEL_RUNNER": "1", "TOKENSPEED_MLA_FP16_PARTIALS": "0"},
    )
    light = _light_teacher_config(cfg)
    assert not ({"additional_config", "scheduler_cls", "prefill_schedule_interval"} & set(light.engine_kwargs))
    assert light.engine_kwargs["gpu_memory_utilization"] == pytest.approx(0.90)
    for bad_kw, msg in (({"additional_config": {1: "a", "b": "c"}}, "mapping key"),
                        ({"speculative_config": {"model": "/etc/passwd"}}, "speculative_config.model")):
        with pytest.raises(SessionProtocolError, match=msg):
            EngineSessionConfig("/goldsplit/input/model", "bfloat16", False, "fa4", False, 0.9, "error", 8, 1, "auto", False, engine_kwargs=bad_kw)

    d = "a" * 64
    for name in ("GOLDSPLIT_ENGINE_TREE_DIGEST", "GOLDSPLIT_STACK_DIGEST", "GOLDSPLIT_NATIVE_BUILD_SPEC_DIGEST",
                 "GOLDSPLIT_NATIVE_ARTIFACT_PUBLICATION_DIGEST", "GOLDSPLIT_RUNTIME_DIGEST", "GOLDSPLIT_WORKER_DISTRIBUTION_DIGEST",
                 "GOLDSPLIT_MODEL_REVISION_DIGEST", "GOLDSPLIT_MODEL_MANIFEST_DIGEST", "GOLDSPLIT_MODEL_CONTENT_DIGEST", "GOLDSPLIT_LAUNCH_DIGEST"):
        monkeypatch.setenv(name, d)
    monkeypatch.setenv("GOLDSPLIT_ENGINE_CONFIG_DIGEST", cfg.digest)
    monkeypatch.setenv("GOLDSPLIT_NATIVE_ARTIFACT_ROOT", f"{worker.CONTAINER_ARTIFACT_BASE}/art")
    for attr, val in (("_read_only_directory", lambda _p: True), ("_validate_private_cache", lambda: None),
                      ("_gpu_architectures", lambda: ("sm103",) * 8), ("_topology_digest", lambda: d)):
        monkeypatch.setattr(worker, attr, val)
    import goldsplit.engine_tree as et, goldsplit.eval.engine_worker as ew, goldsplit.eval.native_artifact as na
    monkeypatch.setattr(et, "reopen_materialized_engine_tree", lambda *_a, **_kw: NS(stack_digest=d, tree_digest=d))
    monkeypatch.setattr(na, "reopen_native_artifact", lambda *_a, **_kw: None)
    for fn in ("_egress_is_blocked", "_loopback_is_up", "_network_namespace_is_loopback_only", "_process_sandbox_is_hardened"):
        monkeypatch.setattr(ew, fn, lambda: True)
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.35.0" if pkg == "vllm" else (_ for _ in ()).throw(AssertionError(pkg)))
    for expected in ("vllm:0.35.0", "0.35.0"):
        monkeypatch.setenv("GOLDSPLIT_EXPECTED_SGLANG_VERSION", expected); assert worker._validate_live_preflight(cfg, launch_digest=d)[0].sglang_version == expected
    monkeypatch.setenv("GOLDSPLIT_EXPECTED_SGLANG_VERSION", "vllm:0.99.0")
    with pytest.raises(worker.SessionWorkerError, match="vLLM differs"): worker._validate_live_preflight(cfg, launch_digest=d)
    bad_backend = EngineSessionConfig("/goldsplit/input/model", "bfloat16", False, "fa4", False, 0.9, "error", 8, 8, "auto", False, engine_env={"GOLDSPLIT_ENGINE_BACKEND": "other"})
    monkeypatch.setenv("GOLDSPLIT_ENGINE_CONFIG_DIGEST", bad_backend.digest)
    with pytest.raises(worker.SessionWorkerError, match="unsupported engine backend"): worker._validate_live_preflight(bad_backend, launch_digest=d)
