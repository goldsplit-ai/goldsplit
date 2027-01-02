"""Seeded sampling: the seed a request is served with, the teacher's request for it, and the metric that reads it."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from goldsplit.eval.oci_request_input import BatchRequest, sampling_seed
from goldsplit.eval.reference_protocol import (
    ENTROPY_EVIDENCE_MAGIC, ROLE_TOKEN_REQUEST_MAGIC, SEEDED_REQUEST_MAGIC, ReferencePromptInput,
    ReferenceProtocolError, ReferenceRequest, ReferenceRoleInput, decode_reference_request, encode_reference_request,
)
from goldsplit.seams import SEEDED_MODULES, SEEDED_SAMPLING_ENV

_D = "a" * 64


def _request(roles) -> ReferenceRequest:
    return ReferenceRequest("1" * 32, _D, _D, "2" * 32, "3" * 32, 0, 2,
                            (ReferencePromptInput("c" * 64, tuple(roles), (1, 2, 3)),))


def test_reference_request_carries_each_roles_seed(monkeypatch):
    from types import SimpleNamespace as NS

    from goldsplit.eval import qualification_runner as runner

    seeds = [sampling_seed(f"{index:032x}") for index in (1, 2, 3)]
    assert len(set(seeds)) == 3 and all(0 <= seed < 2**63 for seed in seeds)
    assert seeds[0] == sampling_seed("0" * 31 + "1")
    plain = [ReferenceRoleInput((10 + i, 11), (1, 2, 3 + i)) for i in range(3)]
    seeded = [ReferenceRoleInput(role.output_ids, role.input_ids, seed)
              for role, seed in zip(plain, seeds)]
    old, new = encode_reference_request(_request(plain)), encode_reference_request(_request(seeded))
    # An unseeded request keeps its bytes; a seeded one adds eight per role and answers on the same evidence wire.
    assert old[:4] == ROLE_TOKEN_REQUEST_MAGIC and new[:4] == SEEDED_REQUEST_MAGIC and len(new) - len(old) == 24
    assert decode_reference_request(old) == _request(plain) and decode_reference_request(new) == _request(seeded)
    assert _request(seeded).evidence_magic == ENTROPY_EVIDENCE_MAGIC
    # The request pristine T receives is the lifetime's selected controls, seeds included (it once dropped them).
    from goldsplit.eval import qualification as qual
    monkeypatch.setattr(qual, "_resident_lifecycle", lambda lc: lc)
    authority = NS(selected_delta_digest=_D, profile=NS(reference=NS(pristine_launch_digest=_D)))
    sent = _request([ReferenceRoleInput((10, 11), (), seeds[0]), *seeded[1:]])  # the baseline's prompt travels once
    assert sent == runner._reference_request(
        NS(plan=NS(selected_delta_digest=_D), crossover=NS(reference_inputs=_request(seeded).prompts)),
        authority, NS(selected_prompt_digests=("c" * 64,)),
        session_id="1" * 32, plan_digest=_D, request_id="2" * 32, nonce="3" * 32, index=0,
    )
    with pytest.raises(ReferenceProtocolError, match="seeds every role"):
        _request([seeded[0], plain[1], seeded[2]])
    with pytest.raises(ReferenceProtocolError, match="sampling seed"):
        ReferenceRoleInput((10, 11), (), 2**63)


def test_engine_requests_and_teacher_send_the_seed(monkeypatch):
    from goldsplit import bootstrap
    from goldsplit.eval.phase_latency import generate_outputs
    from goldsplit.eval.reference_execution import _execute_roles

    sent = []

    class Engine:
        async def async_generate(self, **kwargs):
            sent.append(kwargs["sampling_params"])
            return []

        def generate(self, **kwargs):
            sent.append(kwargs["sampling_params"])
            return [{"meta_info": {
                "input_token_logprobs": [[-0.5, token, None] for token in ids[-2:]],
                # The engine reports the seeded pick where it reported the argmax, then the entropy.
                "input_top_logprobs": [[[-0.25, 77, None], [-0.5, 0, None]] for _ in ids[-2:]],
            }} for ids in kwargs["input_ids"]]

    request = BatchRequest("1" * 32, _D, "2" * 32, "3" * 32, 0, (), 4, 0, 1.0, 3, False, ((1, 2, 3),))
    asyncio.run(generate_outputs(Engine(), request, None))
    monkeypatch.setenv(SEEDED_SAMPLING_ENV, "1")
    asyncio.run(generate_outputs(Engine(), request, None))
    assert "sampling_seed" not in sent[0] and sent[1]["sampling_seed"] == sampling_seed("3" * 32)
    # The loader installs the engine's side on the listed modules only under the sealed switch.
    module = next(iter(SEEDED_MODULES))
    assert bootstrap._install_seeded in bootstrap._hooks(module)
    monkeypatch.delenv(SEEDED_SAMPLING_ENV)
    assert bootstrap._install_seeded not in bootstrap._hooks(module)

    roles = [ReferenceRoleInput((10, 11), (), 5), ReferenceRoleInput((12, 13), (), None)]
    evidence = _execute_roles(Engine(), [[1, 2], [1, 3]], roles, vocab_size=100)
    assert [row.get("sampling_seed") for row in sent[2]] == [5, None]
    assert {token.true_argmax_token_id for role in evidence for token in role.tokens} == {77}


def test_pick_mismatch_grades_tokens_against_the_seeded_pick():
    from goldsplit.eval import reference_quality as quality
    from goldsplit.eval.calibration import (
        CalibrationContext, CalibrationControl, CalibrationError, CalibrationManifest, MetricCalibration, SpeedCalibration,
    )

    served = [quality.RawTokenEvidence(index, 7, "0.5", "0.5", 7 if index else 9) for index in range(4)]
    rollout = quality._rollout(quality.RawRolloutEvidence(tuple(served)), quality.Decimal(2), measure_excess=False)
    assert rollout.teacher_nll.pick_misses == 1 and rollout.teacher_nll.fresh_miss_sum is None
    # Sealed only with its metric: four tokens the reference gave e^-0.5 each, of which a fresh draw would miss 1.57.
    fresh = quality._rollout(quality.RawRolloutEvidence(tuple(served)), quality.Decimal(2), measure_excess=False, fresh=True)
    assert abs(float(fresh.teacher_nll.fresh_miss_sum) - 4 * (1 - 2.718281828459045 ** -0.5)) < 1e-12
    # Evidence without a pick loads as None and grades no pick.
    old = quality.RawTokenEvidence.from_dict({**served[0].to_dict(), "pick": None})
    assert old.pick is None and old.to_dict()["pick"] is None
    unpicked = quality._rollout(quality.RawRolloutEvidence((old,)), quality.Decimal(2), measure_excess=False)
    assert unpicked.teacher_nll.pick_misses is None and unpicked.teacher_nll.to_dict()["pick_misses"] is None

    context = CalibrationContext(*[_D] * 10)
    manifest = CalibrationManifest(
        context=context, algorithm_id="teacher-familywise-upper-bound-v1", status="frozen",
        speed=SpeedCalibration("0.01", "2", "0.02"),
        quality_metrics=(MetricCalibration("pick_excess", "lower", "0.1", "0.1"),
                         MetricCalibration("pick_mismatch", "lower", "0.03", "0.015")),
        familywise_z="2", raw_evidence_digest=_D, seed_digests=("1" * 64, "2" * 64, "3" * 64),
        controls=(CalibrationControl("negative", "1" * 64, _D, "FAIL"), CalibrationControl("positive", "2" * 64, _D, "PASS"),
                  CalibrationControl("stock", "3" * 64, _D, "PASS")),
    )

    def grade(stock: int, candidate: int, control: int, *, picks: bool = True, shipped: int = 0, kept=None):
        def roll(misses: int):  # 1,000 tokens of which a fresh draw would miss 100
            return quality.RolloutQualityEvidence(
                quality.TeacherNLLEvidence(1000, "500", "0.5", 0, None, None, *((misses, "100") if picks else ())))
        prompts = tuple(quality.PromptQualityEvidence(
            f"{index:064x}", roll(stock), roll(110 if index <= shipped else candidate), roll(control), 5, 1000)
            for index in range(1, 129))
        return quality.score_reference_quality(
            quality.ReferenceQualityEvidence(_D, manifest.digest, _D, prompts),
            calibration=manifest, expected_context=context, kept_quality=kept)

    assert grade(7, 12, 6).decision == "PASS"
    # Tokens sampled fairly from the reference's distribution with any other noise miss the pick.
    reseeded = grade(7, 300, 6)
    assert reseeded.decision == "FAIL" and reseeded.failed_metrics == ("pick_excess", "pick_mismatch")
    # One such turn in 128 moves the mean rate by a tenth of a point and passes it; the turn's own count does not.
    shipped = grade(7, 12, 6, shipped=1)
    assert shipped.decision == "FAIL" and shipped.failed_metrics == ("pick_excess",)
    # A stock engine that stopped sampling by seed misses alike in both lifetimes: no candidate is graded on it.
    unseeded = grade(300, 300, 300)
    assert unseeded.decision == "NO_DECISION"
    assert unseeded.overlapping_metrics == ("pick_excess.stock_drift", "pick_mismatch.stock_drift")
    with pytest.raises(quality.ReferenceQualityError, match="seeded pick"):
        grade(7, 12, 6, picks=False)

    # An arena that also lets entries change weights: 5 points for those, 1.5 over the best's own loss for the rest.
    metric = MetricCalibration("pick_mismatch", "lower", "0.03", "0.05", added_delta="0.015")
    assert MetricCalibration.from_dict(metric.to_dict()) == metric and "added_delta" not in manifest.quality_metrics[1].to_dict()
    for bad in ({**metric.to_dict(), "added_delta": None}, {**metric.to_dict(), "added_delta": "0.06"}):
        with pytest.raises(CalibrationError):
            MetricCalibration.from_dict(bad)
    manifest = replace(manifest, quality_metrics=(metric,))
    best = (("pick_mismatch", "0.03"),)
    for misses, kept, decision in ((47, None, "PASS"), (47, best, "PASS"), (47, (("pick_mismatch", "0"),), "FAIL"),
                                   (54, best, "FAIL"), (54, None, "PASS"), (64, None, "FAIL"),
                                   (54, (("pick_mismatch", "0.04"),), "PASS"), (64, (("pick_mismatch", "0.049"),), "FAIL")):
        graded = grade(7, misses, 6, kept=kept)
        assert (graded.decision, graded.lost) == (decision, (("pick_mismatch", f"{(misses - 7) / 1000}"),)), (misses, kept)


def test_token_mismatch_sees_the_long_replies_that_a_count_by_reply_hides():
    from goldsplit.eval import reference_quality as quality
    from goldsplit.eval.calibration import MetricCalibration

    def prompt(index: int):  # one reply in eight writes 8,000 tokens and keeps a wrong draft every 25 past the first 1,000
        tokens, late = (8000, 280) if index % 8 == 0 else (300, 0)
        roll = lambda misses: quality.RolloutQualityEvidence(
            quality.TeacherNLLEvidence(tokens, str(tokens // 2), "0.5", 0, None, None, misses, "10"))
        return quality.PromptQualityEvidence(f"{index:064x}", roll(0), roll(late), roll(0), 5, tokens)

    evidence = quality.ReferenceQualityEvidence(_D, _D, _D, tuple(prompt(index) for index in range(1, 129)))
    by_reply, by_token = (quality._regressions(evidence, MetricCalibration(name, "lower", "0.03", "0.015"))
                          for name in ("pick_mismatch", "token_mismatch"))
    assert sum(by_reply) / 128 == pytest.approx(0.035 / 8)
    assert sum(by_token) / 128 == pytest.approx(280 / (8000 + 7 * 300))
