"""Validate host delivery credit, whole-run service and legacy witness compatibility."""

import pytest

from goldsplit.eval.api_revenue import ApiPriceTable
from goldsplit.eval.goodput_runtime import GoodputPolicy
from goldsplit.eval.service_capacity import LoadRead, ServiceContract, TurnRecord
from goldsplit.eval.speed_verdict import SpeedStageDecision


def test_host_streamed_credit_and_drain_are_enforced_by_the_saved_witness():
    from dataclasses import replace

    from goldsplit.eval.goodput_runtime import GoodputReadSet
    from goldsplit.eval.multiturn_replay import _credit_deliveries
    from goldsplit.eval.service_capacity import ServiceEvidenceError, _read_cost

    contract = ServiceContract(10, 5, .9)
    policy = GoodputPolicy(contract, 1, 0, .03, 0, ApiPriceTable(0, 0, 1), boot_noise=.02,
                           steady_span=.5, cold_span=1, drain_ratio=.97)
    assert GoodputPolicy.from_dict(policy.to_dict()) == policy
    work = {str(i): (1, 0) for i in range(4)}

    def boot(role, index, cutoff, drain):
        start = (index + 1) * 100_000_000_000
        records, deliveries = [], {}
        for i, key in enumerate(work):
            begin, first = start + i, start + 200_000_000
            end = start + (cutoff if i < 3 else drain) * 1_000_000_000
            records.append(TurnRecord(key, "main", 0, begin, begin, first, end, 200, 3000, "ok"))
            deliveries[key, 0] = [(first, 1), (start + cutoff * 1_000_000_000, 998), (end, 3000)]
        return _credit_deliveries(LoadRead(role, 1, "lane", 4, tuple(records)), work, .5, deliveries)

    stock = tuple(boot("incumbent", i, 10, 20) for i in (0, 1))
    assert stock[0].stream_credit[1:] == (3000, 3000, 3000, 998)
    assert _read_cost(stock[0], work, steady_span=.5, cold_span=True, prices=policy.api_prices,
                      streamed=True) == pytest.approx(1e7 / 9998)

    def grade(boots):
        reads = GoodputReadSet(stock, boots, tuple((key, 1, 0) for key in work), 1, 2, 2)
        return GoodputReadSet.from_dict(reads.to_dict()).grade(policy)

    fast = tuple(boot("candidate", i, 8, 17) for i in (2, 3))
    assert grade(fast).decision is SpeedStageDecision.PASS
    deferred = grade(tuple(boot("candidate", i, 8, 22) for i in (2, 3)))
    assert deferred.decision is SpeedStageDecision.FAIL and "service_drain_regression" in deferred.verdict.detail
    with pytest.raises(ServiceEvidenceError, match="stream evidence"):
        grade((fast[0], replace(fast[1], stream_credit=())))
    with pytest.raises(ServiceEvidenceError, match="turn boundaries"):
        replace(fast[0], stream_credit=(*fast[0].stream_credit[:-1], 3001))
    with pytest.raises(ServiceEvidenceError, match="cutoff"):
        grade((fast[0], replace(fast[1], stream_credit=(fast[1].stream_credit[0] + 1, *fast[1].stream_credit[1:]))))


def test_old_reference_encoding_is_stable_and_new_policy_needs_an_output_only_span():
    from goldsplit.eval.continuation_codec import ContinuationCodec

    record = TurnRecord("s", "main", 0, 10, 11, 12, 14, 10, 2, "ok")
    read = LoadRead("incumbent", 1, "lane", 4, (record,))
    codec = ContinuationCodec((LoadRead,))
    saved = codec.encode(read)
    assert "stream_credit" not in saved["value"] and codec.decode(saved) == read
    with pytest.raises(ValueError):
        GoodputPolicy(ServiceContract(10, 5, .9), 1, .01, .02, 0, ApiPriceTable(1, 0, 1),
                      steady_span=.5, cold_span=1, drain_ratio=.97)


@pytest.mark.parametrize("key", ["context_length", "max_model_len"])
def test_teacher_scores_a_reply_that_fills_the_serving_context(key):
    from goldsplit.eval.b300_qualification_commission import _light_teacher_config
    from goldsplit.eval.oci_session_protocol import EngineSessionConfig

    cfg = EngineSessionConfig("/goldsplit/input/model", "bfloat16", False, None, False, .95, "error", 160, 1,
                              None, False, engine_kwargs={key: 32768}, engine_env={"GOLDSPLIT_ENGINE_BACKEND": "vllm"})
    assert _light_teacher_config(cfg, peak_context_tokens=32768).engine_kwargs[key] == 32769
    assert _light_teacher_config(cfg, peak_context_tokens=32767).engine_kwargs[key] == cfg.engine_kwargs[key] == 32768
