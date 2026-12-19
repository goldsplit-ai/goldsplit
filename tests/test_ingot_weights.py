"""Exercise the joint offer, gateway, simulated signer and confirmed Goldsplit clock together."""

import json
import signal

import pytest

from dashboard.winners import live_offer_shares
from goldsplit import chain
from goldsplit.chain import ingot, weight_offer_service as producer
from goldsplit.chain.intake import FinalizedIntakeStore
from goldsplit.chain.weight_share import AuthenticatedWeightOffer
from goldsplit.eval.evidence_store import reopen_evidence
from goldsplit.eval.qualification import QualificationDecision
from tests.support import e2e, weight_roles as roles
from tests.support.chain import advance, amend, reopen_state
from tests.support.pod import pod_answer

supervisors = pytest.fixture(e2e.supervisor_processes, name="supervisors")
gateways = pytest.fixture(roles.gateway_processes, name="gateways")


def test_only_a_fresh_joint_offer_can_pay_both_competitions(tmp_path, monkeypatch, supervisors, gateways):
    root, state, sealed = roles.weights_root(
        tmp_path, monkeypatch, "joint", {"both": 10}, peers=("quant",), profile=e2e.PROFILES["h100-tp1"])
    keys = roles.mint(root / "gateway" / "push.json", "eval")
    gateway = gateways(root, state, keys)
    follow = roles.Follower(root, state, gateway.url)
    with FinalizedIntakeStore(follow.journal, scope=e2e.scope(root)):
        pass
    config = {"checkout": str(root), "rules": str(root), "activation_block": 120, "goldsplit_ppm": 375_000}
    e2e.sealed_json(root / "chain.toml", {})
    job = roles.Producer(root, state, gateway.url, keys, follow.journal, stage={
        "ingot": config, "burn_hotkey": "burn-sink"})
    monkeypatch.setattr(chain, "connect", lambda *args, **kw: reopen_state(state))
    row = {"weights": {"quant": "0.6", "both": "0.4"}, "kings": [], "as_of": "first"}
    monkeypatch.setattr(ingot, "read_kings", lambda *args: dict(row))

    def push(block):
        advance(state, block)
        send = producer.build_offer_publisher(producer.load_offer_service_config(job.config))
        send()
        return AuthenticatedWeightOffer.from_bytes(gateway.offer.read_bytes()).offer.projection

    empty = push(100)
    assert gateway.stored() == (100, {"quant": 600_000, "both": 400_000})
    assert empty.rewarded_evidence_digests == ()
    with e2e.relay(root, sealed):
        supervisor = supervisors(root)
        supervisor.until(e2e.waiting)
        pod_answer(root, sealed, e2e.carriers(root)[0], QualificationDecision.PASS, speedup="1.06")
        supervisor.until(lambda s: s["phase"] == "idle")
        assert supervisor.stop(signal.SIGTERM) == 0
    early = push(105)
    assert early.rewarded_evidence_digests == ()
    assert follow("--require-ingot") == ("source", "committed", True)
    paid = push(120)
    assert gateway.stored() == (120, {"both": 625_000, "quant": 375_000})
    assert len(paid.rewarded_evidence_digests) == 1
    row["as_of"] = "later"
    assert push(120) == paid
    evidence = root / "validator/weight-allocation-evidence"
    report = json.loads(reopen_evidence(evidence, paid.allocation_evidence))
    assert report["first_split_block"] == 120
    assert report["burned_ppm"] == 0
    assert list(live_offer_shares(gateway.offer, submission_roots=[evidence])[1].values()) == [0.375]
    assert follow("--require-ingot") == ("source", "committed", True)
    stage = root / "validator/weights-stage.json"
    original = json.loads(stage.read_text())
    for changed in (dict(activation_block=121), dict(goldsplit_ppm=1)):
        e2e.reseal(stage, stage, ingot={**config, **changed})
        with pytest.raises(producer.WeightOfferServiceError, match="split changed"):
            push(121)
    for bad in (0, 1_000_000, True):
        e2e.reseal(stage, stage, ingot=dict(config, goldsplit_ppm=bad))
        with pytest.raises(producer.WeightOfferServiceError, match="Goldsplit share"):
            producer.load_weights_config(stage)
    stage.unlink()
    e2e.sealed_json(stage, {k: v for k, v in original.items() if k != "ingot"})
    with pytest.raises(producer.WeightOfferServiceError, match="activated Ingot allocation"):
        producer.build_offer_publisher(producer.load_offer_service_config(job.config))()
    e2e.reseal(stage, stage, ingot=config)
    row["weights"] = {"burn-sink": "1"}
    push(124)
    assert gateway.stored() == (124, {"both": 375_000, "burn-sink": 625_000})
    clocks = e2e.store_rows(root, "SELECT value FROM metadata WHERE key='reward_decay_adjustments'")
    assert json.loads(clocks[0][0])[-1]["start_block"] == 120
    amend(state, registrations=[[126, ["validator", "subnet-owner", "burn-sink", "quant", "new"]]])
    missing = push(128)
    assert missing.rewarded_evidence_digests == ()
    assert gateway.stored() == (128, {"burn-sink": 1_000_000})
    row["weights"] = {"quant": "0.1"}
    with pytest.raises(producer.WeightOfferServiceError, match="complete registered distribution"):
        push(140)
    assert gateway.stored()[0] == 128
    old = json.loads(state.read_text())["commits"]
    e2e.run(*follow.argv, "--require-ingot", env=e2e.chain_env(), code=1)
    assert json.loads(state.read_text())["commits"] == old
