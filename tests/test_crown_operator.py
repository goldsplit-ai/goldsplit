"""A settled qualification supplies the next worker's parent without moving its stock baseline."""

import json
import shutil
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from goldsplit.bundle_hash import content_hash
from goldsplit.chain.intake import IntakeError
from goldsplit.chain.publication import publish_worker_bundle
from goldsplit.engine_tree import inspect_contribution
from goldsplit.eval.b300_qualification_capabilities import ClosedContributionSourceResolver
from goldsplit.eval.b300_registered_qualification import _kept_quality
from goldsplit.eval.qualification_runner import CandidateQualificationReport
from goldsplit.stack_identity import canonical_digest
from goldsplit.target_catalog import default_target_catalog
from scripts.arena import render_operator
from tests import test_chain_intake as intake
from tests.support.e2e import safetensors


def settle(tmp_path, monkeypatch, target, *, wrong_digest=False):
    source = shutil.copytree(
        Path("examples/miner_node_identity"),
        tmp_path / "source",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for path in (source, *source.rglob("*")):
        path.chmod(0o700 if path.is_dir() else 0o600)
    manifest = source / "manifest.toml"
    manifest.write_text(manifest.read_text().replace('"forward_pass"', f'"{target}"'))
    if target == "engine_weights":
        manifest.write_text(manifest.read_text() + '\n[[ops]]\nslot = "weights"\nsource = "scales.safetensors"\n')
        data = safetensors({"layers.0.ffn.experts.0.w2.input_scale": ("F32", [], struct.pack("<f", 1.25))})
        (source / "scales.safetensors").write_bytes(data)
        (source / "scales.safetensors").chmod(0o600)
    seen = inspect_contribution(source, catalog=default_target_catalog())
    publication = publish_worker_bundle(source, tmp_path / "published", content_hash(source))
    report = dict(target_id=target, decision="PASS", selected_delta_digest=seen.selected_delta_digest,
                  speed_witness=dict(resident_policy={}), quality_lost=[["pick_mismatch", "0.009"]])
    report_hash = canonical_digest(CandidateQualificationReport._domain, report)
    digests = {"artifact": publication.content_hash, "payload": seen.selected_payload_digest,
               "report-primary": "9" * 64 if wrong_digest else report_hash}
    original_h, arrival, publish = intake._h, intake._arrival, intake._publish
    monkeypatch.setattr(intake, "_h", lambda k: digests.get(k, original_h(k)))
    monkeypatch.setattr(intake, "_arrival", lambda *a, **kw: replace(
        arrival(*a, **kw), content_hash=publication.content_hash, payload_digest=""))
    monkeypatch.setattr(intake, "_publish", lambda *a, **kw: publish(
        *a, root=publication.root, digest=publication.digest))
    with intake._store(tmp_path) as store:
        store.select_arena("arena-a")
        winner = intake._qualified_settlement_candidate(
            store, target=target, attempt_payloads=(json.dumps({"reports": [report]}).encode(), b""))
        lease = store.lease_settlement_cohort(current_block=11)
        plan, evidence = intake._settlement_plan(store, lease)
        store.commit_settlement(lease, plan, evidence, current_block=11)
        assert store.evaluation_stack(winner.arena_digest).manifest.digest == winner.candidate_stack_digest
        return store.path, publication.content_hash


@pytest.mark.parametrize("target", ["engine_weights", "engine"])
def test_crown_reopens_on_next_operator_and_catches_changed_publication(tmp_path, monkeypatch, target):
    database, digest = settle(tmp_path, monkeypatch, target)
    op = dict(target=target, arena_id="arena-a", quality={"limits": {"pick_mismatch": {"added_delta": "0.015"}}})
    inputs, fill = tmp_path / "inputs", {}
    with pytest.raises(IntakeError, match="no settled crown"):
        render_operator.render_parent(database, dict(op, arena_id="other"), inputs, fill)
    parent = render_operator.render_parent(database, op, inputs, fill)
    assert fill["PARENT_DIGEST"] == digest
    packet = """def _incumbent_authority():
    return {}, ClosedContributionSourceResolver({})

def build_capabilities():
    incumbent_entries, resolver = _incumbent_authority()
    return dict(incumbent_entries=incumbent_entries, resolver=resolver)
"""
    stage = tmp_path / "stage"
    carried = shutil.copytree(inputs / "commission-inputs" / "parents" / digest, stage / "parent")
    module = dict(AUTHORITY_ROOT=stage / "qualification-authority", DEPLOYMENT_PROFILE={"incumbent": "stock"},
                  ClosedContributionSourceResolver=ClosedContributionSourceResolver)
    exec(render_operator.bind_parent(packet, *parent), module)
    for _ in range(2):
        caps = module["build_capabilities"]()
        assert "incumbent_entries" not in caps and caps["parent_quality"] == {"pick_mismatch": "0.009"}
        assert caps["parent_entries"][target].artifact_digest == digest
        assert caps["resolver"].resolve_proposal(digest) == carried
    factory = SimpleNamespace(parent_stack=SimpleNamespace(entries=caps["parent_entries"]),
                              source_resolver=caps["resolver"], best_quality=tuple(caps["parent_quality"].items()))
    assert _kept_quality(SimpleNamespace(root=carried), factory) == (("pick_mismatch", "0.009"),)
    stock = SimpleNamespace(root=Path("examples/miner_node_identity"))
    expected = "0" if target == "engine_weights" else "0.009"
    assert _kept_quality(stock, factory) == (("pick_mismatch", expected),)
    (carried / "manifest.toml").chmod(0o600)
    (carried / "manifest.toml").write_text("")
    with pytest.raises(ValueError, match="parent publication changed"):
        module["build_capabilities"]()


def test_crown_rejects_quality_report_mismatch(tmp_path, monkeypatch):
    database, _ = settle(tmp_path, monkeypatch, "engine_weights", wrong_digest=True)
    with pytest.raises(IntakeError, match="report differs"):
        render_operator.render_parent(database, dict(arena_id="arena-a", target="engine_weights"), tmp_path, {})
