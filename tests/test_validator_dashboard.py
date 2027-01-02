"""The read-only dashboard, end to end: the real app over HTTP, reading what production wrote.

Production names one plane per arena in ``GOLDSPLIT_DASH_SOURCES`` and runs ``python -m
dashboard.app`` beside the validator (``dashboard/README.md``). Here ``tests/support/e2e.py``
builds two commissioned arenas. In the primary arena intake, the standing CPU supervisor and the
pod play (``tests/support/pod.py``) leave a PASS whose attempt carries a paired-replay speed
witness, a FAIL whose witness is slower and a worker HOLD; ``weight_offer_service`` pushes
the crowned offer to ``goldsplit serve-weights``, and ``goldsplit follow-weights`` commits it. A
second arena plane is mounted alongside it. The dashboard serves both planes on a local port, its
chain enrichment off, and every read below is an HTTP request to it.

Simulated boundaries, as in the other end-to-end modules: the chain and the pod. The chain
timestamps the dashboard's enrichment thread would cache are written into that cache, the only
clock the disclosure gate reads. ``/api/health`` and ``/api/arenas``, which the results monitor
(``goldsplit.chain.bundle_result_monitor``) polls, read the process table from ``/proc``, so their
test runs only on a host that has one (the validator VM and CI's Linux job), not on a macOS
development host.
"""

from __future__ import annotations

import gzip
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
from nacl.public import PrivateKey

from goldsplit.chain.baseline_band import replay_measurements
from goldsplit.chain.bundle_result_monitor import check_results
from goldsplit.chain.fetch import fetch_bundle_from_local_file_for_testing
from goldsplit.chain.intake import FinalizedIntakeStore
from goldsplit.chain.weight_share import AuthenticatedWeightOffer
from goldsplit.eval.api_revenue import ApiPriceTable
from goldsplit.eval.goodput_runtime import GoodputPolicy, GoodputReadSet
from goldsplit.eval.qualification import QualificationDecision
from goldsplit.eval.qualification_runner import ResidentSpeedWitness, _resident_speed_projection_digest
from goldsplit.eval.resident_speed_policy import ResidentSpeedPolicy
from goldsplit.eval.service_capacity import LoadRead, ServiceContract, TurnRecord
from tests.support import e2e
from tests.support import weight_roles as roles
from tests.support.chain import advance
from tests.support.pod import pod_answer, pod_hold

supervisors = pytest.fixture(e2e.supervisor_processes, name="supervisors")
gateways = pytest.fixture(roles.gateway_processes, name="gateways")
PROFILE = e2e.PROFILES["h100-tp1"]
DELAY = 8 * 3600  # source and raw logs are released eight hours after the result


def _witness(gain: float) -> dict:
    """A policy-24 reference witness: two stock lifetimes and two candidate lifetimes of two three-turn sessions,
    the candidate's warm turns ``gain`` faster."""

    contract = ServiceContract(.1, 5.0, .8)
    policy = ResidentSpeedPolicy(600, 2., .02, "a" * 64, "b" * 64, 24, goodput=GoodputPolicy(
        contract, 1., .001, .02, 0., ApiPriceTable(0.15, 0.015, 0.50), boot_noise=.001))
    expected = (("0", 3, 0), ("1", 3, 0))
    arms = []
    for arm, boots in (("incumbent", range(2)), ("candidate", range(2, 4))):
        lifetimes = []
        for boot in boots:
            turns = []
            for session, _, _ in expected:
                for turn in range(3):
                    start = int((1e3 + 100 * boot + 10 * turn) * 1e9)
                    seconds = 50. if turn == 0 else 4. / (gain if arm == "candidate" else 1)
                    turns.append(TurnRecord(session, "main", turn, start, start, start + 10**8,
                                            start + int(seconds * 1e9), 1000, 4, "ok"))
            lifetimes.append(LoadRead(arm, 1, "lane", 2, tuple(turns)))
        arms.append(tuple(lifetimes))
    excluded = {"resident_policy", "goodput", "started_monotonic_s", "completed_monotonic_s",
                "evidence_digest"}
    fields = {name: f"{index + 1:064x}" for index, name in enumerate(ResidentSpeedWitness.__dataclass_fields__)
              if name not in excluded}
    fields.update(resident_policy=policy, goodput=GoodputReadSet(*arms, expected, 1, boots=2, reference_boots=2),
                  started_monotonic_s=1.,
                  completed_monotonic_s=301., calibration_digest=policy.calibration_digest,
                  calibration_context_digest=policy.calibration_context_digest)
    return ResidentSpeedWitness(**fields, evidence_digest=_resident_speed_projection_digest(**fields)).to_dict()


WITNESS = {"miner-pass": _witness(1.04), "miner-fail": _witness(.9)}


def _retained_request(tmp_path):
    """A real spool carrier whose completed result can arrive after a dashboard read."""
    request, reservation = "a" * 64, "b" * 64
    carrier = tmp_path / "outbox" / request / "request.json"
    carrier.parent.mkdir(parents=True)
    carrier.write_text(json.dumps({"request_id": request, "lease": {
        "members": [{"reservation_id": reservation}]}}))
    root = tmp_path / "results" / request
    (root / "blobs").mkdir(parents=True)
    return request, reservation, root


def test_process_checks_share_one_request_snapshot(tmp_path, monkeypatch):
    """Health checks share process reads without retaining stale state into another request."""
    from dashboard.sources import _process_tables, process_matches

    proc = tmp_path / "proc"
    for pid, command in (("101", b"python\0-m\0intake\0--config=/arena-a/config.json\0"),
                         ("202", b"python\0worker/run.py\0--config=/arena-b/config.json\0")):
        entry = proc / pid
        entry.mkdir(parents=True)
        (entry / "cmdline").write_bytes(command)
        (entry / "cwd").symlink_to(tmp_path)
    original, reads = Path.read_bytes, []

    def read_bytes(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    token = _process_tables.set({})
    try:
        assert process_matches("intake", ("intake", "/arena-a"), proc_root=proc)
        assert process_matches("supervisor", (str(tmp_path / "worker"), "/arena-b"), proc_root=proc)
        assert not process_matches("intake", ("intake", "/arena-b"), proc_root=proc)
        assert len(reads) == 2
    finally:
        _process_tables.reset(token)
    (proc / "101" / "cmdline").write_bytes(b"python\0-m\0stopped\0")
    assert not process_matches("intake", ("intake", "/arena-a"), proc_root=proc)


def test_completed_log_reads_share_one_parse(tmp_path, monkeypatch):
    """Concurrent detail polls must not each expand the same large worker log."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    from goldsplit.eval import explain, remote_run_forensics as forensic

    request, reservation, root = _retained_request(tmp_path)
    original, calls = explain.worker_log_lines, []

    def explain_once(value):
        calls.append(value["events"])
        time.sleep(.02)  # Keep overlapping cold reads in flight.
        return original(value)

    monkeypatch.setattr(explain, "worker_log_lines", explain_once)

    def publish(state):
        payload = json.dumps({"schema": forensic.WORKER_LOG_SCHEMA, "request_id": request,
                              "events": [{"phase": "qualification", "state": state}],
                              "oci_streams": []}).encode()
        digest = hashlib.sha256(payload).hexdigest()
        (root / "blobs" / digest).write_bytes(payload)
        result = {"request_id": request, "state": "completed", "artifacts": [
            {"role": "worker_log", "sha256": digest, "size": len(payload)}]}
        (root / "result.json").write_text(json.dumps(result))
        return result

    publish("completed")
    read = lambda _: forensic.remote_runs((tmp_path,), reservation, set())[0]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(read, range(8)))
    assert len(calls) == 1
    assert all("qualification=completed" in row["worker_log"]["explanation"][1] for row in results)
    results[0]["worker_log"]["explanation"].clear()
    assert read(None)["worker_log"]["explanation"]
    result = publish("failed")
    assert "qualification=failed" in read(None)["worker_log"]["explanation"][1]
    assert len(calls) == 2
    result["request_id"] = "c" * 64
    (root / "result.json").write_text(json.dumps(result))
    assert read(None)["worker_log_error"] == "worker log payload is malformed"


def test_qualification_summary_refreshes_and_keeps_disclosure_private(tmp_path, monkeypatch):
    """A late or replaced result appears, and disclosure cannot mutate the cached report."""
    import hashlib
    from dashboard.forensics import submission_forensics

    request, reservation, root = _retained_request(tmp_path)
    assert submission_forensics(tmp_path, reservation, target_id="model")[0]["qualification"] is None
    original, reads = Path.read_bytes, []

    def read_bytes(path):
        if path.parent == root / "blobs":
            reads.append(path.name)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)

    def publish(reason):
        payload = json.dumps({"payload_kind": "remote_qualification_hold", "payload": {
            "reservation_digests": [reservation], "reason": reason,
            "failure_message": "source-bearing diagnostic"}}).encode()
        digest = hashlib.sha256(payload).hexdigest()
        (root / "blobs" / digest).write_bytes(payload)
        (root / "result.json").write_text(json.dumps({
            "request_id": request, "state": "completed", "response_sha256": digest,
            "artifacts": [{"role": "adapter_result", "sha256": digest, "size": len(payload)}]}))

    publish("first hold")
    first = submission_forensics(tmp_path, reservation, target_id="model")[0]["qualification_hold"]
    first.pop("failure_message")
    again = submission_forensics(tmp_path, reservation, target_id="model")[0]["qualification_hold"]
    assert again["failure_message"] == "source-bearing diagnostic"
    assert len(reads) == 1
    publish("later hold")
    assert submission_forensics(tmp_path, reservation, target_id="model")[0]["qualification_hold"]["reason"] == "later hold"
    assert len(reads) == 2


BUNDLE = f"/goldsplit/engine-tree/goldsplit_c_{'d' * 64}/kernels/layers.py"
VLLM = "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/sampler.py"


@pytest.mark.parametrize(("path", "raised", "shown", "where"), [
    # 2026-12-24: vLLM tags its log lines and an assert has no message, so four crashes showed no error at all.
    (BUNDLE, "AssertionError", "AssertionError", "bundle: kernels/layers.py:7"),
    # 2026-12-26: a kernel the bundle rewrote crashed, and vLLM's next launch reported it.
    (VLLM, "RuntimeError: an illegal instruction was encountered", "RuntimeError: an illegal instruction was encountered",
     "engine: vllm/v1/worker/sampler.py:7"),
    # A bundle can print a traceback of its own making, with the prompts it was sent in both places.
    (BUNDLE + "x" * 5000, "ValueError: " + "x" * 5000, "ValueError: " + "x" * 188, "bundle: kernels/layers.py" + "x" * 175),
])
def test_a_crash_shows_its_error_before_the_raw_log_opens(tmp_path, monkeypatch, path, raised, shown, where):
    """The page names the root error at once, not the engine's obituary, and still withholds the log and its source lines."""
    import base64
    import hashlib
    from dashboard import disclosure
    from dashboard.disclosure import disclose_bundle
    from dashboard.forensics import submission_crash, submission_forensics
    from dashboard.sources import selected

    request, reservation, root = _retained_request(tmp_path)
    tag = "(EngineCore pid=399) ERROR 12-24 11:27:42 [core.py:1829] "
    log = "\n".join(tag + line for line in (
        "Traceback (most recent call last):", f'  File "{path}", line 7, in attend', "    secret_source_line()", raised,
        "Traceback (most recent call last):", f'  File "{VLLM}", line 9, in run',
        "vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue. See stack trace (above).")) + "\n"
    blobs = {"adapter_result": {"payload_kind": "remote_qualification_hold", "payload": {
                 "reservation_digests": [reservation], "reason": "qualification_worker_error", "failure_message": "engine died"}},
             "worker_log": {"schema": "goldsplit.remote-worker-log.v1", "request_id": request, "events": [], "oci_streams": [
                 {"receipt": {}, "payload_base64": base64.b64encode(log.encode()).decode()}]}}
    artifacts = []
    for role, value in blobs.items():
        payload = json.dumps(value).encode()
        artifacts.append({"role": role, "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)})
        (root / "blobs" / artifacts[-1]["sha256"]).write_bytes(payload)
    (root / "result.json").write_text(json.dumps({"request_id": request, "state": "completed", "artifacts": artifacts,
                                                  "response_sha256": artifacts[0]["sha256"]}))
    crash = submission_crash(tmp_path, reservation, "model")
    assert (crash["error"], crash["where"]) == (shown, where)
    assert bool(crash["meaning"]) == (not raised.startswith("ValueError"))
    connection = sqlite3.connect(":memory:")
    connection.executescript("CREATE TABLE reservations(reservation_id, status); CREATE TABLE evaluation_leases(lease_id, state);"
                             "CREATE TABLE evaluation_lease_members(lease_id, reservation_id);")
    connection.execute("INSERT INTO reservations VALUES (?, 'held')", (reservation,))
    detail = {"reservation_id": reservation, "crash": crash,
              "forensics": submission_forensics(tmp_path, reservation, target_id="model")}
    disclose_bundle(connection, detail, lambda block: {})
    assert detail["crash"] == crash and "secret_source_line" not in json.dumps(detail)
    assert detail["forensics"][0]["worker_log"]["explanation"] == []
    # Past the eight hours, an arena that keeps raw logs closed links no log and shows 4 KB of the summary.
    monkeypatch.setattr(disclosure, "bundle_visibility", lambda *a: {"available": True})
    whole, cut = ({**detail, "forensics": submission_forensics(tmp_path, reservation, target_id="model")} for _ in range(2))
    disclose_bundle(connection, whole, None)
    token = selected.set(SimpleNamespace(values={"RAW_LOGS_OPEN": False}))
    disclose_bundle(connection, cut, None)
    selected.reset(token)
    whole, short = (row["forensics"][0]["worker_log"] for row in (whole, cut))
    assert whole["download_url"] and short["download_url"] is None and cut["url"] and cut["crash"] == crash
    told = "\n".join(short["explanation"])
    assert told and len(told.encode()) <= 4096 and "\n".join(whole["explanation"]).startswith(told)


def _deploy(tmp_path: Path, monkeypatch, supervisors, gateways) -> SimpleNamespace:
    """Both arenas as production leaves them; the validator decryption key is the primary arena's."""

    second, second_key = e2e.deployment_root(tmp_path, "arena-second", monkeypatch)
    second_state = e2e.chain(second, {}, ("miner-one",), owner="subnet-owner-coldkey")
    origin = {}
    for tag in ("first", "second"):
        bundle = e2e.miner_bundle(second, tag, e2e.labelled(tag))
        content_hash, archive = e2e.package(bundle, second_key)
        url = f"https://{tag}.example/{content_hash}.sealed"
        origin[url] = archive
        e2e.run("goldsplit.cli", "chain-submit", str(bundle), "--url", url, "--netuid", str(e2e.NETUID),
                "--network", str(second_state), "--wallet", "miner", "--hotkey", "miner-one", env=e2e.chain_env())
    advance(second_state, e2e.HEAD + 10)  # the timelocks open
    assert len(e2e.intake(second, second_state, origin, monkeypatch)) == 1
    e2e.seal_authority(second, *e2e.commission(second, PROFILE))

    root, state, sealed = roles.weights_root(tmp_path, monkeypatch, "arena-free",
                                             {"miner-pass": 10, "miner-fail": 20, "miner-hold": 30}, profile=PROFILE)
    with e2e.relay(root, sealed):
        supervisor = supervisors(root)
        for index, hotkey in enumerate(("miner-pass", "miner-fail", "miner-hold")):
            supervisor.until(lambda status: e2e.waiting(status) and len(e2e.carriers(root)) == index + 1)
            carrier = e2e.carriers(root)[index]
            if hotkey == "miner-hold":
                pod_hold(root, sealed, carrier)
            else:
                decision = QualificationDecision.PASS if hotkey == "miner-pass" else QualificationDecision.FAIL
                pod_answer(root, sealed, carrier, decision, witness=WITNESS[hotkey])
        supervisor.until(lambda status: status["phase"] == "idle", allow={"hold"})
        assert supervisor.stop(signal.SIGTERM) == 0
    keys = roles.mint(root / "gateway" / "push.json", "eval")
    gateway = gateways(root, state, keys)
    follow = roles.Follower(root, state, gateway.url)
    with FinalizedIntakeStore(follow.journal, scope=e2e.scope(root, state)):
        pass
    producer = roles.Producer(root, state, gateway.url, keys, follow.journal)
    assert "weight-offer-service pushed" in producer()
    assert follow() == ("source", "committed", True)
    rows = {name: {row["hotkey"]: row for row in e2e.store_rows(path, "SELECT * FROM reservations")}
            for name, path in (("free", root), ("second", second))}
    return SimpleNamespace(free=root, second=second, sealed=sealed, gateway=gateway, follow=follow, rows=rows,
                           producer=producer,
                           key=PrivateKey(bytes.fromhex((root / "bundle-decryption.key").read_text())))


def _source(tmp_path: Path, root: Path, **options) -> dict:
    """One plane as the production sources file names it."""

    validator = root / "validator"
    return {**options,
            "key": root.name, "slug": root.name, "label": root.name, "model": PROFILE.model,
            "paths": {"db": str(validator / "intake.sqlite3"), "mission": str(validator),
                      "audit": str(validator / "chain-audit.jsonl"), "spool": str(root / "spool"),
                      "heartbeat": str(root / "spool" / "state" / "heartbeat.json"),
                      "registration": str(root / "registration.json"), "logs": str(root / "logs"),
                      "evidence_state": str(validator / "evidence"), "stage": str(root / "stage")},
            "cache": str(tmp_path / f"enrichment-{root.name}.sqlite3"), "evidence_roots": [str(validator / "evidence")],
            "cutoff_reservation": "", "weights_included": True, "checkpoint": None,
            "processes": {"intake": ["chain-validate", str(validator / "intake.sqlite3")],
                          "supervisor": ["goldsplit.chain.standing_cpu_supervisor", str(validator)],
                          "relay": ["cpu-serve", str(root / "spool")]}}


def test_closed_arena_and_distinct_worker_health_without_an_intake(tmp_path, monkeypatch):
    """The preview may serve a key without opening a database or starting enrichment."""
    monkeypatch.setenv("GOLDSPLIT_DASH_ENRICH", "0")
    from fastapi.testclient import TestClient
    from dashboard import app as api
    from dashboard.sources import load_sources, selected
    from dashboard.forensics import submission_forensics

    root, key = e2e.deployment_root(tmp_path, "qwen435b", monkeypatch)
    config = tmp_path / "sources.json"
    row = dict(_source(tmp_path, root), submissions_open=False, weights_included=False, worker_arena=root.name)
    config.write_text(json.dumps({"default": root.name, "sources": [row]}))
    default, sources = load_sources(config, "", 97, False)
    monkeypatch.setattr(api.app.state, "dashboard_default", default)
    monkeypatch.setattr(api.app.state, "dashboard_sources", sources)
    monkeypatch.setattr(api, "process_matches", lambda *a: False)
    client = TestClient(api.app)
    assert "Submissions closed" in client.get("/").text
    assert client.get("/qwen435b").content == client.get("/").content
    assert client.get("/api/bundle-encryption-key").json()["public_key"] == bytes(key.public_key).hex()
    assert client.get("/api/health").json()["workers"] == []
    stage, producer = tmp_path / "weights.json", tmp_path / "producer.json"
    stage.write_text("{}")
    producer.write_text(json.dumps({"weights_stage_config": str(stage)}))
    monkeypatch.setattr(api.app.state, "dashboard_weight_producer_config", str(producer))
    assert client.get("/api/arenas").json()["items"][0]["target_weight_ppm"] is None
    assert not Path(row["paths"]["db"]).exists()
    sources[default].submissions_open = True
    assert "Prepare your bundle" not in client.get("/").text
    origin = {}
    digest, archive = e2e.package(e2e.miner_bundle(root, "miner", e2e.labelled("miner")), key)
    reveal = e2e.reveal("miner", digest, archive, origin)
    chain = e2e.chain(root, {"miner": (reveal,)}, ("miner",))
    assert e2e.intake(root, chain, origin, monkeypatch) == [digest]
    overview = client.get("/api/overview")
    assert overview.json()["totals"]["submissions"] == 1 and overview.json()["counts"]["published"] == 1
    cached = client.get("/api/overview", headers={"If-None-Match": overview.headers["etag"]})
    assert cached.status_code == 304 and not cached.content
    assert client.get("/api/queue").json()["pending"][0]["content_hash"] == digest
    for i in (1, 2):
        spool = root / "spool" / f"pair-{i}"
        state = e2e.private(spool / "state")
        reg = dict(worker_epoch=f"lane-{i}", ready_receipt_digest=str(i)*64, worker_readiness_digest="f"*64,
                   worker_readiness={"arena_id": root.name})
        (state / "current-registration.json").write_text(json.dumps(reg))
        hb = dict(reg, state="idle", time_unix=int(time.time()))
        (state / "heartbeat.json").write_text(json.dumps(hb))
        (state / "worker-heartbeat.json").write_text(json.dumps(dict(hb, worker_epoch="lane-2")))
    request, reservation, result = _retained_request(spool)
    workers = client.get("/api/health").json()["workers"]
    assert [w["gpu_heartbeat"]["state"] for w in workers] == ["epoch_mismatch", "idle"]
    assert all(w["relay_heartbeat"]["fresh"] for w in workers)
    token = selected.set(sources[default])
    try:
        assert [r["worker"] for r in api.spool_requests()] == [2]
        assert submission_forensics(root / "spool", reservation)[0]["request_id"] == request
        (result / "result.json").write_text("{}")
        assert not api.spool_requests()
    finally:
        selected.reset(token)
    reg["worker_readiness"]["arena_id"] = "other"
    (state / "current-registration.json").write_text(json.dumps(reg))
    assert [w["worker_epoch"] for w in client.get("/api/health").json()["workers"]] == ["lane-1"]


def test_two_arenas_of_one_intake_show_only_their_own_entries(tmp_path, monkeypatch):
    """One database and one private folder hold both arenas, and a source answers for the arena it names."""
    monkeypatch.setenv("GOLDSPLIT_DASH_ENRICH", "0")
    from fastapi.testclient import TestClient
    from starlette.datastructures import State
    from dashboard import app as api, winners
    from dashboard.snapshot import ARENA_REQUESTS
    from dashboard.sources import load_sources
    from tests.test_chain_intake import (
        _fingerprint, _publish, _qualified_settlement_candidate, _reserve_one, _settlement_plan, _store)

    arenas = ("arena-free", "arena-second")
    with _store(tmp_path) as store:
        for index, arena in enumerate(arenas):
            store.select_arena(arena)
            passed = _qualified_settlement_candidate(store, index=index, marker=arena, arena_marker=arena)
        while (lease := store.lease_settlement_cohort(current_block=11)) is not None:
            store.commit_settlement(lease, *_settlement_plan(store, lease), current_block=11)
        # The second arena gives one claim back and is grading the same entry on its next one.
        waiting = _reserve_one(store, index=2, hotkey="miner-waiting").reservation_id
        _publish(store, waiting, _fingerprint("forward_pass", "forward_pass"), digest="e" * 64, root="/published/w")
        store._bind_reservation_baseline_segment(waiting, store.evaluation_stack(passed.arena_digest), reason="test")
        first = store.claim_recoverable_qualification(owner="pair", current_block=10)
        store._release_recovery(first, current_block=10, reason="pod_stopped")
        assert store.claim_recoverable_qualification(owner="pair", current_block=10)
        held = "SELECT reservation_id,hotkey,content_hash FROM reservations", "SELECT lease_id FROM evaluation_leases"
        marks = {arena: [mark for query in held for row in store._db.execute(
            f"{query} WHERE competition_arena=?", (arena,)) for mark in row] for arena in arenas}
    rows = [_source(tmp_path, tmp_path / arena, worker_arena=arena) for arena in arenas]
    for row in rows:
        row["paths"].update(db=str(store.path), mission=str(tmp_path))

    def load(*sources):
        (tmp_path / "sources.json").write_text(json.dumps({"default": arenas[0], "sources": sources}))
        return load_sources(tmp_path / "sources.json", "", 97, False)

    # The same arena twice, an arena left unnamed, and another intake's database over this private folder.
    for clash in (dict(rows[1], worker_arena=arenas[0]), {k: v for k, v in rows[1].items() if k != "worker_arena"},
                  dict(rows[1], paths=dict(rows[1]["paths"], db=str(tmp_path / "other.sqlite3")))):
        with pytest.raises(ValueError, match="names its own worker_arena"):
            load(rows[0], clash)
    default, sources = load(*rows)
    monkeypatch.setattr(api.app, "state", State({"dashboard_default": default, "dashboard_sources": sources}))
    monkeypatch.setattr(api, "process_matches", lambda *a: False)
    walk, walks = winners.reward_comparisons, []
    monkeypatch.setattr(winners, "reward_comparisons", lambda con: walks.append(con) or walk(con))
    client = TestClient(api.app)
    get = lambda path, arena: client.get(f"{path}{'&' if '?' in path else '?'}arena={arena}")  # noqa: E731
    for arena, other in (arenas, arenas[::-1], arenas):
        answers = {path: get(path, arena) for path in ARENA_REQUESTS}
        assert {answer.status_code for answer in answers.values()} == {200}
        assert not [path for path, answer in answers.items() if any(mark in answer.text for mark in marks[other])]
        assert all(any(mark in answer.text for answer in answers.values()) for mark in marks[arena])
        assert answers["/api/overview"].json()["totals"]["active_leases"] == arenas.index(arena)
    assert len(walks) == 2  # one reward walk an arena, however often a reader changes between them
    timeline = client.get("/api/arena-events").json()["items"]
    assert sorted(row["sequence"] for row in timeline) == list(range(6))
    # Past the eight-hour delay a bundle leaves the shared folder through its own arena alone. The folder planted here
    # is empty, so the route that reaches it answers 409.
    for index, arena in enumerate(arenas):
        _stamp(tmp_path, 10, 1, arena)
        reservation, _, digest = marks[arena][:3]
        e2e.private(tmp_path / "private" / digest)
        assert get(f"/api/submissions/{reservation}/bundle.tar.gz", arena).status_code == 409
        assert get(f"/api/submissions/{reservation}/bundle.tar.gz", arenas[1 - index]).status_code == 404


@pytest.fixture(name="dashboards")
def _dashboards():
    """Start ``python -m dashboard.app`` over a deployment; a start returns ``get(path, arena)``."""

    started = []

    def start(tmp_path: Path, deployed: SimpleNamespace, **options):
        sources = tmp_path / "dashboard-sources.json"
        sources.write_text(json.dumps({"default": deployed.free.name,
                                       "weight_producer_config": str(deployed.producer.config),
                                       "sources": [_source(tmp_path, deployed.free, **options),
                                                   _source(tmp_path, deployed.second)]}))
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        env = {**os.environ, "GOLDSPLIT_DASH_SOURCES": str(sources), "GOLDSPLIT_DASH_ENRICH": "0",
               "GOLDSPLIT_DASH_PORT": str(port), "GOLDSPLIT_DASH_OFFER": str(deployed.gateway.offer),
               "GOLDSPLIT_DASH_FOLLOW_JOURNAL": str(deployed.follow.journal)}
        log = tmp_path / "dashboard.log"
        started.append(subprocess.Popen([sys.executable, "-m", "dashboard.app"], cwd=e2e.REPO, env=env,
                                        stdout=log.open("w"), stderr=subprocess.STDOUT))

        def get(path: str, arena: str | None = deployed.free.name):
            query = "" if arena is None else ("&" if "?" in path else "?") + f"arena={arena}"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}{query}", timeout=30) as response:
                    code, body = response.status, response.read()
            except urllib.error.HTTPError as error:
                code, body = error.code, error.read()
            try:
                return code, json.loads(body)
            except ValueError:
                return code, body

        get.base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 60
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/bundle-encryption-key", timeout=1).close()
                return get
            except OSError:
                assert started[-1].poll() is None and time.monotonic() < deadline, log.read_text()
                time.sleep(0.1)

    yield start
    for process in started:
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=30)


def _stamp(tmp_path: Path, block: int, unix: int, arena: str = "arena-free") -> None:
    """The chain timestamp of ``block``, as the enrichment thread caches it."""

    with sqlite3.connect(tmp_path / f"enrichment-{arena}.sqlite3") as cache:
        cache.execute("INSERT OR REPLACE INTO block_times VALUES(?, ?)", (block, unix))


def test_the_dashboard_serves_both_arenas_from_what_production_wrote(
        tmp_path, monkeypatch, supervisors, gateways, dashboards):
    deployed = _deploy(tmp_path, monkeypatch, supervisors, gateways)
    get = dashboards(tmp_path, deployed)
    ids = {hotkey: row["reservation_id"] for hotkey, row in deployed.rows["free"].items()}

    # Planes: each arena's page, and no answer for an arena the sources file does not name.
    for path in ("/arena-free", "/arena-second"):
        code, page = get(path, None)
        assert code == 200 and page.startswith(b"<!DOCTYPE html>")
    assert get("/arena-nope", None)[0] == 404
    assert get("/api/overview", "arena-nope") == (404, {"detail": "Unknown arena"})

    # The free arena reports what its intake store holds.
    code, listed = get("/api/submissions")
    assert code == 200 and {row["hotkey"]: (row["status"], row["decision"], row["reason"])
                            for row in listed["items"]} == {
        hotkey: (row["status"], row["decision"], row["reason"]) for hotkey, row in deployed.rows["free"].items()} == {
        "miner-pass": ("qualified", "PASS", "qualified"), "miner-fail": ("failed", "FAIL", "speed_regression"),
        "miner-hold": ("held", "", "remote_qualification_hold:qualification_worker_error")}
    overview = get("/api/overview")[1]
    assert {key: overview["counts"][key] for key in ("qualified", "failed", "held")} == {
        "qualified": 1, "failed": 1, "held": 1}
    (failure,) = overview["failure_reasons"]
    assert overview["totals"]["crowned"] == 1 and (failure["reason"], failure["n"]) == ("speed_regression", 1)
    assert "not faster than the baseline" in failure["cause"]

    # Each graded attempt reads back the replay witness the pod sealed, in its own units; the crown keeps the
    # pod's settled speedup beside it, measured on the commissioned stock baseline.
    details = {hotkey: get(f"/api/submissions/{rid}")[1] for hotkey, rid in ids.items()}
    for hotkey, decision, reason in (("miner-pass", "PASS", "qualified"), ("miner-fail", "FAIL", "speed_regression")):
        (attempt,) = details[hotkey]["qualification_attempts"]
        assert (attempt["decision"], attempt["reason"]) == (decision, reason)
        assert attempt["speed"] == json.loads(json.dumps(replay_measurements(WITNESS[hotkey])))
        assert attempt["speed"]["grading"]["decision"] == decision
        assert attempt["speed"]["per_load"][0]["stock_service"] == pytest.approx(
            {"turns_per_second": 4 / 50, "output_tps": 16 / 50, "attainment": 4 / 6})
    passed = details["miner-pass"]
    assert passed["result"]["detail"] == passed["qualification_attempts"][0]["speed"]["grading"]["detail"]
    assert {key: passed["settlement"][key] for key in ("status", "speedup_primary", "relative_improvement_pct")} == {
        "status": "crowned", "speedup_primary": 1.06, "relative_improvement_pct": 6.0}
    assert (passed["baseline"]["kind"], passed["baseline"]["stack_digest"]) == ("stock", deployed.sealed.incumbent.digest)
    # The HOLD names its cause without its source-bearing message and invents no timed attempt.
    held = details["miner-hold"]
    assert held["qualification_attempts"] == [] and held["forensics"][0]["qualification_hold"] == {
        "decision": "HOLD", "reason": "qualification_worker_error", "failure_type": "RuntimeError"}
    queue = get("/api/queue")[1]
    assert [(row["hotkey"], row["status"]) for row in queue["pending"]] == [("miner-hold", "held")]
    # The relay's pulse is not a worker observation.
    assert (queue["relay_heartbeat"]["reported_state"], queue["gpu_heartbeat"]["state"]) == ("running", "unknown")

    # Crowns, the settlement journal, and the served offer the follower committed.
    winners = get("/api/winners")[1]
    assert [(row["hotkey"], row["settlement_status"], row["speedup"], row["baseline_kind"])
            for row in winners["items"]] == [("miner-pass", "crowned", 1.06, "stock")]
    assert winners["items"][0]["result"] == passed["result"] and winners["waiting_items"] == []
    # One arena with the whole pool serves no breakdown; its offer's hotkey share is the winner's.
    assert (winners["items"][0]["weight_share"], winners["items"][0]["reward_claim_status"]) == (1.0, "earning")
    assert passed["settlement"]["weight_share"] == 1.0
    assert {row["hotkey"]: (row["crowned"], row["weight_share"]) for row in get("/api/miners")[1]["items"]} == {
        "miner-pass": (1, 1.0), "miner-fail": (0, None), "miner-hold": (0, None)}
    assert [(row["event_type"], row["reason"], row["reservation_id"]) for row in get("/api/events")[1]["items"]] == [
        ("STACK_TRANSITION", "incumbent_updated", ids["miner-pass"]), ("ADOPTION", "adopted", ids["miner-pass"]),
        ("CROWN", "qualified_win", ids["miner-pass"])]
    weights = get("/api/weights", None)[1]
    served = AuthenticatedWeightOffer.from_bytes(deployed.gateway.offer.read_bytes()).offer.projection.digest
    assert weights["offer"]["projection_digest"] == served
    assert [(row["hotkey"], row["weight_share"]) for row in weights["vector"]] == [("miner-pass", 1.0)]
    assert [(row["status"], row["projection_digest"]) for row in weights["items"]] == [
        ("confirmed", served), ("intent", served)]

    # Disclosure: source and raw logs wait for an exact result time plus eight hours; a HOLD never releases.
    run = passed["forensics"][0]["request_id"]
    log, bundle = f"/api/submissions/{ids['miner-pass']}/forensics/{run}.log", f"/api/submissions/{ids['miner-pass']}/bundle.tar.gz"
    block = passed["bundle_visibility"]["result_block"]
    assert passed["bundle_visibility"] == {"available": False, "release_at": None, "result_block": block}
    assert passed["url"] == "" and passed["forensics"][0]["worker_log"]["download_url"] is None
    assert get(log)[0] == get(bundle)[0] == 403
    stamped = int(time.time()) - DELAY + 600
    _stamp(tmp_path, block, stamped)
    assert get(f"/api/submissions/{ids['miner-pass']}")[1]["bundle_visibility"] == {
        "available": False, "release_at": stamped + DELAY, "result_block": block}
    assert get(bundle) == (403, {"detail": {"available": False, "release_at": stamped + DELAY, "result_block": block},
                                 "arena": get("/api/overview")[1]["arena"]})
    _stamp(tmp_path, block, int(time.time()) - DELAY - 60)
    assert get(f"/api/submissions/{ids['miner-pass']}")[1]["url"] == bundle + "?arena=arena-free"
    code, text = get(log)
    assert code == 200 and f"request_id={run}".encode() in text
    code, archive = get(bundle)
    assert code == 200
    (tmp_path / "released.tar.gz").write_bytes(archive)
    released = fetch_bundle_from_local_file_for_testing((tmp_path / "released.tar.gz").as_uri(),
                                                        deployed.rows["free"]["miner-pass"]["content_hash"],
                                                        tmp_path / "released")
    assert (released / "kernels" / "forward.py").read_text() == e2e.labelled("miner-pass")
    assert get(f"/api/submissions/{ids['miner-hold']}")[1]["bundle_visibility"]["result_block"] is None
    code, key = get("/api/bundle-encryption-key", None)
    assert code == 200 and key["public_key"] == bytes(deployed.key.public_key).hex()
    assert bytes(deployed.key).hex() not in json.dumps(key)

    # The second arena: the first submission is published; the repeat from the same hotkey is rejected at admission.
    code, listed = get("/api/submissions", "arena-second")
    assert code == 200 and [(row["hotkey"], row["status"]) for row in listed["items"]] == [
        ("miner-one", "published")]
    assert get("/api/payments", "arena-second")[0] == 404
    assert [(row["source"], row["event_type"]) for row in get("/api/arena-events", None)[1]["items"]] == [
        ("arena-free", "STACK_TRANSITION"), ("arena-free", "ADOPTION"), ("arena-free", "CROWN")]

    # A commission that changed what the speedup measures: listed rows show the operator's estimate for the current
    # scale and keep the measured number; the retained attempt is untouched.
    scaled = dashboards(tmp_path, deployed, raw_logs_open=False, scale_estimates={
        "note": "Earlier results are estimates on the current scale.",
        "speedups": {ids["miner-pass"]: 1.03, ids["miner-fail"]: 0.99}})
    # This arena also keeps its raw logs closed: the source stays open and the log opened above is refused.
    code, refused = scaled(log)
    assert (code, refused["detail"]["release_at"], refused["arena"]["raw_logs_open"]) == (403, None, False)
    assert scaled(bundle)[0] == 200 and get(log)[0] == 200
    (winner,) = scaled("/api/winners")[1]["items"]
    assert (winner["speedup"], winner["measured_speedup"], winner["scale_estimate"]) == (1.03, 1.06, True)
    assert winner["improvement_pct"] == winner["relative_improvement_pct"] == pytest.approx(3.0)
    assert (winner["result"]["speedup"], winner["result"]["measured_speedup"]) == (1.03, passed["result"]["speedup"])
    detail = scaled(f"/api/submissions/{ids['miner-pass']}")[1]
    assert (detail["settlement"]["speedup_primary"], detail["settlement"]["relative_improvement_pct"]) == (
        1.03, pytest.approx(3.0)) and detail["arena"]["scale_note"].startswith("Earlier results")
    assert detail["qualification_attempts"][0]["speed"] == passed["qualification_attempts"][0]["speed"]
    assert {row["hotkey"]: row["result"]["speedup"] for row in scaled("/api/submissions")[1]["items"]
            if row["result"]} == {"miner-pass": 1.03, "miner-fail": 0.99}
    assert get("/api/overview")[1]["arena"]["scale_note"] is None

    # A browser gets answers rendered in the background, the same bytes the live routes give; ``scaled`` asks those.
    def ready(path):
        request = urllib.request.Request(scaled.base + path, headers={"Accept-Encoding": "gzip"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return gzip.decompress(response.read())

    deadline, recent = time.monotonic() + 60, None
    while recent is None:
        try:
            recent = json.loads(ready("/api/details?arena=arena-free"))
        except urllib.error.HTTPError as error:
            assert error.code == 404 and time.monotonic() < deadline
            time.sleep(0.1)
    assert {row["reservation_id"] for row in recent["items"]} == set(ids.values())
    for row in recent["items"]:
        assert {**row, "arena": recent["arena"]} == scaled(f"/api/submissions/{row['reservation_id']}")[1]
    boot = ready("/arena-free").decode().partition('<script id="boot" type="application/json">')[2].partition("</script>")[0]
    assert json.loads(boot)["answers"]["/api/winners"] == scaled("/api/winners")[1]


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="the dashboard reads the process table from /proc")
def test_health_arenas_and_the_results_monitor_on_the_validator_host(
        tmp_path, monkeypatch, supervisors, gateways, dashboards):
    deployed = _deploy(tmp_path, monkeypatch, supervisors, gateways)
    get = dashboards(tmp_path, deployed)
    health = get("/api/health")[1]
    assert health["db"] == {"ok": True} and health["worker_epoch"] == deployed.sealed.registration["worker_epoch"]
    assert [row["up"] for row in health["processes"]] == [False, False, False]  # every role has exited
    arenas = get("/api/arenas", None)[1]
    assert [(row["key"], row["target_weight_ppm"]) for row in arenas["items"]] == [
        ("arena-free", 1_000_000), ("arena-second", 0)]

    # The results monitor reads this API: the first poll seeds history, a new outcome is announced once,
    # and a failed send is announced again on the next poll.
    ids = {hotkey: row["reservation_id"] for hotkey, row in deployed.rows["free"].items()}
    state, messages, saved = {}, [], []
    poll = lambda notify: check_results(get.base, state, notify=notify,  # noqa: E731
                                        persist=lambda: saved.append(json.dumps(state)))
    poll(messages.append)
    assert messages == [] and sorted(state["bundle_results"]["arena-free"]) == sorted(ids.values())
    del state["bundle_results"]["arena-free"][ids["miner-pass"]]

    def unreachable(message):
        raise OSError("webhook unreachable")

    with pytest.raises(OSError):
        poll(unreachable)
    poll(messages.append)
    poll(messages.append)
    (message,) = messages
    assert message.splitlines()[0] == "**Goldsplit · arena-free · PASS**"
    assert message.endswith(f"/arena-free?submission={ids['miner-pass']})")
