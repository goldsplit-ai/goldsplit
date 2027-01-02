"""Hostile submissions, end to end: each refusal lands where production makes it.

A miner proposal is hostile input. These tests drive the same deployment root
as ``tests/test_validator_end_to_end.py`` (built by ``tests/support/e2e.py``)
and assert the durable disposition of every hostile shape at the production
step that refuses it:

- finalized intake (``validator_loop.run_validator``) refuses malformed reveal
  payloads, archives whose transport, encryption, members, extension headers,
  inspectable-source budgets or content hash are wrong, manifests the
  component parser rejects (path escape, foreign ABI, a
  node claimed twice or outside the model, malformed competition tables,
  unregistered targets and modes, retired features, dynamic, unresolved and
  partially local imports, native name collisions and CUDA include and
  builder closures) beside the native bundles it admits, and demotes copies of
  an earlier miner's bundle or of the validator's own reference examples. A
  ``failed`` row is terminal: the claim query selects only ``published`` rows;
- the static scanner runs in ``goldsplit scan`` and ``verify`` and in the pod's
  seam load, never at intake, so its refusals are proven through the CLI;
- ``chain-submit`` commits encrypted bundles and the default intake spam guard
  allows at most one evaluated submission per hotkey;
- the standing supervisor's claim parks a bundle for a target the arena
  closed and replays a terminal FAIL onto the same miner's byte-identical
  resubmission without a second carrier.
"""

from __future__ import annotations

import io
import json
import signal
import subprocess
import sys
import tarfile

import pytest
from nacl.public import PrivateKey

from goldsplit.chain.bundle_privacy import encrypt_archive
from goldsplit.chain.fetch import (
    MAX_ARCHIVE_BYTES, MAX_EXTENSION_HEADER_BYTES, MAX_INSPECTABLE_BYTES, MAX_INSPECTABLE_FILE_BYTES,
)
from goldsplit.chain.intake import FinalizedIntakeStore, IntakePolicy
from goldsplit.chain.ssh_worker_transport import _dispatcher_heartbeat
from goldsplit.eval.qualification import QualificationDecision
from tests.support import e2e
from tests.support.chain import advance
from tests.support.pod import pod_answer

supervisors = pytest.fixture(e2e.supervisor_processes, name="supervisors")


def _identity(tag: str) -> str:
    """An identity-preserving body distinct from the example and every other tag."""
    return f"def forward(module, *args, **kwargs):\n    label = {tag!r}\n    return module.forward(*args, **kwargs)\n"


def _tar(members) -> bytes:
    """A gzip tar of (name, kind, data[, pax headers]) members, in order."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as archive:
        for name, kind, data, *pax in members:
            info = tarfile.TarInfo(name)
            info.pax_headers = pax[0] if pax else {}
            if kind == tarfile.REGTYPE:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            else:
                info.type, info.linkname = kind, data
                archive.addfile(info)
    return raw.getvalue()


def _drain(root, state, origin, monkeypatch, **options) -> int:
    """Intake fetches one cohort per pass; run passes until nothing is left to fetch."""

    passes = 0
    while e2e.intake(root, state, origin, monkeypatch, **options):
        passes += 1
    return passes


def _rows(root):
    with FinalizedIntakeStore(root / "validator" / "intake.sqlite3", scope=e2e.scope(root)) as store:
        return {row.arrival.hotkey: row for row in store.all()}


def test_hostile_reveals_archives_and_manifests_fail_at_intake(tmp_path, monkeypatch):
    root, key = e2e.deployment_root(tmp_path, "hostile-intake", monkeypatch)
    origin, reveals, refused = {}, {}, {}
    sealed = lambda data: encrypt_archive(data, bytes(key.public_key).hex())  # noqa: E731

    def stage(hotkey, data, content_hash, reason):
        path = e2e.private(root / "archives") / f"{hotkey}.sealed"
        path.write_bytes(data)
        reveals[hotkey], refused[hotkey] = (e2e.reveal(hotkey, content_hash, path, origin),), reason

    def submit(hotkey, forward, edit=None, recipient=key, files=None):
        bundle = e2e.miner_bundle(root, hotkey, forward)
        for relative, data in (files or {}).items():
            (bundle / relative).parent.mkdir(parents=True, exist_ok=True)
            (bundle / relative).write_bytes(data if isinstance(data, bytes) else data.encode())
        if edit is not None:
            (bundle / "manifest.toml").write_text(edit((bundle / "manifest.toml").read_text()))
        content_hash, archive = e2e.package(bundle, recipient)
        reveals[hotkey] = (e2e.reveal(hotkey, content_hash, archive, origin),)
        return content_hash, archive

    ok_hash, ok = submit("miner-ok", _identity("ok"))
    dsl = ("import cutlass.cute as cute\n\n\ndef forward(module, *args, **kwargs):\n"
           "    cute.compile(module.forward)\n    return module.forward(*args, **kwargs)\n")
    submit("dsl-compile", dsl)
    example = e2e.REPO / "examples" / "miner_node_identity"
    base = [("manifest.toml", tarfile.REGTYPE, (example / "manifest.toml").read_bytes()),
            ("kernels/forward.py", tarfile.REGTYPE, (example / "kernels" / "forward.py").read_bytes())]
    unknown = "ab" * 32
    source = MAX_INSPECTABLE_FILE_BYTES - 1  # one inspectable file just under its own budget
    for hotkey, extra, reason in (
        ("escape", [("../evil.py", tarfile.REGTYPE, b"x")], "fetch:archive member escapes destination"),
        ("absolute", [("/abs.py", tarfile.REGTYPE, b"x")], "fetch:archive member escapes destination"),
        ("symlink", [("kernels/link.py", tarfile.SYMTYPE, "/etc/passwd")], "fetch:archive member is not a regular file"),
        ("hardlink", [("kernels/hard.py", tarfile.LNKTYPE, "manifest.toml")], "fetch:archive member is not a regular file"),
        ("duplicate", [base[0]], "fetch:archive contains duplicate member path"),
        ("excluded", [("kernels/__pycache__/forward.cpython-312.pyc", tarfile.REGTYPE, b"x")],
         "fetch:archive member is excluded from bundle identity"),
        ("empty-directory", [("unused/", tarfile.DIRTYPE, "")],
         "fetch:archive contains identity-excluded empty directories"),
        ("file-parent", [("manifest.toml/x.py", tarfile.REGTYPE, b"x")], "fetch:archive path conflicts with earlier file"),
        ("file-folder", [("kernels", tarfile.REGTYPE, b"x")], "fetch:archive file conflicts with an earlier child"),
        ("pax-header", [("notes.txt", tarfile.REGTYPE, b"x", {"comment": "A" * (MAX_EXTENSION_HEADER_BYTES + 1)})],
         "fetch:archive extension header exceeds its per-header budget"),
        ("inspectable-file", [("kernels/big.py", tarfile.REGTYPE, b"x" * (MAX_INSPECTABLE_FILE_BYTES + 1))],
         "fetch:inspectable archive member exceeds its per-file budget"),
        ("inspectable-total", [(f"kernels/part{index}.py", tarfile.REGTYPE, b"x" * source)
                               for index in range(MAX_INSPECTABLE_BYTES // source + 1)],
         "fetch:inspectable archive members exceed their aggregate budget"),
    ):
        stage(hotkey, sealed(_tar([*base, *extra])), unknown, reason)
    stage("not-gzip", sealed(b"plain bytes"), unknown, "fetch:bundle archive must be gzip-compressed tar")
    stage("corrupt-deflate", sealed(bytes.fromhex("1f8b08000000000002ff06000000000000000000")), unknown,
          "fetch:corrupt archive")  # gzip framing around an invalid DEFLATE block
    stage("oversize", b"", unknown, "fetch:archive exceeds")
    with (root / "archives" / "oversize.sealed").open("r+b") as handle:
        handle.truncate(MAX_ARCHIVE_BYTES + 1)
    stage("hash-mismatch", ok.read_bytes(), unknown, "fetch:content hash mismatch")
    submit("wrong-recipient", _identity("other key"), recipient=PrivateKey.generate())
    refused["wrong-recipient"] = "fetch:encrypted bundle names another validator key"
    tampered_hash, tampered = submit("tampered", _identity("tampered"))
    stage("tampered", tampered.read_bytes()[:-1] + bytes([tampered.read_bytes()[-1] ^ 1]), tampered_hash,
          "fetch:encrypted bundle authentication failed")
    component = "manifest:submission is not a registered component: "
    cu, header, helper = "kernels/native_sm103.cu", "#define HELPER 1\n", {"kernels/helper.py": "value = 1\n"}
    native = {cu: "#include <torch/extension.h>\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}\n",
              "rebuild.json": '{"steps":[{"type":"repo_python","path":"build_cuda_ext.py"}]}\n'}
    declare = lambda *extra: lambda m: m + f"cuda_sources = {json.dumps([cu, *extra])}\n"  # noqa: E731
    include = lambda line: {**native, cu: line + "\n" + native[cu]}  # noqa: E731
    lead = lambda line: line + "\n" + _identity("closure")  # noqa: E731
    compete = lambda table: lambda m: m[:m.index("[competition]")] + table + "\n\n" + m[m.index("[[ops]]"):]  # noqa: E731
    node, cuda = '\n[[ops]]\nslot = "{}"\nsource = "kernels/forward.py"\nentry = "forward"\n', f"CUDA source '{cu}' "
    own = '\n[[ops]]\nslot = "weights"\nsource = "own.safetensors"\n'
    tensors = lambda *names: {"own.safetensors": e2e.safetensors(  # noqa: E731
        {name: ("F32", [1], b"\x00\x00\x80\x3f") for name in names})}
    for hotkey, forward, edit, files, reason in (
        # A bundle's own weights: data under one target, never the router's.
        ("weights-router", None, lambda m: compete("")(m) + own, tensors("layers.0.ffn.gate.bias"),
         "'layers.0.ffn.gate.bias' belongs to the expert router"),
        ("weights-corrupt", None, lambda m: compete("")(m) + own, {"own.safetensors": b"pickle"},
         "weights file has no safetensors header"),
        ("weights-target", None, lambda m: m + own, tensors("norm.weight"),
         "node addresses must sit under ('logits_processor', 'model'); manifest declares 'weights'"),
        ("manifest-escape", _identity("escape"), lambda m: m.replace('"kernels/forward.py"', '"../forward.py"'),
         None, "source path escapes bundle root"),
        ("foreign-abi", _identity("abi"), lambda m: m.replace("goldsplit-op-abi-v0", "foreign-abi-v9"),
         None, "unsupported abi_version"),
        ("node-twice", _identity("twice"), lambda m: m + '\n[[ops]]\nslot = "model.layers.*.mlp"\n'
         'source = "kernels/forward.py"\nentry = "forward"\nvariant = "again"\n', None, "duplicate slot"),
        ("outside-roots", _identity("roots"), lambda m: m.replace('"model.layers.*.mlp"', '"lm_head"'),
         None, "node addresses must sit under"),
        ("dynamic-import", "import importlib\n\n\ndef forward(module, *args, **kwargs):\n"
         "    importlib.import_module('kernels.helper')\n    return module.forward(*args, **kwargs)\n", None,
         None, "dynamic import is unsupported"),
        ("dsl-rebound", "import cutlass.cute as cute\n\n\ndef forward(module, *args, **kwargs):\n"
         "    cute = module\n    cute.compile(module.forward)\n    return module.forward(*args, **kwargs)\n", None,
         None, "dynamic import is unsupported"),
        # Competition tables, targets and modes the catalog does not register.
        ("table-array", None, compete("competition = []"), None, "top-level 'competition' must be a {target, mode} table"),
        ("table-keys", None, compete('[competition]\ntarget = "forward_pass"\nmode = "slot"\nmembers = ["m"]'), None,
         "competition has unknown keys"),
        ("table-no-target", None, compete('[competition]\nmode = "slot"'), None, "competition 'target' must be a string"),
        ("table-int-target", None, compete('[competition]\ntarget = 7\nmode = "slot"'), None,
         "competition 'target' must be a string"),
        ("table-bad-id", None, compete('[competition]\ntarget = "bad id"\nmode = "slot"'), None,
         "competition 'target' must be a simple identifier"),
        ("table-no-mode", None, compete('[competition]\ntarget = "forward_pass"'), None,
         "competition 'mode' must be a string"),
        ("table-int-mode", None, compete('[competition]\ntarget = "forward_pass"\nmode = 7'), None,
         "competition 'mode' must be a string"),
        ("table-mode", None, lambda m: m.replace('"slot"', '"per_slot"'), None,
         "competition 'mode' must be 'slot'"),
        ("unknown-target", None, lambda m: m.replace('"forward_pass"', '"unknown.target"'), None,
         "unknown contribution target 'unknown.target'"),
        ("atomic-mode", None, lambda m: m.replace('"slot"', '"atomic"'), None, "competition 'mode' must be 'slot'"),
        ("cache-node", None, lambda m: m.replace('"model.layers.*.mlp"', '"tree_cache"'), None,
         "node addresses must sit under ('logits_processor', 'model'); manifest declares 'tree_cache'"),
        ("system-request", None, lambda m: m.replace('"forward_pass"', '"sglang.inference.bundle.v1"')
         .replace('"slot"', '"system"'), None, "competition 'mode' must be 'slot'"),
        ("node-and-rootless", None, lambda m: compete("")(m) + node.format("lm_head"), None,
         "proposal 'node-identity-control' has no registered exact target"),
        ("variant-overlap", None, lambda m: m.replace('entry = "forward"', 'entry = "forward"\nvariant = "a"')
         + node.format("model.layers.*.mlp") + 'variant = "b"\n', None, "overlapping capability domains"),
        # Retired and unregistered op features.
        ("override-point", None, lambda m: m + 'base_kernel = "nvfp4_moe"\noverride_point = "epilogue"\n', None,
         "target 'forward_pass' rejects observed features"),
        ("setup", None, lambda m: m + 'setup = "forward"\n', None,
         "target 'forward_pass' rejects observed features"),
        ("op-extension", None, lambda m: m + 'future_knob = "future"\n', None,
         "target 'forward_pass' rejects observed features ('op_extra:future_knob',)"),
        # Python imports outside the selected closure.
        ("relative-missing", lead("from .missing import value"), None, helper, "unresolved relative import"),
        ("relative-star", lead("from . import *"), None, helper, "unresolved relative import"),
        ("partial-names", lead("from kernels import helper, missing"), None, helper, "partially local import"),
        ("partial-module", lead("import kernels.missing"), None, helper, "partially local import"),
        ("partial-from", lead("from kernels.missing import value"), None, helper, "partially local import"),
        ("partial-native", lead("import native_sm103.missing"), declare(), native, "partially local import"),
        ("vendored-dsl", dsl, None, {"cutlass/__init__.py": "VALUE = 1\n", "cutlass/cute.py": "VALUE = 2\n"},
         "dynamic import is unsupported"),
        ("bare-namespace", lead("import kernels"), None, None, "bare local namespace import"),
        ("module-path", None, lambda m: m.replace("kernels/forward.py", "kernels-v2/forward.py"),
         {"kernels-v2/forward.py": _identity("path")}, "python module path has a non-identifier component"),
        # Native names and the CUDA include and builder closures.
        ("native-collision", lead("import native_sm103"), declare(), {**native, "native_sm103.py": "x = 1\n"},
         "import 'native_sm103' is both local Python and declared native"),
        ("native-stems", None, declare("other/native_sm103.cu"), {**native, "other/native_sm103.cu": native[cu]},
         "ambiguous native module stem 'native_sm103'"),
        ("undeclared-header", None, declare(), {**include('#include "helper.cuh"'), "kernels/helper.cuh": header},
         cuda + "includes undeclared local input 'kernels/helper.cuh'"),
        ("dynamic-include", None, declare(), include('#define HEADER "unbound.cuh"\n#include HEADER'),
         cuda + "contains a dynamic include directive"),
        ("system-include", None, declare(), include("#include </tmp/unbound.cuh>"),
         cuda + "has an unsafe system include"),
        ("parent-include", None, declare(), include("#include <../../unbound.cuh>"),
         cuda + "has an unsafe system include"),
        ("escaping-include", None, declare(), include('#include "../unbound.cuh"'),
         cuda + "has an unsafe dependency include"),
        ("include-next", None, declare(), include('#include_next "/tmp/unbound.cuh"'),
         cuda + "contains an unsupported include directive"),
        ("digraph-include", None, declare(), include('%:include "/tmp/unbound.cuh"'),
         cuda + "contains an unsupported include directive"),
        ("spliced-include", None, declare(), include('#inc\\\nlude "/tmp/unbound.cuh"'),
         f"CUDA include in '{cu}' is not a safe relative path"),
        ("cu-includes-cu", None, declare("kernels/other.cu"), {**include('#include "other.cu"'), "kernels/other.cu":
         native[cu]}, cuda + "includes a compilation unit 'kernels/other.cu'"),
        ("builder-only", None, None, {"rebuild.json": native["rebuild.json"]},
         "complete feature evidence selects rebuild:build_cuda_ext without declared CUDA sources"),
        ("header-only", None, lambda m: m + 'cuda_sources = ["kernels/only.cuh"]\n',
         {"kernels/only.cuh": header, "rebuild.json": native["rebuild.json"]},
         "rebuild:build_cuda_ext requires a declared .cu compilation unit"),
    ):
        submit(hotkey, forward, edit, files=files)
        refused[hotkey] = component + reason
    # The native shape intake admits: a declared header, and a comment after its literal include.
    submit("native-ok", lead("import native_sm103"), declare("kernels/helper.cuh"),
           files={**include('#include "helper.cuh" /* declared */'), "kernels/helper.cuh": header})
    # Installed libraries may JIT declared CUDA inside the worker without a separate prebuild.
    submit("jit-header", _identity("jit-header"), lambda m: m + 'cuda_sources = ["kernels/only.cuh"]\n',
           files={"kernels/only.cuh": header})
    reference_copy = (example / "kernels" / "forward.py").read_text()
    submit("reference-copy", reference_copy)
    refused["reference-copy"] = "copy_of:validator_reference:miner_node_identity"
    for hotkey, url in (("garbage", None), ("file-url", "file:///etc/passwd"), ("plain-http", "http://x.example/a")):
        data = "not a payload" if url is None else json.dumps({"v": 1, "h": ok_hash, "u": url}, separators=(",", ":"))
        reveals[hotkey], refused[hotkey] = ((e2e.REVEAL_BLOCK, data),), "invalid_payload"
    later = submit("reformatted", '"""Reworded."""\n\n\ndef forward(module, *args, **kwargs):\n'
                                  "    # A comment.\n    label = 'ok'\n\n    return module.forward(*args, **kwargs)\n")
    reveals["reformatted"] = (e2e.reveal("reformatted", *later, origin, block=e2e.REVEAL_BLOCK + 1),)
    alone = lambda m: compete("")(m).split("[[ops]]")[0] + own  # noqa: E731  no kernel at all
    submit("weights-ok", None, alone, files=tensors("norm.weight", "head.weight"))
    reordered = submit("weights-reordered", None, alone, files=tensors("head.weight", "norm.weight"))
    reveals["weights-reordered"] = (e2e.reveal("weights-reordered", *reordered, origin, block=e2e.REVEAL_BLOCK + 1),)

    state = e2e.chain(root, reveals, tuple(reveals))
    assert _drain(root, state, origin, monkeypatch) == 10  # seventy-four fetched, one cohort of eight per pass
    rows = _rows(root)
    refused["reformatted"] = f"copy_of:{rows['miner-ok'].reservation_id}"
    refused["weights-reordered"] = f"copy_of:{rows['weights-ok'].reservation_id}"
    assert {hotkey for hotkey, row in rows.items() if row.status == "published"} == {
        "miner-ok", "dsl-compile", "native-ok", "jit-header", "weights-ok"}
    for hotkey, reason in refused.items():
        assert (rows[hotkey].status, rows[hotkey].reason[:len(reason)]) == ("failed", reason), hotkey
    assert e2e.intake(root, state, origin, monkeypatch) == []  # terminal rows are never fetched again


def test_scan_refuses_egress_exec_escape_and_undeclared_artifacts(tmp_path):
    root = e2e.private(tmp_path / "scan")
    for name, forward, extra, violation in (
        ("egress", "import socket\n\n\ndef forward(module, *args, **kwargs):\n"
         "    socket.create_connection(('x.example', 80))\n    return module.forward(*args, **kwargs)\n",
         None, "banned import 'socket'"),
        ("exec", "import os\n\n\ndef forward(module, *args, **kwargs):\n    os.system('id')\n"
         "    return module.forward(*args, **kwargs)\n", None, "banned call .system()"),
        ("escape", "def forward(module, *args, **kwargs):\n    getattr(__builtins__, 'ev' + 'al')('1')\n"
         "    return module.forward(*args, **kwargs)\n", None, "dynamic getattr() with a non-literal attribute"),
        ("cuda", None, ("extra.cu", b"__global__ void k() {}\n"), "not declared in manifest cuda_sources"),
        ("binary", None, ("fast.so", b"\x7fELF"), "binary/artifact file not allowed in a bundle (.so)"),
    ):
        bundle = e2e.miner_bundle(root, name, forward)
        if extra is not None:
            (bundle / "kernels" / extra[0]).write_bytes(extra[1])
        done = subprocess.run([sys.executable, "-m", "goldsplit.cli", "scan", str(bundle)], cwd=e2e.REPO,
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 2 and "[VIOLATIONS]" in done.stdout and violation in done.stdout, done.stdout
    declared = e2e.miner_bundle(root, "declared-cuda")
    (declared / "kernels" / "extra.cu").write_bytes(b"__global__ void k() {}\n")
    manifest = declared / "manifest.toml"
    manifest.write_text(manifest.read_text() + 'cuda_sources = ["kernels/extra.cu"]\n')
    controls = [path.parent for path in sorted((e2e.REPO / "examples").glob("*/manifest.toml"))]
    for bundle in (declared, *controls):  # the sanctioned CUDA tier and every public control scan clean
        assert "[VIOLATIONS]" not in e2e.run("goldsplit.cli", "scan", str(bundle))


def test_chain_submit_and_one_evaluated_submission_per_hotkey_guard(tmp_path, monkeypatch):
    root, key = e2e.deployment_root(tmp_path, "spam-guard-intake", monkeypatch)
    miners = ("miner-one", "miner-peer")
    state = e2e.chain(root, {}, miners, owner="subnet-owner-coldkey")
    origin = {}

    def submit(bundle, hotkey, url, *flags):
        return subprocess.run([sys.executable, "-m", "goldsplit.cli", "chain-submit", str(bundle), "--url", url,
                               "--netuid", str(e2e.NETUID), "--network", str(state), "--wallet", "miner",
                               "--hotkey", hotkey, *flags],
                              cwd=e2e.REPO, env=e2e.chain_env(), capture_output=True, text=True, timeout=300)

    for tag, hotkey in (("first", "miner-one"), ("second", "miner-one"), ("peer", "miner-peer")):
        bundle = e2e.miner_bundle(root, tag, _identity(tag))
        content_hash, archive = e2e.package(bundle, key)
        url = f"https://{tag}.example/{content_hash}.sealed"
        origin[url] = archive
        done = submit(bundle, hotkey, url)
        assert done.returncode == 0 and "set_reveal_commitment submitted=True" in done.stdout, done.stdout + done.stderr
    done = submit(bundle, "miner-peer", url.replace("https://", "http://"), "--dry-run")
    assert done.returncode == 2 and "REFUSED before signing" in done.stdout and "url must be canonical" in done.stdout
    assert submit(bundle, "miner-peer", url + "/" + "x" * 1100, "--dry-run").returncode == 2  # over payload cap

    assert _drain(root, state, origin, monkeypatch) == 0  # timelocks still closed
    advance(state, e2e.HEAD + 10)
    assert _drain(root, state, origin, monkeypatch) == 1
    with FinalizedIntakeStore(root / "validator" / "intake.sqlite3", scope=e2e.scope(root)) as store:
        by_hotkey = {}
        for row in store.all():
            by_hotkey.setdefault(row.arrival.hotkey, []).append(row)
    assert len(by_hotkey["miner-one"]) == 2
    first_row, blocked_row = by_hotkey["miner-one"]
    assert first_row.status == "published" and first_row.arrival.block == e2e.HEAD + 10
    assert (blocked_row.status, blocked_row.decision, blocked_row.reason) == (
        "failed", "", "hotkey_already_evaluated",
    )
    assert len(by_hotkey["miner-peer"]) == 1 and by_hotkey["miner-peer"][0].status == "published"


def test_claim_parks_a_closed_target_and_replays_a_duplicate_fail(tmp_path, monkeypatch, supervisors):
    root, key = e2e.deployment_root(tmp_path, "hostile-claim", monkeypatch)
    origin = {}
    fail_hash, fail = e2e.package(e2e.miner_bundle(root, "miner-fail", _identity("fail")), key)
    cache_hash, cache_archive = e2e.package(e2e.cache_bundle(root, "miner-cache"), key)
    state = e2e.chain(root, {
        "miner-fail": (e2e.reveal("miner-fail", fail_hash, fail, origin),
                       e2e.reveal("miner-fail", fail_hash, fail, origin, block=e2e.REVEAL_BLOCK + 1)),
        "miner-cache": (e2e.reveal("miner-cache", cache_hash, cache_archive, origin),),
    }, ("miner-fail", "miner-cache"))
    assert _drain(root, state, origin, monkeypatch, policy=IntakePolicy(max_evaluated_per_hotkey=2)) == 1
    assert {row.status for row in _rows(root).values()} == {"published"}

    materialized, ready_path, ready = e2e.commission(root, e2e.PROFILES["h100-tp1"])
    sealed = e2e.seal_authority(root, materialized, ready_path, ready)
    # The prompt registers forward_pass only.
    assert sealed.manifest["closed_targets"] == ["engine", "engine_files", "engine_weights", "prefix_cache"]
    heartbeat = e2e.private(root / "spool" / "state") / "heartbeat.json"
    with _dispatcher_heartbeat(sealed.registration, heartbeat, lambda: None):
        supervisor = supervisors(root)
        supervisor.until(e2e.waiting)
        (carrier,) = e2e.carriers(root)
        first = pod_answer(root, sealed, carrier, QualificationDecision.FAIL)
        supervisor.until(lambda status: status["phase"] == "idle")
        assert supervisor.stop(signal.SIGTERM) == 0
    assert e2e.carriers(root) == [carrier]  # the resubmission never reached the pod

    with FinalizedIntakeStore(root / "validator" / "intake.sqlite3", sealed.policy,
                              scope=sealed.scope) as store:
        rows = {(row.arrival.hotkey, row.arrival.block): row for row in store.all()}
        attempts = {name: store.qualification_attempts(row.reservation_id) for name, row in rows.items()}
    original, again = rows["miner-fail", e2e.REVEAL_BLOCK], rows["miner-fail", e2e.REVEAL_BLOCK + 1]
    parked = rows["miner-cache", e2e.REVEAL_BLOCK]
    assert original.reservation_id == first and (original.status, original.decision) == ("failed", "FAIL")
    assert (again.status, again.decision) == ("failed", "FAIL")
    assert again.reason == f"duplicate_of:{first[:16]}:{original.reason}"
    assert (parked.status, parked.decision, parked.reason) == ("expired", "NO_DECISION",
                                                               "target_unavailable:prefix_cache")
    assert attempts == {("miner-fail", e2e.REVEAL_BLOCK): 1, ("miner-fail", e2e.REVEAL_BLOCK + 1): 0,
                        ("miner-cache", e2e.REVEAL_BLOCK): 0}
