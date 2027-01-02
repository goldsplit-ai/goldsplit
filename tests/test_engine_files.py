"""The engine_files target: what an entry may hold, what it is laid over, and when it is somebody else's work."""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from goldsplit.bundle_hash import content_hash
from goldsplit.chain.fetch import MAX_INSPECTABLE_FILE_BYTES
from goldsplit.chain.intake import FinalizedIntakeStore
from goldsplit.engine_files import (
    EngineFilesError, MAX_FILES, export_base, merge_tree, read_entry, serve_document, tree_digest,
)
from goldsplit.engine_tree import EngineTreeError, inspect_contribution, materialize_engine_tree
from goldsplit.stack_manifest import ProposalContributionRef
from goldsplit.target_catalog import default_target_catalog
from tests.support import e2e
from tests.test_settlement import _context, _h, _stack
from tests.test_validator_second_target import _crown

supervisors = pytest.fixture(e2e.supervisor_processes, name="supervisors")
MANIFEST =('bundle_id = "{}"\nabi_version = "goldsplit-op-abi-v0"\n\n'
            '[competition]\ntarget = "engine_files"\nmode = "slot"\narena = "engine-files"\n')
SCHEDULER, KERNEL = "sglang/srt/managers/scheduler.py", "sglang/kernels/mlp.cuh"
CODE = {SCHEDULER: 'class Scheduler:\n    """Runs batches."""\n\n    def order(self, waiting):\n        return waiting\n',
        KERNEL: "// Two at a time.\n#define WIDTH 2\n"}
BOTH = {"role": "both", "gpus": [1, 0], "args": {"tp_size": 2, "mem_fraction_static": 0.8}, "env": {"NCCL_DEBUG": "WARN"}}
PREFILL, DECODE = ({"role": role, "gpus": [gpu], "args": {}, "env": {}} for role, gpu in (("prefill", 0), ("decode", 1)))


def _entry(root: Path, files=CODE, serve: object = None, manifest: str = MANIFEST) -> Path:
    """An entry folder; ``serve`` is written as JSON unless it is already bytes."""

    if serve is not None:
        files = {**files, "serve.json": serve if isinstance(serve, bytes) else json.dumps(serve).encode()}
    for name, data in {**files, "manifest.toml": manifest.format(root.name)}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data if isinstance(data, bytes) else data.encode())
    return root


def _serve(*servers, router=None) -> dict:
    return {"servers": list(servers), "router": router or {}}


def _base(root: Path) -> Path:
    """An installed package with a linked header and bytecode that nothing checks against its source."""

    for name, data in (("version.py", b"v = 1\n"), ("srt/managers/scheduler.py", b"stock = True\n"),
                       ("srt/managers/__pycache__/scheduler.cpython-312.pyc", b"\x00stock"),
                       ("kernels/shared.cuh", b"#define WIDTH 1\n")):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    (root / "kernels" / "mlp.cuh").symlink_to("shared.cuh")
    (root / "linked").symlink_to("srt")
    return root


def test_one_digest_names_an_entry_from_the_miners_folder_to_the_merged_engine(tmp_path):
    entry_root = _entry(tmp_path / "entry", serve=_serve(BOTH))
    assert "[clean] 2 files" in e2e.run("goldsplit.cli", "verify", str(entry_root))
    entry, catalog = read_entry(entry_root, gpus=2), default_target_catalog()
    assert [path for path, *_ in entry.files] == [KERNEL, SCHEDULER]
    assert serve_document(entry.serve, entry.router) == (
        b'{"router":{},"servers":[{"args":{"mem_fraction_static":0.8,"tp_size":2},"env":{"NCCL_DEBUG":"WARN"},'
        b'"gpus":[1,0],"role":"both"}]}')
    seen = inspect_contribution(entry_root, catalog=catalog)
    ref = ProposalContributionRef(seen.target_id, seen.target_spec_digest, content_hash(entry_root),
                                  seen.selected_payload_digest, _h("attribution"))
    assembled = {"context": _context(catalog), "catalog": catalog,
                 "resolver": {("proposal", ref.artifact_digest): entry_root}}
    tree = materialize_engine_tree(_stack(catalog, {"engine_files": ref}), destination=tmp_path / "tree", **assembled)
    assert read_entry(tree.root, gpus=2) == entry and entry.digest == ref.selected_payload_digest
    other = ProposalContributionRef("engine", catalog.target_spec_digest("engine"), _h("a"), _h("b"), _h("c"))
    with pytest.raises(EngineTreeError, match="is the whole engine and cannot share a stack"):
        materialize_engine_tree(_stack(catalog, {"engine_files": ref, "engine": other}),
                                destination=tmp_path / "mixed", **assembled)

    base = _base(tmp_path / "base")
    stock = tree_digest(base)
    control = read_entry(_entry(tmp_path / "control", {}), gpus=2)
    merge_tree(base, tmp_path / "control", control, tmp_path / "stock" / "sglang")
    merged = tmp_path / "merged" / "sglang"
    merge_tree(base, tree.root, entry, merged)
    assert tree_digest(tmp_path / "stock" / "sglang") == stock != tree_digest(merged)
    for name, data in CODE.items():
        served = merged.parent / name
        assert served.read_text() == data and not served.is_symlink() and stat.S_IMODE(served.stat().st_mode) == 0o644
    assert (merged / "kernels/shared.cuh").read_text() == "#define WIDTH 1\n"  # the link was replaced, not followed
    assert not list(merged.rglob("*.pyc")) and tree_digest(base) == stock and len(list(base.rglob("*.pyc"))) == 1
    with pytest.raises(FileExistsError):
        merge_tree(base, tree.root, entry, merged)
    for name in ("sglang/version.py/x.py", "sglang/linked/x.py", "sglang/srt/managers"):
        clash = _entry(tmp_path / f"clash{name.count('/')}{name[7]}", {name: "x = 1\n"})
        with pytest.raises(EngineFilesError, match="installed package"):
            merge_tree(base, clash, read_entry(clash, gpus=2), tmp_path / "refused" / "sglang")
    assert not (tmp_path / "refused" / "sglang").exists() and tree_digest(base) == stock


def _file(name, data=b"x = 1\n"):
    return lambda root: _entry(root, {name: data})


def _served(*servers, router=None):
    return lambda root: _entry(root, serve=_serve(*servers, router=router))


def _link(root):
    (_entry(root) / "sglang" / "more").symlink_to(root / "sglang" / "srt")


@pytest.mark.parametrize("build, reason", [
    # The folder.
    (lambda root: (_entry(root) / "manifest.toml").unlink(), "manifest.toml not found"),
    (lambda root: _entry(root, manifest=MANIFEST + '\n[[ops]]\nslot = "model"\n'), r"takes no \[\[ops\]\]"),
    (lambda root: _entry(root, {"kernels/forward.py": "x = 1\n"}, manifest=(
        e2e.REPO / "examples/miner_node_identity/manifest.toml").read_text()), "does not name the target 'engine_files'"),
    (_file("README.md"), "README.md: an entry holds manifest.toml, serve.json and files under sglang/"),
    (_file("sglang/a.so", b"\x7fELF\xff"), "sglang/a.so is not UTF-8 text"),
    (_file("sglang/a.txt", b"a\0b"), "sglang/a.txt is not text"),
    (_file("sglang/__pycache__/a.cpython-312.pyc"), "holds no links, devices, __pycache__"),
    (_file("sglang/._a.py"), "holds no links, devices, __pycache__"),
    (_link, "sglang/more: an entry holds no links"),
    (_file("sglang/$a.py"), "path component is unsafe"),
    (_file("sglang/a.py", b"#" * (MAX_INSPECTABLE_FILE_BYTES + 1)), "no file over 8 MiB"),
    (lambda root: _entry(root, {f"sglang/{n}.py": b"#" * (7 << 20) for n in range(5)}), "at most 2000 files and 32 MiB"),
    (lambda root: _entry(root, {f"sglang/{n}.py": b"" for n in range(MAX_FILES + 1)}), "at most 2000 files and 32 MiB"),
    # How it is served.
    (lambda root: _entry(root, serve=b"{"), "serve.json is not JSON"),
    (lambda root: _entry(root, serve=b'{"servers": [], "servers": [], "router": {}}'), "duplicate key 'servers'"),
    (lambda root: _entry(root, serve={"servers": [BOTH]}), r"missing=\('router',\)"),
    (_served({**BOTH, "port": 1}), r"server 0 fields mismatch: missing=\(\), extra=\('port',\)"),
    (lambda root: _entry(root, serve={"servers": {}, "router": {}}), "servers must be a list"),
    (_served(), "needs only 'both' servers, or at least one 'prefill' and one 'decode'"),
    (_served(PREFILL), "needs only 'both' servers"),
    (_served({**BOTH, "gpus": [0]}, DECODE), "needs only 'both' servers"),
    (_served({**BOTH, "role": "draft"}), "role must be 'both', 'prefill' or 'decode'"),
    *((_served({**BOTH, "gpus": gpus}), "gpus must list one or more of the lane's GPUs, 0 to 1")
      for gpus in ([], [2], [-1], [True], 0)),
    (_served({**BOTH, "gpus": [0, 0]}), "gives a GPU out twice"),
    (_served(PREFILL, {**DECODE, "gpus": [0]}), "gives a GPU out twice"),
    (_served({**BOTH, "args": []}), "server 0 args must be an object"),
    (_served({**BOTH, "args": {"tp-size": 2}}), "'tp-size', which is not a Python name"),
    *((_served({**BOTH, "args": {name: "x"}}), f"server 0 args may not set '{name}'") for name in (
        "model", "model_path", "tokenizer_path", "revision", "load_format", "trust_remote_code", "random_seed",
        "speculative_draft_model", "speculative_draft_model_path", "host", "port", "api_key", "admin_api_key",
        "served_model_name")),
    *((_served({**BOTH, "env": {name: "x"}}), f"server 0 env may not set '{name}'") for name in (
        "GOLDSPLIT_SEEDED_SAMPLING", "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "PYTHONPATH", "PYTHONHOME",
        "PYTHONSTARTUP", "CUDA_VISIBLE_DEVICES")),
    (_served({**BOTH, "env": {"NCCL_DEBUG": 1}}), "env values must be strings"),
    (_served({**BOTH, "args": {"mem_fraction_static": float("nan")}}), "a value JSON cannot carry"),
    (_served(BOTH, router={"policy": "random"}), "one server runs without a router"),
    (_served(PREFILL, DECODE, router={"port": 1}), "router may not set 'port'"),
])
def test_an_entry_is_refused_for_what_it_may_not_hold(tmp_path, build, reason):
    build(tmp_path / "entry")
    with pytest.raises(EngineFilesError, match=reason):
        read_entry(tmp_path / "entry", gpus=2)


def test_intake_publishes_new_code_and_refuses_a_winners_files_reworded_or_resettled(tmp_path, monkeypatch):
    root, key = e2e.deployment_root(tmp_path, "engine-files", monkeypatch)
    split, reworded = _serve(PREFILL, DECODE, router={"policy": "round_robin"}), {
        SCHEDULER: '# Mine.\nclass Scheduler:\n    """Reworded."""\n    def order(self, waiting):\n\n        return (waiting)\n',
        KERNEL: "/* Reworded. */\n#define   WIDTH 2\n"}
    entries = {
        "first": (CODE, split), "same": (CODE, split), "reworded": (reworded, json.dumps(split, indent=2).encode()),
        "changed": ({**CODE, KERNEL: "#define WIDTH 4\n"}, split), "added": ({**CODE, "sglang/new.py": "x = 1\n"}, split),
        "resettled": (CODE, _serve(BOTH)), "broken": ({"sglang/srt/broken.py": "def (:\n"}, None),
        "binary": ({"sglang/a.so": b"\x7fELF\xff"}, None)}
    origin, reveals = {}, {}
    for block, (hotkey, (files, serve)) in enumerate(entries.items(), e2e.REVEAL_BLOCK - len(entries)):
        packed = e2e.package(_entry(root / "miners" / hotkey, files, serve), key)
        reveals[hotkey] = (e2e.reveal(hotkey, *packed, origin, block=block),)
    e2e.intake(root, e2e.chain(root, reveals, tuple(reveals)), origin, monkeypatch)
    with FinalizedIntakeStore(root / "validator" / "intake.sqlite3", scope=e2e.scope(root)) as store:
        rows = {row.arrival.hotkey: row for row in store.all()}
    copy = f"copy_of:{rows['first'].reservation_id}"
    assert {hotkey: (row.status, row.reason) for hotkey, row in rows.items()} == {
        **{hotkey: ("published", "") for hotkey in ("first", "changed", "added", "broken")},
        **{hotkey: ("failed", copy) for hotkey in ("same", "reworded", "resettled")},
        "binary": ("failed", "manifest:submission is not a registered component: sglang/a.so is not UTF-8 text")}
    first = rows["first"]
    assert (first.target_id, first.target_members) == ("engine_files", ("engine_files",))
    assert read_entry(Path(first.publication_root), gpus=2) == read_entry(root / "miners" / "first", gpus=2)


def test_an_arena_open_to_entries_crowns_one_and_then_the_one_built_on_it(tmp_path, monkeypatch, supervisors):
    root, key = e2e.deployment_root(tmp_path, "engine-files", monkeypatch)
    origin, reveals = {}, {}
    for hotkey, files, block in (("first", CODE, 90), ("second", {**CODE, "sglang/new.py": "x = 1\n"}, 105)):
        packed = e2e.package(_entry(root / "miners" / hotkey, files), key)
        reveals[hotkey] = (e2e.reveal(hotkey, *packed, origin, block=block),)
    state = e2e.chain(root, reveals, tuple(reveals))
    materialized, ready_path, ready = e2e.commission(root, e2e.PROFILES["h100-tp1"], ("engine_files",))
    sealed = e2e.seal_authority(root, materialized, ready_path, ready)
    assert sealed.manifest["closed_targets"] == ["engine", "engine_weights", "forward_pass", "prefix_cache"]
    for head, speedup, winner in ((100, "1.06", "first"), (110, "1.1", "second")):
        stack = _crown(root, state, origin, monkeypatch, supervisors, sealed, head, speedup)
        assert stack == {"engine_files": winner}


def test_the_new_target_moves_no_other_targets_identity():
    catalog = default_target_catalog()
    assert {target: catalog.target_spec_digest(target) for target in (
        "engine", "engine_weights", "forward_pass", "prefix_cache")} == {
        "engine": "90ad33b9c78cb84a90306657e3156610261662195fc6db62e8d476a7df530d5a",
        "engine_weights": "ef7b1bb8681d0cc0055d62951a374dfeb538dd6f57999c650f506395b584347c",
        "forward_pass": "87292fe3b0044f42c80a2ff7a3675e19d1761f6dbe1321143f7310bcb3a2d9f9",
        "prefix_cache": "c84575ecc0ee27bbeee5f070138ccdd4b6410fc5eaecec72a9b3cfb06bf74df3"}
    seen = inspect_contribution(e2e.REPO / "examples" / "miner_node_identity", catalog=catalog)
    assert (seen.selected_payload_digest, seen.selected_delta_digest) == (
        "e99956709f97c5f1cd18384ce8ed55943f14e6b80434aaf5a3f7db6cd98d5c89",
        "41f82053c75625edc13583a4e43a98d894e7062c19baec2c38208c6b03896ca4")


def test_the_base_leaves_its_image_once_and_only_whole(tmp_path):
    package, calls = _base(tmp_path / "image" / "sglang"), tmp_path / "calls"
    (package / "__init__.py").write_text("raise SystemExit('imported')\n")
    docker = tmp_path / "docker"  # runs the program on this machine's Python, with the image's package on its path
    docker.write_text(f"#!{sys.executable}\nimport os, sys\nopen({str(calls)!r}, 'a').write(' '.join(sys.argv[1:10]) + '\\n')\n"
                      f"os.environ['PYTHONPATH'] = {str(package.parent)!r}\n"
                      "os.execv(sys.executable, [sys.executable, '-c', sys.argv[-1]])\n")
    docker.chmod(0o755)
    base = tmp_path / "bases" / "one"
    (tmp_path / "bases" / ".one.killed").mkdir(parents=True)  # what an export leaves when the controller is killed in it
    for _ in range(2):
        assert export_base(str(docker), "sha256:one", base) == os.path.realpath(package)
    assert tree_digest(base) == tree_digest(package)
    assert calls.read_text() == ("run --rm --pull=never --network=none --log-driver=none --entrypoint=/usr/bin/python3.12 sha256:one -I -c\n")
    with pytest.raises(RuntimeError, match="was copied out of image sha256:one, not sha256:two"):
        export_base(str(docker), "sha256:two", base)
    (package / "__init__.py").unlink()
    package.rename(tmp_path / "image" / "other")
    with pytest.raises(RuntimeError, match="cannot copy sglang out of image sha256:two"):
        export_base(str(docker), "sha256:two", tmp_path / "bases" / "two")
    assert sorted(path.name for path in base.parent.iterdir()) == ["one", "one.json"]
