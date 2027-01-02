"""Render one arena's commissioning operator from the tracked templates and its operator.json.

The templates are the bytes that commissioned the Muse Spark pair (operator r26, derived from the
DeepSeek-V4.1-Flash operator r25) with every arena-specific value lifted into an ``@NAME@``
placeholder, so a new arena is one ``operator.json`` under ``examples/arena_inputs/<arena>/`` and
one render, and the diff between two arenas' rendered operators is exactly their parameter
difference. The output is the task-directory layout the validator VM launches from:
``operator/`` and ``cpu-operator-<slug>.tar`` (the scripts the pod and the VM run), ``inputs/``
and ``retained-bootstrap-inputs-<slug>.tar`` (the commission inputs extracted into the pod's
shared root), the rendered ``launch_stage.py``, a copy of ``launch_node.py``, and a receipt that
digests every template, retained input and output.

The deployment-owned sealed inputs are not templates and are never fabricated here: the packet
(the fixed qualification capabilities, the finalize step, the adapter and the
sealed prompt authority), the model provision receipt and the pod transport are read from the
``--retained-inputs`` directory and copied by digest; only the packet's replay load (one session
count, or a list of them for a multi-load arena), its per-load decode floors, scored windows and audit
controls are rewritten to the arena's values. With --crown-db the renderer also includes the
settled publication and the measured quality loss from the matching PASS.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).resolve().with_name("templates")
SCHEMA = "goldsplit-arena-operator-v1"
PLACEHOLDER = re.compile(r"@([A-Z][A-Z0-9_]*)@")
KEYS = {"schema", "arena_id", "slug", "model_profile_key", "tensor_parallel_size", "replay_load",
        "tokens_per_prompt", "tokenizer_asset", "model_in_ram", "owner", "audit_control_delta_digests", "node"}
# decode_floors: per-user decode floor per load (tok/s keyed by session count), required with several loads;
# replay_windows: the scored windows per load, replacing the packet's; audit_row_floor_ppm: the node audit's
# sealed per-row floor, absent at the 2% default; load_margin: the per-load regression margin, off when absent;
# replay_warm_windows: the untimed windows before the scored ones (0-2), replacing the packet's; steady_span: score
# each load until active sessions fall below this share of it, sealed with decode_floors; bar_futility: true ends a
# stage whose first lifetime reads more than the packet's futility margin below the payment bar;
# pause_order: true releases replay turns in the order of the trace's recorded pauses, absent for arrival on completion;
# audit_sample_rate_ppm / audit_max_new_tokens: eager Audit A call share (default 1e6) and token cap (default 2);
# cold_span: true starts each load's steady span at the host's cold-round release, sealed with steady_span;
# quality_every_load: true draws the quality controls from every load's first window, not only the top load's;
# pause_load: true lets the requests in flight follow the trace's recorded pauses around each load (with pause_order);
# target: the one target the prompt authority registers, engine_weights where entries may carry weights, engine_files
# where they replace SGLang's own files, else absent.
OPTIONAL_KEYS = {"decode_floors", "decode_p10_floors", "replay_windows", "audit_row_floor_ppm", "load_margin",
                 "replay_warm_windows", "steady_span", "quality", "speed_policy_version", "bar_futility",
                 "pause_order", "audit_sample_rate_ppm", "audit_max_new_tokens", "cold_span", "quality_every_load",
                 "flush_each_load", "load_sessions", "feedback_turns", "itl_bound_s", "api_prices",
                 "service_contract", "temperature", "pause_load", "replay_max_work_seconds", "target", "drain_ratio",
                 "seed_turns", "speed_bar"}
# speed_bar: the per-user speed the loads are scored at and the limits that hold with it, with seed_turns, replacing
# the decode floors; seed_turns: true makes every session's first turn an untimed one-token seed.
SPEED_BAR = ("bar_tps", "bar_reply_tokens", "bar_wait_s", "bar_p10_share")
# architecture and topology_class: the GPU's sm target and NVLink class the deployment profile seals (sm103 and
# nvlink-sxm6 on the B300 pods, sm90 and nvlink-sxm5 on H200).
NODE_KEYS = {"name", "scheduler_starts", "helper_starts", "client_cpus", "architecture", "topology_class"}
# engine_cpus: an engine's first GPU -> [DP controller vCPU, frontend vCPU] (oci_cpuset.canonical_cpu_roles).
# lifetime_memory_gib, init_timeout_seconds, batch_timeout_seconds: the sealed OCI runtime capacity of one engine
# lifetime (the host KV tier is pinned inside its memory; a boot or one request that outlasts the 1,800 s defaults).
RUNTIME_LIMITS = {"lifetime_memory_gib": "memory_bytes", "init_timeout_seconds": "init_timeout_seconds",
                  "batch_timeout_seconds": "batch_timeout_seconds"}
OPTIONAL_NODE_KEYS = {"engine_cpus", *RUNTIME_LIMITS}
PACKET = ("goldsplit_b300_qualification_adapter.py", "finalize-authority.py",
          "prompt-authority.current.json", "qualification_capabilities.py")
# The cpu-operator archive: commission_worker, prepare_worker and runtime_uid_preflight run on the pod;
# connect_worker, prepare_cpu_pair and worker_runtime run on the validator VM;
# runtime_service is installed beside the pod transport.
OPERATOR = {
    "commission_worker.py.tmpl": "commission_worker.py",
    "connect_worker.py.tmpl": "connect_worker.py",
    "prepare_cpu_pair.py.tmpl": "prepare_cpu_pair_{slug}.py",
    "prepare_worker.py.tmpl": "prepare_worker.py",
    "runtime_service.py": "runtime_service.py",
    "runtime_uid_preflight.py": "runtime_uid_preflight.py",
    "twin.sh.tmpl": "twin_{slug}.sh",
    "worker_runtime.py.tmpl": "worker_runtime.py",
}
# The retained bootstrap inputs archive, extracted into the pod's shared root by launch_stage.
INPUTS = {
    "commission_pair.sh.tmpl": "commission-inputs/commission_pair_{slug}.sh",
    "fill_deployment.py.tmpl": "commission-inputs/fill_deployment_{slug}.py",
    "req.py": "commission-inputs/req_{slug}.py",
    "deployment.json.tmpl": "inputs/deployment.json",
    "check_runtime_paths.py": "check_runtime_paths.py",
    "preflight_replay_tokenizer.py": "preflight_replay_tokenizer.py",
}
# Member modes of the retained inputs archive, as the commissioned archives carry them.
MODES = {"commission-inputs/commission_pair_{slug}.sh": 0o700, "inputs/deployment.json": 0o400,
         "inputs/pod-remote-worker-service.py": 0o400,
         "commission-inputs/packet/prompt-authority.current.json": 0o400,
         "commission-inputs/packet/qualification_capabilities.py": 0o400}
RECEIPT_MODE = 0o444


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_operator(path: Path) -> dict:
    """Read and shape-check one arena's operator.json; policy stays with the owner."""
    operator = json.loads(path.read_bytes())
    if set(operator) - OPTIONAL_KEYS != KEYS or operator["schema"] != SCHEMA:
        raise SystemExit(f"{path}: expected keys {sorted(KEYS)}, optionally {sorted(OPTIONAL_KEYS)}, and schema {SCHEMA}")
    if set(operator["node"]) - OPTIONAL_NODE_KEYS != NODE_KEYS:
        raise SystemExit(f"{path}: node needs {sorted(NODE_KEYS)}, optionally {sorted(OPTIONAL_NODE_KEYS)}")
    if not re.fullmatch(r"[a-z0-9]+", operator["slug"]):
        raise SystemExit(f"{path}: slug must be lowercase letters and digits")
    width, loads = operator["tensor_parallel_size"], operator["replay_load"]
    loads = loads if isinstance(loads, list) else [loads]
    if not all(type(value) is int and value > 0
               for value in (width, operator["tokens_per_prompt"], operator.get("replay_windows", 1),
                             operator.get("replay_max_work_seconds", 1),
                             *(operator["node"].get(key, 1) for key in RUNTIME_LIMITS), *loads)
               ) or loads != sorted(set(loads)):
        raise SystemExit(f"{path}: tensor_parallel_size, tokens_per_prompt, replay_windows, replay_max_work_seconds, "
                         f"node.{', node.'.join(RUNTIME_LIMITS)} and the ascending replay_load (one session count or a "
                         "list) are positive integers")
    if "replay_max_work_seconds" in operator and operator["replay_max_work_seconds"] > 7200:
        raise SystemExit(f"{path}: replay_max_work_seconds is at most 7200")
    bar = operator.get("speed_bar", {})
    if bar and (set(bar) != set(SPEED_BAR) or operator.get("seed_turns") is not True or "steady_span" not in operator
                or not all(re.fullmatch(r"0\.[0-9]*[1-9]|[1-9][0-9]*(\.[0-9]*[1-9])?", str(value)) for value in bar.values())
                or operator.keys() & {"decode_floors", "decode_p10_floors", "cold_span", "load_margin"}):
        raise SystemExit(f"{path}: speed_bar carries {', '.join(SPEED_BAR)}, sealed with seed_turns and steady_span and no floors")
    floors = operator.get("decode_floors", {}) or ({str(load): "1" for load in loads} if bar else {})
    if not floors and operator.keys() & {"decode_p10_floors", "itl_bound_s", "api_prices"}:
        raise SystemExit(f"{path}: pricing and latency controls require decode_floors")
    if (sorted(floors) != (sorted(map(str, loads)) if floors or len(loads) > 1 else [])
            or not all(re.fullmatch(r"[1-9][0-9]*(\.[0-9]*[1-9])?", value) for value in floors.values())):
        raise SystemExit(f"{path}: decode_floors maps every replay load to a canonical decimal tok/s floor")
    if operator.get("replay_warm_windows", 0) not in (0, 1, 2) or type(operator.get("replay_warm_windows", 0)) is not int:
        raise SystemExit(f"{path}: replay_warm_windows is 0, 1 or 2")
    if "load_margin" in operator and (not floors or not re.fullmatch(r"0\.[0-9]*[1-9]", operator["load_margin"])):
        raise SystemExit(f"{path}: load_margin is a canonical decimal in (0, 1), sealed with decode_floors")
    if "steady_span" in operator and (not floors or not re.fullmatch(r"0\.[0-9]*[1-9]", operator["steady_span"])):
        raise SystemExit(f"{path}: steady_span is a canonical decimal in (0, 1), sealed with decode_floors")
    if "bar_futility" in operator and (not floors or operator["bar_futility"] is not True):
        raise SystemExit(f"{path}: bar_futility is true, sealed with decode_floors")
    if "cold_span" in operator and ("steady_span" not in operator or operator["cold_span"] is not True):
        raise SystemExit(f"{path}: cold_span is true, sealed with steady_span")
    if "drain_ratio" in operator and (
        not operator.get("cold_span") or operator.get("replay_warm_windows") != 0
        or operator.get("replay_windows") != 1 or type(operator["drain_ratio"]) is not str
        or not re.fullmatch(r"1|0\.[0-9]*[1-9]", operator["drain_ratio"])
        or operator.get("api_prices", {}).get("input_per_m") != "0"
    ):
        raise SystemExit(f"{path}: drain_ratio requires one cold output-only pass and a floor in (0, 1]")
    for flag in ("quality_every_load", "flush_each_load", "feedback_turns", "pause_load", "seed_turns"):
        if flag in operator and operator[flag] is not True:
            raise SystemExit(f"{path}: {flag} is true when present")
    if "load_sessions" in operator:
        ls = operator["load_sessions"]
        if type(ls) is not dict or sorted(ls) != sorted(map(str, loads)) or any(
            type(v) is not int or v < int(k) for k, v in ls.items()
        ):
            raise SystemExit(f"{path}: load_sessions maps every replay load to resident sessions >= load")
    if "pause_load" in operator and (
            "pause_order" not in operator or "load_sessions" not in operator
            or any(sessions <= int(load) for load, sessions in operator["load_sessions"].items())):
        raise SystemExit(f"{path}: pause_load is sealed with pause_order and more resident sessions than each load")
    if "decode_p10_floors" in operator:
        p10 = operator["decode_p10_floors"]
        if sorted(p10) != sorted(map(str, loads)) or not all(
            re.fullmatch(r"[1-9][0-9]*(\.[0-9]*[1-9])?", value) for value in p10.values()
        ):
            raise SystemExit(f"{path}: decode_p10_floors maps every replay load to a canonical decimal tok/s floor")
    if "itl_bound_s" in operator and not re.fullmatch(r"(?:0\.[0-9]*[1-9]|[1-9][0-9]*(\.[0-9]*[1-9])?)", operator["itl_bound_s"]):
        raise SystemExit(f"{path}: itl_bound_s must be a positive canonical decimal")
    if "api_prices" in operator:
        ap = operator["api_prices"]
        if type(ap) is not dict or set(ap) != {"input_per_m", "cached_input_per_m", "output_per_m"} or any(
            type(v) is not str for v in ap.values()
        ):
            raise SystemExit(f"{path}: api_prices must carry input_per_m, cached_input_per_m, output_per_m strings")
    if "service_contract" in operator:
        sc = operator["service_contract"]
        if (type(sc) is not dict
                or not {"decode_floor_tps", "ttft_bound_s", "attainment"} <= set(sc)
                <= {"decode_floor_tps", "ttft_bound_s", "attainment", "max_itl_s"}
                or any(type(v) is not str for v in sc.values())):
            raise SystemExit(f"{path}: service_contract carries decode_floor_tps, ttft_bound_s, attainment[, max_itl_s] strings")
    if "speed_policy_version" in operator and (type(operator["speed_policy_version"]) is not int or operator["speed_policy_version"] not in (24, 25)):
        raise SystemExit(f"{path}: speed_policy_version must be 24 or 25")
    if "temperature" in operator and (type(operator["temperature"]) is not int or operator["temperature"] not in (0, 1)):
        raise SystemExit(f"{path}: temperature must be 0 or 1")
    if operator.get("target", "engine_weights") not in ("engine_files", "engine_weights"):
        raise SystemExit(f"{path}: target is engine_files or engine_weights, absent at the engine default")
    starts, helpers = operator["node"]["scheduler_starts"], operator["node"]["helper_starts"]
    if len(helpers) != len(starts) or not all(type(c) is int for c in (*starts, *helpers)):
        raise SystemExit(f"{path}: helper_starts names one helper vCPU per scheduler start, in GPU order")
    for lane, cpus in operator["node"]["client_cpus"].items():
        devices = [int(value) for value in lane.split(",")]
        if len(devices) != width or devices != sorted(devices) or not cpus:
            raise SystemExit(f"{path}: client_cpus lane {lane!r} must name {width} sorted devices")
    controls = operator["audit_control_delta_digests"]
    if controls != sorted(set(controls)) or not all(re.fullmatch(r"[0-9a-f]{64}", d) for d in controls):
        raise SystemExit(f"{path}: audit_control_delta_digests must be sorted, distinct, lowercase sha256 hex")
    for key, top, default in (("audit_row_floor_ppm", 400_000, 20_000), ("audit_sample_rate_ppm", 1_000_000, 1_000_000), ("audit_max_new_tokens", 1024, 2)):
        if (value := operator.get(key)) is not None and (type(value) is not int or not 0 < value <= top or value == default):
            raise SystemExit(f"{path}: {key} is an integer in (0, {top}], absent at the {default} default")
    return operator


def values(operator: dict, arena_inputs: str) -> dict[str, str]:
    width = operator["tensor_parallel_size"]
    quality = operator.get("quality", {})
    return {
        "PARENT_DIGEST": "",
        "ARENA_ID": operator["arena_id"], "ARENA_INPUTS": arena_inputs, "SLUG": operator["slug"],
        "MODEL_PROFILE_KEY": operator["model_profile_key"], "TP": str(width),
        "TOKENS_PER_PROMPT": str(operator["tokens_per_prompt"]),
        "QUALITY_PROMPTS": str(quality.get("select_count", 8)),
        "SPEED_VERSION_FIELD": (f'\n    "version": {operator["speed_policy_version"]},' if "speed_policy_version" in operator else ""),
        "NLL_TAIL_THRESHOLD": quality.get("nll_tail_threshold", "0.35"),
        "TOKENIZER_ASSET": operator["tokenizer_asset"],
        "OWNER": operator["owner"], "RAM_MODEL_ARGS": " '--ram-model'," if operator["model_in_ram"] else "",
        "SCHEDULER_STARTS": json.dumps(operator["node"]["scheduler_starts"]),
        "HELPER_STARTS": json.dumps(operator["node"]["helper_starts"]),
        "NODE_NAME": operator["node"]["name"], "CLIENT_SETS": repr(operator["node"]["client_cpus"]),
        "ARCHITECTURE": operator["node"]["architecture"], "TOPOLOGY_CLASS": operator["node"]["topology_class"],
        "ENGINE_CPUS": repr(operator["node"].get("engine_cpus")),
        "RUNTIME_LIMITS": repr({field: operator["node"][key] << 30 if key == "lifetime_memory_gib" else operator["node"][key]
                                for key, field in RUNTIME_LIMITS.items() if key in operator["node"]}),
    }


def render(template: Path, destination: Path, fill: dict[str, str], mode: int) -> None:
    text = template.read_text()
    names = set(PLACEHOLDER.findall(text))
    if names - set(fill):
        raise SystemExit(f"{template.name}: no value for {sorted(names - set(fill))}")
    text = PLACEHOLDER.sub(lambda match: fill[match.group(1)], text)
    check(destination.name, text)
    destination.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    destination.write_text(text)
    destination.chmod(mode)


def check(name: str, text: str) -> None:
    """Every rendered file parses in the language it is run as."""
    if PLACEHOLDER.search(text):
        raise SystemExit(f"{name}: unrendered placeholder {PLACEHOLDER.search(text).group(0)}")
    if name.endswith(".py"):
        ast.parse(text, filename=name)
    elif name.endswith(".json"):
        json.loads(text)
    elif name.endswith(".sh"):
        subprocess.run(["sh", "-n"], input=text, text=True, check=True)


def copy(source: Path, destination: Path, mode: int) -> None:
    destination.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(mode)


def archive(output: Path, root: Path, members: list[Path]) -> None:
    with tarfile.open(output, "x") as out:
        for path in members:
            out.add(path, arcname=str(path.relative_to(root)), recursive=False)
    output.chmod(0o600)


def render_quality(packet: Path, policy: dict, receipt: Path, slice_digest: str, max_noise: str = "0.02") -> None:
    """Replace the retained synthetic calibration with the measured controls consumed by this commission."""
    import pprint

    controls = json.loads(receipt.read_bytes())
    if controls["policy"] != policy or not 1 < policy["select_count"] <= 4096:
        raise SystemExit("quality controls differ from the operator policy")
    # The sealer proved every control prompt belongs to this slice; the commission proves the packet's slice is the
    # one on disk. Between them the limits cannot reach a workload they were not measured on.
    if controls.get("slice_digest") != slice_digest:
        raise SystemExit("quality controls were measured on a different workload than the packet seals")
    adapter = packet / "goldsplit_b300_qualification_adapter.py"
    text = adapter.read_text()
    begin = text.index("def _threshold(context):")
    end = text.index("def _seal_calibration_from_durable()", begin)
    loader = (TEMPLATES / "quality_controls.py.tmpl").read_text().replace(
        "@CONTROL_RECEIPT@", pprint.pformat(controls, sort_dicts=True)).replace("@MAX_NOISE@", max_noise)
    text = text[:begin] + loader + "\n\n" + text[end:]
    before = '"source": "bootstrap-calibration-seed"'
    if text.count(before) != 1:
        raise SystemExit("unrecognized calibration provenance in the retained adapter")
    text = text.replace(before, '"source": "measured-teacher-controls", "controls": QUALITY_CONTROLS')
    text = text.replace("sealed from the settled bootstrap calibration", "sealed from measured teacher controls and the stock speed")
    check(adapter.name, text)
    adapter.write_text(text)


def render_parent(database: Path, operator: dict, inputs: Path, fill: dict) -> tuple:
    """Carry the settled contribution and its measured loss, keeping the reference stock."""
    from goldsplit.bundle_hash import content_hash
    from goldsplit.chain.qualification_settlement import current_parent
    from goldsplit.engine_tree import inspect_contribution
    from goldsplit.eval.calibration import decimal_value
    from goldsplit.target_catalog import default_target_catalog

    target = operator.get("target", "engine")
    ref, publication, lost = current_parent(database, operator["arena_id"], target)
    limited = {k for k, v in operator["quality"]["limits"].items() if "added_delta" in v}
    quality = dict(lost)
    if len(quality) != len(lost) or set(quality) != limited:
        raise SystemExit("parent quality differs from the sealed metric set")
    for value in quality.values():
        decimal_value(value)
    dest = inputs / "commission-inputs" / "parents" / ref.artifact_digest
    for row in publication.files:
        copy(publication.root / row.path, dest / row.path, 0o444)
    seen = inspect_contribution(dest, catalog=default_target_catalog())
    if content_hash(dest) != ref.artifact_digest or seen.selected_delta_digest != ref.selected_delta_digest:
        raise SystemExit("staged parent differs from the crowned contribution")
    fill["PARENT_DIGEST"] = ref.artifact_digest
    return ref.to_dict(), quality


def bind_parent(text: str, ref: dict, quality: dict) -> str:
    begin = text.index("def _incumbent_authority():")
    end = text.index("\ndef ", begin)
    loader = (TEMPLATES / "parent_authority.py.tmpl").read_text().replace("@CONTRIBUTION@", repr(ref))
    for before, local in (("parent_entries=parent_entries,", "parent_entries"),
                          ("incumbent_entries=incumbent_entries,", "incumbent_entries")):
        if text.count(before) == 1:
            return (text[:begin] + loader + text[end:]).replace(
                before, f"parent_entries={local}, parent_quality={quality!r},")
    raise SystemExit("unrecognized parent binding in the retained packet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", required=True, help="directory name under examples/arena_inputs")
    parser.add_argument("--retained-inputs", required=True, type=Path,
                        help="packet/, model-receipts/ and pod-remote-worker-service.py of this arena")
    parser.add_argument("--out", required=True, type=Path, help="new task directory layout to write")
    parser.add_argument("--quality-controls", type=Path, help="receipt from seal_quality_controls.py")
    parser.add_argument("--crown-db", type=Path, help="read the settled parent from this intake database")
    parser.add_argument("--slice-manifest", required=True, type=Path,
                        help="workload/manifest.json of the replay inputs archive; its digest replaces the packet's")
    args = parser.parse_args()
    os.umask(0o077)
    arena = ROOT / "examples" / "arena_inputs" / args.arena
    operator = load_operator(arena / "operator.json")
    fill = values(operator, args.arena)
    slug = operator["slug"]
    retained = args.retained_inputs.resolve(strict=True)
    if ("quality" in operator) != (args.quality_controls is not None):
        raise SystemExit("an arena declaring quality metrics requires its measured quality controls")
    (receipt,) = sorted((retained / "model-receipts").glob("model-provision-sha256-*.json"))
    json.loads(receipt.read_bytes())
    out = args.out
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    operator_dir, inputs = out / "operator", out / "inputs"

    parent = None
    if args.crown_db is not None:
        if not args.quality_controls:
            raise SystemExit("--crown-db requires the measured quality controls")
        parent = render_parent(args.crown_db, operator, inputs, fill)
    for name, target in OPERATOR.items():
        render(TEMPLATES / name, operator_dir / target.format(slug=slug), fill, 0o600)
    copy(ROOT / "scripts" / "bootstrap_worker.py", operator_dir / "bootstrap_worker.py", 0o600)
    render(TEMPLATES / "launch_stage.py.tmpl", out / "launch_stage.py", fill, 0o600)
    copy(Path(__file__).with_name("launch_node.py"), out / "launch_node.py", 0o600)
    for name, target in INPUTS.items():
        render(TEMPLATES / name, inputs / target.format(slug=slug), fill, MODES.get(target, 0o644))
    for name in PACKET:
        target = f"commission-inputs/packet/{name}"
        copy(retained / "packet" / name, inputs / target, MODES.get(target, 0o644))
    # The manifest's own digest over its named files; the commission's tokenizer preflight recomputes it from the
    # archive it unpacks, so a render against another slice stops there.
    slice_digest = json.loads(args.slice_manifest.read_bytes())["sha256_of_named_files"]
    if not re.fullmatch(r"[0-9a-f]{64}", slice_digest):
        raise SystemExit(f"{args.slice_manifest}: sha256_of_named_files is not a sha256 digest")
    if args.quality_controls:
        render_quality(inputs / "commission-inputs/packet", operator["quality"], args.quality_controls, slice_digest,
                       "0.05" if "speed_bar" in operator else "0.02")
    capabilities = inputs / "commission-inputs/packet/qualification_capabilities.py"
    text = capabilities.read_text()
    if parent is not None:
        text = bind_parent(text, *parent)
    # The registered audit controls are the arena's own bundles (a wrong control for this model's node address):
    # their digests replace the previous arena's in the sealed policy, as the replay load does.
    sealed = [(k, operator[k]) for k in ("audit_row_floor_ppm", "audit_sample_rate_ppm", "audit_max_new_tokens") if operator.get(k)]
    controls = lambda match: "".join((*(f'{match["indent"]}"{key}": {value},\n' for key, value in sealed),
                                      f'{match["indent"]}"audit_control_delta_digests": [\n',
                                      *(f'{match["indent"]}    "{digest}",\n'
                                        for digest in operator["audit_control_delta_digests"]), f'{match["indent"]}]'))
    rewrites = [(r'"load": (?:\d+|\[[\d, ]*\])', lambda _: f'"load": {json.dumps(operator["replay_load"])}'),
                (r'"slice_digest": "[0-9a-f]{64}"', lambda _: f'"slice_digest": "{slice_digest}"'),
                (r'(?P<indent>[ \t]*)"audit_control_delta_digests": \[(?:\s*"[0-9a-f]{64}",)*\s*\]', controls)]
    if "replay_max_work_seconds" in operator:  # one boot's whole replay, at most 7,200 (agent_replay)
        rewrites.append((r'"max_work_seconds": \d+', lambda _: f'"max_work_seconds": {operator["replay_max_work_seconds"]}'))
    if operator.keys() & {"decode_floors", "speed_bar"}:  # keywords of the packet's GOODPUT_POLICY = GoodputPolicy(...)
        floors = "".join(f"({load}, {operator['decode_floors'][load]}), " for load in sorted(operator.get("decode_floors", ()), key=int)).rstrip()
        margin = "".join(f", {key}={value}" for key, value in operator.get("speed_bar", {}).items())
        margin += f', load_margin={operator["load_margin"]}' if "load_margin" in operator else ""
        margin += f', steady_span={operator["steady_span"]}' if "steady_span" in operator else ""
        margin += ", bar_futility=1.0" if "bar_futility" in operator else ""
        margin += ", cold_span=1.0" if "cold_span" in operator else ""
        margin += f', drain_ratio={operator["drain_ratio"]}' if "drain_ratio" in operator else ""
        if "itl_bound_s" in operator:
            margin += f', itl_bound_s={operator["itl_bound_s"]}'
        if "decode_p10_floors" in operator:
            p10s = ", ".join(f"({l}, {operator['decode_p10_floors'][l]})" for l in sorted(operator["decode_p10_floors"], key=int))
            margin += f", decode_p10_floors=({p10s},)"
        if "api_prices" in operator:
            ap = operator["api_prices"]
            margin += f', api_prices=__import__("goldsplit.eval.api_revenue", fromlist=["ApiPriceTable"]).ApiPriceTable({ap["input_per_m"]}, {ap["cached_input_per_m"]}, {ap["output_per_m"]})'
        rewrites.append((
            r"GoodputPolicy\((?P<args>[^)]*)\)",
            lambda m: f"GoodputPolicy({m['args']}, decode_floors=({floors}){margin})",
        ))
    # The commission refuses boolean replay flags that are not true.
    replay_flags = ("pause_order", "quality_every_load", "flush_each_load", "feedback_turns", "load_sessions",
                    "pause_load", "seed_turns")
    if ({"replay_windows", *replay_flags}) & set(operator):
        extra = "".join(f', "{key}": {operator[key]!r}' for key in replay_flags if key in operator)
        rewrites.append((r'"windows": (\d+)', lambda m: f'"windows": {operator.get("replay_windows", m[1])}{extra}'))
    # The commission refuses a zero count, so no warm windows drops the packet's key.
    if "replay_warm_windows" in operator:
        warm = operator["replay_warm_windows"]
        rewrites.append((r'\n[ \t]*"warm_windows": \d+,' if not warm else r'"warm_windows": \d+',
                         (lambda _: "") if not warm else (lambda _: f'"warm_windows": {warm}')))
    if "service_contract" in operator:
        sc = operator["service_contract"]
        itl = f', max_itl_s={sc["max_itl_s"]}' if "max_itl_s" in sc else ""
        rewrites.append((
            r"ServiceContract\([^)]+\)",
            lambda _: f'ServiceContract({sc["decode_floor_tps"]}, {sc["ttft_bound_s"]}, {sc["attainment"]}{itl})',
        ))
    if "temperature" in operator:
        rewrites.append((r'"temperature": (?:"\d+(?:\.\d+)?"|\d+(?:\.\d+)?)', lambda _: f'"temperature": "{operator["temperature"]}"'))
    for pattern, value in rewrites:
        text, count = re.subn(pattern, value, text)
        if count != 1:
            raise SystemExit(f"{capabilities.name}: expected one match of {pattern}, found {count}")
    check(capabilities.name, text)
    capabilities.chmod(0o600)
    capabilities.write_text(text)
    capabilities.chmod(MODES["commission-inputs/packet/qualification_capabilities.py"])
    copy(receipt, inputs / "commission-inputs/model-receipts" / receipt.name, RECEIPT_MODE)
    copy(retained / "pod-remote-worker-service.py", inputs / "inputs/pod-remote-worker-service.py",
         MODES["inputs/pod-remote-worker-service.py"])

    for path in inputs.rglob("*"):
        if path.is_dir():
            path.chmod(0o755)  # the commissioned archives carry world-traversable directories
    archive(out / f"cpu-operator-{slug}.tar", operator_dir, sorted(operator_dir.iterdir()))
    archive(out / f"retained-bootstrap-inputs-{slug}.tar", inputs, sorted(inputs.rglob("*")))
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    report = {
        "schema": "goldsplit-arena-operator-render-v1", "arena": args.arena, "operator": operator, "slice_digest": slice_digest,
        **({"parent_artifact_digest": fill["PARENT_DIGEST"]} if parent is not None else {}),
        "source_head": head.stdout.strip() if head.returncode == 0 else None,
        "templates": {path.name: sha256(path) for path in sorted(TEMPLATES.iterdir())},
        "retained_inputs": {str(path.relative_to(retained)): sha256(path)
                            for path in sorted(retained.rglob("*")) if path.is_file()},
        "outputs": {str(path.relative_to(out)): sha256(path)
                    for path in sorted(out.rglob("*")) if path.is_file()},
    }
    (out / "render-receipt.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"arena": args.arena, "slug": slug, "out": str(out),
                      "operator_archive": f"cpu-operator-{slug}.tar",
                      "bootstrap_inputs": f"retained-bootstrap-inputs-{slug}.tar",
                      "files": len(report["outputs"])}))


if __name__ == "__main__":
    main()
