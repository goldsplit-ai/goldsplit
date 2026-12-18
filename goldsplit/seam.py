"""Shared seam activation, used by both the .pth bootstrap and the plugin hook.

Installs the validator-owned dispatchers from the seam table and, when the env marks
this process as the candidate, loads + enables the vetted bundle. Driven by env
so the same code serves both runs of the two-launch eval:

    GOLDSPLIT_BUNDLE_PATH   path to the bundle (empty -> baseline)
    GOLDSPLIT_ACTIVE        "1" to load + enable the miner kernel, else baseline
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import sys
from importlib import abc, import_module, machinery
from pathlib import Path
from goldsplit._strict import truthy_flag
from goldsplit.seams import SGLANG_CONTROL_ATTRS

logger = logging.getLogger("goldsplit.seam")
_ENGINE_TREE = "/goldsplit/engine-tree"
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_NAMESPACE = re.compile(r"goldsplit_c_[0-9a-f]{64}\Z")


class _MaterializedNamespaceFinder(abc.MetaPathFinder):
    def __init__(self, root: str):
        self.root = root

    def find_spec(self, fullname, path=None, target=None):
        if path is not None or _NAMESPACE.fullmatch(fullname) is None:
            return None
        return machinery.PathFinder.find_spec(fullname, [self.root])


def _install_materialized_namespace() -> bool:
    """Expose only sealed contribution namespaces after child spawn preparation."""

    release_required = _truthy(os.environ.get("GOLDSPLIT_RELEASE_REQUIRED"))
    root = _ENGINE_TREE
    release_digest = os.environ.get("GOLDSPLIT_RELEASE_DESCRIPTOR_DIGEST", "")
    release_verified = os.environ.get("GOLDSPLIT_RELEASE_VERIFIED", "")
    if (
        os.environ.get("GOLDSPLIT_ENGINE_WORKER") != "1"
        or os.environ.get("GOLDSPLIT_BUNDLE_PATH") != root
        or _DIGEST.fullmatch(os.environ.get("GOLDSPLIT_ENGINE_TREE_DIGEST", "")) is None
        or _DIGEST.fullmatch(os.environ.get("GOLDSPLIT_STACK_DIGEST", "")) is None
        or (
            release_required
            and (
                _DIGEST.fullmatch(release_digest) is None
                or release_verified != release_digest
            )
        )
    ):
        return False
    try:
        info = os.lstat(root)
    except OSError:
        return False
    if not stat.S_ISDIR(info.st_mode) or os.path.realpath(root) != root:
        return False
    if not any(
        isinstance(finder, _MaterializedNamespaceFinder) and finder.root == root
        for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _MaterializedNamespaceFinder(root))
    return True


_truthy = truthy_flag


def _release_abort(message: str) -> None:
    """Terminate signed-release startup past bootstrap's development catch-all."""

    raise SystemExit(f"goldsplit signed release refused: {message}")


# Set TRUE in the validator's driver/timer process (NOT inherited by the spawned
# scheduler, because spawn starts a fresh interpreter and module globals don't
# cross). When true, we install the pass-through seam but NEVER import the miner
# module here. That keeps the process that measures wall-clock free of any miner
# code, so a malicious kernel cannot monkeypatch the timer. The miner kernel is
# loaded only in the scheduler child, which is where it actually runs.
_IS_DRIVER = False


def mark_driver() -> None:
    """Call in the timing/driver process BEFORE importing sglang."""
    global _IS_DRIVER
    _IS_DRIVER = True


# Bundle is loaded once per process even though activate() may run many times
# (once per watched module import) and load_candidate_bundle() is re-entrant.
_bundle_loaded = False


def activate() -> None:
    """Install all seams; ARM (but never load) the bundle in active processes.

    Called by the bootstrap post-import hook after ANY seamed module loads. Each
    install no-ops until its module is present, so calling activate repeatedly patches
    whatever is available each time. The adapter list comes from the single seam table
    (goldsplit/seams.py) — the same table the bootstrap watch-list and the compat canary
    use, so there is no parallel list to keep in sync.

    Miner code is NEVER imported here. Watched modules are imported by
    non-execution engine children too — sglang's spawned detokenizer transitively
    imports parallel_state and five other watched modules (measured on the
    B300 worker image, 2026-07-13) — and miner module-level code in an
    output-path process is the output-substitution surface (a bundle could
    patch detokenization and spoof benchmark-accuracy text downstream of the
    sampler). The load authority begins only in load_candidate_bundle(), invoked
    by scheduler_gate at run_scheduler_process entry. The engine-side
    active-member coverage gate then counts exactly the scheduler ranks
    (tp_size), and any extra armed process is a refusal.
    """
    release_required = _truthy(os.environ.get("GOLDSPLIT_RELEASE_REQUIRED"))
    if not _IS_DRIVER:
        namespace_installed = _install_materialized_namespace()
        if release_required and not namespace_installed:
            _release_abort("materialized namespace did not reopen")

    from goldsplit.registry import REGISTRY

    _install_adapters(release_required)

    if _IS_DRIVER:
        # Timing process: seams installed (pass-through) but we never load the
        # miner module here, so the timer is out of the miner's reach.
        REGISTRY.disable()
        return

    if _bundle_loaded:
        # A watched module imported after the scheduler-entry load (lazy model
        # imports): adapters were (re)installed above.
        return

    bundle = os.environ.get("GOLDSPLIT_BUNDLE_PATH", "").strip()
    if not bundle or not _truthy(os.environ.get("GOLDSPLIT_ACTIVE")):
        if release_required:
            _release_abort("candidate activation was not armed")
    # Armed or baseline: stay pass-through until (unless) this process proves it
    # is a scheduler execution rank via load_candidate_bundle().
    REGISTRY.disable()


def _install_adapters(release_required: bool) -> None:
    from goldsplit.registry import REGISTRY
    from goldsplit.seams import SEAM_ADAPTERS

    for adapter in SEAM_ADAPTERS:
        try:
            mod = import_module(f"goldsplit.integrations.{adapter.integration}")
            mod.install(REGISTRY)
        except Exception:  # noqa: BLE001 - preserve the adapter's exact cause
            logger.exception("goldsplit: failed to install seam %s", adapter.name)
            if release_required:
                _release_abort(f"seam {adapter.name} did not install")
            if _truthy(os.environ.get("GOLDSPLIT_ACTIVE")):
                raise


def load_candidate_bundle() -> None:
    """Load + enable the vetted bundle in THIS process; scheduler ranks only.

    The single caller is the scheduler_gate seam (goldsplit/integrations/
    sglang_scheduler_gate.py) wrapping run_scheduler_process entry. Idempotent;
    a no-op in the driver, in baseline processes, and once loaded.
    """
    release_required = _truthy(os.environ.get("GOLDSPLIT_RELEASE_REQUIRED"))
    if _IS_DRIVER or _bundle_loaded:
        return

    from goldsplit.registry import REGISTRY

    bundle = os.environ.get("GOLDSPLIT_BUNDLE_PATH", "").strip()
    if not bundle or not _truthy(os.environ.get("GOLDSPLIT_ACTIVE")):
        if release_required:
            _release_abort("candidate activation was not armed")
        REGISTRY.disable()
        return

    _load_candidate_bundle_locked(bundle, REGISTRY, release_required)


_SEALED_ENGINE_ATTRS = (
    *SGLANG_CONTROL_ATTRS,
    ("sglang.srt.managers.scheduler", "Scheduler", "__init__"),
    ("sglang.srt.managers.scheduler", "Scheduler", "flush_cache"),
    ("sglang.srt.server_args", "ServerArgs", None),
    ("sglang.srt.model_executor.model_runner", "ModelRunner", "load_model"),
    ("sglang.srt.layers.sampler", "Sampler", "forward"),
    # vLLM (Kimi K3.1 image cbadf19): the same concerns as its TP workers and EngineCore hold them. The
    # list named only SGLang until 2026-12-11, so on vLLM the check passed empty. A module the loading
    # process has not imported yet is skipped, here as on SGLang. The objects the seeded sampling hooks and
    # the tree_cache content check install or look up at call time are sealed as installed (audit
    # 2026-12-11; vllm_plugin installs both before the load). Kimi's specialized decode runtime
    # (runtime/decode.py, hybrid.py) is first imported after the worker's bundle load (model_runner.py:492)
    # and stays outside: its import pulls the CuTe DSL stack, whose import effects the image's vLLM source
    # does not show.
    *((module, cls, name) for module, cls, names in (
        ("vllm.model_executor.model_loader.base_loader", "BaseModelLoader", ("load_model",)),
        ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner",
         ("load_model", "execute_model", "sample", "sample_tokens", "capture_model", "finish_requests", "update_requests")),
        ("vllm.v1.worker.gpu.cudagraph_utils", "CudaGraphManager", ("capture", "dispatch", "run_fullgraph")),
        ("vllm.v1.worker.gpu.cudagraph_utils", "ModelCudaGraphManager", ("capture", "run_fullgraph")),
        ("vllm.v1.worker.gpu.sample.sampler", "Sampler",
         ("__call__", "sample", "__init__", "add_request", "apply_sampling_params")),
        ("vllm.v1.worker.gpu.spec_decode.rejection_sampler", "RejectionSampler", ("__call__", "__init__", "_verify")),
        ("vllm.v1.worker.gpu.sample.prompt_logprob", "PromptLogprobsWorker",
         ("add_request", "remove_request", "compute_prompt_logprobs")),
        ("goldsplit.integrations.vllm_cache_audit", "CacheAudit", (None, "record", "check", "poll")),
        ("vllm.v1.worker.gpu.spec_decode.dspark.speculator", "DSparkSpeculator", ("load_model", "propose", "capture")),
        ("vllm.config.vllm", "VllmConfig", (None,)),
        ("vllm.v1.engine.core", "EngineCore", ("step", "step_with_batch_queue")),
        ("vllm.v1.core.sched.scheduler", "Scheduler",
         ("schedule", "update_from_output", "finish_requests", "reset_prefix_cache")),
        ("vllm.v1.core.kv_cache_manager", "KVCacheManager",
         ("get_computed_blocks", "allocate_slots", "free", "reset_prefix_cache")),
    ) for name in names),
    # Module-level functions and values the hooks resolve through module globals.
    *((module, name, None) for module, names in (
        ("vllm.v1.worker.gpu.sample.gumbel", ("gumbel_sample",)),
        ("vllm.v1.sample.ops.topk_topp_sampler", ("apply_top_k_top_p",)),
        ("vllm.v1.worker.gpu.sample.prompt_logprob", ("compute_topk_scores",)),
        ("vllm.v1.worker.gpu.spec_decode.dspark.speculator", ("gumbel_sample",)),
        ("vllm.models.kimi_k3.nvidia.specialized_decode.drafter.markov",
         ("spec_step_seed", "_DRAFT_NOISE_SALT", "sample_sequential", "FusedMarkov", "ShardedMarkov",
          "ShardedMarkovSteps")),
        ("goldsplit.integrations.vllm_seeded",
         ("accept", "check_request", "teacher_picks", "_top_p", "_site", "_module", "_STATE")),
        ("goldsplit.integrations.vllm_cache_audit", ("install", "_audit", "_refuse")),
    ) for name in names),
)


def _snapshot_sealed_attrs() -> dict[tuple[str, str, str | None], object]:
    snap: dict[tuple[str, str, str | None], object] = {}
    for mod_name, cls_name, attr_name in _SEALED_ENGINE_ATTRS:
        mod = sys.modules.get(mod_name)
        obj = getattr(mod, cls_name, None) if mod is not None else None
        if obj is not None:
            target = getattr(obj, attr_name, None) if attr_name else obj
            if target is not None:
                snap[(mod_name, cls_name, attr_name)] = target
    return snap


def _verify_sealed_attrs(before: dict[tuple[str, str, str | None], object]) -> None:
    for (mod_name, cls_name, attr_name), expected in before.items():
        mod = sys.modules.get(mod_name)
        obj = getattr(mod, cls_name, None) if mod is not None else None
        actual = getattr(obj, attr_name, None) if (obj is not None and attr_name) else obj
        if actual is not expected:
            label = f"{mod_name}.{cls_name}.{attr_name}" if attr_name else f"{mod_name}.{cls_name}"
            raise RuntimeError(f"candidate mutated non-slot engine object {label}")


def _load_candidate_bundle_locked(
    bundle,
    REGISTRY,
    release_required: bool,
) -> None:
    global _bundle_loaded
    try:
        sealed_before = _snapshot_sealed_attrs()
        logger.info("goldsplit: %d engine objects sealed for the bundle load", len(sealed_before))
        if not _enable_loaded_bundle(bundle):
            if release_required:
                _release_abort("bundle registered no slots")
            raise RuntimeError("bundle registered no slots")
        _verify_sealed_attrs(sealed_before)
        # Retry adapters after bundle registration so any registry-conditional
        # integration sees the active slot set without relying on a later import.
        _install_adapters(release_required)
    except Exception as exc:  # noqa: BLE001 - a bad bundle must not wedge the engine
        logger.exception("goldsplit: bundle load failed for %s", bundle)
        from goldsplit import receipts

        payload = {
            "bundle": bundle,
            "error_type": type(exc).__name__,
            "reason": str(exc)[:512],
        }
        if receipts.validator_runtime_failure(payload["error_type"], payload["reason"]):
            payload["failure_owner"] = "validator_runtime"
        root = Path(bundle)
        cursor = exc.__traceback__
        location = None
        while cursor is not None:
            source = Path(cursor.tb_frame.f_code.co_filename)
            try:
                relative = source.relative_to(root)
            except ValueError:
                cursor = cursor.tb_next
                continue
            location = (relative.as_posix()[:128], cursor.tb_lineno)
            cursor = cursor.tb_next
        if location is not None:
            payload.update(source=location[0], line=location[1])
        receipts.write("load_failed", payload)
        REGISTRY.clear()
        if release_required:
            _release_abort("bundle activation failed")
        raise


def _enable_loaded_bundle(bundle: str) -> list[str]:
    """Load and enable one bundle, recording what happened. Returns its slots.

    The only path allowed to bring a bundle live. There used to be two, and the
    resident one wrote no receipts, so a resident rank could not answer "did the
    module import" or "did it register" at all — the two questions a miner asks
    first when their kernel appears not to have run. The evidence belongs with
    the load, not with one of its callers.
    """

    global _bundle_loaded

    # Imported here, not at module scope: every other function in this file does
    # the same, because importing the registry at import time would run it before
    # the spawn-safe seam is installed.
    from goldsplit.registry import REGISTRY

    _load_bundle_into_registry(bundle)
    REGISTRY.enable()
    _bundle_loaded = True
    # Between enable and first dispatch is the only window where every entry is
    # registered and none has been called, so the instrument sees a bundle's
    # first invocation — which is the one that reveals which path it takes.
    from goldsplit.kernel_trace import arm

    arm(REGISTRY)
    slots = sorted(REGISTRY.slots())
    logger.info("goldsplit: bundle %s active -> slots %s", bundle, slots)
    from goldsplit import receipts

    if slots:
        # Positive evidence for the eval driver (anti phantom-pass): this rank
        # loaded the bundle and enabled the registry. See goldsplit/receipts.py.
        receipts.write("active", {"bundle": bundle, "slots": slots})
    else:
        # Loaded without exception but registered nothing (scan-tree reject, no
        # known slots, every op skipped): for the eval this is exactly as
        # stock-vs-stock as a failed load — say so, don't stay silent.
        receipts.write("load_failed", {"bundle": bundle, "reason": "no slots registered"})
    return slots


def _load_bundle_into_registry(bundle: str) -> None:
    from goldsplit import entry_weights
    from goldsplit.manifest import declared_files, load_manifest, resolve_source
    from goldsplit.registry import REGISTRY, KernelImpl, eligibility_from_metadata
    from goldsplit.sandbox import callable_from, load_module, scan_path, scan_tree

    manifest = load_manifest(bundle)
    # Recursive vendored-tree guard: a bundle can carry a whole vendored library; every .py
    # must clear the policy scan, not just the declared entries. Fail closed (load nothing).
    # Pass the declared files so runtime load enforces the same strict allowlist
    # as intake; undeclared non-Python files reject here too.
    tree = scan_tree(bundle, declared=declared_files(bundle, manifest))
    if not tree.ok:
        logger.warning("goldsplit: skip bundle %s, recursive scan failed: %s", bundle, tree.violations)
        return
    # The reviewed patchers' compiled CUDA artifacts must exist in
    # THIS process: sglang runs the model in spawned scheduler ranks, and the driver's
    # sys.modules preloads do not survive the spawn. Cache-hit fast after the trusted
    # prebuild phase built once. (2026-07-07: without this the engine
    # silently scored the shim's reference fallback — a phantom-kernel run.) A patcher
    # failure raises out to activate() -> load_failed receipt -> the eval refuses.
    from goldsplit.rebuild import apply_rebuild_plan

    # Production scheduler ranks consume only the publication produced by the
    # trusted OCI prebuild worker.  The explicit direct-eval lane has no native
    # publication (it uses the content-addressed development cache), so replay
    # the already-selected development plan there.  Never infer production from
    # one marker alone: a partial marker set must fail rather than downgrade a
    # hardened worker into the build-capable development lane.
    prebuilt = _truthy(os.environ.get("GOLDSPLIT_PREBUILT_ARTIFACTS"))
    engine_worker = _truthy(os.environ.get("GOLDSPLIT_ENGINE_WORKER"))
    if prebuilt != engine_worker:
        raise RuntimeError(
            "candidate scheduler has an incomplete native-artifact authority"
        )
    entry_weights.admit(bundle)
    apply_rebuild_plan(bundle, phase="load" if prebuilt else "all")
    # ONE module instance per SOURCE FILE, shared across ops: two slots declared on
    # the same source (e.g. the shallow + deep fused-epilogue entries sharing one IPC
    # workspace in module globals) must not get two module instances — each would
    # re-init its own comm state and the second barrier could interleave across ranks.
    loaded_by_src: dict[Path, object] = {}
    for op in manifest.ops:
        if op.slot == entry_weights.ADDRESS:
            # Data, so no module to load: the entry is our own reader of this process's bundle.
            REGISTRY.register(KernelImpl(slot=op.slot, bundle_id=manifest.bundle_id, entry=entry_weights.active))
            continue
        src = resolve_source(bundle, op)
        scan = scan_path(src)
        if not scan.ok:  # defense-in-depth: re-scan in the worker before load
            logger.warning("goldsplit: skip %s, failed scan: %s", op.slot, scan.violations)
            continue
        meta = json.loads((Path(bundle) / op.metadata).read_text()) if op.metadata else {}
        # ONE module instance per op source: loading entry and prepare separately
        # would re-execute the module body per callable and split
        # them across different module namespaces (module-global state shared between
        # prepare and entry would vanish; sys.modules would point at the last copy
        # while entry closed over an earlier one — torch.compile re-imports by name).
        src_key = Path(src).resolve()
        module = loaded_by_src.get(src_key)
        if module is None:
            module = loaded_by_src[src_key] = load_module(src)
        entry = callable_from(module, op.entry)
        # A node's prepare(module) runs once per bound node and feeds forward.
        prepare = callable_from(module, op.prepare) if getattr(op, "prepare", None) else None
        REGISTRY.register(
            KernelImpl(
                slot=op.slot,
                bundle_id=manifest.bundle_id,
                entry=entry,
                prepare=prepare,
                eligibility=eligibility_from_metadata(
                    meta, op.dtypes, op.architectures
                ),
                variant=op.variant,
            )
        )
