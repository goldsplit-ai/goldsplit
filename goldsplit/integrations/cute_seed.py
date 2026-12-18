"""Persist CuTe DSL `cute.compile` results in a runtime seed directory.

Set GOLDSPLIT_CUTE_SEED=<dir> and ``goldsplit.bootstrap`` (the installed ``.pth``
line) imports this module early in every interpreter, spawned vLLM workers
included. Unset, it is never imported.

What is cached: the module exactly as `Compiler.compile` leaves it after the
`cute-to-nvvm` pass pipeline (host LLVM dialect plus the `gpu.binary` cubin),
before any post-compile hook. That is the input of everything that follows on a
miss (post-compile hook, ExecutionEngine JIT, cubin load at launch). A hit parses
those bytes, runs the same hook, and builds the compiled function through the
DSL's own cache-hit branch (`_build_compiled_function(cache_hit=True)`), the
branch NVIDIA's file cache uses. Tracing still runs on every call: the key is
computed from the traced module.

Key: the DSL's `get_module_hash` (traced-module bytecode, DSL source + native
library digest, compile-affecting CUTE_DSL_* settings, compile options) plus the
resolved pass pipeline, target arch, linked bitcode contents, function name and
signature, backend and DSL class. A corrupt entry, a key mismatch inside an entry,
or two fresh compiles of one key that disagree raise; nothing falls back.
"""

import hashlib
import io
import os
import sys
import threading
import time
import uuid

ENV = "GOLDSPLIT_CUTE_SEED"
_FORMAT = b"goldsplit-cute-seed-1"
_TARGET = "cutlass.base_dsl.compile_backend"
_HOOK_LOCK = threading.Lock()


def _log(event, key, name, seconds):
    sys.stderr.write(f"cute_seed {event} pid={os.getpid()} t={time.time():.3f} key={key[:16]} s={seconds:.3f} fn={name}\n")


def _link_digest(dsl):
    from cutlass.base_dsl.compiler import LinkLibraries

    h = hashlib.sha256()
    opt = dsl.compile_options.options.get(LinkLibraries)
    raw = (opt.value or "") if opt is not None else ""
    for path in filter(None, raw.split(",")):
        with open(path, "rb") as f:
            h.update(path.encode() + b"\0" + hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def _key(backend, ctx, arch, pipeline):
    dsl = backend._dsl
    parts = (
        _FORMAT.decode(),
        dsl.get_module_hash(ctx.module, ctx.function_name),
        pipeline,
        arch,
        type(backend).__qualname__,
        type(dsl).__qualname__,
        ctx.function_name,
        str(ctx.sig),
        repr(ctx.no_jit_engine),
        _link_digest(dsl),
    )
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _encode(key, payload):
    return b"%s\n%s\n%s\n" % (_FORMAT, key.encode(), hashlib.sha256(payload).hexdigest().encode()) + payload


def _decode(path, key):
    with open(path, "rb") as f:
        blob = f.read()
    head, sep, rest = blob.partition(b"\n")
    stored_key, _, rest = rest.partition(b"\n")
    digest, _, payload = rest.partition(b"\n")
    if not sep or head != _FORMAT:
        raise RuntimeError(f"cute_seed: {path}: not a seed entry (format {head[:32]!r})")
    if stored_key != key.encode():  # a non-UTF-8 key line raised a bare UnicodeDecodeError naming no file
        raise RuntimeError(f"cute_seed: {path}: entry key {stored_key[:16]!r} != file key {key[:16]}")
    if hashlib.sha256(payload).hexdigest().encode() != digest:
        raise RuntimeError(f"cute_seed: {path}: payload sha256 mismatch (corrupt entry)")
    return payload


def _publish(path, blob):
    """Atomic first-writer-wins; a later writer must have produced the same bytes.
    No fsync: a torn file after a crash fails the sha256 check on load and raises."""
    tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as f:
            f.write(blob)
        try:
            os.link(tmp, path)
        except FileExistsError:
            with open(path, "rb") as f:
                if f.read() != blob:
                    raise RuntimeError(f"cute_seed: {path}: a concurrent compile of this key produced different bytes")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _patch(cb):
    from cutlass._mlir import ir

    root = os.environ[ENV]
    os.makedirs(root, exist_ok=True)
    original = cb.CompilerBackend.compile

    def compile(self, ctx):
        dsl = self._dsl
        opts = dsl.compile_options
        if (
            ctx.cache_enabled
            or not isinstance(self, cb.LegacyCompilerBackend)
            or opts.full_ptx_path
            or opts.full_cubin_path
            or opts.dump_sass_path
        ):
            return original(self, ctx)
        arch = self._resolve_compile_gpu_arch()
        pipeline = dsl.preprocess_pipeline(dsl._get_pipeline(ctx.pipeline), arch)
        key = _key(self, ctx, arch, pipeline)
        path = os.path.join(root, key + ".cute")
        provider = dsl.compiler_provider
        hook = provider._post_compile_hook
        start = time.perf_counter()
        if os.path.exists(path):
            payload = _decode(path, key)
            module = ir.Module.parse(payload, context=ctx.module.context)
            if hook:
                hook(module)
            self._validate_compile(ctx)
            self._validate_execution_target(arch)
            state = cb.CompileCacheState(module=module, cache_hit=True, load_from_file_cache=True)
            fn = self._build_compiled_function(ctx, arch, state)
            _log("hit", key, ctx.function_name, time.perf_counter() - start)
            return fn
        captured = []

        def capture(module):
            buf = io.BytesIO()
            module.operation.write_bytecode(buf)
            captured.append(buf.getvalue())
            if hook:
                hook(module)

        with _HOOK_LOCK:
            hook = provider._post_compile_hook
            provider._post_compile_hook = capture
            try:
                fn = original(self, ctx)
            finally:
                provider._post_compile_hook = hook
        if len(captured) != 1:
            raise RuntimeError(f"cute_seed: expected one pipeline run for {ctx.function_name}, saw {len(captured)}")
        _publish(path, _encode(key, captured[0]))
        _log("miss", key, ctx.function_name, time.perf_counter() - start)
        return fn

    cb.CompilerBackend.compile = compile


class _Finder:
    """Patch the DSL compile backend the moment it is imported."""

    def find_spec(self, name, path=None, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        import importlib.util

        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def run(module):
            exec_module(module)
            _patch(module)

        spec.loader.exec_module = run
        return spec


if os.environ.get(ENV):
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _Finder())
