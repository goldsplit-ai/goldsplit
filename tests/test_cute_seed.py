"""The CuTe compile seed: a miss compiles once and publishes, a hit skips the compiler through the DSL's cache-hit
branch, and a bad entry raises naming its file."""

import re
import sys
from types import SimpleNamespace

import pytest

from goldsplit.integrations import cute_seed


def test_cute_seed_compiles_each_key_once_and_refuses_bad_entries(monkeypatch, tmp_path, capsys) -> None:
    link, lib, seed, compiled = object(), tmp_path / "link.bc", tmp_path / "seed", []
    lib.write_bytes(b"bitcode")
    parse = SimpleNamespace(parse=lambda payload, context: ("parsed", payload))
    for name, attrs in {"cutlass": {}, "cutlass._mlir": {"ir": SimpleNamespace(Module=parse)},
                        "cutlass.base_dsl": {}, "cutlass.base_dsl.compiler": {"LinkLibraries": link}}.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    class Backend:
        def compile(self, ctx):
            compiled.append(ctx.module.src)
            self._dsl.compiler_provider._post_compile_hook(ctx.module)
            return "fresh"

        _resolve_compile_gpu_arch = lambda self: "sm_103a"  # noqa: E731
        _validate_compile = _validate_execution_target = lambda self, *args: None  # noqa: E731
        _build_compiled_function = lambda self, ctx, arch, state: (state.module, state.cache_hit)  # noqa: E731

    cb = SimpleNamespace(CompilerBackend=Backend, LegacyCompilerBackend=type("Legacy", (Backend,), {}),
                         CompileCacheState=lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setenv(cute_seed.ENV, str(seed))
    cute_seed._patch(cb)
    opts = SimpleNamespace(options={link: SimpleNamespace(value=str(lib))}, full_ptx_path=None,
                           full_cubin_path=None, dump_sass_path=None)
    backend = cb.LegacyCompilerBackend()
    backend._dsl = SimpleNamespace(
        compile_options=opts, compiler_provider=SimpleNamespace(_post_compile_hook=None), _get_pipeline=str,
        preprocess_pipeline=lambda pipeline, arch: f"{pipeline}@{arch}", get_module_hash=lambda m, fn: m.src.hex())

    def ctx(src, sig="(f16)"):
        bytecode = SimpleNamespace(write_bytecode=lambda b: b.write(b"ir:" + src))
        module = SimpleNamespace(src=src, context=None, operation=bytecode)
        return SimpleNamespace(cache_enabled=False, pipeline="cute-to-nvvm", module=module, function_name="gemm",
                               sig=sig, no_jit_engine=False)

    assert backend.compile(ctx(b"a")) == "fresh" and compiled == [b"a"]
    (entry,) = seed.iterdir()
    assert backend.compile(ctx(b"a")) == (("parsed", b"ir:a"), True) and compiled == [b"a"]
    backend.compile(ctx(b"b"))
    backend.compile(ctx(b"a", sig="(bf16)"))
    assert len(compiled) == 3 and len(list(seed.iterdir())) == 3  # another source or signature is another key
    log = capsys.readouterr().err.splitlines()
    assert [line.split()[1] for line in log] == ["miss", "hit", "miss", "miss"]
    assert re.fullmatch(r"cute_seed hit pid=\d+ t=[\d.]+ key=[0-9a-f]{16} s=[\d.]+ fn=gemm", log[1])
    blob = entry.read_bytes()
    head, key, rest = blob.split(b"\n", 2)
    for bad in (blob[:-2], b"", head + b"\n\xff" + key[1:] + b"\n" + rest):  # truncated, empty, key line not UTF-8
        entry.write_bytes(bad)
        with pytest.raises(RuntimeError, match=re.escape(str(entry))):
            backend.compile(ctx(b"a"))
    entry.write_bytes(blob)
    cute_seed._publish(str(entry), blob)  # racing writers: the loser's identical bytes are accepted
    with pytest.raises(RuntimeError, match="concurrent compile"):
        cute_seed._publish(str(entry), b"other")
    assert backend.compile(ctx(b"a"))[1] is True and len(list(seed.iterdir())) == 3  # no temp file survives

    # Missing LinkLibraries option, write error cleanup, and absent target spec in _Finder.
    opts.options.clear()
    assert cute_seed._link_digest(backend._dsl)
    with pytest.raises(TypeError):
        cute_seed._publish(str(seed / "broken.cute"), None)
    assert not list(seed.glob("*.tmp.*"))
    finder = cute_seed._Finder()
    sys.meta_path.insert(0, finder)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert finder.find_spec(cute_seed._TARGET) is None and finder not in sys.meta_path
