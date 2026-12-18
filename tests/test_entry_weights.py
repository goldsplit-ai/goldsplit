"""A bundle's own weights: what the file may hold, how a bundle carries it, and what SGLang loads because of it."""

import math
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from goldsplit import audit, entry_weights, receipts
from goldsplit.engine_tree import inspect_contribution, materialize_engine_tree
from goldsplit.eval.b300_registered_qualification import _kept_quality
from goldsplit.integrations import sglang_weights, vllm_plugin
from goldsplit.manifest import ManifestError, load_manifest
from goldsplit.registry import KernelImpl, KernelRegistry
from goldsplit.stack_manifest import ProposalContributionRef
from goldsplit.target_catalog import TargetResolutionError, default_target_catalog
from tests.support.e2e import REPO, run, safetensors
from tests.test_settlement import _context, _h, _stack

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

ROW = '\n[[ops]]\nslot = "weights"\nsource = "weights.safetensors"\n'
NODE = '\n[[ops]]\nslot = "model.layers.*.mlp"\nsource = "kernels/forward.py"\nentry = "forward"\n'
NORM, EXPERT = "layers.0.attn.q_norm.weight", "layers.0.ffn.experts.{}.w2"


def _f32(*values):
    return "F32", [len(values)] if len(values) > 1 else [], struct.pack(f"<{len(values)}f", *values)


SCALES = {EXPERT.format(expert) + ".input_scale": _f32(0.25 * (expert + 1)) for expert in (0, 1)}


def _bundle(root: Path, tensors, ops: str = ROW + NODE, competition: str = "") -> Path:
    (root / "kernels").mkdir(parents=True)
    source = REPO / "examples" / "miner_node_identity" / "kernels" / "forward.py"
    (root / "kernels" / "forward.py").write_text(source.read_text())
    (root / "weights.safetensors").write_bytes(tensors if isinstance(tensors, bytes) else safetensors(tensors))
    (root / "manifest.toml").write_text('bundle_id = "t"\nabi_version = "goldsplit-op-abi-v0"\n' + competition + ops)
    return root


def test_a_bundle_carries_its_weights_from_intake_to_the_engine(tmp_path, monkeypatch):
    catalog = default_target_catalog()
    bundle = _bundle(tmp_path / "entry", SCALES)
    seen = inspect_contribution(bundle, catalog=catalog)
    assert seen.target_id == "engine_weights"  # the one target whose roots hold the address
    ref = ProposalContributionRef(
        seen.target_id, seen.target_spec_digest, _content(bundle), seen.selected_payload_digest, _h("attribution"))
    tree = materialize_engine_tree(
        _stack(catalog, {seen.target_id: ref}), context=_context(catalog), catalog=catalog,
        resolver={("proposal", ref.artifact_digest): bundle}, destination=tmp_path / "tree")
    served = entry_weights.of_bundle(tree.root)
    assert served != bundle / "weights.safetensors" and entry_weights.read(served).keys() == SCALES.keys()
    for name, active, path in (("GOLDSPLIT_ACTIVE", "1", served), ("GOLDSPLIT_ACTIVE", "0", None)):
        monkeypatch.setenv("GOLDSPLIT_BUNDLE_PATH", str(tree.root))
        monkeypatch.setenv(name, active)
        assert entry_weights.active() == path
    # The scan reads the tensors, and the engine's own loader registers the address without importing anything for it.
    out = run("goldsplit.cli", "verify", str(tree.root))
    assert "[clean] weights <- weights/" in out and "[INTERFACE OK] model.layers.*.mlp" in out
    with pytest.raises(RuntimeError, match="'weights' has no vLLM binding"):
        vllm_plugin._bundle_slot_roles(str(tree.root))
    engine = '\n[competition]\ntarget = "engine"\nmode = "slot"\n'
    with pytest.raises(TargetResolutionError, match="manifest declares 'weights'"):  # Inkling's target stays as it was
        catalog.resolve_manifest(load_manifest(_bundle(tmp_path / "engine", SCALES, competition=engine)))
    for index, ops in enumerate((ROW + 'entry = "forward"\n', ROW + 'variant = "a"\n', ROW.replace(".safetensors", ".bin"))):
        with pytest.raises(ManifestError, match="takes a .safetensors 'source' and no other field"):
            load_manifest(_bundle(tmp_path / f"row{index}", SCALES, ops))


def _content(bundle: Path) -> str:
    from goldsplit.bundle_hash import content_hash

    return content_hash(bundle)


def test_only_an_entry_that_keeps_the_bests_weights_is_held_to_what_the_best_lost(tmp_path):
    catalog, lost = default_target_catalog(), (("pick_mismatch", "0.03"),)
    best, other = _bundle(tmp_path / "best", SCALES), _bundle(tmp_path / "other", {NORM: _f32(1.0, 2.0)})
    engine = '\n[competition]\ntarget = "engine_weights"\nmode = "slot"\n'
    kernels = _bundle(tmp_path / "kernels", SCALES, NODE, engine)
    (kernels / "weights.safetensors").unlink()
    resaved = _bundle(tmp_path / "resaved", dict(reversed(SCALES.items())), ROW + NODE.replace("*", "0"))
    seen = inspect_contribution(best, catalog=catalog)
    crowned = _stack(catalog, {seen.target_id: ProposalContributionRef(
        seen.target_id, seen.target_spec_digest, _content(best), seen.selected_payload_digest, _h("attribution"))})
    resolver = SimpleNamespace(resolve_proposal={_content(best): best}.__getitem__)
    over_best = SimpleNamespace(parent_stack=crowned, source_resolver=resolver, best_quality=lost)
    over_stock = SimpleNamespace(parent_stack=None, source_resolver=resolver, best_quality=lost)
    stock = (("pick_mismatch", "0"),)
    for root, best_is_crowned, best_is_stock in ((resaved, lost, None), (other, None, None), (kernels, stock, lost)):
        assert _kept_quality(SimpleNamespace(root=root), over_best) == best_is_crowned
        assert _kept_quality(SimpleNamespace(root=root), over_stock) == best_is_stock


def test_the_file_is_held_to_its_header_and_the_router_is_off_limits(tmp_path):
    path = tmp_path / "weights.safetensors"
    good = {NORM: _f32(1.0, 2.0), **SCALES}
    path.write_bytes(safetensors(good))
    identity = entry_weights.digest(path)
    path.write_bytes(safetensors(dict(reversed(good.items()))))
    assert entry_weights.digest(path) == identity and entry_weights.check(path).keys() == good.keys()
    path.write_bytes(safetensors({**good, NORM: _f32(1.0, 2.5)}))
    assert entry_weights.digest(path) != identity
    raw = safetensors(good)
    for data, reason in (
        (b"", "no safetensors header"), (raw[:40], "no safetensors header"), (raw[:-1], "does not hold"),
        (raw + b"\0", "bytes that no tensor names"), (safetensors({}), "holds no tensor"),
        (safetensors({NORM: ("F32", [3], bytes(8))}), "badly"), (safetensors({NORM: ("F32", [0], b"")}), "badly"),
        (safetensors({NORM: ("STR", [1], b"x")}), "badly"), (safetensors({"a/b": _f32(1.0)}), "badly"),
        (raw.replace(b'"layers.0.ffn.experts.1.w2', b'"layers.0.ffn.experts.0.w2'), "names a tensor twice"),
        (safetensors({NORM: _f32(1.0, math.nan)}), "infinite or undefined"),
        (safetensors({NORM: ("BF16", [2], b"\x80\x3f\x80\x7f")}), "infinite or undefined"),
        (safetensors({NORM: ("F8_E4M3", [2], b"\x38\x7f")}), "infinite or undefined"),
        (safetensors({"a.input_scale": _f32(0.0)}), "one positive F32 number"),
        (safetensors({"a.input_scale": _f32(1.0, 1.0)}), "one positive F32 number"),
    ):
        path.write_bytes(data)
        with pytest.raises(entry_weights.EntryWeightsError, match=reason):
            entry_weights.read(path)
    for name in ("layers.0.ffn.gate.bias", "model.layers.0.mlp.gate.weight", "layers.0.router.weight"):
        path.write_bytes(safetensors({name: _f32(1.0, 2.0)}))
        with pytest.raises(entry_weights.EntryWeightsError, match="expert router"):
            entry_weights.check(path)


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """SGLang's two readers (2026-12-15) over a checkpoint of two target experts, a norm and a drafter's expert."""

    exponents = torch.tensor([[-10, 0, -3, -2], [-4, -4, -9, -1]])
    scale = (exponents + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
    checkpoint = {NORM: torch.ones(2), **{
        f"{name}.{part}": value for name in (EXPERT.format(0), EXPERT.format(1), "mtp.0.ffn.experts.0.w2")
        for part, value in (("weight", torch.arange(-64, 64, dtype=torch.int8).reshape(2, 64)), ("scale", scale))}}

    class DefaultModelLoader:
        def _get_weights_iterator(self, source, *, resolved_source=None):
            return iter(checkpoint.items())

    loader = ModuleType("sglang.srt.model_loader.loader")
    loader.DefaultModelLoader = DefaultModelLoader
    loader._get_quantization_config = lambda model_config, load_config: model_config.nvfp4_moe_meta
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    for name, value in (("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path / "receipts")), ("GOLDSPLIT_ACTIVE", "1"),
                        ("GOLDSPLIT_BUNDLE_PATH", str(tmp_path / "entry"))):
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(audit._state, "rate", 1.0)
    registry = KernelRegistry()
    sglang_weights.install(registry)
    sglang_weights.install(registry)  # idempotent

    def load(tensors=None, *, draft=False):
        registry.clear()
        if tensors is not None:
            if not (tmp_path / "entry").exists():
                _bundle(tmp_path / "entry", {})
            (tmp_path / "entry" / "weights.safetensors").write_bytes(safetensors(tensors))
            registry.register(KernelImpl("weights", "test", entry_weights.active))
            registry.enable()
        source = SimpleNamespace(model_config=SimpleNamespace(is_draft_model=draft))
        return dict(DefaultModelLoader()._get_weights_iterator(source))

    def built_for(*, draft=False):
        config = SimpleNamespace(is_draft_model=draft, nvfp4_moe_meta=None)
        return loader._get_quantization_config(config, None), config.nvfp4_moe_meta

    return SimpleNamespace(load=load, built_for=built_for, stock=checkpoint, registry=registry, scale=scale,
                           receipts=lambda kind: receipts.collect(tmp_path / "receipts", kind))


def test_router_weight_is_refused_before_assembly_registration_and_serving(tmp_path, engine):
    from goldsplit import seam
    from goldsplit.engine_tree import EngineTreeError

    tensors = {"layers.0.ffn.gate.bias": _f32(1., 2.)}
    bundle = _bundle(tmp_path / "control", tensors, ROW)
    (bundle / "kernels/forward.py").unlink()
    with pytest.raises(EngineTreeError, match="expert router"):
        inspect_contribution(bundle, catalog=default_target_catalog())
    with pytest.raises(entry_weights.EntryWeightsError, match="expert router"):
        seam._load_bundle_into_registry(str(bundle))
    with pytest.raises(entry_weights.EntryWeightsError, match="expert router"):
        engine.load(tensors)
    with pytest.raises(entry_weights.EntryWeightsError, match="expert router"):
        engine.built_for()


def test_the_engine_loads_the_bundles_tensors_over_the_checkpoints(engine):
    served = engine.load({NORM: _f32(3.0, 4.0)})
    assert served.keys() == engine.stock.keys() and served[NORM].tolist() == [3.0, 4.0]
    assert all(served[name] is engine.stock[name] for name in served if name != NORM)
    assert engine.built_for() == (None, None)  # no input scales, so the experts keep their format
    (done,), (counted,) = engine.receipts("completed"), engine.receipts("audit")
    assert done["slot"] == counted["slot"] == "weights" and (counted["n"], counted["worst_frac"]) == (2, 1.0)
    stock = engine.load()
    assert stock.keys() == engine.stock.keys() and all(stock[name] is engine.stock[name] for name in stock)
    for tensors, reason in (({NORM: _f32(1.0, 2.0, 3.0)}, "in the bundle and torch.float32 \\(2,\\) in the model"),
                            ({NORM: ("F16", [2], bytes(4))}, "torch.float16 \\(2,\\) in the bundle"),
                            ({"layers.9.attn.q_norm.weight": _f32(1.0, 2.0)}, "holds no tensor of 1 names"),
                            (dict(list(SCALES.items())[:1]), "all together or not at all")):
        with pytest.raises(ValueError, match=reason):
            engine.load(tensors)
    assert engine.receipts("failed")[0]["slot"] == "weights"


def test_input_scales_switch_the_target_experts_to_four_bit_inputs_exactly(engine):
    served = engine.load(SCALES)
    # The loader alone hears of the format: the config it was handed, which the launch options share, stays as it was.
    assert engine.built_for() == ({"group_size": 16, "exclude_modules": []}, None)
    assert engine.built_for(draft=True) == (None, None)
    for expert in (0, 1):
        name = EXPERT.format(expert)
        assert name + ".scale" not in served and served[name + ".weight"].dtype == torch.uint8
        assert torch.equal(served[name + ".weight"].view(torch.int8), engine.stock[name + ".weight"])
        block, whole = served[name + ".weight_scale"], served[name + ".weight_scale_2"]
        assert block.dtype == torch.float8_e4m3fn and whole.shape == () and whole.dtype == torch.float32
        assert torch.equal(block.float() * whole, engine.scale.float().repeat_interleave(2, dim=-1))
        assert served[name + ".input_scale"].item() == 0.25 * (expert + 1)
    drafter = "mtp.0.ffn.experts.0.w2"
    assert served[drafter + ".scale"] is engine.stock[drafter + ".scale"]
    assert engine.load(SCALES, draft=True).keys() == engine.stock.keys()  # the drafter's own load keeps the format
    with pytest.raises(ValueError, match="span more than an 8-bit float holds"):
        sglang_weights._rescaled(torch.tensor([[100, 115]], dtype=torch.uint8).view(torch.float8_e8m0fnu))
