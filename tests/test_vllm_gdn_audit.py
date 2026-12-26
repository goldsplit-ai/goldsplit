"""Exercise representation-agnostic GDN shadow-state auditing through the vLLM dispatcher."""

import hashlib
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from goldsplit import audit, receipts
from goldsplit.engine_tree import MaterializedEngineTree
from goldsplit.eval.oci_backend import CONTAINER_ENGINE_WORKER_POLICY, OCIBackendError
from goldsplit.eval.oci_worker_policy import worker_policy_files
from goldsplit.integrations import sglang_nodes
from goldsplit.integrations.vllm_gdn_audit import SpeculativeStates, supports
from goldsplit.integrations.vllm_plugin import make_vllm_node_dispatcher
from goldsplit.registry import Eligibility, KernelImpl, KernelRegistry


class GDNAttentionMetadata(SimpleNamespace):
    """Only the fields read by the pinned adapter."""


@pytest.mark.parametrize("mode", ["private", "deferred", "mrope", "ordinary", "dropped-state", "bad-boundary",
                                  "bad-boundary-diluted", "bad-outputs", "bad-conv"])
def test_shadow_stock_and_multistep_detection(monkeypatch, tmp_path, mode):
    """Any private speculative representation passes; dropped state or bad boundary materialization fails."""
    n, width, dim, block_size = 8, 4, 16, 64
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))
    monkeypatch.setitem(audit._state, "rate", 1.0)
    for owner, field in ((audit, "_stats"), (receipts, "_CALLS"), (sglang_nodes, "_pooled"), (sglang_nodes, "_noise")):
        monkeypatch.setattr(owner, field, {})
    monkeypatch.setattr(sglang_nodes, "_WINDOW", n)
    monkeypatch.setattr(sglang_nodes, "_PIECE", 3 * 16 * 16)
    slots = torch.arange(1, 1 + n * width).reshape(n, width)
    extra = torch.arange(1 + n * width, 1 + n * width + 64) if mode == "bad-boundary-diluted" else None
    md = GDNAttentionMetadata(
        num_spec_decodes=n, spec_state_indices_tensor=slots, spec_query_start_loc=torch.arange(n + 1) * width,
        num_accepted_tokens=torch.ones(n, dtype=torch.long), spec_token_indx=None,
        non_spec_state_indices_tensor=extra, checkpoint=None,
    )
    conv, state = torch.ones(n * width + 65, 2), torch.zeros(n * width + 65, 1, dim, dim, dtype=torch.bfloat16)
    mod = torch.nn.Identity()
    mod.kv_cache, mod.prefix, mod.cache_config = (conv, state), "linear", SimpleNamespace(mamba_block_size=block_size)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(
        is_forward_context_available=lambda: True, get_forward_context=lambda: SimpleNamespace(attn_metadata={"linear": md})))
    rand = torch.Generator().manual_seed(42)
    key = torch.nn.functional.normalize(torch.randn(3, n, width, dim, generator=rand), dim=-1)
    delta, query = torch.randn(3, n, width, dim, generator=rand), torch.randn(3, n, width, dim, generator=rand)
    step_idx, starts, private_log = [0], [], {}

    def _recur(init, s):
        value, outs, hist = init.clone(), [], []
        for j in range(width):
            value = torch.addcmul(value * 0.875, delta[s, :, j, :, None], key[s, :, j, None, :])
            hist.append(value.bfloat16())
            outs.append((value * query[s, :, j, None, :]).sum(-1))
        return torch.stack(outs, dim=1).reshape(n * width, dim), hist

    def _materialize(record=False):
        ids = md.spec_state_indices_tensor
        value = state[ids[torch.arange(n), md.num_accepted_tokens - 1], 0].float()
        if record:
            starts.append(value.clone())
        out, hist = _recur(value, step_idx[0])
        for j, mat in enumerate(hist):
            state[ids[:, j], 0] = mat
        return out

    def candidate(m, x, positions):
        if mode in ("ordinary", "bad-conv"):
            if mode == "bad-conv":
                conv.zero_()
            return _materialize()
        ids, tok = md.spec_state_indices_tensor, (positions[0] if positions.ndim == 2 else positions)[::width].tolist()
        init = torch.stack([
            private_log[int(ids[i, 0])][1][int(md.num_accepted_tokens[i]) - 1].float()
            if int(ids[i, 0]) in private_log and private_log[int(ids[i, 0])][0] + int(md.num_accepted_tokens[i]) == tok[i]
            else state[ids[i, int(md.num_accepted_tokens[i]) - 1], 0].float()
            for i in range(n)
        ])
        out, hist = _recur(init, step_idx[0])
        for i in range(n):
            b0, at = int(ids[i, 0]), tok[i]
            if mode == "deferred":
                state[ids[i, 1], 0].fill_(-7.0)
            else:
                state[ids[i, 0], 0], state[ids[i, 1], 0] = init[i].bfloat16(), 3.25
            if (at + 2 * width - 1) // block_size > at // block_size and not mode.startswith("bad-boundary"):
                for j, mat in enumerate(hist):
                    state[ids[i, j], 0] = mat[i]
                private_log.pop(b0, None)
            elif mode != "dropped-state":
                private_log[b0] = (at, [mat[i].clone() for mat in hist])
        return out * 5 if mode == "bad-outputs" else out

    reg, slot = KernelRegistry(), "model.layers.0"
    reg.register(KernelImpl(slot, "control", candidate, eligibility=Eligibility()))
    reg.enable()
    run = make_vllm_node_dispatcher(slot, mod, lambda x, positions: _materialize(record=True), [], registry=reg)
    x = torch.ones(n * width, dim)
    pos = lambda off: off.repeat_interleave(width).unsqueeze(0).expand(3, -1) if mode == "mrope" else off.repeat_interleave(width)
    first = torch.full((n,), 10, dtype=torch.long)
    run(x, positions=pos(first))
    stats = audit._stats[slot]
    if mode in ("bad-outputs", "bad-conv"):
        assert stats["violations"]
        return
    assert not stats["violations"] and not stats["compare_errors"]
    step_idx[0], accepted = 1, torch.arange(n) % width + 1
    md.num_accepted_tokens, md.spec_state_indices_tensor = accepted.flip(0), slots.flip(0)
    run(x, positions=pos((first + accepted).flip(0)))
    if mode == "dropped-state":
        assert stats["violations"]
        return
    assert not stats["violations"] and not stats["compare_errors"]
    assert torch.equal(starts[2], starts[3]) and not torch.allclose(starts[2], torch.full_like(starts[2], 3.25))
    step_idx[0], boundary = 2, torch.full((n,), block_size - width, dtype=torch.long)
    state.zero_()
    private_log.clear()
    # Diluted case crosses boundary on only 2 of 8 requests amidst 64 passing non-spec blocks; dedicated boundary window catches it.
    boundary[2:] = 10 if mode == "bad-boundary-diluted" else block_size - width
    md.num_accepted_tokens, md.spec_state_indices_tensor = torch.ones(n, dtype=torch.long), slots
    run(x, positions=pos(boundary))
    assert bool(stats["violations"]) == mode.startswith("bad-boundary")


def test_boundary_and_mixed_rows_keep_public_checks_exact():
    """Interior scratch skips physical compare while checkpoints, non-spec, and boundary slots stay checked."""
    slots = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
    md = GDNAttentionMetadata(
        num_spec_decodes=3, spec_state_indices_tensor=slots, spec_query_start_loc=torch.tensor([0, 2, 6, 6]),
        num_accepted_tokens=torch.ones(3, dtype=torch.long), spec_token_indx=torch.arange(3, 9),
        non_spec_state_indices_tensor=torch.tensor([13]), checkpoint=SimpleNamespace(state_indices=torch.tensor([7])),
    )
    buffer, positions, live, history = torch.zeros(14, 2, 16, 16, dtype=torch.bfloat16), torch.tensor([0, 0, 0, 60, 61, 10, 11, 12, 13]), torch.arange(1, 14), {}
    assert supports((torch.empty(0), buffer), md) and supports((torch.empty(0), buffer.float()), md) and not supports((buffer,), md)
    state = SpeculativeStates(buffer, md, positions, history, live, block_size=64)
    keep, bound = state.graded_rows(live)
    assert [int(live[i]) for i in keep] == [5, 6, 7, 8, 9, 10, 11, 12, 13] and [int(live[i]) for i in bound] == [1, 2]
    state.remember(live, [buffer[live]])
    assert set(history) == {1} and history[1][0] == 60
    md.checkpoint, positions[3] = None, 10
    keep, bound = SpeculativeStates(buffer, md, positions, history, live, block_size=64).graded_rows(live)
    assert [int(live[i]) for i in keep] == [9, 10, 11, 12, 13] and bound == []


def test_vllm_audit_mounts_are_read_only_and_content_bound(tmp_path):
    """Untimed sessions consume exactly the installed validator adapters."""
    tree = MaterializedEngineTree(tmp_path, "", "", (), None)
    args = tree, tmp_path, CONTAINER_ENGINE_WORKER_POLICY, OCIBackendError
    timed, _ = worker_policy_files(*args)
    mounts, stamps = worker_policy_files(*args, vllm_audit=True)
    assert mounts[:1] == timed and len(mounts) == 3
    for mount in mounts[1:]:
        source = Path(mount.split("src=")[1].split(",")[0])
        assert mount.endswith(f"/integrations/{source.name},bind-propagation=rprivate,readonly")
        assert stamps[f"GOLDSPLIT_CONTROLLER_{source.stem.upper()}_SHA256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    # A timed engine gets the same adapters only for a bundle that claims the drafter's output head.
    claims = MaterializedEngineTree(tmp_path / "tree", "", "", (), "manifest.toml")
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples/miner_node_identity", claims.root)
    manifest = (claims.root / "manifest.toml").read_text()
    for slot, expected in (("logits_processor", timed), ("model.mtp.logits_processor", mounts)):
        (claims.root / "manifest.toml").write_text(manifest.replace("model.layers.*.mlp", slot))
        assert worker_policy_files(claims, *args[1:])[0] == expected
