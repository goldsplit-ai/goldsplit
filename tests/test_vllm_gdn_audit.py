"""Exercise both GDN representations through the actual vLLM audit dispatcher."""

import hashlib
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


def _updates(n, width):
    rand = torch.Generator().manual_seed(42)
    key = torch.nn.functional.normalize(torch.randn(n, width, 128, generator=rand), dim=-1)
    delta = torch.randn(n, width, 128, generator=rand)
    buf = torch.zeros(n, width, 260)
    # Scatter each component into the four-component columns of its source lane.
    i = torch.arange(128)
    buf[:, :, (i % 8 // 4) * 64 + (i // 32) * 16 + (i % 32 // 8) * 4 + i % 4] = key
    buf[:, :, 128:256] = delta
    buf[:, :, 256:258] = 0.875
    return key, delta, buf.view(torch.bfloat16).flatten(1)


@pytest.mark.parametrize("bad", ["", "mrope", "updates", "outputs", "convolution", "ordinary", "no-state"])
def test_prefixes_and_following_acceptance(monkeypatch, tmp_path, bad):
    """Incorrect updates must fail even if the current layer returned perfect outputs."""
    n, width = 8, 4
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))
    monkeypatch.setitem(audit._state, "rate", 1.0)
    for owner, field in ((audit, "_stats"), (receipts, "_CALLS"), (sglang_nodes, "_pooled"),
                         (sglang_nodes, "_noise")):
        monkeypatch.setattr(owner, field, {})
    monkeypatch.setattr(sglang_nodes, "_WINDOW", n)
    monkeypatch.setattr(sglang_nodes, "_PIECE", 3 * 128 * 128)
    slots = torch.arange(1, 1 + n * width).reshape(n, width)
    md = GDNAttentionMetadata(num_spec_decodes=n, spec_state_indices_tensor=slots,
        spec_query_start_loc=torch.arange(n + 1) * width, num_accepted_tokens=torch.ones(n, dtype=torch.long),
        spec_token_indx=None, non_spec_state_indices_tensor=None, checkpoint=None)
    conv = torch.ones(n * width + 1, 2)
    state = torch.zeros(n * width + 1, 1, 128, 128, dtype=torch.bfloat16)
    mod = torch.nn.Identity()
    mod.kv_cache, mod.prefix = (conv, state), "linear"
    ctx = SimpleNamespace(attn_metadata={"linear": md})
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(
        is_forward_context_available=lambda: True, get_forward_context=lambda: ctx))
    key, delta, encoded = _updates(n, width)
    first = torch.arange(n) * 20
    base = torch.zeros(n, 128, 128)
    starts = []

    def stock(x, positions):
        ids = md.spec_state_indices_tensor
        value = state[ids[torch.arange(n), md.num_accepted_tokens - 1], 0].float()
        starts.append(value.clone())
        for j in range(width):
            value = torch.addcmul(value * 0.875, delta[:, j, :, None], key[:, j, None, :])
            state[ids[:, j], 0] = value.bfloat16()
        return x.clone()

    def candidate(m, x, positions):
        ids = md.spec_state_indices_tensor
        if bad == "ordinary":
            return stock(x, positions)
        if bad != "no-state":
            state[ids[:, 0], 0] = base.bfloat16()
            state.flatten(1)[ids[:, 1], :encoded.size(1)] = encoded
        if bad == "updates":
            state.flatten(1)[ids[:, 1], 256:512] = 0
        if bad == "convolution":
            conv.zero_()
        return x * 5 if bad == "outputs" else x.clone()

    reg = KernelRegistry()
    slot = "model.layers.0"
    reg.register(KernelImpl(slot, "control", candidate, eligibility=Eligibility()))
    reg.enable()
    run = make_vllm_node_dispatcher(slot, mod, stock, [], registry=reg)
    x = torch.ones(n * width, 2)
    def positions(offset):
        tokens = offset.repeat_interleave(width)
        return tokens.unsqueeze(0).expand(3, -1) if bad == "mrope" else tokens

    run(x, positions=positions(first))
    stats = audit._stats[slot]
    assert bool(stats["violations"]) == (bad not in ("", "mrope", "ordinary"))
    if bad not in ("", "mrope"):
        return
    # Reorder all requests, accept every possible length, leave the miner's
    # packed bytes intact for its next call.
    assert torch.equal(state.flatten(1)[slots[:, 1], :encoded.size(1)].view(torch.int16), encoded.view(torch.int16))
    accepted = torch.arange(n) % width + 1
    for j in range(width):
        after = torch.addcmul(base * 0.875, delta[:, j, :, None], key[:, j, None, :])
        base = torch.where((accepted > j)[:, None, None], after, base)
    base = base.bfloat16().float().flip(0)
    md.num_accepted_tokens = accepted.flip(0)
    md.spec_state_indices_tensor = slots.flip(0)
    run(x, positions=positions((first + accepted).flip(0)))
    assert torch.equal(starts[2], base) and torch.equal(starts[3], base)
    assert not stats["violations"] and not stats["compare_errors"]
    # Reusing the same blocks for unrelated prompt positions must discard the shadow.
    state.zero_()
    base.zero_()
    run(x, positions=positions(torch.zeros_like(first)))
    assert not starts[-1].any()


def test_short_mixed_verifications_leave_other_rows_alone():
    """One short packed reply, a materialized checkpoint, prefill and padding share a call."""
    slots = torch.arange(1, 13).view(3, 4)
    md = GDNAttentionMetadata(num_spec_decodes=3, spec_state_indices_tensor=slots,
        spec_query_start_loc=torch.tensor([0, 2, 6, 6]), num_accepted_tokens=torch.ones(3, dtype=torch.long),
        spec_token_indx=torch.arange(3, 9), non_spec_state_indices_tensor=torch.tensor([13]),
        checkpoint=SimpleNamespace(state_indices=torch.tensor([7])))
    buffer = torch.zeros(14, 2, 128, 128, dtype=torch.bfloat16)
    assert supports((torch.empty(0), buffer), md)
    assert not supports((torch.empty(0), buffer.float()), md)
    key, delta, encoded = _updates(2, 4)
    buffer[2].flatten(1)[:, :1040] = encoded[:, :1040]
    buffer[6].flatten(1)[:, :2080] = encoded
    buffer[13].fill_(3)
    live = torch.arange(1, 14)
    history = {}
    state = SpeculativeStates(buffer, md, torch.arange(9), history, live)
    state.observe(live, [buffer[live]])
    assert set(history) == {1} and history[1][0] == 3
    one = delta[:, 0, :, None] * key[:, 0, None, :]
    two = torch.addcmul(one * 0.875, delta[:, 1, :, None], key[:, 1, None, :])
    actual = state.values(live)
    assert torch.equal(actual[:2], torch.stack([one, two]).bfloat16())
    assert torch.equal(actual[2:].view(torch.int16), buffer[3:].view(torch.int16))
    # A malformed record in just one head must leave the whole request on the physical check.
    buffer[2, 1].view(torch.float32).flatten()[256] = float("nan")
    state = SpeculativeStates(buffer, md, torch.arange(9), history, live)
    state.observe(live, [buffer[live]])
    assert not history and torch.equal(state.values(live).view(torch.int16), buffer[live].view(torch.int16))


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
