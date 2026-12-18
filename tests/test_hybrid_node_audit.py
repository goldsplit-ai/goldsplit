"""The hybrid node audit restores compact KV and linear state by model layer."""

from types import SimpleNamespace as NS

import pytest
import torch

from goldsplit.integrations.sglang_nodes import _state_rows


def test_hybrid_layer_must_map_to_its_own_graded_state():
    temporal = torch.zeros(1, 4, 3)
    pool = NS(mamba_cache=NS(temporal=temporal, conv=[]))
    requests = NS(mamba_pool=pool, mamba_map={10: 0}, get_mamba_indices=lambda x: x,
                  translate_mamba_indices=lambda x: x)
    keys = [torch.zeros(4, 3) for _ in range(2)]
    cache = NS(full_attention_layer_id_mapping={3: 0, 11: 1}, full_kv_pool=NS(k_buffer=keys))
    runner = NS(req_to_token_pool=requests, token_to_kv_pool=cache)
    batch = NS(req_pool_indices=torch.tensor([1]), out_cache_loc=torch.tensor([2]), mamba_track_indices=None)
    (buf, _, idx, _), = _state_rows(runner, (batch,), 11)
    assert buf is keys[1] and idx.tolist() == [2]
    (buf, _, idx, _), = _state_rows(runner, (batch,), 10)
    assert buf.data_ptr() == temporal.data_ptr() and idx.tolist() == [1]
    with pytest.raises(RuntimeError, match="no audited hybrid"):
        _state_rows(runner, (batch,), 12)
