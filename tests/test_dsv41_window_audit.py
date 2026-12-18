"""The stock twin and the candidate must enter with the same request-window state."""

from types import SimpleNamespace as NS

import pytest
import torch

from goldsplit.integrations import sglang_nodes as nodes


def pages(layers=1):
    return NS(page_size=4, kv_layout="v41_new", size=24,
              kv_buffer=[torch.zeros(8, 4 * 528, dtype=torch.uint8) for _ in range(layers)])


def setup_pool():
    layout = NS(req=torch.tensor([2, 1, 2]), size=12, direct=False)
    window = NS(state=pages(2), workspace=pages(), capacity=8, num_slots=3,
                tags=torch.full((2, 28), -1), layout=layout, prepared=(1, False))
    index = NS(index_k_with_scale_buffer=[torch.zeros(8, 2 * 68, dtype=torch.uint8)],
               use_fp4_indexer=True, page_size=2, index_head_dim=128)
    state = NS(request_scoped=True, ring_size=6, kv_score_buffer=NS(kv_score=torch.zeros(24, 1024)))
    mapping = (2, 0, pages())
    pool = NS(request_window=window, swa_kv_pool=None, unified_kv_pool=None, page_size=8,
              num_req_slots=3, sliding_window=3, _stage_start=2, _stage_end=4,
              layer_mapping=[None, None, mapping, mapping], sources_by_ratio={2: [2]},
              index_pools={2: index}, compress_state_pools=[None, None, state, None])
    batch = NS(req_pool_indices=torch.tensor([2, 1, 2]), out_cache_loc=torch.tensor([8, 15, 8]),
               forward_mode=NS(is_idle=lambda: False))
    return NS(req_to_token_pool=NS(), token_to_kv_pool=pool), batch


def test_twin_rewinds_ring_tags_workspace_and_compressor():
    runner, batch = setup_pool()
    pool = runner.token_to_kv_pool
    window = pool.request_window
    layout = window.layout
    workspace = window.workspace.kv_buffer[0]
    state = window.state.kv_buffer[0]
    compressed = pool.layer_mapping[2][2].kv_buffer[0]
    index = pool.index_pools[2].index_k_with_scale_buffer[0]
    pairs = pool.compress_state_pools[2].kv_score_buffer.kv_score
    rows = nodes._cache_rows(pool, batch, 2)
    assert [ix.tolist() for _, _, ix, _ in rows] == [
        [0, 1, 2], [2, 3, 4, 5], list(range(8, 24)), [1], [2, 3], [1, 2]
    ]
    assert len(nodes._cache_rows(pool, batch, 3)) == 3
    assert len(nodes._cache_rows(pool, batch, None)) == 8

    def stock(_):
        assert window.layout is layout and window.prepared == (1, False)
        window.layout, window.prepared = None, (0, False)
        workspace[2, 528] = 56
        workspace[2, 528 + 512] = 127
        state[5].copy_(workspace[2])
        window.tags[0, 21] = 45
        compressed[1, 0] = 9
        index[3, 0], index[3, 128] = 0x22, 127
        pairs[17, 8] += 2
        return torch.tensor([1.0])

    expected, twin = nodes._references("mlp", torch.nn.Identity(), stock, runner, (batch,), {}, 2)
    assert all(torch.count_nonzero(part) == 0 for part in twin)
    assert window.layout is layout and window.prepared == (1, False)
    assert (window.tags == -1).all()
    assert not any(t.any() for t in (state, workspace, compressed, index, pairs))
    output = stock(batch)
    assert nodes._values(*rows[1])[3, 1, 0] == 1
    assert nodes._values(*rows[4])[1, 0, 0] == 1
    window.tags[0, 21] = 46
    pairs[17, 8] = 1
    errors = nodes._errors([(output, 0)], rows, expected)
    assert errors[3].max() == 1 and errors[-1].max() == 0.5


def test_dspark_and_plain_paged_storage_use_distinct_addresses():
    runner, batch = setup_pool()
    pool = runner.token_to_kv_pool
    pool.swa_kv_pool, pool.request_window = pool.request_window.state, None
    pool.swa_req_ring_size = 8
    pool.swa_valid_from = torch.tensor([0, 8, 10])
    rows = nodes._cache_rows(pool, batch, 3)
    assert rows[0][0] is pool.swa_valid_from and rows[0][2].tolist() == [1, 2]
    assert rows[1][2].tolist() == [2, 3, 4, 5]
    pool.swa_valid_from = pool.swa_req_ring_size = None
    pool.translate_loc_from_full_to_swa = lambda loc: loc - 8
    assert nodes._cache_rows(pool, batch, 3)[0][2].tolist() == [0, 1]
    pool.unified_kv_pool = object()
    with pytest.raises(RuntimeError, match="sliding-window"):
        nodes._cache_rows(pool, batch, 3)


def test_idle_uses_its_own_scratch_and_malformed_windows_fail_closed():
    runner, batch = setup_pool()
    pool = runner.token_to_kv_pool
    batch.forward_mode.is_idle = lambda: True
    pool.request_window.layout = None
    assert nodes._cache_rows(pool, batch, 2)[0][2].tolist() == [0, 1]
    pool.request_window.tags = torch.zeros(2, 8, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="request window"):
        nodes._cache_rows(pool, batch, 2)
