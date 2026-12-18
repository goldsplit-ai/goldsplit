"""Select raw writable pages, tags and pending pairs for the DeepSeek-V4 node audit."""

from __future__ import annotations

from functools import partial

import torch

# The sixteen E2M1 values, indexed by their four-bit code.
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _nibbles(rows: torch.Tensor) -> torch.Tensor:
    """Unpack two E2M1 codes per byte, the even index in the low nibble."""
    return torch.stack((rows & 0x0F, rows >> 4), -1).reshape(*rows.shape[:-1], -1)


def _fp8_page_values(raw: torch.Tensor, *, page: int, data: int, tile: int, scale: int,
                     rope: int) -> torch.Tensor:
    """A page of ``data``-byte token rows, then ``scale`` exponent bytes per token.

    The quantized head of each row is E4M3 with one UE8M0 exponent per ``tile``
    values; a ``rope`` tail, when present, is kept as BF16.
    """
    n = raw.shape[0]
    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[1] < page * (data + scale):
        raise RuntimeError("unrecognized paged DeepSeek-V4 cache layout")
    rows = raw[:, : page * data].reshape(n, page, data)
    quantized = data - rope * 2
    values = rows[..., :quantized].view(torch.float8_e4m3fn).float()
    exponents = raw[:, page * data : page * (data + scale)].reshape(n, page, scale)
    scales = torch.exp2(exponents[..., : quantized // tile].float() - 127)
    values = (values.reshape(n, page, quantized // tile, tile) * scales.unsqueeze(-1))
    values = values.reshape(n, page, quantized)
    if not rope:
        return values
    rotary = rows[..., quantized:].contiguous().view(torch.bfloat16).float()
    return torch.cat((values, rotary), -1)


def _fp4_page_values(raw: torch.Tensor, *, page: int, data: int, tile: int,
                     scale: int) -> torch.Tensor:
    """A page of packed E2M1 token rows, then one E4M3 scale per ``tile`` values."""
    n = raw.shape[0]
    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[1] < page * (data + scale):
        raise RuntimeError("unrecognized paged DeepSeek-V4 FP4 cache layout")
    values = _E2M1.to(raw.device)[_nibbles(raw[:, : page * data].reshape(n, page, data)).long()]
    scales = raw[:, page * data : page * (data + scale)].reshape(n, page, scale)
    scales = scales.view(torch.float8_e4m3fn).float()
    return (values.reshape(n, page, scale, tile) * scales.unsqueeze(-1)).reshape(n, page, data * 2)


def _fp4_index_values(raw: torch.Tensor, *, page: int, head: int) -> torch.Tensor:
    """An index page: packed E2M1 keys, then one UE8M0 exponent per 32 values."""
    n, payload, scale = raw.shape[0], head // 2, head // 32
    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[1] != page * (payload + scale):
        raise RuntimeError("unrecognized paged DeepSeek-V4 index cache layout")
    values = _E2M1.to(raw.device)[_nibbles(raw[:, : page * payload].reshape(n, page, payload)).long()]
    scales = torch.exp2(raw[:, page * payload :].reshape(n, page, scale).float() - 127)
    return (values.reshape(n, page, scale, 32) * scales.unsqueeze(-1)).reshape(n, page, head)


def _uniform_fp8_page_values(raw: torch.Tensor, *, page: int) -> torch.Tensor:
    """TRT-LLM stores all 512 NoPE/RoPE values as E4M3 with fixed unit scale.

    The pool still declares V4, but has neither packed scales nor a BF16 tail
    (SGLang fork 5e72ce5, DeepSeekV4UniformFP8KVPool).
    """
    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[1] != page * 512:
        raise RuntimeError("unrecognized uniform-FP8 DeepSeek-V4 cache layout")
    return raw.view(torch.float8_e4m3fn).float().reshape(raw.shape[0], page, 512)


def _interleaved(held, raw: torch.Tensor, *, page: int, data: int, scale: int, **rest) -> torch.Tensor:
    """The same encoding with each token's scales right after its data, read as the page-split form."""
    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[1] < page * (data + scale):
        raise RuntimeError("unrecognized interleaved DeepSeek-V4 cache layout")
    rows = raw[:, : page * (data + scale)].reshape(raw.shape[0], page, data + scale)
    split = torch.cat((rows[..., :data].flatten(1), rows[..., data:].flatten(1)), 1)
    return held(split, page=page, data=data, scale=scale, **rest)


# The paged FlashMLA layouts a pool declares, by their runtime name.
_LAYOUTS = {
    "v4": partial(_fp8_page_values, data=576, tile=64, scale=8, rope=64),
    "v41": partial(_fp8_page_values, data=512, tile=32, scale=16, rope=0),
    "v41_fp4": partial(_fp4_page_values, data=256, tile=16, scale=32),
    "v41_new": partial(_interleaved, _fp8_page_values, data=512, tile=32, scale=16, rope=0),
    "v41_fp4_new": partial(_interleaved, _fp4_page_values, data=256, tile=16, scale=32),
}


def _page_format(kv_pool):
    layout = getattr(kv_pool, "kv_layout", None)
    name, dtype = getattr(layout, "value", layout), kv_pool.kv_buffer[0].dtype
    held = (_uniform_fp8_page_values if name == "v4" and dtype == torch.float8_e4m3fn
            else _LAYOUTS.get(name) if dtype == torch.uint8 else None)
    if held is None:
        raise RuntimeError(f"unrecognized DeepSeek-V4 cache layout {layout!r}")
    return partial(held, page=int(kv_pool.page_size))


def _slot_pages(slots, capacity, page):
    if capacity <= 0 or capacity % page:
        raise RuntimeError("DeepSeek-V4 request ring must contain whole pages")
    count = capacity // page
    return (slots[:, None] * count + torch.arange(count, device=slots.device)).flatten()


def _window_rows(pool, batch, full, slots):
    """A request window commits workspace rows to per-slot pages and position tags."""
    swa = getattr(pool, "swa_kv_pool", None)
    window = getattr(pool, "request_window", None)
    ring = getattr(pool, "swa_req_ring_size", None)
    if pool.unified_kv_pool is not None or (swa is None) == (window is None):
        raise RuntimeError("unrecognized DeepSeek-V4 sliding-window storage")
    rows = []
    if window is not None:
        swa = window.state
        workspace = window.workspace
        if (ring is not None or window.num_slots != pool.num_req_slots
                or window.tags.dtype != torch.int64 or window.tags.ndim != 2
                or window.tags.shape[0] != len(swa.kv_buffer)
                or window.tags.shape[1] < window.capacity * window.num_slots
                or len(workspace.kv_buffer) != 1 or workspace.page_size != swa.page_size
                or workspace.kv_layout != swa.kv_layout):
            raise RuntimeError("unrecognized DeepSeek-V4 request window")
        idle = batch.forward_mode.is_idle()
        layout = None if idle else window.layout
        if layout is not None:
            if layout.direct:
                raise RuntimeError("direct DeepSeek-V4 request windows are not audited")
            slots = torch.cat((slots, layout.req.long())).unique()
        # One scratch buffer serves every layer. Idle ranks prepare one empty history.
        # A late-layer tail can replace the layout during the model call.
        groups = 1 if idle else batch.req_pool_indices.numel()
        extent = groups * pool.sliding_window + full.numel()
        if layout is not None:
            extent = max(extent, layout.size)
        if extent > workspace.size:
            raise RuntimeError("DeepSeek-V4 workspace does not cover the forward")
        count = (extent + swa.page_size - 1) // swa.page_size
        rows.append((workspace.kv_buffer[0], 0, torch.arange(count, device=slots.device),
                     _page_format(workspace)))
        ring = window.capacity
    if ring is not None:
        windows = _slot_pages(slots, ring, swa.page_size)
    else:
        windows = torch.unique(pool.translate_loc_from_full_to_swa(full).long() // swa.page_size)
    valid_from = getattr(pool, "swa_valid_from", None)
    if valid_from is not None:
        rows.append((valid_from, 0, slots, valid_from.dtype))
    return swa, windows, slots, rows


def dsv4_state_rows(pool, batch, layer: int | None = None) -> list[tuple] | None:
    """Return the paged rows a call may write and their formats, or None for other pools.

    Every layer writes its sliding-window pages. A kv-source layer also writes the
    compressed pages, the index pages and, at ratio 2, the pending-pair ring of
    each request; the other layers of its ratio only read them.
    """
    mapping = getattr(pool, "layer_mapping", None)
    if mapping is None:
        return None
    full = batch.out_cache_loc.long()
    pages = torch.unique(full // pool.page_size)
    slots = batch.req_pool_indices.long().unique()
    swa, windows, slots, rows = _window_rows(pool, batch, full, slots)
    window = getattr(pool, "request_window", None)
    if window is not None:
        tags = _slot_pages(slots, window.capacity, 1)
    window_held = _page_format(swa)
    for index in range(pool._stage_start, pool._stage_end) if layer is None else [layer]:
        item = mapping[index] if 0 <= index < len(mapping) else None
        if item is None:
            raise RuntimeError(f"layer {index} has no DeepSeek-V4 cache in this pool")
        window_id = index - pool._stage_start
        rows.append((swa.kv_buffer[window_id], 0, windows, window_held))
        if window is not None:
            rows.append((window.tags[window_id], 0, tags, window.tags.dtype))
        # Index-only layers score existing keys. Only the KV owner writes index K.
        ratio, local, kv_pool = item
        if kv_pool is None or (ratio in (1, 2) and index not in pool.sources_by_ratio[ratio]):
            continue
        rows.append((kv_pool.kv_buffer[local], 0, pages, _page_format(kv_pool)))
        indexer = pool.index_pools.get(ratio)
        if indexer is not None:
            if (not indexer.use_fp4_indexer or indexer.index_k_with_scale_buffer is None
                    or kv_pool.page_size % indexer.page_size):
                raise RuntimeError("only the FP4 DeepSeek-V4 index cache is recognized")
            per_page = int(kv_pool.page_size) // int(indexer.page_size)
            index_pages = pages[:, None] * per_page + torch.arange(per_page, device=pages.device)
            held = partial(_fp4_index_values, page=int(indexer.page_size), head=int(indexer.index_head_dim))
            rows.append((indexer.index_k_with_scale_buffer[local], 0, index_pages.reshape(-1), held))
        state = pool.compress_state_pools[index]
        if state is not None:
            if not getattr(state, "request_scoped", False):
                raise RuntimeError("only request-scoped DeepSeek-V4 compressor state is recognized")
            # The allocation also holds a spare ring, sentinel and alignment rows.
            scores = state.kv_score_buffer.kv_score[:pool.num_req_slots * state.ring_size]
            ring = scores.reshape(pool.num_req_slots, -1)
            rows.append((ring, 0, slots, scores.dtype))
    # Restore the raw bytes: index_copy_ does not support FP8 on every runtime.
    return [(buffer.view(torch.uint8) if buffer.dtype == torch.float8_e4m3fn else buffer,
             dim, index, held) for buffer, dim, index, held in rows]
