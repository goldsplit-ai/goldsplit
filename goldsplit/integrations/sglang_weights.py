"""Put a bundle's own weights in place of the checkpoint's while SGLang loads the model.

Every checkpoint tensor reaches the model through ``DefaultModelLoader._get_weights_iterator`` as a name and a
tensor, once for the target and again for its drafter. A bundle that names ``weights`` has its tensors handed over
there instead, so sharding, packing and every kernel downstream see an ordinary load. A tensor of another type or
shape than the checkpoint's, or one the checkpoint does not hold, stops the engine as the candidate's failure.

DeepSeek stores its experts in four bits and serves them with eight-bit inputs. SGLang also has kernels that take
four-bit inputs, if each expert matrix has an ``input_scale`` fitted to the inputs it sees. A file that holds those
scales asks for that format: the loader then builds the target's experts for it, and each expert's block scales are
rewritten on the way in from DeepSeek's layout (a power of two per 32 weights) to the one those kernels read (an 8-bit
float per 16 weights and one power of two per matrix). Both spell the same weights: the rewrite is exact or it raises.
The drafter keeps DeepSeek's format.

Only the loader hears of the format. Told at launch, SGLang also moves the MoE runner to FlashInfer's, for the drafter
too, whose experts that runner cannot build beside the all-in-one expert kernel (``moe_a2a_backend`` megamoe).
"""

from __future__ import annotations

import copy
import functools
import re
import sys

from goldsplit import audit, entry_weights, receipts as _receipts
from goldsplit.capabilities import CallDescriptor
from goldsplit.registry import REGISTRY, KernelRegistry

ADDRESS = entry_weights.ADDRESS
_LOADER = "sglang.srt.model_loader.loader"
_STOCK = "_goldsplit_stock_weights"
_TARGET_EXPERT = re.compile(r"(layers\.\d+\.ffn\.experts\.\d+\.w\d)\.(weight|scale)\Z")


def _rescaled(scale):
    """DeepSeek's block scales as (8-bit float per 16 weights, one power of two per matrix), exactly."""

    import torch

    # A stored byte is a power of two's exponent plus 127. The largest in the matrix becomes 2^8, the 8-bit float's
    # largest, so a matrix fits while its blocks lie within 2^14 of each other; 1214's lie within about 2^10.
    exponents = scale.view(torch.uint8)
    low, high = map(int, torch.aminmax(exponents))
    if high - low > 14:
        raise ValueError("block scales span more than an 8-bit float holds")
    block = (exponents - (high - 15)) << 3
    block = block.unsqueeze(-1).expand(*block.shape, 2).flatten(-2).view(torch.float8_e4m3fn)
    return block, torch.tensor(2.0 ** (high - 135), dtype=torch.float32)


def _four_bit_inputs(name: str, tensor, own: dict):
    """One target expert's checkpoint tensor in the names and types the four-bit kernels load."""

    import torch

    matrix, part = _TARGET_EXPERT.match(name).groups()
    if part == "weight":
        yield name, tensor.view(torch.uint8)
        return
    if matrix + entry_weights.INPUT_SCALE not in own:
        raise ValueError(f"{matrix} has no input_scale: experts take four-bit inputs all together or not at all")
    block, whole = _rescaled(tensor)
    yield matrix + ".weight_scale", block
    yield matrix + ".weight_scale_2", whole
    yield matrix + entry_weights.INPUT_SCALE, own[matrix + entry_weights.INPUT_SCALE]


def _wants_four_bit_inputs(names) -> bool:
    return any(name.endswith(entry_weights.INPUT_SCALE) for name in names)


def _served(path, stream, *, draft: bool):
    from safetensors.torch import load_file

    own = load_file(str(path))
    entry_weights.check_names(own)
    four_bit = not draft and _wants_four_bit_inputs(own)
    unused = set(own)
    for row in stream:
        for name, tensor in (_four_bit_inputs(*row, own) if four_bit and _TARGET_EXPERT.match(row[0]) else (row,)):
            mine = own.get(name)
            if mine is not None:
                if mine.dtype != tensor.dtype or mine.shape != tensor.shape:
                    raise ValueError(f"{name} is {mine.dtype} {tuple(mine.shape)} in the bundle and "
                                     f"{tensor.dtype} {tuple(tensor.shape)} in the model")
                tensor = mine
                unused.discard(name)
            yield name, tensor
    if draft:
        return
    if unused:
        raise ValueError(f"the model holds no tensor of {len(unused)} names in the bundle, such as {min(unused)}")
    _receipts.completed(ADDRESS)
    if audit._rate() > 0:
        audit.record_fraction(ADDRESS, 1.0, 1.0, "matched_ratio", units=sum(t.numel() for t in own.values()))


def _blamed(stream):
    """The same stream, with a raise in our own part of it written down as the candidate's."""

    try:
        yield from stream
    except ValueError as exc:
        _receipts.failed(ADDRESS, exc, phase="load")
        raise


def install(registry: KernelRegistry = REGISTRY) -> None:
    """Wrap the loader's checkpoint reader and its choice of format; both stay stock's for an entry without weights."""

    loader = sys.modules.get(_LOADER)
    reader = getattr(loader, "DefaultModelLoader", None)
    stock_stream = getattr(reader, "_get_weights_iterator", None)
    stock_format = getattr(loader, "_get_quantization_config", None)
    if stock_stream is None or stock_format is None or hasattr(stock_stream, _STOCK):
        return

    def own_file():
        impl = registry.select(ADDRESS, CallDescriptor()).impl
        return None if impl is None else impl.entry()

    @functools.wraps(stock_stream)
    def _get_weights_iterator(self, source, *args, **kwargs):
        stream, path = stock_stream(self, source, *args, **kwargs), own_file()
        draft = bool(getattr(source.model_config, "is_draft_model", False))
        return stream if path is None else _blamed(_served(path, stream, draft=draft))

    @functools.wraps(stock_format)
    def _get_quantization_config(model_config, *args, **kwargs):
        path = None if model_config.is_draft_model else own_file()
        if path is not None and _wants_four_bit_inputs(entry_weights.check(path)):
            model_config = copy.copy(model_config)
            model_config.nvfp4_moe_meta = {"group_size": 16, "exclude_modules": []}
        return stock_format(model_config, *args, **kwargs)

    setattr(_get_weights_iterator, _STOCK, stock_stream)
    reader._get_weights_iterator, loader._get_quantization_config = _get_weights_iterator, _get_quantization_config
