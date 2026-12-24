"""Compare logical Gated DeltaNet states in the eager vLLM audit.

A verifier can store one matrix and a sequence of rank-one updates in
speculative pages.  Only the verifier knows the next accepted length.  Check
every possible prefix now and keep stock's answers for the next stock call.
Convolution, prompt state, exported checkpoints and other cache layouts still
use the ordinary physical row comparison.
"""

from __future__ import annotations

import torch


def supports(cache, metadata):
    """Limit replay to the two-buffer, BF16 GDN layout with room for all records."""
    if type(metadata).__name__ != "GDNAttentionMetadata" or len(cache) != 2:
        return False
    state = cache[1]
    if state.ndim != 4 or state.dtype != torch.bfloat16 or state.shape[-2:] != (128, 128):
        return False
    table = metadata.spec_state_indices_tensor
    return table is None or 2 <= table.shape[1] <= 128 * 128 // 520


def _unpack(records):
    """Read a vectorized FP32 key, correction, decay and gate per head and step."""
    # Keys are written by 32 lanes, four components per lane. Undo the two
    # 64-column tiles and the four-wide lane groups before the outer product.
    keys = records[..., :128].unflatten(-1, (2, 4, 4, 4)).movedim(-4, -2).flatten(-4)
    return keys, records[..., 128:256], records[..., 256], records[..., 257]


class SpeculativeStates:
    """One GDN call, scoped to one layer's verifier-owned stock history."""

    def __init__(self, buffer, metadata, positions, history, live):
        self.buffer = buffer
        self.history = history
        self.seeds = []
        self.requests = []
        self.logical = {}
        self.checkpoints = set()
        count = metadata.num_spec_decodes
        if count:
            slots = metadata.spec_state_indices_tensor[:count]
            begins = metadata.spec_query_start_loc[:count + 1].long()
            lengths = begins.diff()
            active = lengths > 0
            first = begins[:-1][active]
            if metadata.spec_token_indx is not None:
                first = metadata.spec_token_indx[first].long()
            # M-RoPE passes [axes, tokens]. The first axis advances with text.
            tokens = positions[0] if positions.ndim == 2 else positions
            starts = tokens[first]
            accepted = metadata.num_accepted_tokens[:count]
            for row, start, length, take in zip(slots[active].tolist(), starts.tolist(), lengths[active].tolist(),
                                                 accepted[active].tolist(), strict=True):
                if row[0] <= 0 or row[1] <= 0:
                    continue
                old = history.get(row[0])
                if old is not None:
                    at, table, answers = old
                    if at + take == start and table == row and 0 < take <= len(answers):
                        self.seeds.append((row[take - 1], answers[take - 1]))
                self.requests.append((row, start, length))
            if metadata.checkpoint is not None:
                self.checkpoints.update(metadata.checkpoint.state_indices.flatten().tolist())
            if metadata.non_spec_state_indices_tensor is not None:
                self.checkpoints.update(metadata.non_spec_state_indices_tensor.flatten().tolist())
        # Reuse, fresh prefill and a return to materialized state invalidate old
        # entries. A temporarily unscheduled request can still be resumed.
        if history:
            for block in live.tolist():
                history.pop(block, None)

    def seed(self):
        """Install only the selected stock prefix before each of the two stock calls."""
        for block, answer in self.seeds:
            self.buffer[block].copy_(answer, non_blocking=True)

    def observe(self, index, reference):
        """Recognize a complete record set per request, independently of its score."""
        if not self.requests:
            return
        slots = [row[1] for row, _, _ in self.requests]
        width = len(self.requests[0][0])
        # Each 128x128 BF16 page has room for the base matrix or padded
        # 260-float records. Restrict the gather to the latter's actual extent.
        raw = self.buffer.flatten(2)[:, :, :width * 520]
        records = raw[slots].contiguous().view(torch.float32).unflatten(-1, (width, 260))
        keys, delta, decay, gate = _unpack(records)
        norms = keys.square().sum(-1)
        normalized = (norms > 0.5) & (norms <= 1.001)
        valid = (normalized & torch.isfinite(delta).all(-1) & (decay >= 0) & (decay <= 1)
                 & (gate >= 0) & (gate <= 1)).all(1)
        stock = dict(zip(index.tolist(), (row for part in reference for row in part), strict=True))
        for i, ((row, start, length), mask) in enumerate(zip(self.requests, valid.tolist(), strict=True)):
            if (length > width or not all(mask[:length])
                    or any(block <= 0 or block in self.checkpoints for block in row[:length])):
                continue
            self.history[row[0]] = (start, row, tuple(stock[k] for k in row[:length]))
            for step, block in enumerate(row[:length]):
                self.logical[block] = (i, step + 1, row[0])
        if self.logical:
            self.updates = keys, delta, decay

    def values(self, index):
        """Materialize the requested prefix rows in a disposable gather, never in the live cache."""
        result = self.buffer[index]
        if not self.logical:
            return result
        rows = [(j, *self.logical[k]) for j, k in enumerate(index.tolist()) if k in self.logical]
        if not rows:
            return result
        dest, request, length, source = zip(*rows)
        keys, delta, decay = self.updates
        state, which = self.buffer[list(source)].float(), list(request)
        for step in range(max(length)):
            advanced = torch.addcmul(state * decay[which, :, step, None, None],
                                     delta[which, :, step, :, None], keys[which, :, step, None, :])
            for i, end in enumerate(length):
                if step + 1 == end:
                    result[dest[i]].copy_(advanced[i])
            state = advanced
        return result
