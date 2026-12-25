"""Audit Gated DeltaNet speculative steps with validator-owned stock state.

Between speculative steps inside one Mamba block, only the layer itself reads its
speculative scratch pages, so candidates may store them in any layout (full matrices,
rank-one logs, multi-step deferred flushes, or side storage). Both stock references
seed from validator-owned stock history on continuing requests while the candidate
retains its own bytes. Layer outputs, convolution state, prefill/non-speculative
rows, exported checkpoints, and active block-boundary slots stay physically checked.
"""

from __future__ import annotations


def supports(cache, metadata):
    """Apply shadow stock history to two-buffer GDN speculative verifications."""
    return type(metadata).__name__ == "GDNAttentionMetadata" and len(cache) == 2 and cache[1].ndim == 4 and cache[1].numel() > 0


class SpeculativeStates:
    """One GDN call, scoped to one layer's validator-owned stock history."""

    def __init__(self, buffer, metadata, positions, history, live, *, block_size=0):
        self.buffer, self.history, self.seeds, self.requests = buffer, history, [], []
        self.scratch, self.boundary, required = set(), set(), set()
        if metadata.checkpoint is not None:
            required.update(metadata.checkpoint.state_indices.flatten().tolist())
        if metadata.non_spec_state_indices_tensor is not None:
            required.update(metadata.non_spec_state_indices_tensor.flatten().tolist())
        count = metadata.num_spec_decodes
        if count:
            slots = metadata.spec_state_indices_tensor[:count]
            width = slots.shape[1]
            begins = metadata.spec_query_start_loc[:count + 1].long()
            lengths = begins.diff()
            active = lengths > 0
            first = begins[:-1][active]
            if metadata.spec_token_indx is not None:
                first = metadata.spec_token_indx[first].long()
            # M-RoPE passes [axes, tokens]. The first axis advances with text.
            starts = (positions[0] if positions.ndim == 2 else positions)[first]
            accepted = metadata.num_accepted_tokens[:count]
            for row, start, length, take in zip(
                slots[active].tolist(), starts.tolist(), lengths[active].tolist(), accepted[active].tolist(), strict=True
            ):
                if row[0] <= 0 or length > width:
                    continue
                old = history.get(row[0])
                if old is not None:
                    at, table, answers = old
                    if at + take == start and table == row and 0 < take <= len(answers):
                        self.seeds.append((row[take - 1], answers[take - 1]))
                if any(block <= 0 or block in required for block in row[:length]):
                    continue
                self.requests.append((row, start, length))
                for step, block in enumerate(row):
                    if block <= 0 or block in required:
                        continue
                    # vLLM's postprocess_mamba_fused_kernel and precopy_mamba_align_fused_kernel
                    # copy any active slot whose accepted state or next step crosses block_size.
                    if step < length and block_size > 0 and (start + step + width) // block_size > start // block_size:
                        self.boundary.add(block)
                    else:
                        self.scratch.add(block)
            self.boundary -= required
            self.scratch -= required | self.boundary
        # Reuse, fresh prefill and a return to materialized state invalidate old
        # entries. A temporarily unscheduled request can still be resumed.
        if history:
            for block in live.tolist():
                history.pop(block, None)

    def seed(self):
        """Install only the selected stock prefix before each of the two stock calls."""
        for block, answer in self.seeds:
            self.buffer[block].copy_(answer, non_blocking=True)

    def remember(self, index, reference):
        """Record stock's materialized prefix states for the next speculative step."""
        if not self.requests:
            return
        stock = dict(zip(index.tolist(), (row for part in reference for row in part), strict=True))
        for row, start, length in self.requests:
            self.history[row[0]] = (start, row, tuple(stock[k] for k in row[:length]))

    def graded_rows(self, index):
        """Return ``(public_positions, boundary_positions)`` in ``index`` for physical comparison."""
        if not self.scratch and not self.boundary:
            return None, []
        blocks = index.tolist()
        keep = [i for i, b in enumerate(blocks) if b not in self.scratch and b not in self.boundary]
        bound = [i for i, b in enumerate(blocks) if b in self.boundary] if self.boundary else []
        return (None if len(keep) == len(blocks) else keep), bound
