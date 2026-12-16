"""Affine tensor bindings and compact tile traversal for attention programs."""

import math

import numpy as np

from aks.loop import Loop, LoopBinding, LoopCall, _bounds


def _external_deltas(rank, source, *, row=False, column=False, trailing=2):
    delta = [0]*(rank+2)
    prefix = source.ndim-trailing
    for i in range(prefix):
        if source.shape[i] != 1: delta[rank-prefix+i] = source.strides[i]
    if row: delta[rank] = source.strides[-trailing]
    if column: delta[rank+1] = source.strides[-1 if row else -trailing]
    return tuple(delta)


def _parent(array):
    candidate = array
    while type(candidate) is np.ndarray:
        if candidate.flags.c_contiguous or candidate.flags.f_contiguous:
            low, high = _bounds(candidate)
            begin, end = _bounds(array)
            if low <= begin <= end <= high: return candidate
        candidate = candidate.base
    raise ValueError('compact attention needs a contiguous ndarray allocation parent for moving views')


class TileLoops:
    def __init__(self, plan):
        self.plan = plan
        self.rank = len(plan.batch_shape)
        if self.rank+2 > 64: raise ValueError('compact attention exceeds 64 induction axes')
        self.bindings, self.calls = {}, []

    def external(self, view, source, *, row=False, column=False, trailing=2, parent=None):
        delta = _external_deltas(self.rank, source, row=row, column=column, trailing=trailing)
        owner = _parent(source) if parent is None else _parent(parent)
        self.bindings[id(view)] = view, LoopBinding(owner, tuple(delta))
        return view

    def append(self, call):
        def binding(array):
            record = self.bindings.get(id(array))
            return record[1] if record is not None else None
        self.calls.append(LoopCall(call, tuple(binding(a) for a in call.inputs),
                                  tuple(binding(a) for a in call.outputs)))

    def tiles(self, emit, row_range=None, column_range=None):
        """Emit constant-many templates; loop indices are element coordinates."""
        p, prefix = self.plan, self.calls
        if not math.prod(p.batch_shape) or not p.query_shape[-2] or not p.key_shape[-2]:
            return tuple(prefix)
        rows, columns = p.query_shape[-2], p.key_shape[-2]
        mr, nr = p.tile
        row_groups = self.groups(rows, mr, row_range)
        begin, end = (0, columns) if column_range is None else column_range
        self.groups(columns, nr, column_range)
        column_groups = [(1, begin, min(nr, end-begin), True)] if end > begin else []
        remaining = self.groups(columns, nr, (min(begin+nr, end), end))
        column_groups.extend((count, start, size, False) for count, start, size in remaining)
        row_body = []
        for count, start, m in row_groups:
            column_body = []
            for repeats, offset, n, first in column_groups:
                self.calls = []
                emit((0,)*self.rank, 0, 0, m, n, first, offset+(repeats-1)*nr+n == columns)
                column_body.append(Loop(self.rank+1, repeats, tuple(self.calls), start=offset, step=nr))
            row_body.append(Loop(self.rank, count, tuple(column_body), start=start, step=mr))
        body = tuple(row_body)
        for axis in reversed(range(self.rank)): body = (Loop(axis, p.batch_shape[axis], body),)
        self.calls = prefix
        return (*prefix, *body)

    @staticmethod
    def groups(extent, tile, limits=None):
        begin, end = (0, extent) if limits is None else limits
        if not 0 <= begin <= end <= extent or (begin % tile and begin != end) or (end != extent and end % tile):
            raise ValueError('region bounds must align with attention tiles')
        if begin == end: return []
        full_end = end//tile*tile
        result = [((full_end-begin)//tile, begin, tile)] if full_end > begin else []
        if end % tile: result.append((1, full_end, end % tile))
        return result

    def zero_tiles(self, emit, *, column=False, limits=None, batch_shape=None):
        """Zero owned gradient rows before any broadcast-batch accumulation."""
        p, prefix = self.plan, self.calls
        extent, tile = (p.key_shape[-2], p.tile[1]) if column else (p.query_shape[-2], p.tile[0])
        parts = []
        for count, start, size in self.groups(extent, tile, limits):
            self.calls = []
            emit((0,)*self.rank, size)
            body = (Loop(self.rank+int(column), count, tuple(self.calls), start=start, step=tile),)
            if not column: body = (Loop(self.rank+1, 1, body),)
            batches = p.batch_shape if batch_shape is None else batch_shape
            for axis in reversed(range(self.rank)): body = (Loop(axis, batches[axis], body),)
            parts.extend(body)
        self.calls = [*prefix, *parts]

    def forward_tiles(self, emit, row_range=None):
        """Pair interior columns so recurrence-buffer parity stays static."""
        p, prefix = self.plan, self.calls
        rows, columns = p.query_shape[-2], p.key_shape[-2]
        if not math.prod(p.batch_shape) or not rows: return tuple(prefix)
        mr, nr = p.tile
        begin, end = (0, rows) if row_range is None else row_range
        if not 0 <= begin <= end <= rows or begin % mr or (end != rows and end % mr):
            raise ValueError('region row bounds must align with query tiles')
        full_end = end//mr*mr
        row_groups = [((full_end-begin)//mr, begin, mr)] if full_end > begin else []
        if end % mr: row_groups.append((1, full_end, end % mr))
        tiles = max(1, (columns+nr-1)//nr)
        row_body = []
        for count, start, m in row_groups:
            def calls(column, n, first, last, phase):
                self.calls = []
                emit((0,)*self.rank, 0, column, m, n, first, last, phase=phase)
                return tuple(self.calls)
            first = calls(0, min(nr, columns), True, tiles == 1, 0)
            parts = [Loop(self.rank+1, 1, first)]
            if tiles > 1:
                pairs, remainder = divmod(tiles-2, 2)
                if pairs:
                    pair = calls(0, nr, False, False, 1) + calls(nr, nr, False, False, 0)
                    parts.append(Loop(self.rank+1, pairs, pair, start=nr, step=2*nr))
                if remainder:
                    parts.append(Loop(self.rank+1, 1, calls(0, nr, False, False, 1), start=(1+2*pairs)*nr))
                offset = (tiles-1)*nr
                parts.append(Loop(self.rank+1, 1, calls(0, columns-offset, False, True, (tiles-1)%2), start=offset))
            row_body.append(Loop(self.rank, count, tuple(parts), start=start, step=mr))
        body = tuple(row_body)
        for axis in reversed(range(self.rank)): body = (Loop(axis, p.batch_shape[axis], body),)
        self.calls = prefix
        return (*prefix, *body)
