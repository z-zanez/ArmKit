"""Prepare only the input row whose consumers are about to execute."""

import math

from .lowering import Instruction


def row_input_preparation(lowerer, shape, coordinates, *, cache_nodes=(), enabled=None,
                          guarded=False, unswitched=False, direct_reads=False):
    automatic = enabled is None
    if automatic:
        from .sve_row_cache import preferred_cached_rows
        enabled = bool(cache_nodes) and preferred_cached_rows(lowerer, cache_nodes)
        guarded = unswitched = direct_reads = True
    if not enabled or shape[-1] <= 1 or math.prod(shape[:-1]) <= 1:
        return None
    if any(n.op in {'transpose', 'reshape', 'index'} for n in lowerer.kernel.nodes):
        return None
    inputs = tuple(n for n in lowerer.kernel.inputs if n.shape == shape and n.dtype.value == 'f32')
    row_bytes = ((shape[-1]*4+63)//64)*64
    if not inputs or len(inputs)*row_bytes > 65536 or (automatic and len(inputs) > 2):
        return None
    return RowInputPreparation(lowerer, shape, coordinates, inputs, guarded=guarded,
                               unswitched=unswitched, direct_reads=direct_reads)


class RowInputPreparation:
    def __init__(self, lowerer, shape, coordinates, inputs, *, guarded=False, unswitched=False,
                 direct_reads=False):
        self.lowerer, self.shape, self.coordinates = lowerer, shape, coordinates
        self.bases, self.direct, self.setup, self.local = {}, {}, [], {}
        self.guarded, self.unswitched = guarded, unswitched
        self.direct_reads = direct_reads
        if unswitched and not guarded:
            raise ValueError('loop specialization requires guarded preparation')
        if direct_reads and not unswitched:
            raise ValueError('direct row reads require loop specialization')
        stride_limit = 4 if direct_reads else 1
        for node in inputs:
            size = math.prod(shape) if guarded else shape[-1]
            self.bases[node] = lowerer.reserve_workspace(size*4, pinned=True)
            self.direct[node] = lowerer.direct_view(node, len(shape)-1, self.setup)
            if guarded:
                stride = lowerer.view_stride(node, len(shape)-1, self.setup)
                lower = lowerer.binary(self.setup, 'ge', stride, lowerer.const(self.setup, -stride_limit), 'bool')
                upper = lowerer.binary(self.setup, 'le', stride, lowerer.const(self.setup, stride_limit), 'bool')
                self.local[node] = lowerer.binary(self.setup, 'and', lower, upper, 'bool')
        if unswitched:
            local = lowerer.const(self.setup, True, 'bool')
            indirect = lowerer.const(self.setup, False, 'bool')
            for node in inputs:
                local = lowerer.binary(self.setup, 'and', local, self.local[node], 'bool')
                reverse = lowerer.emit(self.setup, 'logical_not', 'bool', self.direct[node])
                indirect = lowerer.binary(self.setup, 'logical_or', indirect, reverse, 'bool')
            self.loop_guard = lowerer.binary(self.setup, 'and', local, indirect, 'bool')
            self.local = dict.fromkeys(inputs, self.loop_guard)

    def finish_setup(self):
        if not self.guarded:
            return self.setup
        l = self.lowerer
        saved_views, saved_preparations = l.packed_views, l.preparations
        try:
            for node, base in self.bases.items():
                l.packed_views = {(node, len(self.shape)-1): (base//4, tuple(range(len(self.shape))), 0)}
                l.preparations = []
                original = l.packing()
                fallback = l.emit(self.setup, 'logical_not', 'bool', self.local[node])
                self.setup.append(Instruction('if', args=(fallback,), body=original))
        finally:
            l.packed_views, l.preparations = saved_views, saved_preparations
        return self.setup

    def prepare(self, body):
        if self.direct_reads:
            return
        l, width = self.lowerer, self.shape[-1]
        for node, base in self.bases.items():
            columns, chunk = [], l.value('i64')
            col = l.binary(columns, 'mul', chunk, l.const(columns, l.lanes))
            predicate = l.emit(columns, 'arm_predicate', 'vpred',
                               l.binary(columns, 'sub', l.const(columns, width), col))
            source = l.view_offset(node, self.coordinates + (col,), columns)
            stride = l.view_stride(node, len(self.shape)-1, columns)
            lanes = l.emit(columns, 'arm_index_i32', 'vi32', l.const(columns, 0, 'i32'),
                           l.const(columns, 1, 'i32'))
            zero = l.emit(columns, 'arm_splat', 'vf32', l.const(columns, 0, 'f32'))
            value = l.emit(columns, 'arm_gather', 'vf32', predicate, lanes, zero, stride,
                           source, input=l.inputs[node], storage='f32',
                           index_extent=l.lanes, affine_view=True)
            offset = l.binary(columns, 'add', l.workspace_base(columns, base, unit=4), col)
            columns.append(Instruction('arm_workspace_store', args=(predicate, offset, value)))
            indirect = l.emit(body, 'logical_not', 'bool', self.direct[node])
            if self.guarded:
                indirect = l.binary(body, 'and', indirect, self.local[node], 'bool')
            body.append(Instruction('if', args=(indirect,), body=[
                Instruction('for', attrs={'iv': chunk, 'extent': (width+l.lanes-1)//l.lanes}, body=columns)]))

    def load(self, node, indices, predicate, body):
        if not self.direct_reads:
            return self.packed_load(node, indices, predicate, body)
        l, yes, no = self.lowerer, [], []
        source = l.view_offset(node, indices, yes)
        stride = l.view_stride(node, len(self.shape)-1, yes)
        lanes = l.emit(yes, 'arm_index_i32', 'vi32', l.const(yes, 0, 'i32'), l.const(yes, 1, 'i32'))
        zero = l.emit(yes, 'arm_splat', 'vf32', l.const(yes, 0, 'f32'))
        gathered = l.emit(yes, 'arm_gather', 'vf32', predicate, lanes, zero, stride, source,
                          input=l.inputs[node], storage='f32', index_extent=l.lanes, affine_view=True)
        packed = self.packed_load(node, indices, predicate, no)
        result = l.value('vf32')
        body.append(Instruction('if_values', args=(self.loop_guard, gathered, packed),
                                attrs={'results': (result,), 'then_count': len(yes)}, body=yes + no))
        return result

    def packed_load(self, node, indices, predicate, body):
        l = self.lowerer
        index = indices[-1]
        if self.guarded:
            full = l.linear_offset(node.shape, indices, body)
            index = full if self.direct_reads else l.emit(body, 'select', 'i64', self.local[node], index, full)
        offset = l.binary(body, 'add', l.workspace_base(body, self.bases[node], unit=4), index)
        source = l.view_offset(node, indices, body)
        return l.emit(body, 'arm_packed_load', 'vf32', predicate, offset, source,
                      self.direct[node], splat=False, input=l.inputs[node], storage='f32')
