"""Workload- and stride-qualified ordered output sweeps for SVE GEMV."""
from dataclasses import replace

from .lowering import Instruction
from .loop_unswitch import unswitch_private_loop
from .sme_panel import clone_region
from .sve_matvec import SVEMatvecLowerer


def _specialize_loads(lowerer, loop):
    def flatten(body):
        for ins in body:
            yield ins
            yield from flatten(ins.body)

    items = tuple(flatten([loop]))
    if loop.op != 'for' or len(items) > 1024:
        return [loop]
    definitions = {i.result: i for i in items if i.result is not None and not i.body}
    loads, slots = [], set()
    for ins in items:
        if ins.op != 'arm_packed_load' or len(ins.args) != 4:
            continue
        condition = definitions.get(ins.args[3])
        if condition is None or condition.op != 'eq':
            return [loop]
        left, right = (definitions.get(a) for a in condition.args)
        if left is not None and left.op == 'constant':
            left, right = right, left
        if (left is None or left.op != 'stride' or right is None
                or right.op != 'constant' or right.attrs['value'] != 1):
            return [loop]
        slots.add(left.attrs['slot'])
        loads.append(ins)
    if not loads or len(slots) != 1:
        return [loop]
    setup = []
    stride = lowerer.emit(setup, 'stride', 'i64', slot=next(iter(slots)))
    guard = lowerer.emit(setup, 'eq', 'bool', stride, lowerer.const(setup, 1))
    yes, no = lowerer.const(setup, True, 'bool'), lowerer.const(setup, False, 'bool')
    selected = {id(i) for i in loads}

    def expose(body):
        result = []
        for ins in body:
            if id(ins) in selected:
                direct, packed = lowerer.value(ins.result.dtype), lowerer.value(ins.result.dtype)
                result.append(Instruction('if_values', args=(guard, direct, packed),
                    attrs={'results': (ins.result,), 'then_count': 1}, body=[
                        replace(ins, result=direct, args=(*ins.args[:3], yes)),
                        replace(ins, result=packed, args=(*ins.args[:3], no))]))
            else:
                result.append(replace(ins, body=expose(ins.body)))
        return result

    body = unswitch_private_loop(lowerer, replace(loop, body=expose(loop.body)), guard,
                                 setup, instruction_limit=3072)
    return [loop] if body is None else setup + body


class OutputSweepLowerer(SVEMatvecLowerer):
    """Keep ascending-K FMAs while reusing x across contiguous output panels."""

    def eligible(self):
        m, n = self.dot.shape
        k = self.dot.args[0].shape[1]
        width = min(2, self.schedule.tile[0] * (self.schedule.tile[1] // self.lanes)) * self.lanes
        return (n == 1 and m >= 16 * width and k >= 16 * self.lanes
                and not self.region_plan and not self.materialized)

    def lower(self):
        if not self.eligible():
            return super().lower()
        # Both branches must share allocation state and be finalized only once.
        fallback, _ = self.ordered_body()
        self.preparations.clear()
        sweep, setup = self.sweep_body()
        guard = []
        direct = self.direct_view(self.dot.args[0], 0, guard)
        other = self.emit(guard, 'logical_not', 'bool', direct)
        body = guard + [Instruction('if', args=(direct,), body=sweep),
                        Instruction('if', args=(other,), body=clone_region(self, fallback))]
        return self.make_program(body, setup)

    def sweep_body(self):
        m, _ = self.dot.shape
        k = self.dot.args[0].shape[1]
        vectors = min(2, self.schedule.tile[0] * (self.schedule.tile[1] // self.lanes))
        width = vectors * self.lanes
        span = max(width, (min(m, 4096) + width - 1) // width * width)
        scratch = self.reserve_workspace(span * 4, pinned=True)
        panel = self.value('i64')
        body = []
        first = self.binary(body, 'mul', panel, self.const(body, span))
        zero = self.const(body, 0)
        full = self.emit(body, 'arm_full_predicate', 'vpred')

        def location(items, group, index):
            offset = self.binary(items, 'add', self.binary(items, 'mul', group,
                                 self.const(items, width)), self.const(items, index * self.lanes))
            row = self.binary(items, 'add', first, offset)
            valid = self.binary(items, 'lt', row, self.const(items, m), 'bool')
            safe = self.emit(items, 'select', 'i64', valid, row, zero)
            predicate = self.emit(items, 'arm_predicate', 'vpred',
                                  self.binary(items, 'sub', self.const(items, m), row))
            address = self.binary(items, 'add', self.workspace_base(items, scratch, unit=4), offset)
            return safe, predicate, address

        init, iv = [], self.value('i64')
        empty = self.emit(init, 'arm_splat', 'vf32', self.const(init, 0, 'f32'))
        for index in range(vectors):
            _, _, address = location(init, iv, index)
            init.append(Instruction('arm_workspace_store', args=(full, address, empty)))
        body.append(Instruction('for', attrs={'iv': iv, 'extent': span // width, 'unroll': False}, body=init))

        def sweep(destination, base, count):
            xs, ks = [], []
            for step in range(count):
                kk = self.binary(destination, 'add', base, self.const(destination, step))
                ks.append(kk)
                xs.append(self.load_view(self.dot.args[1], (kk, zero), -1, full, destination))
            rows, iv = [], self.value('i64')
            for index in range(vectors):
                row, pg, address = location(rows, iv, index)
                acc = self.emit(rows, 'arm_workspace_load', 'vf32', pg, address, splat=False)
                for kk, xv in zip(ks, xs):
                    av = self.load_view(self.dot.args[0], (row, kk), 0, pg, rows)
                    acc = self.emit(rows, 'arm_fma', 'vf32', pg, acc, av, xv)
                rows.append(Instruction('arm_workspace_store', args=(pg, address, acc)))
            loop = Instruction('for', attrs={'iv': iv, 'extent': span // width}, body=rows)
            destination.extend(_specialize_loads(self, loop))

        grouped, kg = [], self.value('i64')
        start = self.binary(grouped, 'mul', kg, self.const(grouped, 8))
        sweep(grouped, start, 8)
        body.append(Instruction('for', attrs={'iv': kg, 'extent': k // 8}, body=grouped))
        if k % 8:
            sweep(body, self.const(body, k // 8 * 8), k % 8)
        finish, iv = [], self.value('i64')
        for index in range(vectors):
            row, pg, address = location(finish, iv, index)
            result = self.emit(finish, 'arm_workspace_load', 'vf32', pg, address, splat=False)
            value = self.epilogue(self.output, row, zero, pg, result, finish, {})
            finish.append(Instruction('arm_store', args=(pg, row, value),
                                      attrs={'output': 0, 'vector_axis': 0}))
        body.append(Instruction('for', attrs={'iv': iv, 'extent': span // width, 'unroll': False}, body=finish))
        outer = Instruction('for', attrs={'iv': panel, 'extent': (m + span - 1) // span}, body=body)
        return self.prologue + [outer], self.packing()
