"""Stride-guarded GEMV reduction with a direct full-vector main loop."""
from dataclasses import replace

from .arm import ArmFP32Lowerer
from .lowering import Instruction
from .sve_output_sweep import OutputSweepLowerer


def legacy_program(kernel, schedule, target):
    """Reconstruct the preceding fast GEMV for exact artifact validation."""
    products = [node for node in kernel.nodes if node.op == 'matmul']
    if (schedule.matrix_engine != 'sve' or schedule.math_mode != 'fast'
            or schedule.vector_loop != 'masked' or len(products) != 1
            or len(products[0].shape) != 2 or products[0].shape[1] != 1):
        return None
    from .arm import _lower_sve
    return replace(_lower_sve(kernel, schedule, target, legacy_matvec=True),
                   sve_bits=target.sve_bits)


class DirectKLowerer(ArmFP32Lowerer):
    def direct_load(self, node, base, offset, predicate, body):
        leaf, _ = self.view(node)
        element = self.binary(body, 'add', base, offset)
        address = self.binary(body, 'mul', element, self.const(body, 4))
        words = self.emit(body, 'arm_source_words', 'vi32', predicate, address,
                          input=self.inputs[leaf])
        return self.emit(body, 'arm_reinterpret_f32', 'vf32', words)

    def lower(self):
        m, _ = self.dot.shape
        k = self.dot.args[0].shape[1]
        rows, reduction = [], []
        count, span = min(self.schedule.tile[0], m), self.schedule.tile[1]
        group, kg = self.value('i64'), self.value('i64')
        zero = self.const(rows, 0)
        full = self.emit(rows, 'arm_full_predicate', 'vpred')
        one = self.emit(rows, 'arm_predicate', 'vpred', self.const(rows, 1))
        start = self.binary(rows, 'mul', group, self.const(rows, count))
        locations = []
        a, x = self.dot.args
        xbase = self.view_offset(x, (zero, zero), rows)
        for index in range(count):
            row = self.binary(rows, 'add', start, self.const(rows, index))
            valid = self.binary(rows, 'lt', row, self.const(rows, m), 'bool')
            safe = self.emit(rows, 'select', 'i64', valid, row, zero)
            base = self.view_offset(a, (safe, zero), rows)
            locations.append((row, base, valid))
        accs = [self.value('vf32') for _ in locations]
        results = [self.value('vf32') for _ in locations]

        def update(body, offset, predicate, values):
            xv = self.direct_load(x, xbase, offset, predicate, body)
            for index, (_, base, _) in enumerate(locations):
                av = self.direct_load(a, base, offset, predicate, body)
                values[index] = self.emit(body, 'arm_fma', 'vf32', predicate, values[index], av, xv)

        kstart = self.binary(reduction, 'mul', kg, self.const(reduction, span))
        updates = list(accs)
        for offset in range(0, span, self.lanes):
            kk = self.binary(reduction, 'add', kstart, self.const(reduction, offset))
            update(reduction, kk, full, updates)
        rows.append(Instruction('reduce_group', args=tuple(updates), attrs={
            'iv': kg, 'extent': k//span, 'accs': tuple(accs), 'results': tuple(results)}, body=reduction))
        values = list(results)
        for offset in range(0, k % span, self.lanes):
            width = min(self.lanes, k % span-offset)
            predicate = full if width == self.lanes else self.emit(
                rows, 'arm_predicate', 'vpred', self.const(rows, width))
            update(rows, self.const(rows, (k//span)*span+offset), predicate, values)
        for (row, _, valid), value in zip(locations, values):
            stores = []
            scalar = self.emit(stores, 'arm_horizontal_tree_sum', 'f32', full, value)
            result = self.emit(stores, 'arm_splat', 'vf32', scalar)
            result = self.epilogue(self.output, row, zero, one, result, stores, {})
            stores.append(Instruction('arm_store', args=(one, row, result), attrs={'output': 0}))
            rows.append(Instruction('if', args=(valid,), body=stores))
        body = [Instruction('for', attrs={'iv': group, 'extent': (m+count-1)//count}, body=rows)]
        return self.make_program(self.prologue+body, self.packing())


class GuardedLowerer(OutputSweepLowerer):
    def __init__(self, kernel, schedule, target):
        super().__init__(kernel, schedule, target)
        self.target = target

    def lower(self):
        fallback = super().lower()
        if (self.schedule.math_mode != 'fast' or not self.dot.shape[0]
                or not self.dot.args[0].shape[1] or self.region_plan or self.materialized):
            return fallback
        guard = []
        a, x = self.dot.args
        contiguous_a = self.direct_view(a, 1, guard)
        contiguous_x = self.direct_view(x, 0, guard)
        direct = self.binary(guard, 'and', contiguous_a, contiguous_x, 'bool')
        other = self.emit(guard, 'logical_not', 'bool', direct)
        lowerer = DirectKLowerer(self.kernel, self.schedule, self.target)
        lowerer.counter = self.counter
        candidate = lowerer.lower()
        if candidate.setup or candidate.workspace_bytes or candidate.preparations:
            return fallback
        # Fallback workspace remains available, but its preparation must not run
        # unconditionally or be exported as reusable preparation for both paths.
        body = guard + [Instruction('if', args=(direct,), body=candidate.body),
                        Instruction('if', args=(other,), body=fallback.setup+fallback.body)]
        return replace(fallback, body=body, setup=[], preparations=())
