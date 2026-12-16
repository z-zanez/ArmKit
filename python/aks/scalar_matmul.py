"""Ordered scalar-IR register blocking, independent of the native emitter."""
from .lowering import Instruction, Lowerer
from .schedule import Schedule


def eligible(kernel, schedule):
    return (schedule == Schedule(output_layout=schedule.output_layout)
            and len(kernel.outputs) == 1 and kernel.outputs[0].op == 'matmul'
            and kernel.outputs[0].dtype.value == 'f64'
            and all(n.op == 'input' for n in kernel.outputs[0].args)
            and all(n.op in {'input', 'matmul'} for n in kernel.nodes))


class RegisterLowerer(Lowerer):
    def __init__(self, kernel, schedule):
        super().__init__(kernel, schedule)
        self.rhs_column = self.strides[kernel.outputs[0].args[1]] + 1
        self.unit_rhs = False

    def emit(self, body, op, dtype, *args, **attrs):
        if self.unit_rhs and op == 'stride' and attrs.get('slot') == self.rhs_column:
            return super().emit(body, 'constant', 'i64', value=1)
        return super().emit(body, op, dtype, *args, **attrs)

    def blocked(self):
        dot = self.kernel.outputs[0]
        a, b = dot.args
        m, n = dot.shape
        body = []

        def rows(parent, row_base, height):
            def columns(parent, col_base, width):
                reduction, cache = [], {}
                kk = self.value('i64')
                locations = []
                lhs, rhs = [], []
                for r in range(height):
                    row = self.emit(parent, 'add', 'i64', row_base, self.const(parent, r))
                    locations.append(row)
                    lhs.append(self.expression(a, (row, kk), reduction, cache))
                cols = []
                for c in range(width):
                    col = self.emit(parent, 'add', 'i64', col_base, self.const(parent, c))
                    cols.append(col)
                    rhs.append(self.expression(b, (kk, col), reduction, cache))
                accumulators, updates, results = [], [], []
                for x in lhs:
                    for y in rhs:
                        acc, result = self.value('f64'), self.value('f64')
                        product = self.emit(reduction, 'mul', 'f64', x, y)
                        updates.append(self.emit(reduction, 'add', 'f64', acc, product))
                        accumulators.append(acc)
                        results.append(result)
                parent.append(Instruction('reduce_group', args=tuple(updates), attrs=dict(
                    iv=kk, extent=a.shape[1], accs=tuple(accumulators),
                    results=tuple(results)), body=reduction))
                for r, row in enumerate(locations):
                    start = self.emit(parent, 'mul', 'i64', row, self.const(parent, n))
                    for c, col in enumerate(cols):
                        offset = self.emit(parent, 'add', 'i64', start, col)
                        parent.append(Instruction('store', args=(offset, results[r*width+c]),
                                                  attrs={'output': 0}))

            if n // 8:
                nested, column = [], self.value('i64')
                base = self.emit(nested, 'mul', 'i64', column, self.const(nested, 8))
                columns(nested, base, 8)
                parent.append(Instruction('for', attrs={'iv': column, 'extent': n//8}, body=nested))
            if n % 8:
                columns(parent, self.const(parent, n//8*8), n % 8)

        if not m or not n:
            return body
        if m // 4:
            nested, row = [], self.value('i64')
            base = self.emit(nested, 'mul', 'i64', row, self.const(nested, 4))
            rows(nested, base, 4)
            body.append(Instruction('for', attrs={'iv': row, 'extent': m//4}, body=nested))
        if m % 4:
            rows(body, self.const(body, m//4*4), m % 4)
        return body

    def lower(self):
        # Version only address layout; arithmetic and output ownership are identical.
        guard = []
        stride = self.emit(guard, 'stride', 'i64', slot=self.rhs_column)
        unit = self.emit(guard, 'eq', 'bool', stride, self.const(guard, 1))
        other = self.emit(guard, 'logical_not', 'bool', unit)
        self.unit_rhs = True
        contiguous = self.blocked()
        self.unit_rhs = False
        general = self.blocked()
        return self.make_program(guard + [Instruction('if', args=(unit,), body=contiguous),
                                         Instruction('if', args=(other,), body=general)])


