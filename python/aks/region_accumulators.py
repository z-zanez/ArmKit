"""Retain proven additive loop states in ZA without floating reassociation."""

from dataclasses import dataclass, replace

from .lowering import Instruction


def unwrap(node):
    while node.op == 'after':
        node = node.args[1]
    return node


@dataclass
class Accumulator:
    state: int
    product: object
    parameter: object
    tiles: tuple
    partials: tuple
    state_first: bool
    reuse_product: bool = False
    fold_integer: bool = False
    shared_product: bool = False

    @property
    def integer(self):
        return self.product.dtype.value == 'i32'


@dataclass
class RetainedStates:
    entries: tuple
    current: tuple = ()
    active: object = None
    count: object = None

    @property
    def states(self):
        return frozenset(e.state for e in self.entries)

    def product(self, node):
        return next((entry for entry in self.entries if entry.product is node), None)

    def begin(self, lowerer, bound=None):
        lowerer.resident_matrices = {e.product: e for e in self.entries}
        self.count = bound
        prefix = []
        if bound is not None and any(e.reuse_product for e in self.entries):
            self.active = lowerer.emit(prefix, 'gt', 'bool', bound, lowerer.const(prefix, 0))
        body = self.io(lowerer, store=False)
        return prefix + ([Instruction('if', args=(self.active,), body=body)] if self.active is not None else body)

    def finish(self, lowerer):
        body = self.io(lowerer, store=True)
        lowerer.resident_matrices = {}
        return [Instruction('if', args=(self.active,), body=body)] if self.active is not None else body

    def loop_extent(self, lowerer, nodes, live, bound, body):
        from .za_integer_recurrence import can_collapse

        if can_collapse(self, nodes, live):
            return lowerer.cast(body, self.active, 'i64')
        return bound

    def io(self, lowerer, *, store):
        body, inner, bases = [], [], []
        for entry in self.entries:
            if entry.fold_integer and not store:
                continue
            slot = self.current[entry.state]
            if store and not entry.fold_integer:
                body.append(lowerer.workspace_begin(slot))
            base = lowerer.workspace_base(body, lowerer.materialized[slot][0])
            bases.append(base)
            inner += transfer(lowerer, entry, base, store=store,
                              count=self.count if entry.fold_integer else None)
        if store and any(e.fold_integer for e in self.entries):
            bases.append(self.count)
        if inner:
            body.append(Instruction('arm_stream', args=tuple(bases),
                attrs={'shared_za': True, 'resident_state': 'store' if store else 'load'}, body=inner))
        return body


def plan(region, lanes, condition=None):
    """Prove that matrix states are private additive recurrences fitting ZA."""
    if any(n.op in {'loop_result', 'while_result', 'conditional_result', 'assertion',
                    'memory_write', 'scatter', 'segment_sum'} for n in region.nodes):
        return None
    products = {n for n in region.nodes if n.op in {'matmul', 'batched_matmul'}}
    if not products:
        return None
    users = {n: set() for n in region.nodes}
    for node in region.nodes:
        for arg in node.args:
            users[arg].add(node)

    def private_chain(source, terminal):
        pending, seen = [source], set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            if node in region.outputs and node is not terminal:
                return False
            for user in users[node]:
                if user is terminal:
                    continue
                if user.op != 'after' or user.args[1] is not node:
                    return False
                pending.append(user)
        return True

    entries, used, first, temporary = [], set(), 0, 0
    for index, output in enumerate(region.outputs):
        update = unwrap(output)
        if update.op != 'add' or len(update.shape) != 2 or not all(update.shape):
            continue
        left, right = map(unwrap, update.args)
        state_first = left.op == 'input' and left.attr('name') == f'state_{index}'
        state, dot = (left, right) if state_first else (right, left)
        if (state.op != 'input' or state.attr('name') != f'state_{index}'
                or dot not in products or dot in used or dot.op != 'matmul'
                or state.type != dot.type or dot.dtype.value not in {'i32', 'f32'}):
            continue
        if condition is not None and any(n.attr('name') == state.attr('name') for n in condition.inputs):
            continue
        if not private_chain(state, update) or not private_chain(dot, update) or not private_chain(update, output):
            continue
        rows, columns = ((size + lanes - 1) // lanes for size in dot.shape)
        count = rows * columns
        temporary = max(temporary, count if dot.dtype.value == 'f32' else 0)
        entries.append(Accumulator(index, dot, state, tuple(range(first, first + count)), (), state_first))
        first += count
        used.add(dot)
    # Any unowned product could clobber a resident state; keep that loop ordinary.
    if used != products or first + temporary > 4:
        return None
    return RetainedStates(tuple(replace(e, partials=tuple(range(first, first + len(e.tiles))))
        if not e.integer else e for e in entries))


def transfer(lowerer, entry, base, *, store=False, merge=False, count=None):
    """Move or combine only valid ZA rows, never padding or inactive columns."""
    l, body = lowerer, []
    lanes = l.target.sme_bits // 32
    rows, columns = entry.product.shape
    column_tiles = (columns + lanes - 1) // lanes
    for index, tile in enumerate(entry.tiles):
        row_start, column_start = (index // column_tiles) * lanes, (index % column_tiles) * lanes
        inner, row = [], l.value('i64')
        pg = l.emit(inner, 'arm_predicate', 'vpred', l.const(inner, min(lanes, columns - column_start)))
        vector = 'vi32' if entry.integer else 'vf32'
        suffix = '_i32' if entry.integer else ''
        if merge:
            acc = l.emit(inner, 'arm_za_read' + suffix, vector, pg, row, tile=tile)
            partial = l.emit(inner, 'arm_za_read' + suffix, vector, pg, row, tile=entry.partials[index])
            operands = (acc, partial) if entry.state_first else (partial, acc)
            value = l.emit(inner, 'arm_integer_add' if entry.integer else 'arm_add', vector, pg, *operands)
        else:
            offset = l.binary(inner, 'add', l.binary(inner, 'mul',
                l.binary(inner, 'add', row, l.const(inner, row_start)), l.const(inner, columns)),
                l.const(inner, column_start))
            address = l.binary(inner, 'add', l.emit(inner, 'idiv', 'i64', base, l.const(inner, 4)), offset)
            if store:
                value = l.emit(inner, 'arm_za_read' + suffix, vector, pg, row, tile=tile)
                if count is not None:
                    factor = l.emit(inner, 'arm_splat_i32', 'vi32', l.cast(inner, count, 'i32'))
                    value = l.emit(inner, 'arm_integer_mul', 'vi32', pg, value, factor)
                    initial = l.emit(inner, 'arm_workspace_load_i32', 'vi32', pg, address, splat=False)
                    value = l.emit(inner, 'arm_integer_add', 'vi32', pg, initial, value)
                inner.append(Instruction('arm_workspace_store' + suffix, args=(pg, address, value)))
            else:
                value = l.emit(inner, 'arm_workspace_load' + suffix, vector, pg, address, splat=False)
        if not store:
            inner.append(Instruction('arm_za_write' + suffix, args=(pg, row, value), attrs={'tile': tile}))
        body.append(Instruction('for', attrs={'iv': row, 'extent': min(lanes, rows - row_start)}, body=inner))
    return body


def specialize(child, entry):
    """Reuse the ordinary matrix compute loop but keep its results in ZA."""
    child.output_row = lambda *args: None
    child.output_grid_row = lambda *args: None
    child.output_columns = lambda *args: None
    child.make_program = lambda body, setup=None, **kwargs: body
    tiles = entry.tiles if entry.integer and not entry.reuse_product else entry.partials
    mask = sum(0x11 << tile for tile in tiles)

    def rewrite(block):
        result = []
        for ins in block:
            if ins.op == 'arm_za_zero':
                if not entry.integer or entry.reuse_product:
                    result.append(replace(ins, attrs=dict(ins.attrs, mask=mask)))
                continue
            attrs = dict(ins.attrs)
            if ins.op.startswith('arm_mopa'):
                attrs['tile'] = tiles[attrs['tile']]
            result.append(replace(ins, attrs=attrs, body=rewrite(ins.body)))
        return result
    return rewrite
