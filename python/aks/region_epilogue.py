"""Fuse pointwise matrix consumers at structured-program frontiers."""

from dataclasses import replace
import math

from .ir import Kernel, input_tensor
from .lowering import Instruction
from .sme_row import SMERowLowerer, SMEFloat16RowLowerer, SMEBFloat16RowLowerer
from .region_sme import PackedWorkspaceOutput, WorkspaceMatrixLowerer
from .sve_reduction_group import _PURE


_POINTWISE = frozenset({'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'exp', 'log',
    'tanh', 'floor', 'ceil', 'trunc', 'round_even', 'lt', 'gt', 'le', 'ge',
    'eq', 'ne', 'select', 'logical_and', 'logical_or', 'logical_xor',
    'logical_not', 'broadcast_to'})
_REDUCTIONS = frozenset({'sum', 'min', 'max'})


def reduction_math_frontiers(groups):
    """Keep expensive reduction inputs available to the vector consumer.

    Matrix-export fusion otherwise computes the transcendental under live ZA,
    then writes a complete intermediate for a separate reduction/packing pass.
    Stop at that math frontier so the existing vector consumer can evaluate,
    reduce and pack together. Standalone activations and precomputed broadcast
    factors retain their existing epilogues.
    """
    pending = [n.args[0] for group in groups for n in group if n.op in _REDUCTIONS]
    seen, result = set(), set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op in {'exp', 'log', 'tanh'}:
            result.add(node)
        if node.op in _POINTWISE | {'cast', 'reshape', 'transpose', 'after'}:
            pending.extend(node.args[1:] if node.op == 'after' else node.args)
    return result


def retain_broadcast(node, shape, lanes, *, value_shape=None):
    """Amortize costly lane-invariant expressions before matrix export."""
    from .region_reuse import _COSTLY
    value_shape = node.shape if value_shape is None else value_shape
    elements = math.prod(value_shape)
    padded = (1,) * (len(shape) - len(value_shape)) + value_shape
    return (node.op in _COSTLY and node.dtype.value == 'f32'
            and len(value_shape) <= len(shape) and lanes <= elements <= 16384
            and elements < math.prod(shape)
            and all(s in (1, extent) for s, extent in zip(padded, shape)))


class WorkspaceEpilogue:
    def load_view(self, node, indices, axis, predicate, body, **kwargs):
        if node not in self.epilogue_bases:
            return super().load_view(node, indices, axis, predicate, body, **kwargs)
        indices = self.broadcast_indices(body, indices, node.shape)
        if axis >= 0 and node.shape[axis] == 1:
            axis = -1
        if axis >= 0 and math.prod(node.shape[axis + 1:]) != 1:
            raise NotImplementedError('epilogue snapshots require contiguous vectors')
        offset = self.const(body, 0)
        for size, index in zip(node.shape, indices):
            offset = self.binary(body, 'add', self.binary(body, 'mul', offset,
                                 self.const(body, size)), index)
        offset = self.binary(body, 'add', self.emit(body, 'idiv', 'i64',
                             self.epilogue_bases[node], self.const(body, 4)), offset)
        integer = not node.dtype.floating
        value = self.emit(body, 'arm_workspace_load_i32' if integer else 'arm_workspace_load',
                          'vi32' if integer else 'vf32', predicate, offset, splat=axis < 0)
        if node.dtype.value == 'bool':
            value = self.emit(body, 'arm_to_predicate', 'vpred', predicate, value)
        return value

    def make_program(self, body, setup=None, **kwargs):
        if setup:
            raise ValueError('region epilogue unexpectedly requires preparation')
        def redirect(block):
            result = []
            for ins in block:
                if ins.op == 'arm_store':
                    pg, offset, value = ins.args
                    index = ins.attrs['output']
                    if index in self.shared_export_indices:
                        continue
                    base = self.epilogue_outputs[index]
                    storage = self.epilogue_storage[index]
                    size = 4 if storage == 'f32' else 2
                    if size == 2:
                        value = self.emit(result, 'arm_bfloat_round' if storage == 'bf16'
                                          else 'arm_half_round', 'vf32', pg, value)
                        value = self.emit(result, 'arm_half_bits', 'vi32', pg, value, storage=storage)
                    offset = self.binary(result, 'add', self.emit(result, 'idiv', 'i64',
                                         base, self.const(result, size)), offset)
                    op = 'arm_workspace_store' if size == 4 else 'arm_workspace_store_half_bits'
                    result.append(Instruction(op, args=(pg, offset, value),
                                              attrs={'region_matrix_epilogue': True}))
                else:
                    result.append(replace(ins, body=redirect(ins.body)))
            return result
        return redirect(body)


class FloatEpilogue(WorkspaceEpilogue, WorkspaceMatrixLowerer, SMERowLowerer):
    validate_fp32 = SMERowLowerer.validate_fp32
    validate_rows = SMERowLowerer.validate_rows
    output_row = SMERowLowerer.output_row
    output_segments = SMERowLowerer.output_segments
    coordinates = staticmethod(SMERowLowerer.coordinates)
    output_coordinates = SMERowLowerer.output_coordinates
    validate_coordinates = SMERowLowerer.validate_coordinates


class HalfEpilogue(WorkspaceEpilogue, PackedWorkspaceOutput, SMEFloat16RowLowerer):
    pass


class BFloatEpilogue(WorkspaceEpilogue, PackedWorkspaceOutput, SMEBFloat16RowLowerer):
    pass


def plan_epilogue(driver, groups, start, outputs, excluded):
    from .epilogue_dependencies import independent_expression
    product = groups[start][0]
    if (product.op != 'matmul' or len(product.shape) != 2 or not all(product.shape)
            or product.dtype.value != 'f32' or product in excluded
            or product in driver.resident_matrices
            or driver.target.sve_bits != driver.target.sme_bits):
        return None
    pending = {n for group in groups[start:] for n in group}
    preceding = {n for group in groups[:start] for n in group}

    def completed(node):
        if node in driver.region_values or node.op in {'constant', 'memory_anchor'}:
            return True
        # Bound captures and preceding materializations have executed. A slot
        # reserved for a future producer alone does not establish completion.
        if (node in driver.materialized and node not in pending
                and (node.op == 'input' or node in preceding)):
            return True
        if node.op == 'memory_token':
            return completed(node.args[0])
        return node.op == 'after' and all(completed(a) for a in node.args)

    def operands(node):
        return node.args[1:] if node.op == 'after' else node.args

    dependencies = {product: True}
    def dependent(node):
        if node not in dependencies:
            dependencies[node] = any(dependent(a) for a in operands(node))
        return dependencies[node]

    selected = {product}
    math_frontiers = reduction_math_frontiers(groups[start + 1:])
    for group in groups[start + 1:]:
        # Keep ordered reductions in the SVE driver. Pulling a complete row into
        # SME changes matrix tiling and couples its live vectors to reduction math.
        if any(n.op in _REDUCTIONS for n in group):
            break
        if any(n in math_frontiers and dependent(n) for n in group):
            break
        if all(not dependent(n) and independent_expression(driver, n, pending) for n in group):
            continue
        if any(n in excluded or n in driver.materialized or not (
                n.op in _POINTWISE | _REDUCTIONS | {'input', 'constant', 'arange', 'reshape', 'transpose', 'cast'}
                or (n.op == 'after' and completed(n.args[0]))) for n in group):
            break
        for node in group:
            if dependent(node):
                if node.op == 'cast' or any(dependent(a) and a not in selected for a in operands(node)):
                    continue
                if node.op not in _POINTWISE | {'after'}:
                    # Keep the supported prefix. The view remains outside the
                    # epilogue and makes its selected input a required export.
                    continue
                selected.add(node)
    if not any(n.op in _POINTWISE - {'broadcast_to'} for n in selected):
        return None
    all_nodes = tuple(n for group in groups for n in group)
    escaped = set(outputs) & selected
    escaped.update(a for n in all_nodes if n not in selected for a in n.args if a in selected)
    exports = tuple(n for n in all_nodes if n in escaped)
    if not exports or any(n.dtype.value != 'f32' for n in exports):
        return None
    left, right = (input_tensor(name, value.shape, value.dtype)
                   for name, value in zip(('left', 'right'), product.args))
    dot = left @ right
    memo, leaves = {product: dot}, {}

    ready = {}
    def available(node):
        if node not in ready:
            if node.op in {'input', 'constant', 'arange', 'axis_extent'} or node in driver.region_values:
                result = True
            elif node in driver.materialized:
                result = node not in pending
            elif node.op == 'after':
                result = completed(node.args[0]) and available(node.args[1])
            else:
                result = node.op in _PURE and all(available(a) for a in node.args)
            ready[node] = result
        return ready[node]

    def clone(node):
        if node in memo:
            return memo[node]
        if node.op == 'after' and completed(node.args[0]):
            value = clone(node.args[1])
        elif node in selected:
            value = replace(node, args=tuple(clone(a) for a in node.args))
        elif node.op == 'constant':
            value = node
        elif node.op == 'input' or (node not in pending and
                (node in driver.materialized or node in driver.region_values)):
            if node.dtype.value not in {'f32', 'i32', 'bool'}:
                raise ValueError('unsupported epilogue snapshot')
            value = input_tensor('epilogue_leaf_' + str(len(leaves)), node.shape, node.dtype)
            leaves[value] = node
        elif node.op in _POINTWISE and not dependent(node):
            if retain_broadcast(node, product.shape, driver.lanes) and available(node):
                value = input_tensor('epilogue_leaf_' + str(len(leaves)), node.shape, node.dtype)
                leaves[value] = node
            else:
                value = replace(node, args=tuple(clone(a) for a in node.args))
        elif not dependent(node) and available(node) and node.dtype.value in {'f32', 'i32', 'bool'}:
            value = input_tensor('epilogue_leaf_' + str(len(leaves)), node.shape, node.dtype)
            leaves[value] = node
        else:
            raise ValueError('unavailable epilogue dependency')
        memo[node] = value
        return value
    try:
        kernel = Kernel('region_row_epilogue', tuple(clone(n) for n in exports))
        schedule = driver.product_schedule(product)
        cls = {'f32': FloatEpilogue, 'f16': HalfEpilogue, 'bf16': BFloatEpilogue}[product.args[0].dtype.value]
        child = cls(kernel, schedule, driver.target)
    except (ValueError, NotImplementedError, KeyError):
        return None
    child.value = driver.value
    return Epilogue(product, selected, exports, child, left, right, leaves, excluded)


class Epilogue:
    def __init__(self, product, selected, exports, child, left, right, leaves, excluded):
        self.product, self.selected, self.exports = product, selected, exports
        self.child, self.left, self.right, self.leaves = child, left, right, leaves
        self.excluded = excluded

    def prepare(self, driver, body, destinations, *, inplace=()):
        from .consumer_packing import select_operands
        self.child.epilogue_bases = {}
        for leaf, node in self.leaves.items():
            if node not in driver.materialized:
                driver.reserve_materialized(node)
                if node in driver.region_values:
                    body.append(driver.workspace_begin(node))
                    driver.materialized_store(node, (), driver.region_values[node], body)
                else:
                    body += driver.copy_operand(node)
            self.child.epilogue_bases[leaf] = driver.workspace_base(body, driver.materialized[node][0])
        destinations, canonical, bases, storage = dict(destinations), {}, [], []
        self.child.shared_export_indices = set()
        excluded = self.excluded | set(destinations) | set(driver.materialized)
        for source, node in zip(self.child.kernel.outputs, self.exports):
            operands = select_operands(driver, (), node, excluded=excluded)
            if operands is not None:
                slot = driver.reserve_workspace(math.prod(node.shape) * 2)
                body.append(Instruction('workspace_begin', attrs={'buffer': slot}))
                for operand in operands:
                    driver.compact_operands[operand] = slot
                    value = operand
                    while value is not node:
                        self.selected.add(value)
                        value = value.args[1] if value.op == 'after' else value.args[0]
                bases.append(driver.workspace_base(body, slot))
                storage.append(operands[0].dtype.value)
                continue
            target = node
            while target.op == 'after':
                target = target.args[1]
            if source in canonical:
                driver.materialized[target] = driver.materialized[canonical[source]]
                if driver.coalesce_shared_exports:
                    self.child.shared_export_indices.add(len(bases))
            else:
                if node in destinations:
                    driver.materialized[target] = driver.materialized[destinations[node]]
                driver.reserve_materialized(target)
                canonical[source] = target
                if node in inplace:
                    body.append(Instruction('workspace_touch',
                        attrs={'buffers': (driver.materialized[target][0],)}))
                else:
                    body.append(driver.workspace_begin(target))
            driver.materialized[node] = driver.materialized[target]
            bases.append(driver.workspace_base(body, driver.materialized[target][0]))
            storage.append('f32')
        self.child.epilogue_outputs = bases
        if self.child.shared_export_indices:
            from .lowering_decisions import record
            record(driver, 'coalesced_matrix_exports', self.product)
        self.child.epilogue_storage = storage
        self.captures = tuple(dict.fromkeys((*self.child.epilogue_bases.values(), *bases)))
        # Matrix lowering only needs an address placeholder; redirected exports
        # own the actual storage, which can now be compact half precision.
        self.output_slot = next((driver.materialized[n] for n in self.exports
                                 if n in driver.materialized), None)
        if self.output_slot is None:
            self.output_slot = slot, 'f32'


def terminal_state_destinations(driver, plan, groups, start, outputs, destinations):
    """Donate proven coordinate-local states only after their final other read."""
    result = {}
    nodes = tuple(n for group in groups for n in group)
    remaining = tuple(n for group in groups[start:] for n in group if n not in plan.selected)
    for output, current in dict(destinations).items():
        if output not in plan.exports or output.type != current.type:
            continue
        aliases = {n for n in driver.materialized
                   if driver.materialized[n] == driver.materialized[current]}
        dependent = {}
        for root in (*nodes, *outputs):
            pending = [(root, False)]
            while pending:
                node, expanded = pending.pop()
                if node in dependent:
                    continue
                if node in aliases:
                    dependent[node] = True
                elif expanded:
                    dependent[node] = any(dependent[a] for a in node.args)
                else:
                    pending.append((node, True))
                    pending.extend((a, False) for a in node.args)
        # Include later effects and all other exports, not just state updates.
        if any(dependent[n] for n in (*remaining, *outputs, *plan.exports) if n is not output):
            continue
        result[output] = current
    return result


def lower_epilogue(driver, groups, start, outputs, *, once=(), retained=(), destinations=(),
                   inplace_destinations=()):
    if groups[start][0] in getattr(driver, 'streamed_matrix_products', ()):
        return [], groups[start]
    if not driver.region_vectorize or not hasattr(driver, 'matrix_schedule'):
        return None
    from .column_export import lower as lower_column_export
    fused = lower_column_export(driver, groups, start, outputs, once=once,
                                retained=retained, destinations=destinations)
    if fused is not None:
        return fused
    plan = plan_epilogue(driver, groups, start, outputs, set(once) | set(retained))
    if plan is None:
        return None
    body = []
    inplace = terminal_state_destinations(driver, plan, groups, start, outputs, inplace_destinations)
    plan.prepare(driver, body, {**dict(destinations), **inplace}, inplace=inplace)
    old = driver.materialized.get(plan.product)
    # The child redirects each output; this placeholder is only an address argument.
    if old is None:
        driver.materialized[plan.product] = plan.output_slot
    driver.row_epilogue = plan
    try:
        body += driver.materialize_matrix(plan.product)
    finally:
        driver.row_epilogue = None
        if plan.product not in plan.exports or old is None:
            if old is None:
                driver.materialized.pop(plan.product, None)
            else:
                driver.materialized[plan.product] = old
    return body, plan.selected
