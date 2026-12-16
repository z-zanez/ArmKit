"""Stage pure operands ahead of C-backend row-product reduction updates."""

from dataclasses import replace

from .diagnostics import diagnose
from .lowering import Instruction, Value
from .scoped_math import product_sum
from .sve_reduction import SVEReductionLowerer


_PURE_NODES = {'input', 'constant', 'reshape', 'transpose', 'index', 'broadcast_to',
               'add', 'sub', 'mul', 'abs', 'neg'}
_PURE_IR = {'constant', 'stride', 'add', 'sub', 'mul', 'idiv', 'rem', 'lt', 'le',
            'gt', 'ge', 'eq', 'ne', 'and', 'or', 'select', 'logical_not',
            'arm_predicate', 'arm_full_predicate', 'arm_splat', 'arm_add',
            'arm_sub', 'arm_mul', 'arm_abs', 'arm_neg', 'arm_fma',
            'arm_packed_load', 'arm_workspace_load', 'arm_prefetch'}


def eligible(kernel, backend, schedule):
    if backend != 'c' or schedule.matrix_engine != 'sve' or schedule.math_mode != 'fast':
        return False
    if schedule.vector_loop != 'masked':
        return False
    if not product_sum(kernel):
        return False
    reduction, = [node for node in kernel.nodes if node.op == 'sum']
    return len(reduction.args[0].shape) == 2 and reduction.attr('axis') == 1


def _values(value):
    if isinstance(value, Value):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _values(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _values(item)


def _pure_source(node):
    seen, inputs = set(), set()

    def visit(value):
        if value in seen:
            return True
        seen.add(value)
        if len(seen) > 16 or value.op not in _PURE_NODES or value.dtype.value != 'f32':
            return False
        if any(type(n) is not int or n <= 0 for n in value.shape):
            return False
        if value.op == 'input':
            inputs.add(value)
        return all(visit(child) for child in value.args)

    source = node.args[0]
    return node.attr('axis') == len(source.shape) - 1 and visit(source) and 1 <= len(inputs) <= 2


def _stage(lowerer, loop):
    if loop.op != 'reduce_group':
        return None
    extent, accs = loop.attrs['extent'], loop.attrs['accs']
    if type(extent) is not int or extent < 16 or not 1 <= len(accs) <= 4:
        return None
    if any(ins.body or ins.op not in _PURE_IR for ins in loop.body):
        return None
    independent, compute, dependent = [], [], set(accs)
    for ins in loop.body:
        if set(_values((ins.args, ins.attrs))) & dependent:
            if ins.op not in ('arm_add', 'arm_fma') or ins.result is None:
                return None
            compute.append(ins)
            dependent.add(ins.result)
        else:
            independent.append(ins)
    definitions = {ins.result for ins in independent if ins.result is not None}
    used = set(_values([(ins.args, ins.attrs) for ins in compute]))
    carried = tuple(ins.result for ins in independent if ins.result in definitions & used)
    if not compute or not 1 <= len(carried) <= 8 or any(v.dtype != 'vf32' for v in carried):
        return None
    if len(accs) + 2 * len(carried) > 20 or any(v not in dependent for v in loop.args):
        return None

    def clone(instructions, mapping, destination, outputs=None):
        mapping = dict(mapping)
        for ins in instructions:
            if ins.result is not None:
                mapping[ins.result] = (outputs or {}).get(ins.result) or lowerer.value(ins.result.dtype)

        def remap(value):
            if isinstance(value, Value):
                return mapping.get(value, value)
            if isinstance(value, tuple):
                return tuple(remap(v) for v in value)
            if isinstance(value, list):
                return [remap(v) for v in value]
            if isinstance(value, dict):
                return {k: remap(v) for k, v in value.items()}
            return value

        destination.extend(replace(ins, result=remap(ins.result), args=remap(ins.args),
                                   attrs=remap(ins.attrs)) for ins in instructions)
        return mapping

    # Seed iteration zero, then preload only iterations within the original loop.
    result = []
    initial_map = clone(independent, {loop.attrs['iv']: lowerer.const(result, 0)}, result)
    initial_accs = loop.attrs.get('initials')
    if initial_accs is None:
        initial_accs = tuple(lowerer.emit(result, 'arm_splat', 'vf32', lowerer.const(result, 0, 'f32'))
                             for _ in accs)
    pending = tuple(lowerer.value('vf32') for _ in carried)
    final_accs = tuple(lowerer.value('vf32') for _ in accs)
    final_pending = tuple(lowerer.value('vf32') for _ in carried)
    iv, inner = lowerer.value('i64'), []
    upcoming = lowerer.binary(inner, 'add', iv, lowerer.const(inner, 1))
    next_map = clone(independent, {loop.attrs['iv']: upcoming}, inner)
    current_map = clone(compute, dict(zip(carried, pending)), inner)
    result.append(Instruction('reduce_group',
        args=tuple(current_map[v] for v in loop.args) + tuple(next_map[v] for v in carried),
        attrs={'iv': iv, 'extent': extent - 1, 'accs': tuple(accs) + pending,
               'results': final_accs + final_pending,
               'initials': tuple(initial_accs) + tuple(initial_map[v] for v in carried),
               'unroll': False}, body=inner))
    # Preserve the accumulator update order and drain into the original SSA names.
    clone(compute, dict(zip(accs, final_accs)) | dict(zip(carried, final_pending)), result,
          outputs=dict(zip(loop.args, loop.attrs['results'])))
    return result


class OperandPipelineLowerer(SVEReductionLowerer):
    def reassociated_sum(self, node, indices, outer):
        start = len(outer)
        result = super().reassociated_sum(node, indices, outer)
        if _pure_source(node):
            transformed = []
            for instruction in outer[start:]:
                replacement = _stage(self, instruction)
                transformed.extend(replacement if replacement is not None else [instruction])
            outer[start:] = transformed
        return result


@diagnose('lowering')
def lower(kernel, schedule, target, *, block_plan=None):
    from .arm import _lower_pointwise_reads
    from .sve_reduction_pair import FactoredReductionLowerer, instructions, pair_iterations
    from .workspace_demand import analyze
    program = replace(_lower_pointwise_reads(OperandPipelineLowerer, kernel, schedule, target, block_plan=block_plan),
                      sve_bits=target.sve_bits)
    if not any(ins.op == 'reduce_group' and type(ins.attrs.get('extent')) is int
               and ins.attrs['extent'] >= 16 and 5 <= len(ins.attrs['accs']) <= 12
               for ins in instructions(program.body)):
        return program
    class FactoredPipelineLowerer(FactoredReductionLowerer, OperandPipelineLowerer):
        pass
    factored = replace(_lower_pointwise_reads(FactoredPipelineLowerer, kernel, schedule, target, block_plan=block_plan),
                       sve_bits=target.sve_bits)
    if factored.workspace_bytes != program.workspace_bytes or analyze(factored) != analyze(program):
        return program
    paired = pair_iterations(factored, carried_bounds=(5, 12))
    return paired if analyze(paired) == analyze(program) else program
