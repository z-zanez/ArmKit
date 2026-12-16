"""Pair bounded serial SVE reductions while preserving each accumulator's order."""
from dataclasses import replace

from .lowering import Instruction, Value
from .sve_operand_pipeline import _PURE_IR, _pure_source, _values
from .sve_reduction import SVEReductionLowerer


def instructions(block):
    for ins in block:
        yield ins
        yield from instructions(ins.body)


def eligible(kernel, backend, schedule):
    reductions = [node for node in kernel.nodes if node.op == 'sum']
    return (backend == 'llvm' and schedule.matrix_engine == 'sve'
            and schedule.vector_loop == 'masked' and len(reductions) == 1
            and len(reductions[0].args[0].shape) == 1
            and dict(reductions[0].attrs).get('order') == 'reassociated'
            and _pure_source(reductions[0]))


class FactoredReductionLowerer(SVEReductionLowerer):
    def load_view(self, node, indices, axis, predicate, body, *, direct_access=None):
        value = super().load_view(node, indices, axis, predicate, body, direct_access=direct_access)
        if (self.schedule.matrix_engine != 'sve' or node.dtype.value != 'f32'
                or axis < 0 or node.shape[axis] <= 1 or direct_access is not None
                or (node, axis) not in self.packed_views or not body):
            return value
        ins = body[-1]
        if (ins.result != value or ins.op != 'arm_packed_load'
                or ins.attrs.get('splat') or len(ins.args) != 4):
            return value
        base, order, panel = self.packed_views[node, axis]
        if panel or not order or order[-1] != axis:
            return value
        # Direct and packed views share this innermost affine coordinate.
        body.pop()
        origin = list(indices)
        origin[axis] = self.const(body, 0)
        packed = self.packed_offset(node, origin, body, base, order, panel)
        source = self.view_offset(node, origin, body)
        body.append(replace(ins, args=(predicate, packed, source, ins.args[3], indices[axis])))
        return value


def pair_iterations(program, *, carried_bounds=(1, 4)):
    minimum, maximum = carried_bounds
    if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum <= 12:
        raise ValueError('invalid carried-vector bounds')
    names = {v.name for ins in instructions([*program.setup, *program.body])
             for v in _values((ins.result, ins.args, ins.attrs))}
    counter = 0
    references = list(program.workspace_references)
    original_references = {name:(base, unit, addend) for name, base, unit, addend in references}

    def fresh(dtype):
        nonlocal counter
        while True:
            name = '_aks_pair_' + str(counter)
            counter += 1
            if name not in names:
                names.add(name)
                return Value(name, dtype)

    def emit(block, op, *args, **attrs):
        value = fresh('i64')
        block.append(Instruction(op, value, args, attrs))
        return value

    def clone(block, mapping, destination, outputs=None):
        mapping = dict(mapping)
        for ins in block:
            if ins.result is not None:
                mapping[ins.result] = (outputs or {}).get(ins.result) or fresh(ins.result.dtype)
                if ins.result.name in original_references:
                    references.append((mapping[ins.result].name, *original_references[ins.result.name]))

        def remap(value):
            if isinstance(value, Value):
                return mapping.get(value, value)
            if isinstance(value, tuple):
                return tuple(remap(v) for v in value)
            if isinstance(value, list):
                return [remap(v) for v in value]
            if isinstance(value, dict):
                return {k:remap(v) for k,v in value.items()}
            return value

        destination.extend(replace(ins, result=remap(ins.result), args=remap(ins.args),
                                   attrs=remap(ins.attrs)) for ins in block)
        return mapping

    def pair(loop):
        if loop.op != 'reduce_group':
            return None
        extent, accs = loop.attrs['extent'], loop.attrs['accs']
        if (type(extent) is not int or extent < 16 or not minimum <= len(accs) <= maximum
                or any(v.dtype != 'vf32' for v in accs)
                or len(loop.body) > 512
                or sum(ins.result is not None and ins.result.dtype == 'vf32' for ins in loop.body) > 20
                or any(ins.body or ins.op not in _PURE_IR for ins in loop.body)):
            return None
        if len(loop.args) != len(accs) or len(set(loop.args)) != len(accs):
            return None
        definitions = {ins.result for ins in loop.body if ins.result is not None}
        if any(update not in definitions for update in loop.args):
            return None
        body, iv = [], fresh('i64')
        twice = emit(body, 'constant', value=2)
        first = emit(body, 'mul', iv, twice)
        first_map = clone(loop.body, {loop.attrs['iv']:first}, body)
        second = emit(body, 'add', first, emit(body, 'constant', value=1))
        second_map = clone(loop.body, {loop.attrs['iv']:second,
            **dict(zip(accs, (first_map[v] for v in loop.args)))}, body)
        results = tuple(fresh('vf32') for _ in accs) if extent % 2 else loop.attrs['results']
        result = [replace(loop, args=tuple(second_map[v] for v in loop.args),
            attrs=dict(loop.attrs, iv=iv, extent=extent//2, results=results, unroll=False), body=body)]
        # Drain an odd full iteration before the original predicated tail.
        if extent % 2:
            final = emit(result, 'constant', value=extent-1)
            clone(loop.body, {loop.attrs['iv']:final, **dict(zip(accs, results))}, result,
                  outputs=dict(zip(loop.args, loop.attrs['results'])))
        return result

    def walk(block):
        result = []
        for ins in block:
            replacement = pair(ins)
            result.extend(replacement if replacement is not None else
                          [replace(ins, body=walk(ins.body)) if ins.body else ins])
        return result

    setup, body = walk(program.setup), walk(program.body)
    definitions = {ins.result.name for ins in instructions([*setup, *body]) if ins.result is not None}
    return replace(program, setup=setup, body=body,
                   workspace_references=tuple(ref for ref in references if ref[0] in definitions))


def lower(program, kernel, schedule, target, *, block_plan=None):
    from .arm import _lower_pointwise_reads
    from .workspace_demand import analyze

    if not any(ins.op == 'reduce_group' and type(ins.attrs.get('extent')) is int
               and ins.attrs['extent'] >= 16 and 1 <= len(ins.attrs['accs']) <= 4
               for ins in instructions([*program.setup, *program.body])):
        return program
    factored = replace(_lower_pointwise_reads(FactoredReductionLowerer, kernel, schedule, target, block_plan=block_plan),
                       sve_bits=target.sve_bits)
    if factored.workspace_bytes != program.workspace_bytes or analyze(factored) != analyze(program):
        return program
    paired = pair_iterations(factored)
    return paired if analyze(paired) == analyze(program) else program
