"""Store coordinate-local producers while reducing independent SVE lanes."""
from dataclasses import dataclass
from math import prod

from .lowering import Instruction, reduction_identity
from .reduction_traversal import independent_traversal


@dataclass(frozen=True)
class ProducerReduction:
    reduction: object
    reduction_output: int
    producers: tuple
    epilogues: tuple
    reads: tuple


def plan(kernel):
    from .sve_checked_outputs import plan as checked_plan
    checked=checked_plan(kernel)
    if checked is not None:
        return checked
    reductions = [node for node in kernel.nodes if node.op in {'sum', 'min', 'max'}]
    if len(reductions) != 1 or not 2 <= len(kernel.outputs) <= 8:
        return None
    reduction = reductions[0]
    if reduction.dtype.value != 'f32':
        return None
    source, axis = reduction.args[0], reduction.attr('axis')
    shape = source.shape
    if (len(shape) < 2 or axis >= len(shape)-1
            or any(type(d) is not int or d <= 0 for d in shape) or shape[-1] <= 1):
        return None
    producers = tuple((i, node) for i, node in enumerate(kernel.outputs) if node.shape == shape)
    epilogues = tuple((i, node) for i, node in enumerate(kernel.outputs) if node.shape != shape)
    if (not producers or not epilogues or len(producers) > 3
            or any(node.dtype.value != 'f32' for node in kernel.outputs)
            or any(node.shape != reduction.shape for _, node in epilogues)):
        return None
    dependency = {reduction: True}
    def depends(node):
        if node not in dependency:
            dependency[node] = any(depends(arg) for arg in node.args)
        return dependency[node]
    if any(depends(node) for _, node in producers):
        return None
    tails, seen = [], set()
    def same_coordinates(node):
        if node is reduction or node in seen:
            return True
        seen.add(node)
        if not depends(node):
            tails.append(node)
            return True
        if (node.shape != reduction.shape
                or node.op in {'index', 'transpose', 'reshape', 'broadcast_to'}):
            return False
        return all(same_coordinates(arg) for arg in node.args)
    if not all(same_coordinates(node) for _, node in epilogues):
        return None
    # A common value must be consumed at the same logical coordinates. Computed
    # indexing/transposition is not evidence of same-coordinate producer reuse.
    frontier = set()
    def visit(node):
        if node in frontier:
            return
        frontier.add(node)
        if node.op not in {'index', 'transpose', 'reshape', 'broadcast_to'}:
            for arg in node.args:
                visit(arg)
    visit(source)
    if not any(node in frontier for _, node in producers):
        return None
    return ProducerReduction(reduction, kernel.outputs.index(reduction) if reduction in kernel.outputs else None,
                             producers, epilogues, (source, *(node for _, node in producers), *tails))


def retained_invariants(selection):
    """Bound live broadcast values without reordering reduction arithmetic."""
    source = selection.reduction.args[0]
    shape, axis = source.shape, selection.reduction.attr('axis')
    if shape[axis] < 8:
        return ()
    from .output_fusion import _POINTWISE
    pointwise = _POINTWISE - {'input', 'constant', 'arange', 'index', 'gather', 'reshape', 'broadcast_to'}
    candidates, seen = [], set()

    def work(node, visited):
        if node in visited:
            return 0
        visited.add(node)
        if node.op in {'input', 'index', 'gather'}:
            return 1
        weight = 4 if node.op in {'div', 'sqrt'} else int(node.op in pointwise)
        return weight + sum(work(arg, visited) for arg in node.args)

    def visit(node):
        if node in seen:
            return
        seen.add(node)
        if (node.dtype.value == 'f32' and len(node.shape) == len(shape)
                and node.shape[axis] == 1 and node.shape[-1] == shape[-1]
                and all(a in (1, b) for a, b in zip(node.shape, shape))):
            score = work(node, set())
            if score:
                candidates.append((node, score))
            return
        # Coordinate-changing nodes are boundaries, not evidence that their
        # children are broadcast along the same reduction axis.
        if node.op in pointwise:
            for arg in node.args:
                visit(arg)

    visit(source)
    if len(seen) > 128:
        return ()
    return tuple(node for node, _ in sorted(candidates, key=lambda item: -item[1])[:4])


def lower(lowerer, selection):
    from .sve_checked_outputs import CheckedOutputs, lower as checked_lower
    if isinstance(selection, CheckedOutputs):
        return checked_lower(lowerer, selection)
    reduction = selection.reduction
    source, axis = reduction.args[0], reduction.attr('axis')
    traversal = independent_traversal(source.shape, axis)
    rows, chunks, inner = [], [], []
    line, chunk, position = (lowerer.value('i64') for _ in range(3))
    prefix = lowerer.unravel(traversal.prefix_shape, line, rows)
    col = lowerer.binary(chunks, 'mul', chunk, lowerer.const(chunks, lowerer.lanes))
    predicate = lowerer.emit(chunks, 'arm_predicate', 'vpred',
        lowerer.binary(chunks, 'sub', lowerer.const(chunks, traversal.width), col))
    coordinates = traversal.coordinates(prefix, position, col)
    cache = {}
    for node in retained_invariants(selection):
        invariant_coordinates = tuple(lowerer.const(chunks, 0) if i == axis else v
                                      for i, v in enumerate(coordinates))
        value = lowerer.vector_expression(node, invariant_coordinates, traversal.vector_axis,
                                         predicate, chunks, {})
        cache[lowerer.group_key(node, invariant_coordinates, traversal.vector_axis)] = value
    for output_id, producer in selection.producers:
        value = lowerer.vector_expression(producer, coordinates, traversal.vector_axis, predicate, inner, cache)
        address = lowerer.output_offset(producer.shape, coordinates, inner)
        inner.append(Instruction('arm_store', args=(predicate, address, value), attrs={'output':output_id}))
    value = lowerer.vector_expression(source, coordinates, traversal.vector_axis, predicate, inner, cache)
    accumulator, result = lowerer.value('vf32'), lowerer.value('vf32')
    initial = lowerer.emit(chunks, 'arm_splat', 'vf32',
                           lowerer.const(chunks, reduction_identity(reduction), 'f32'))
    operation = {'sum':'add', 'min':'minimum', 'max':'maximum'}[reduction.op]
    update = lowerer.emit(inner, 'arm_'+operation, 'vf32', predicate, accumulator, value)
    chunks.append(Instruction('reduce', result, (update,),
        {'iv':position, 'acc':accumulator, 'extent':source.shape[axis], 'initial':initial}, inner))
    output_coordinates = traversal.coordinates(prefix, lowerer.const(chunks, 0), col)
    if not reduction.attr('keepdims'):
        output_coordinates = tuple(value for i, value in enumerate(output_coordinates) if i != axis)
    vector_axis = len(reduction.shape)-1
    cache = {lowerer.group_key(reduction, output_coordinates, vector_axis): result}
    for output_id, node in selection.epilogues:
        value = lowerer.vector_expression(node, output_coordinates, vector_axis, predicate, chunks, cache)
        address = lowerer.output_offset(node.shape, output_coordinates, chunks)
        chunks.append(Instruction('arm_store', args=(predicate, address, value), attrs={'output':output_id}))
    rows.append(Instruction('for', attrs={'iv':chunk, 'extent':(traversal.width+lowerer.lanes-1)//lowerer.lanes}, body=chunks))
    return [Instruction('for', attrs={'iv':line, 'extent':prod(traversal.prefix_shape)}, body=rows)]
