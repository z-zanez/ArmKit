"""Balance loop overhead, code expansion and registers for affine arithmetic."""
import math
from .schedule import Schedule

_ARITHMETIC = {'input', 'index', 'transpose', 'reshape', 'broadcast_to',
               'constant', 'add', 'sub', 'mul', 'fma'}
_PREDICATED = _ARITHMETIC | {'bitcast', 'select', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
                            'logical_and', 'logical_or', 'logical_xor', 'logical_not'}
_LONG_LATENCY = {'div', 'sqrt'}


def group_pressure(group):
    """Peak varying Z, shared-constant Z and P values in output order."""
    from collections import Counter
    from .access_analysis import AccessAnalysis
    analysis = AccessAnalysis()
    sequence, seen, uses = [], set(), Counter()
    def storage(node):
        while node.op == 'bitcast':
            node = node.args[0]
        return node
    def visit(node):
        node = storage(node)
        if node in seen:
            return
        seen.add(node)
        arguments = (() if node.op == 'constant' or analysis.view(node) is not None
                     else tuple(storage(arg) for arg in node.args))
        for arg in arguments:
            visit(arg)
            uses[arg] += 1
        sequence.append((node, arguments))
    stores = []
    for _, output in group:
        output = storage(output)
        visit(output)
        uses[output] += 1
        stores.append((len(sequence), output))
    live = set()
    peaks = [0, 0, 0]
    def release(node):
        uses[node] -= 1
        if not uses[node]:
            live.discard(node)
    store = 0
    for index, (node, arguments) in enumerate(sequence, 1):
        # A result may reuse a dying input register; reinterprets already share
        # storage. Constants are uniform across the expanded vectors.
        for arg in arguments:
            release(arg)
        live.add(node)
        peaks[0] = max(peaks[0], sum(n.dtype.value != 'bool' and n.op != 'constant' for n in live))
        peaks[1] = max(peaks[1], sum(n.dtype.value != 'bool' and n.op == 'constant' for n in live))
        peaks[2] = max(peaks[2], sum(n.dtype.value == 'bool' for n in live))
        while store < len(stores) and stores[store][0] == index:
            release(stores[store][1])
            store += 1
    return tuple(peaks)


def select_schedule(kernel, target):
    if 'sve' not in target.features or not target.sve_bits:
        return None
    from .transforms import common_subexpressions
    from .sve_affine_reads import eligible
    from .output_fusion import root_output_groups as output_groups
    from .access_analysis import AccessAnalysis
    from .vector_domain import axis
    kernel = common_subexpressions(kernel)
    seed = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1))
    supported = _PREDICATED | _LONG_LATENCY
    latency_math = any(n.op in _LONG_LATENCY for n in kernel.nodes)
    if (any(n.op not in supported or n.dtype.value not in {'f32', 'i32', 'bool'} for n in kernel.nodes)
            or any(n.op in _LONG_LATENCY and n.dtype.value != 'f32' for n in kernel.nodes)
            or not eligible(kernel, seed)):
        return None
    groups = output_groups(kernel.outputs, {})
    simple = (all(len(group) == 1 for group in groups)
              and all(n.op in _ARITHMETIC and n.dtype.value == 'f32' for n in kernel.nodes))
    pressure = {}

    def registers(node):
        if node not in pressure:
            if node.op in {'input', 'index', 'transpose', 'constant'}:
                pressure[node] = 1
            else:
                pressure[node] = max((position + registers(arg)
                                      for position, arg in enumerate(node.args)), default=1)
        return pressure[node]

    analysis, domains = AccessAnalysis(), []
    for group in groups:
        output = group[0][1]
        if not output.shape or any(type(d) is not int or d <= 0 for d in output.shape):
            return None
        group_reads = [analysis.reads(node) for _, node in group]
        if any(reads is None for reads in group_reads):
            return None
        reads = set(read for items in group_reads for read in items)
        seen = set()
        def visit(node):
            if node in seen:
                return
            seen.add(node)
            if node.op not in {'input', 'index', 'transpose'}:
                for arg in node.args:
                    visit(arg)
        for _, node in group:
            visit(node)
        if latency_math and (len(group) < 2 or sum(n.op in _LONG_LATENCY for n in seen) < 2):
            return None
        operations = sum(n.op in (supported - {'input', 'index', 'transpose', 'reshape',
                                               'broadcast_to', 'constant', 'bitcast'}) for n in seen)
        vector_axis = axis(output.shape)
        rows = math.prod(output.shape[:vector_axis])
        vectors = math.ceil(output.shape[vector_axis] / seed.tile[1])
        domains.append((rows, vectors, operations + len(reads) + len(group)))
    if simple:
        # Preserve the preceding tree-pressure model for independent arithmetic.
        limit = min(4, 16 // max(map(registers, kernel.outputs)))
    else:
        pressures = [group_pressure(group) for group in groups]
        # The live-range estimate includes the fused output frontier. Leave
        # eight of the 32 Z registers for addressing and instruction temporaries.
        limit = max((width for width in range(1, 5)
                     if all(width*z+c <= 24 and width*p <= 8 for z,c,p in pressures)), default=1)
        if latency_math:
            # Each expanded vector completes its output group before the next
            # one. Two independent bodies expose division/sqrt overlap without
            # requiring two complete live frontiers; retain a bounded expansion.
            limit = 2 if all(z+c <= 24 and p <= 8 for z,c,p in pressures) else 1
    if limit < 2:
        return None
    incomplete = [(rows, vectors, instructions) for rows, vectors, instructions in domains
                  if vectors > limit]
    if incomplete and (simple or len(incomplete) == len(domains)
                       or max(vectors for _, vectors, _ in incomplete) > 4):
        return None
    # Small independent boundary groups need not veto expansion of the bulk.
    # Charge a full body per remaining row against the saved bulk loop work;
    # uniform long rows and rows beyond the expansion bound retain the policy.
    remainder_cost = sum(rows * instructions for rows, _, instructions in incomplete)
    # Fused/predicated bodies expand both guarded load paths. Charge their code
    # footprint more heavily so near-ties retain the compact traversal.
    expansion_cost = 1 if simple else 2
    def cost(width):
        return sum(4 * rows * math.ceil(vectors / width) + expansion_cost * width * instructions
                   for rows, vectors, instructions in domains) + (remainder_cost if width > 1 else 0)
    width = min(range(1, limit + 1), key=lambda value: (cost(value), value))
    return (Schedule(matrix_engine='sve', tile=(1, width * seed.tile[1], 1))
            if width > 1 else None)
