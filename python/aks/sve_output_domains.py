"""Fuse affine outputs over disjoint cells of their logical domains."""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import prod

from .access_analysis import AccessAnalysis
from .lowering import Instruction


@dataclass(frozen=True)
class Cell:
    lower: tuple
    upper: tuple
    outputs: tuple
    shared: frozenset


@dataclass(frozen=True)
class DomainPlan:
    cells: tuple
    reads: tuple


def plan(outputs, lanes=1):
    shapes = tuple(node.shape for node in outputs)
    if (not 2 <= len(shapes) <= 8 or len(set(shapes)) == 1 or not shapes[0]
            or any(len(s) != len(shapes[0]) or any(type(d) is not int or d <= 0 for d in s)
                   or s[-1] <= 1 for s in shapes)):
        return None
    cuts = [sorted({0, *(s[axis] for s in shapes)}) for axis in range(len(shapes[0]))]
    # Adjacent extents within a vector share one iteration and separate masks.
    cuts[-1] = sorted({0, *((s[-1]+lanes-1)//lanes*lanes for s in shapes)})
    if prod(len(axis)-1 for axis in cuts) > 32:
        return None
    analysis, maps = AccessAnalysis(), []
    for output in outputs:
        reads = analysis.reads(output)
        if reads is None:
            return None
        mapping, unsafe = {}, set()
        for read in reads:
            view = read.view
            if read.node.op == 'transpose':
                # The evaluator recurses through view transposes before loading.
                # Do not reuse its inner read at the outer cell coordinates.
                source = read.node
                while source.op == 'transpose':
                    source = source.args[0]
                unsafe.add(source)
            # Only identity projections are evaluated with the cell's coordinates.
            # A computed transpose may encounter the same input at another mapping.
            if (read.node.shape != output.shape or read.node.op not in {'input', 'index'}
                    or read.axes != tuple(view.stride(i) for i in range(len(output.shape)))
                    or read.axes[-1].constant):
                unsafe.add(read.node)
            else:
                mapping[read.node] = (view.leaf, view.origin, read.axes)
        maps.append({node: key for node, key in mapping.items() if node not in unsafe})
    cells, saved, traffic = [], 0, 0
    for intervals in product(*(tuple(zip(axis, axis[1:])) for axis in cuts)):
        lower, upper = tuple(x[0] for x in intervals), tuple(x[1] for x in intervals)
        active = tuple(sorted((i for i, shape in enumerate(shapes)
            if all(end <= size for end, size in zip(upper[:-1], shape[:-1]))
            and upper[-1] <= (shape[-1]+lanes-1)//lanes*lanes),
            key=lambda i: -shapes[i][-1]))
        if not active:
            continue
        counts = Counter(key for i in active for key in set(maps[i].values()))
        shared = frozenset(key for key, count in counts.items() if count > 1)
        if len(shared) > 8:
            return None
        volume = prod(end-start for start, end in intervals)
        saved += volume * sum(counts[key]-1 for key in shared)
        traffic += volume * sum(counts.values())
        cells.append(Cell(lower, upper, active, shared))
    # Retaining several common vectors must amortize extra domain boundaries.
    if not any(len(cell.shared) >= 4 for cell in cells) or 8*saved < traffic:
        return None
    return DomainPlan(tuple(cells), tuple(maps))


def lower(lowerer, domains):
    from .sve_reduction import _OUTPUT_STORES

    result = []
    for cell in domains.cells:
        shape = tuple(end-start for start, end in zip(cell.lower, cell.upper))
        rows, columns = [], []
        row, group = lowerer.value('i64'), lowerer.value('i64')
        prefix = lowerer.unravel(shape[:-1], row, rows)
        prefix = tuple(lowerer.binary(rows, 'add', index, lowerer.const(rows, start))
                       if start else index for index, start in zip(prefix, cell.lower))
        width = lowerer.schedule.tile[1]
        start = lowerer.binary(columns, 'mul', group, lowerer.const(columns, width))
        for offset in range(0, width, lowerer.lanes):
            local = lowerer.binary(columns, 'add', start, lowerer.const(columns, offset))
            valid = lowerer.binary(columns, 'lt', local, lowerer.const(columns, shape[-1]), 'bool')
            part = []
            col = lowerer.binary(part, 'add', local, lowerer.const(part, cell.lower[-1]))
            indices = (*prefix, col)
            lowerer.domain_values = {}
            for output_id in cell.outputs:
                node = lowerer.kernel.outputs[output_id]
                pg = lowerer.emit(part, 'arm_predicate', 'vpred',
                    lowerer.binary(part, 'sub', lowerer.const(part, node.shape[-1]), col))
                # Longest output first: a retained load's predicate contains
                # every later consumer's mask without reading past its own view.
                lowerer.domain_reads = {n: key for n, key in domains.reads[output_id].items()
                                        if key in cell.shared}
                value = lowerer.vector_expression(node, indices, len(shape)-1, pg, part, {})
                address = lowerer.output_offset(node.shape, indices, part)
                part.append(Instruction(_OUTPUT_STORES[node.dtype.value], args=(pg, address, value),
                                        attrs={'output': output_id}))
            lowerer.domain_reads = {}
            lowerer.domain_values = {}
            columns.append(Instruction('if', args=(valid,), body=part))
        rows.append(Instruction('for', attrs={'iv': group, 'extent': (shape[-1]+width-1)//width}, body=columns))
        result.append(Instruction('for', attrs={'iv': row, 'extent': prod(shape[:-1])}, body=rows))
    return result
