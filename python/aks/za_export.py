"""Fold unobserved ZA extraction into a predicate-identical workspace store."""
from collections import Counter
from dataclasses import replace

from .lowering import Instruction as I
from .vector_phases import uses, walk


READS = {
    'arm_za_read': ('arm_workspace_store', 'horizontal', 'vf32'),
    'arm_za_read_i32': ('arm_workspace_store_i32', 'horizontal', 'vi32'),
    'arm_za_read_vertical_f32': ('arm_workspace_store', 'vertical', 'vf32'),
    'arm_za_read_vertical_i32': ('arm_workspace_store_i32', 'vertical', 'vi32'),
}
ADDRESS_OPS = frozenset({'constant', 'add', 'sub', 'mul', 'idiv', 'rem',
                         'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'and', 'or', 'select'})


def fold(program, stats=None):
    stats = stats if stats is not None else {}
    instructions = tuple(walk([*program.setup, *program.body]))
    counts = Counter(value for ins in instructions for value in uses(ins))

    def visit(block, streaming=False):
        result = []
        for ins in block:
            active = streaming or ins.op in {'arm_stream', 'arm_tile'}
            if ins.op in {'if_values', 'while'}:
                key = 'then_count' if ins.op == 'if_values' else 'condition_count'
                split = ins.attrs[key]
                first = visit(ins.body[:split], active)
                body = first + visit(ins.body[split:], active)
                ins = replace(ins, attrs={**ins.attrs, key: len(first)}, body=body)
            elif ins.body:
                ins = replace(ins, body=visit(ins.body, active))
            result.append(ins)
        if not streaming:
            return result
        deleted = set()
        for index, ins in enumerate(result):
            if ins.op not in {'arm_workspace_store', 'arm_workspace_store_i32'}:
                continue
            if len(ins.args) != 3 or ins.body:
                continue
            predicate, offset, value = ins.args
            if counts[value] != 1:
                continue
            for previous in range(index-1, -1, -1):
                source = result[previous]
                if source.op in READS and source.result == value:
                    store, orientation, dtype = READS[source.op]
                    tile = source.attrs.get('tile')
                    if (store != ins.op or value.dtype != dtype or source.body
                            or len(source.args) != 2 or source.args[0] != predicate
                            or type(tile) is not int or not 0 <= tile < 4
                            or source.args[1].dtype != 'i64'):
                        break
                    result[index] = I('arm_za_workspace_store_' + orientation,
                        args=(predicate, offset, source.args[1]),
                        attrs={**ins.attrs, 'tile': tile})
                    deleted.add(previous)
                    stats[orientation] = stats.get(orientation, 0) + 1
                    break
                # Do not delay a read across control flow, memory, FP-state or ZA work.
                if (source.body or source.op not in ADDRESS_OPS or source.result is None
                        or source.result.dtype not in {'i64', 'i32', 'bool'}):
                    break
        return [ins for index, ins in enumerate(result) if index not in deleted]

    # A whole-SME program has sve_bits=None; mixed drivers enter explicit streams.
    whole_stream = program.sve_bits is None and program.schedule.matrix_engine == 'sme'
    return replace(program, setup=visit(program.setup, whole_stream),
                   body=visit(program.body, whole_stream))
