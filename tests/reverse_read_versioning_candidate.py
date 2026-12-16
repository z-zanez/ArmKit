"""Expose one immutable reverse-read decision outside a private loop."""
from contextlib import contextmanager
from dataclasses import replace
from itertools import islice
from unittest.mock import patch

from aks import access_versioning
from aks.loop_unswitch import unswitch_private_loop
from reverse_read_candidate import candidate as direct_reads


def version_reverse_reads(lowerer, body, *, instruction_limit=1024):
    def flatten(block):
        for ins in block:
            yield ins
            yield from flatten(ins.body)

    def specialize(loop, available):
        items = tuple(islice(flatten((loop,)), instruction_limit + 1))
        if len(items) > instruction_limit or loop.result is not None or loop.args:
            return None
        definitions = dict(available)
        definitions.update((i.result, i) for i in items if i.result is not None and not i.body)
        branches = {}
        for ins in items:
            if ins.op != 'if_values' or len(ins.attrs['results']) != 1:
                continue
            split = ins.attrs['then_count']
            yes, no = ins.body[:split], ins.body[split:]
            if not (any(i.op == 'arm_gather' for i in yes) and
                    any(i.op in {'arm_packed_load', 'arm_half_load', 'arm_integer_load'} for i in no)):
                continue
            guard = definitions.get(ins.args[0])
            if guard is None or guard.op != 'eq':
                continue
            stride, constant = (definitions.get(v) for v in guard.args)
            if (stride is not None and stride.op == 'stride' and constant is not None
                    and constant.op == 'constant' and constant.attrs['value'] == -1):
                branches[id(ins)] = stride.attrs['slot']
        slots = set(branches.values())
        if len(slots) != 1:
            return None
        setup = []
        stride = lowerer.emit(setup, 'stride', 'i64', slot=slots.pop())
        guard = lowerer.emit(setup, 'eq', 'bool', stride, lowerer.const(setup, -1))

        def expose(block):
            return [replace(ins, args=(guard, *ins.args[1:]) if id(ins) in branches else ins.args,
                            body=expose(ins.body)) for ins in block]

        selected = unswitch_private_loop(lowerer, replace(loop, body=expose(loop.body)), guard, setup,
                                         instruction_limit=instruction_limit)
        return None if selected is None else setup + selected

    def walk(block, available):
        output, available = [], dict(available)
        for ins in block:
            selected = specialize(ins, available) if ins.op == 'for' else None
            if selected is not None:
                output.extend(selected)
            elif ins.op in {'if', 'for'}:
                output.append(replace(ins, body=walk(ins.body, available)))
            else:
                output.append(ins)
            if ins.result is not None and not ins.body:
                available[ins.result] = ins
        return output
    return walk(body, {})


@contextmanager
def candidate():
    ordinary = access_versioning.optimize_body
    def optimize(lowerer, body, access_guard=None):
        result = ordinary(lowerer, body, access_guard)
        if (lowerer.schedule.matrix_engine != 'sve' or lowerer.schedule.vector_loop != 'masked'
                or lowerer.region_plan or lowerer.buffer_refs):
            return result
        return version_reverse_reads(lowerer, result)
    with direct_reads(), patch.object(access_versioning, 'optimize_body', optimize):
        yield
