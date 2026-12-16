"""Bounded loop versioning from immutable affine-access descriptors."""
from dataclasses import replace
from itertools import islice

from .lowering import Instruction
from .loop_unswitch import unswitch_private_loop


def version_affine_reads(lowerer, body, *, instruction_limit=1024, descriptor_limit=2,
                         access_guard=None):
    """Expose a unit-stride loop without speculating tensor reads.

    Only raw descriptor strides are eligible. Computed strides remain unknown:
    moving their arithmetic would require an overflow/speculation proof. A
    selected outer loop is versioned once; nested loops are not versioned again.
    """
    from .descriptor_facts import specialize_reads
    body = specialize_reads(body, access_guard)
    def flatten(block):
        for ins in block:
            yield ins
            yield from flatten(ins.body)

    def specialize(loop, available):
        items = tuple(islice(flatten((loop,)),instruction_limit+1))
        if (len(items) > instruction_limit or loop.result is not None or loop.args
                or any(i.op in {'while', 'arm_stream', 'arm_tile'} for i in items)):
            return None
        definitions = dict(available)
        definitions.update((i.result, i) for i in items if i.result is not None and not i.body)
        candidates = {}
        for ins in items:
            if (ins.op != 'arm_gather' or not ins.attrs.get('affine_view')
                    or ins.attrs.get('unit_stride') or ins.attrs.get('non_unit_stride')
                    or len(ins.args) != 5):
                continue
            stride = definitions.get(ins.args[3])
            if (stride is not None and stride.op == 'stride' and not stride.args
                    and stride.result.dtype == 'i64' and type(stride.attrs.get('slot')) is int):
                candidates[id(ins)] = stride.attrs['slot']
        slots = sorted(set(candidates.values()))
        if not slots or len(slots) > descriptor_limit:
            return None
        setup = []
        one = lowerer.const(setup, 1)
        conditions = []
        for slot in slots:
            stride = lowerer.emit(setup, 'stride', 'i64', slot=slot)
            conditions.append(lowerer.emit(setup, 'eq', 'bool', stride, one))
        guard = conditions[0]
        for condition in conditions[1:]:
            guard = lowerer.emit(setup, 'logical_and', 'bool', guard, condition)

        def expose(block):
            result = []
            for ins in block:
                if id(ins) in candidates:
                    direct, fallback = lowerer.value(ins.result.dtype), lowerer.value(ins.result.dtype)
                    result.append(Instruction('if_values', args=(guard, direct, fallback),
                        attrs={'results': (ins.result,), 'then_count': 1}, body=[
                            replace(ins, result=direct, attrs={**ins.attrs, 'unit_stride':True}),
                            replace(ins, result=fallback, attrs={**ins.attrs,
                                **({'non_unit_stride':True} if len(slots)==1 else {})})]))
                elif ins.op == 'if_values':
                    split = ins.attrs['then_count']
                    left, right = expose(ins.body[:split]), expose(ins.body[split:])
                    result.append(replace(ins, body=left+right, attrs={**ins.attrs, 'then_count':len(left)}))
                else:
                    result.append(replace(ins, body=expose(ins.body)))
            return result

        exposed = replace(loop, body=expose(loop.body))
        versioned = unswitch_private_loop(lowerer, exposed, guard, setup,
                                         instruction_limit=instruction_limit*3)
        return None if versioned is None else setup + versioned

    def walk(block, available):
        result, available = [], dict(available)
        for ins in block:
            replacement = specialize(ins, available) if ins.op == 'for' else None
            if replacement is not None:
                result.extend(replacement)
            elif ins.op in {'for', 'if'}:
                result.append(replace(ins, body=walk(ins.body, available)))
            else:
                result.append(ins)
            if ins.result is not None and not ins.body:
                available[ins.result] = ins
        return result

    return walk(body, {})


def optimize_body(lowerer,body,access_guard=None):
    if (lowerer.schedule.matrix_engine == 'sve' and lowerer.schedule.vector_loop == 'masked'
            and not lowerer.region_plan and not lowerer.buffer_refs):
        return version_affine_reads(lowerer,body,access_guard=access_guard)
    return body
