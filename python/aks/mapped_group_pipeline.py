"""Overlap a closed vector producer with the preceding ZA consumer group."""
from dataclasses import replace
from itertools import zip_longest
from .column_export import remap
from .lowering import Instruction as I
from .vector_phases import definitions, uses


def _pipeline(driver, loop):
    if loop.op != 'reduce_group' or len(loop.attrs['accs']) != 1 or loop.attrs['extent'] < 3:
        return [loop]
    if any(ins.body or (ins.result is None and ins.op != 'arm_mopa_bf16') for ins in loop.body):
        return [loop]
    if not any(ins.op == 'arm_mopa_bf16' for ins in loop.body):
        return [loop]
    acc, = loop.attrs['accs']
    running = acc
    targets = []
    for ins in loop.body:
        if ins.op == 'arm_add' and ins.args[1] == running:
            targets.append(ins.args[2])
            running = ins.result
    if not targets or (running,) != loop.args:
        return [loop]

    needed = set(targets)
    producer = []
    consumer = []
    for ins in reversed(loop.body):
        if ins.result in needed:
            needed.update(uses(ins))
            producer.append(ins)
        else:
            consumer.append(ins)
    producer.reverse()
    consumer.reverse()
    if acc in needed:
        return [loop]
    cross = {v for ins in consumer for v in uses(ins)}
    carried = [ins.result for ins in producer if ins.result in cross]
    iv = loop.attrs['iv']
    # Carry only the values required by the next stage. No stores or ZA reads
    # can cross the next iteration's workspace reads in this closed region.
    if not carried or any(ins.op.startswith(('arm_za','arm_read_za')) for ins in producer):
        return [loop]

    def copy(items, names):
        out = []
        for ins in items:
            for value in definitions(ins):
                if value not in names:
                    names[value] = driver.value(value.dtype)
            out.append(replace(ins, result=remap(ins.result,names),
                               attrs=remap(ins.attrs,names),args=remap(ins.args,names)))
        return out
    out = []
    start = {iv: driver.const(out,0)}
    out.extend(copy(producer,start))
    initial, = loop.attrs['initials']
    extent = loop.attrs['extent']
    step = driver.value('i64')
    accum = driver.value(acc.dtype)
    args = tuple(driver.value(v.dtype) for v in carried)
    states = (accum,*args)
    results = tuple(driver.value(v.dtype) for v in states)
    body = []
    next_names = {iv: driver.binary(body,'add',step,driver.const(body,1))}
    current = {iv:step,acc:accum,**dict(zip(carried,args))}
    mapping = copy(producer,next_names)
    consuming = copy(consumer,current)
    body.extend(ins for pair in zip_longest(mapping,consuming) for ins in pair if ins is not None)
    out.append(I('reduce_group',args=(current[running],*(next_names[v] for v in carried)),
        attrs=dict(iv=step,extent=extent-1,accs=states,results=results,
                   initials=(initial,*(start[v] for v in carried)),unroll=False),body=body))
    drain = {iv:driver.const(out,extent-1),acc:results[0],running:loop.attrs['results'][0],
             **dict(zip(carried,results[1:]))}
    out.extend(copy(consumer,drain))
    return out


def lower(driver, versioned):
    # A versioned mapped loop has immutable workspace operands, an explicit
    # approximation contract, and separate ordered fast and fallback branches.
    if not versioned.attrs.get('bounded_exp_column') or len(versioned.body) != 2:
        return versioned
    left, right = (_pipeline(driver, arm) for arm in versioned.body)
    return replace(versioned, attrs={**versioned.attrs, 'then_count':len(left)}, body=left+right)
