"""Bounded lookahead for cache-qualified, pure FP32 reduction streams."""
from dataclasses import replace

from .lowering import Instruction
from .prefetch_window import bounded_lookahead
from .sme_panel import clone_region


PURE = frozenset({'input', 'constant', 'add', 'sub', 'mul', 'abs', 'neg'})


def qualify(lowerer, node):
    source, axis = node.args[0], node.attr('axis')
    target = getattr(lowerer, 'target', None)
    if target is None or axis != len(source.shape) - 1 or source.dtype.value != 'f32':
        return False
    leaves, seen = set(), set()

    def visit(value):
        if value in seen:
            return True
        seen.add(value)
        if value.op not in PURE or value.dtype.value != 'f32':
            return False
        if value.op == 'input':
            if value.shape != source.shape:
                return False
            leaves.add(value)
        return all(visit(arg) for arg in value.args)

    if not visit(source) or not leaves:
        return False
    from .cache_locality import private_l2_bytes
    cache = private_l2_bytes(target)
    # A reduction has no output stream competing with its input rows in L2.
    return bool(cache and len(leaves) * source.shape[-1] * 4 > cache)


def transform(lowerer, loop):
    width = lowerer.schedule.tile[1]
    extent = loop.attrs['extent']
    window = bounded_lookahead(extent, width, 4, 4096)
    if window is None or any(ins.body for ins in loop.body):
        return None
    ahead = window.ahead_iterations
    body, count = [], 0
    for ins in loop.body:
        body.append(ins)
        if ins.op != 'arm_packed_load' or ins.attrs.get('splat'):
            continue
        if len(ins.args) not in (4, 5):
            return None
        args = ins.args[1:]
        if len(args) == 3:
            args += (lowerer.const(body, 0),)
        body.append(Instruction('arm_stream_prefetch', args=args,
            attrs={'input': ins.attrs['input'], 'ahead': window.ahead_elements}))
        count += 1
    if not count:
        return None
    # Carry the same lanes into the hint-free suffix. The last hinted address
    # stays inside the full-vector input region, and tails remain unchanged.
    intermediate = tuple(lowerer.value(v.dtype) for v in loop.attrs['results'])
    prefix = replace(loop, attrs={**loop.attrs, 'extent': window.prefix_iterations,
                                  'results': intermediate}, body=body)
    suffix = clone_region(lowerer, [loop])[0]
    local, prologue = lowerer.value('i64'), []
    origin = lowerer.const(prologue, window.prefix_iterations)
    prologue.append(Instruction('add', suffix.attrs['iv'], (local, origin)))
    suffix = replace(suffix, attrs={**suffix.attrs, 'iv': local, 'extent': ahead,
        'initials': intermediate, 'results': loop.attrs['results']},
        body=prologue + suffix.body)
    return prefix, suffix


def apply(lowerer, node, outer, begin):
    if not qualify(lowerer, node):
        return
    changed = []
    for ins in outer[begin:]:
        replacement = transform(lowerer, ins) if ins.op == 'reduce_group' else None
        changed.extend(replacement if replacement else [ins])
    outer[begin:] = changed
