"""Private-cache-qualified SVE prefixes with unchanged execution contracts."""
from dataclasses import replace

from .alias_choice import AliasChoice
from .parallel import ParallelExecutable
from .plan_choice import ChoiceExecutable
from .pointwise_groups import eligible


def select(kernel, previous, target, cache_bytes):
    if (not cache_bytes or cache_bytes <= 0 or not target.sve_bits
            or previous.threads < 2 or previous.matrix_engine != 'sve'
            or previous.math_mode != 'strict' or previous.task_policy != 'static'
            or previous.task_axis != 0 or previous.task_shape
            or previous.output_layout != 'contiguous' or previous.shared_packing
            or previous.vector_loop != 'masked' or not eligible(kernel)):
        return None
    lanes = target.sve_bits // 32
    shape = kernel.outputs[0].shape
    streams = [node for node in kernel.inputs if node.shape]
    if (previous.tile != (1, lanes, 1) or len(shape) != 1 or len(streams) != 1
            or streams[0].shape != shape or previous.task_rows <= 0
            or previous.task_rows >= shape[0]):
        return None
    rows = previous.task_rows
    if rows < 8 * 4 * lanes:
        return None
    budget = cache_bytes * 3 // 4
    if 4 * rows > budget:
        return None
    from .default_plan_choice import _compact_selector
    selector = _compact_selector(kernel)
    if 8 * rows > budget:
        selector = AliasChoice(selector, kernel.inputs.index(streams[0]), 0)
        selector.validate_kernel(kernel)
    return selector, replace(previous, tile=(1, 4 * lanes, 1), vector_loop='split-full')


def with_stream_prefix(fallback, *, compiler, target, backend):
    if type(fallback) is not ParallelExecutable or backend not in ('c', 'llvm'):
        return fallback
    from .cache_locality import private_l2_bytes
    selected = select(fallback.kernel, fallback.schedule, target, private_l2_bytes(target))
    if selected is None:
        return fallback
    selector, _ = selected
    schedule = replace(fallback.schedule, _stream_prefix=True)
    alternate = compiler.build(fallback.kernel, schedule=schedule,
        target=target, backend=backend, pool=fallback.pool)
    return ChoiceExecutable(selector, (alternate, fallback))


def lower_prefix(lowerer, original):
    declared = lowerer.schedule
    if not declared._stream_prefix or getattr(lowerer, 'pointwise_direct_reads', False):
        return original()
    lowerer.schedule = replace(declared, tile=(1, 4*lowerer.lanes, 1), vector_loop='split-full')
    try:
        program = original()
    finally:
        lowerer.schedule = declared
    return replace(program, schedule=declared)
