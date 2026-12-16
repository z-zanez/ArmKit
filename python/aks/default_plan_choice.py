"""Metadata-only plan alternatives for qualified physical workload classes."""
from dataclasses import replace
import math

from .plan_choice import ChoiceExecutable, StrideChoice


def _matvec_plan(kernel, previous, *, compiler, target, backend):
    """Keep the ordinary plan unless compact FP32 SVE GEMV qualifies."""
    from .sme_matvec import is_matvec
    if (previous.threads != 32 or previous.matrix_engine != 'sve' or previous.shared_packing
            or previous.task_policy != 'static' or len(previous.task_shape) != 2
            or previous.task_shape[0] <= 0 or previous.task_shape[1] != 0
            or target.sve_bits != 512 or not kernel.is_concrete or not is_matvec(kernel)):
        return None
    matrix, vector = kernel.outputs[0].args
    normal = matrix.op == 'input' and previous.math_mode == 'fast'
    transposed = (matrix.op == 'transpose' and matrix.attr('axes') == (1, 0)
                  and matrix.args[0].op == 'input')
    if (not (normal or transposed) or vector.op != 'input' or len(kernel.inputs) != 2):
        return None
    from .cache_locality import private_l2_bytes
    cache_bytes = private_l2_bytes(target)
    if cache_bytes is None or cache_bytes <= 0 or (normal and cache_bytes != 768 * 1024):
        return None
    m, k = matrix.shape
    # Retain at least eight independent streams. This qualified team model is
    # not a residency proof and must not be extended to SME or packed views.
    budget = max(1, cache_bytes // 2)
    needed = max(8, (4*m*k + budget - 1) // budget)
    workers = 1 << (needed - 1).bit_length()
    if normal and workers >= previous.threads:
        # Preserve qualified compact teams. Fill the full-team rounding gap
        # using actual aligned row footprints, without runtime profiling.
        grain = previous.tile[0]
        for team in range(8, previous.threads):
            width = ((m + team*grain - 1) // (team*grain)) * grain
            tasks = (m + width - 1) // width
            if tasks == team and 4*width*k <= budget:
                workers = team
                break
        else:
            return None
    if workers >= previous.threads:
        return None
    lanes = previous.tile[0] if normal else target.sve_bits // 32
    width = ((m + workers*lanes - 1) // (workers*lanes)) * lanes
    if width >= m:
        return None
    candidate = replace(previous, threads=workers, task_shape=(width, 0), task_rows=0)
    try:
        estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return None
    if estimate.workspace_bytes > 1 << 30:
        return None
    return _compact_selector(kernel), candidate


def _compact_selector(kernel):
    terms, slot = [], 0
    for node in kernel.inputs:
        strides, stride = [], 1
        for size in reversed(node.shape):
            strides.append(stride)
            stride *= size
        terms.extend((slot + axis, value) for axis, value in enumerate(reversed(strides)))
        slot += len(node.shape)
    return StrideChoice(tuple(len(node.shape) for node in kernel.inputs), (tuple(terms),))


def _pointwise_lowered_cost(kernel):
    from .sve_root_math import root_kind, root_input
    visited = set()

    def walk(node):
        if node in visited:
            return 0
        visited.add(node)
        # Fast reciprocal-root lowering consumes the sqrt internally. A sqrt
        # also used elsewhere is visited independently and still contributes.
        if root_kind(node) == 'rsqrt':
            return 1 + walk(root_input(node))
        cost = int(node.op == 'sqrt' or node.op == 'div' and node.args[1].op != 'constant')
        return cost + sum(walk(arg) for arg in node.args)

    return sum(walk(output) for output in kernel.outputs)


def _pointwise_plan(kernel, previous, *, compiler, target, backend):
    """Bound compact, low-cost vector teams by the qualified private-cache class."""
    if (previous.threads != 32 or previous.matrix_engine != 'sve'
            or previous.task_policy != 'static' or previous.task_axis != 0
            or previous.task_shape or previous.output_layout != 'contiguous'
            or target.sve_bits != 512 or not kernel.is_concrete or len(kernel.outputs) != 1):
        return None
    shape = kernel.outputs[0].shape
    allowed = {'input', 'constant', 'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'fma'}
    if (len(shape) != 1 or shape[0] <= 0 or not kernel.inputs
            or any(n.shape != shape for n in kernel.inputs)
            or any(n.op not in allowed or n.dtype.value != 'f32' for n in kernel.nodes)):
        return None
    operations = [n for n in kernel.nodes if n.op not in ('input', 'constant')]
    expensive = sum(n.shape == shape and (n.op == 'sqrt' or
                    n.op == 'div' and n.args[1].op != 'constant') for n in operations)
    if expensive > 1 and previous.math_mode == 'fast':
        expensive = _pointwise_lowered_cost(kernel)
    if expensive != 1 or len(operations) > 8:
        return None
    from .cache_locality import private_l2_bytes
    cache = private_l2_bytes(target)
    if cache != 768 * 1024:
        return None
    footprint = 4 * math.prod(shape) * (len(kernel.inputs) + 1)
    workers = 2
    while workers < previous.threads and footprint > workers * (cache * 3 // 4):
        workers *= 2
    if workers >= previous.threads:
        return None
    lanes = target.sve_bits // 32
    rows = ((shape[0] + workers - 1) // workers + lanes - 1) // lanes * lanes
    candidate = replace(previous, threads=workers, task_rows=rows)
    try:
        estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return None
    if estimate.workspace_bytes > 1 << 30:
        return None
    return _compact_selector(kernel), candidate


def _signed_rhs_selector(kernel):
    compact = _compact_selector(kernel)
    terms, = compact.guards
    # The same compact plan accepts forward or reversed contiguous RHS rows.
    rhs = kernel.outputs[0].args[1]
    slot = sum(len(n.shape) for n in kernel.inputs[:kernel.inputs.index(rhs)]) + 1
    reversed_rhs = tuple((index, -value if index == slot else value) for index, value in terms)
    return StrideChoice(compact.input_ranks, (terms, reversed_rhs))


def _inplace_pointwise_plan(kernel, previous, *, compiler, target, backend):
    """Use cache-sized teams only for exact-view single-stream arithmetic."""
    if (previous.threads != 32 or previous.matrix_engine != 'sve'
            or previous.task_policy != 'static' or previous.task_axis != 0
            or previous.task_shape or previous.output_layout != 'contiguous'
            or target.sve_bits != 512 or not kernel.is_concrete or len(kernel.outputs) != 1):
        return None
    shape = kernel.outputs[0].shape
    allowed = {'input', 'constant', 'add', 'sub', 'mul', 'abs', 'fma'}
    operations = [node for node in kernel.nodes if node.op not in ('input', 'constant')]
    streams = [node for node in kernel.inputs if node.shape]
    if (len(shape) != 1 or shape[0] <= 0 or len(streams) != 1 or streams[0].shape != shape
            or not 1 <= len(operations) <= 8
            or any(node.op not in allowed or node.dtype.value != 'f32' for node in kernel.nodes)):
        return None
    from .cache_locality import private_l2_bytes
    cache = private_l2_bytes(target)
    if cache != 768 * 1024:
        return None
    # Retain the measured read-plus-write working-set budget even with aliasing.
    footprint = 8 * math.prod(shape)
    workers = 2
    while workers < previous.threads and footprint > workers * (cache * 3 // 4):
        workers *= 2
    if workers >= previous.threads:
        return None
    lanes = target.sve_bits // 32
    rows = ((shape[0] + workers - 1) // workers + lanes - 1) // lanes * lanes
    candidate = replace(previous, threads=workers, task_rows=rows)
    try:
        estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return None
    if estimate.workspace_bytes > 1 << 30:
        return None
    from .alias_choice import AliasChoice
    return AliasChoice(_compact_selector(kernel), kernel.inputs.index(streams[0]), 0), candidate


def default_choice_plan(kernel, previous, *, compiler, target, backend):
    """Admit qualified workload classes using metadata, never timed trials."""
    if (previous.threads == 32 and previous.matrix_engine == 'sme'
            and previous.shared_packing and previous.task_policy == 'static'
            and previous.math_mode == previous.bf16_mode == 'strict'
            and not previous._compact_bf16_rhs and target.sve_bits == target.sme_bits == 512
            and kernel.is_concrete and len(kernel.outputs) == 1
            and kernel.outputs[0].op == 'matmul' and len(kernel.inputs) == 2
            and all(n.op in {'input', 'matmul'} for n in kernel.nodes)
            and all(n.op == 'input' and n.dtype.value == 'bf16' and len(n.shape) == 2
                    and min(n.shape) > 0 for n in kernel.outputs[0].args)):
        from .cache_locality import private_l2_bytes
        if private_l2_bytes(target) == 768 * 1024:
            candidate = replace(previous, _compact_bf16_rhs=True)
            try:
                estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
            except (ValueError, NotImplementedError):
                return None
            if estimate.workspace_bytes <= 1 << 30:
                return _signed_rhs_selector(kernel), candidate
        return None
    if (len(kernel.outputs) == 1 and kernel.outputs[0].op == 'matmul'
            and kernel.outputs[0].dtype.value == 'f64'):
        if (previous.threads != 32 or target.sve_bits != 512
                or previous.tile != (8, 16, 1) or not kernel.is_concrete
                or len(kernel.inputs) != 2
                or any(n.op not in {'input', 'matmul'} for n in kernel.nodes)):
            return None
        dot = kernel.outputs[0]
        if any(n.op != 'input' or len(n.shape) != 2 or n.dtype.value != 'f64' for n in dot.args):
            return None
        from .cache_locality import private_l2_bytes
        from .fp64_task_grid import select_grid
        cache_bytes = private_l2_bytes(target)
        # Admission is limited to the validated private-cache hardware class.
        if cache_bytes != 768 * 1024:
            return None
        m, n = dot.shape
        candidate = select_grid(previous, (m, n, dot.args[0].shape[1]), cache_bytes)
        if candidate == previous:
            return None
        try:
            estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
        except (ValueError, NotImplementedError):
            return None
        if estimate.workspace_bytes > 1 << 30:
            return None
        return _compact_selector(kernel), candidate
    plan = _matvec_plan(kernel, previous, compiler=compiler, target=target, backend=backend)
    if plan is not None:
        return plan
    plan = _pointwise_plan(kernel, previous, compiler=compiler, target=target, backend=backend)
    return plan if plan is not None else _inplace_pointwise_plan(
        kernel, previous, compiler=compiler, target=target, backend=backend)


def with_default_choice(fallback, *, compiler, target, backend):
    from .parallel import ParallelExecutable
    if type(fallback) is not ParallelExecutable:
        return fallback
    plan = default_choice_plan(fallback.kernel, fallback.schedule,
                               compiler=compiler, target=target, backend=backend)
    if plan is None:
        from .l2_stream_prefix import with_stream_prefix
        return with_stream_prefix(fallback, compiler=compiler, target=target, backend=backend)
    selector, schedule = plan
    alternate = compiler.build(fallback.kernel, schedule=schedule, target=target,
                               backend=backend, pool=fallback.pool)
    return ChoiceExecutable(selector, (alternate,) * selector.fallback + (fallback,))
