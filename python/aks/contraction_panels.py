"""Select independent output panels for chains of contractions."""
import math
from dataclasses import replace
from functools import lru_cache

from .partition import POINTWISE, _broadcast_axis, _input_view, _matmul_axes, _reduction_axis
from .schedule import Schedule


PRODUCTS = frozenset({'matmul', 'batched_matmul'})


def rank_panel_times(kernel, admitted, incumbent, profile):
    """Challenge the workspace choice only inside the calibrated execution class."""
    model = profile.data.get('strict_bf16_row_panels')
    if not model or any(node.op not in PRODUCTS | {'input', 'cast', 'add', 'mul'}
                        for node in kernel.nodes):
        return incumbent
    products = [node for node in kernel.nodes if node.op in PRODUCTS]
    if len(products) != 2 or any(node.op != 'matmul' or node.args[0].dtype.value != 'bf16'
                                 for node in products):
        return incumbent
    rows = kernel.outputs[0].shape[-2]
    work_per_row = sum(2 * math.prod(node.args[1].shape) for node in products)

    def time_us(schedule):
        panel = schedule.task_shape[-2]
        tasks = math.ceil(rows / panel)
        waves = math.ceil(tasks / schedule.threads)
        return (model['us_per_task'] * tasks + model['us_per_million_ops'] *
                min(rows, panel) * work_per_row * waves / 1e6)

    fastest = min((schedule for _, schedule in admitted), key=time_us)
    if time_us(incumbent) - time_us(fastest) > model['pair_error_us']:
        return fastest
    return incumbent


def has_computed_product_operand(kernel):
    """A contraction fed by computed data may need a parallel preparation stage."""
    def computed(node):
        while node.op in {'index', 'transpose', 'reshape', 'broadcast_to'}:
            node = node.args[0]
        return node.op not in {'input', 'constant', 'arange'}

    return any(computed(operand) for node in kernel.nodes if node.op in PRODUCTS
               for operand in node.args)


def row_product_chain(kernel):
    """Prove that a dependent pair of products follows the same free output axis.

    A None axis denotes data reused whole by each panel. Never duplicate a
    reduction or matrix product on that path. Depth counts dependent products,
    so adding the results of two independent GEMMs does not qualify.
    """
    if len(kernel.outputs) != 1 or sum(n.op in PRODUCTS for n in kernel.nodes) < 2:
        return False
    output = kernel.outputs[0]
    if len(output.shape) < 2:
        return False

    @lru_cache(None)
    def depth(node, axis):
        if _input_view(node) or node.op in {'constant', 'arange'}:
            return 0
        if node.op in POINTWISE and node.op != 'after':
            axes = []
            for arg in node.args:
                mapped = None if axis is None else _broadcast_axis(node, arg, axis)
                # A one-row tail has a genuine row axis on both sides. Only a
                # singleton expanded to a larger extent is shared across rows.
                if axis is not None and node.shape[axis] == 1:
                    aligned = axis - len(node.shape) + len(arg.shape)
                    if aligned >= 0:
                        mapped = aligned
                axes.append(mapped)
            increment = 0
        elif axis is None:
            return None
        elif node.op in PRODUCTS:
            axes = _matmul_axes(node, axis)
            increment = 1
        elif node.op in {'sum', 'min', 'max'}:
            if node.attr('keepdims') and axis == node.attr('axis'):
                return None
            axes = (_reduction_axis(node, axis),)
            increment = 0
        elif node.op == 'transpose':
            axes = (node.attr('axes')[axis],)
            increment = 0
        else:
            return None
        children = [depth(arg, mapped) for arg, mapped in zip(node.args, axes)]
        if None in children:
            return None
        return increment + max(children)

    try:
        count = depth(output, len(output.shape) - 2)
        return count is not None and count >= 2
    finally:
        depth.cache_clear()


def supports_panel_precision(kernel):
    return all(n.args[0].dtype.value in {'f32', 'bf16'} for n in kernel.nodes if n.op in PRODUCTS)


def packed_panel_schedule(kernel, target, workers, profile):
    """Rank row panels for homogeneous packed products using LX2 measurements."""
    models = profile.data.get('packed_row_panels', {}) if profile else {}
    dots = [node for node in kernel.nodes if node.op in PRODUCTS]
    if not dots or any(node.op != 'matmul' for node in dots):
        return None
    dtype = dots[0].args[0].dtype
    if dtype.value not in models or any(node.args[0].dtype != dtype for node in dots):
        return None
    group, feature = {'i8': (4, 'sme-i8i32'), 'f16': (2, 'sme-f16f32')}[dtype.value]
    if (workers < 2 or not target.sme_bits or feature not in target.features
            or not row_product_chain(kernel) or len(kernel.outputs[0].shape) != 2):
        return None
    extent = kernel.outputs[0].shape[0]
    lanes = target.sme_bits // 32
    # Pack the RHS once per task; computation follows the most heavily
    # loaded worker. Only compare widths with independent tasks to dispatch.
    widths = [lanes * factor for factor in (1, 2, 4) if lanes * factor < extent]
    if not widths:
        return None
    elements = sum(math.prod(node.args[1].shape) for node in dots)
    task_us, pack_us, compute_us = models[dtype.value]

    def cost(rows):
        tasks = math.ceil(extent / rows)
        waves = math.ceil(tasks / workers)
        return (task_us * tasks + pack_us * tasks * elements * dtype.itemsize / 1e5
                + compute_us * 2 * rows * waves * elements / 1e6)

    rows = min(widths, key=cost)
    return Schedule(matrix_engine='sme', tile=(lanes, 2 * lanes, group), workspace_reuse=True,
                    threads=min(workers, math.ceil(extent / rows)), task_shape=(rows, 0),
                    task_policy='static')


def check_serial_alternative(kernel, schedule, workers):
    lanes = schedule.tile[0]
    return (kernel.outputs[0].shape[0] < workers * lanes
            and all(all(size % lanes == 0 for size in (*dot.shape, dot.args[0].shape[-1]))
                    and dot.shape[-1] >= 2 * lanes for dot in kernel.nodes if dot.op in PRODUCTS))


def panel_schedule(kernel, target, workers):
    if (workers < 2 or not target.sme_bits or 'sme-f32f32' not in target.features
            or not supports_panel_precision(kernel) or not row_product_chain(kernel)):
        return None
    shape = kernel.outputs[0].shape
    if not all(shape):
        return None
    lanes = target.sme_bits // 32
    batches = math.prod(shape[:-2])
    extent = shape[-2]
    rows = lanes * max(1, math.ceil(extent * batches / (lanes * workers)))
    if batches == 1:
        # Strict BF16 widens both operands before FP32 accumulation. Each
        # task repeats preparation of its RHS, but LHS traffic grows by row.
        # Amortize that fixed traffic over panel rows before adding tasks.
        shared_bytes = 0
        row_bytes = 0
        for dot in kernel.nodes:
            if dot.op in PRODUCTS and dot.args[0].dtype.value == 'bf16':
                left, right = dot.args
                shared_bytes += math.prod(right.shape[-2:]) * (right.dtype.itemsize + dot.dtype.itemsize)
                row_bytes += left.shape[-1] * (left.dtype.itemsize + dot.dtype.itemsize)
                row_bytes += dot.shape[-1] * dot.dtype.itemsize
        if row_bytes:
            rows = max(rows, lanes * math.ceil(shared_bytes / (lanes * row_bytes)))
    tiles = (*(1 if size > 1 else 0 for size in shape[:-2]), rows if rows < extent else 0, 0)
    tasks = batches * math.ceil(extent / rows)
    if tasks < 2:
        return None
    return Schedule(matrix_engine='sme', tile=(lanes, 2 * lanes, 1), workspace_reuse=True,
                    threads=min(tasks, workers), task_shape=tiles, task_policy='static')


def whole_panel_alternative(kernel, schedule):
    """Reduce duplicated operand preparation across independent BF16 panels."""
    if not any(n.op in PRODUCTS and n.args[0].dtype.value == 'bf16' for n in kernel.nodes):
        return None
    shape = kernel.outputs[0].shape
    if math.prod(shape[:-2]) != 1:
        return None
    extent, rows = shape[-2], schedule.task_shape[-2]
    wider = rows + schedule.tile[0]
    if not rows or extent % rows == 0:
        return None
    if extent % wider:
        # Pair full panels only if the same subtile tail survives. This
        # halves their private RHS preparations without extending the tail.
        tail = extent % rows
        wider = 2 * rows
        if tail >= schedule.tile[0] or extent % wider != tail:
            return None
    if extent // wider < 2:
        return None
    return replace(schedule, threads=min(schedule.threads, math.ceil(extent / wider)),
                   task_shape=(*schedule.task_shape[:-2], wider, 0))
