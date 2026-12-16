"""Kernel-driven schedule discovery using existing lowering and measured tuning."""

from dataclasses import replace
import json
import math

from .ir import Kernel
from .schedule import Schedule
from .target import Target
from .task_geometry import gemm_task_shapes, _task_waves
from .tuning import (TuningConfig, _json, _preparation_split_choices, _za_export_choices,
                     fp32_gemm_candidates, packed_gemm_candidates, tune)
from .tuning_selection import ConfirmationPolicy
from .tuning_database import TuningDatabase, tune_cached


_PLAN_KEY = 'aks_schedule_discovery'


class SchedulePlan:
    """Immutable planning evidence; legality is not a performance prediction."""

    def __init__(self, report):
        self._text = _json(report)

    @property
    def report(self):
        return json.loads(self._text)

    @property
    def configurations(self):
        return tuple(TuningConfig.from_dict(row['configuration'])
                     for row in self.report['candidates'] if row['status'] == 'eligible')


def _seeds(kernel, target, backend, bf16_mode, output_layout, za_export_rows=(1,)):
    from .sme_materialize import transpose_seed
    if bf16_mode == 'strict' and output_layout == 'contiguous':
        transpose = transpose_seed(kernel, target)
        if transpose is not None:
            yield TuningConfig(transpose, backend)
    from .region_sme import has_region_products
    if has_region_products(kernel) and target.sme_bits:
        lanes = target.sme_bits // 32
        for width in (2, 4):
            yield TuningConfig(Schedule(matrix_engine='sme', tile=(lanes, width * lanes, 32),
                                       output_layout=output_layout, bf16_mode=bf16_mode), backend)
    products = [n for n in kernel.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    if len(products) == 1:
        dot = products[0]
        dtype = dot.args[0].dtype.value
        if dtype == 'f32':
            yield from fp32_gemm_candidates(target, backend=backend, output_layout=output_layout)
        elif (dtype == 'f64' and bf16_mode == 'strict' and 'sve' in target.features
              and target.sve_bits and dot.op == 'matmul' and kernel.outputs == (dot,)
              and all(node.op in {'input', 'matmul'} for node in kernel.nodes)):
            yield TuningConfig(Schedule(matrix_engine='sve',
                tile=(8, 2 * (target.sve_bits // 64), 1), output_layout=output_layout), backend)
        elif dtype == 'bf16' and bf16_mode == 'strict' and dot.op == 'matmul':
            yield from fp32_gemm_candidates(target, backend=backend, output_layout=output_layout,
                                           sme_tiles=((1, 1), (1, 2), (1, 4), (2, 2)))
        elif dtype in ('i8', 'f16', 'bf16') and (dtype != 'bf16' or bf16_mode == 'sme-standard'):
            grouped = dot.op == 'block_scaled_matmul'
            widths = (1, 2, 4)
            if grouped and target.sme_bits and type(dot.shape[-1]) is int:
                lanes = target.sme_bits // 32
                # Include the exact single-row panel when it fits in one ZA array.
                panels = (dot.shape[-1] + lanes - 1) // lanes
                if 0 < panels <= max(widths) and panels not in widths:
                    widths = tuple(sorted((*widths, panels)))
            yield from packed_gemm_candidates(target, dtype, backend=backend, za_tiles=widths,
                block_scaled=grouped, scale_pairings=(False, True) if grouped else (False,),
                bf16_mode=bf16_mode, output_layout=output_layout, za_export_rows=za_export_rows)
            if not grouped and target.sme_bits and {'sme', 'sve', 'sve2'} <= set(target.features):
                lanes = target.sme_bits // 32
                for export_rows in za_export_rows:
                    grid = Schedule(matrix_engine='sme', tile=(2 * lanes, 2 * lanes, 32),
                                    bf16_mode=bf16_mode, output_layout=output_layout,
                                    za_export_rows=export_rows)
                    yield TuningConfig(grid, backend)
                    yield TuningConfig(replace(grid, direct_rhs=True), backend)
    from .sve_mixed import eligible as mixed_eligible
    if (bf16_mode == 'strict' and 'sve' in target.features and target.sve_bits
            and (not any(node.dtype.value == 'f64' for node in kernel.nodes) or mixed_eligible(kernel))):
        lanes = target.sve_bits // 32
        for vectors in (1, 4):
            for mode in ('masked', 'split-full'):
                yield TuningConfig(Schedule(matrix_engine='sve', tile=(1, lanes * vectors, 1),
                    vector_loop=mode, bf16_mode=bf16_mode, output_layout=output_layout), backend)


def _resource_fp32_seeds(target, backend, output_layout):
    # Cover layout/packing tradeoffs without taking their full Cartesian product.
    seen = set()
    vectors = []
    for tile, rhs, streaming in (((2,2),True,True), ((1,4),True,True),
                                  ((2,2),True,False), ((2,2),False,True)):
        choices = fp32_gemm_candidates(target, backend=backend, output_layout=output_layout,
            sme_tiles=(tile,), rhs_packings=(rhs,), za_packings=(True,),
            streaming_packings=(streaming,))
        for config in choices:
            if config in seen: continue
            seen.add(config)
            if config.schedule.matrix_engine == 'sve': vectors.append(config)
            else: yield config
    yield from vectors


def _wide_reduction(kernel, target):
    """Amortize four independent accumulators for simple FP32 vector sums."""
    if 'sve' not in target.features or not target.sve_bits or len(kernel.outputs) != 1:
        return False
    sums = [node for node in kernel.nodes if node.op == 'sum']
    if len(sums) != 1:
        return False
    reduction = sums[0]
    source = reduction.args[0]
    if (dict(reduction.attrs).get('order') != 'reassociated' or len(source.shape) != 1
            or type(source.shape[0]) is not int
            or source.shape[0] < 16 * (target.sve_bits // 32)):
        return False
    # Keep this policy within cheap, coordinate-preserving FP32 arithmetic.
    # Scalar sqrt permits a norm epilogue, not a different vector-math policy.
    for node in kernel.nodes:
        if node.dtype.value != 'f32':
            return False
        if node.op == 'sqrt' and not node.shape:
            continue
        if node.op not in {'input', 'constant', 'add', 'sub', 'mul', 'abs', 'sum'}:
            return False
    return True


def _grouped_pointwise_exp(kernel, target):
    """Expose independent exp chains with bounded surrounding live state."""
    if 'sve' not in target.features or not target.sve_bits or len(kernel.outputs) != 1:
        return False
    shape = kernel.outputs[0].shape
    if (len(shape) not in (1, 2) or any(type(n) is not int or n <= 0 for n in shape)
            or shape[-1] < 4 * (target.sve_bits // 32)):
        return False
    # Grouped lowering versions one exp anchor. Do not multiply the live state
    # of additional transcendental chains, reductions or layout transformations.
    allowed = {'input', 'constant', 'add', 'sub', 'mul', 'div', 'neg', 'abs', 'relu', 'exp'}
    return (sum(node.op == 'exp' for node in kernel.nodes) == 1
            and all(node.op in allowed and node.dtype.value == 'f32' for node in kernel.nodes))


def _vector_sized_fp32_schedule(kernel, target):
    """Avoid streaming-mode setup for a plain product within one vector cube."""
    if ('sve' not in target.features or not target.sve_bits or len(kernel.outputs) != 1
            or kernel.outputs[0].op != 'matmul'
            or sum(node.op == 'matmul' for node in kernel.nodes) != 1
            or any(node.dtype.value != 'f32' or node.op not in {'input', 'index', 'transpose', 'matmul'}
                   for node in kernel.nodes)):
        return None
    dot = kernel.outputs[0]
    m, n = dot.shape
    k = dot.args[0].shape[1]
    lanes = target.sve_bits // 32
    if 0 < m <= lanes and 1 < n <= lanes and 0 < k <= lanes:
        # One column vector leaves room for sixteen independent row accumulators.
        rows = 16 if m > 8 else 8
        return Schedule(matrix_engine='sve', tile=(rows, lanes, 1), vector_loop='split-full')
    return None


def _default_seeds(kernel, target, backend, *, workers=1):
    """Rank existing seeds for the guarded contiguous iteration space."""
    from .sve_affine_reads import eligible as affine_reads
    from .neighborhood_reuse import cache_resident, row_reuse
    from .transforms import common_subexpressions
    if 'sve' in target.features and target.sve_bits:
        from .sve_matvec import permuted_schedule
        column = permuted_schedule(kernel, target)
        if column is not None:
            yield TuningConfig(column, backend)
        from .range_fold import eligible as checked_fold
        if checked_fold(kernel):
            yield TuningConfig(Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1)), backend)
        affine = Schedule(matrix_engine='sve', tile=(2, 4 * (target.sve_bits // 32), 1))
        if (affine_reads(kernel, affine) and row_reuse(common_subexpressions(kernel))
                and cache_resident(kernel, target)):
            yield TuningConfig(affine, backend)
    from .affine_vector_width import select_schedule as affine_columns
    columns = affine_columns(kernel, target)
    if columns is not None:
        yield TuningConfig(columns, backend)
    from .sve_fp64_pointwise import eligible as fp64_pointwise
    if fp64_pointwise(kernel) and 'sve' in target.features and target.sve_bits:
        from .weighted_neighborhood import preferred_outer_product
        outer = preferred_outer_product(kernel, target, workers=workers)
        if outer is not None:
            yield TuningConfig(outer, backend)
        yield TuningConfig(Schedule(matrix_engine='sve',
            tile=(1, 4 * (target.sve_bits // 64), 1)), backend)
    from .pointwise_fma import operands
    from .pointwise_groups import group_width
    pointwise_product = operands(kernel) is not None
    if 'sve' in target.features and target.sve_bits and pointwise_product:
        lanes = target.sve_bits // 32
        seed = Schedule(matrix_engine='sve', tile=(1, lanes, 1))
        if group_width(kernel, seed, lanes):
            yield TuningConfig(replace(seed, math_mode='fast'), backend)
    from .scoped_math import bounded_math
    if 'sve' in target.features and target.sve_bits and bounded_math(kernel) and not pointwise_product:
        yield TuningConfig(Schedule(matrix_engine='sve',
            tile=(1, 4 * (target.sve_bits // 32), 1), math_mode='fast'), backend)
    if workers == 1:
        from .sme_converted_panel import schedule_for
        panel = schedule_for(kernel, target)
        if panel is not None:
            yield TuningConfig(panel, backend)
    if target.sme_bits and workers == 1:
        from .sme_operand_fusion import shifted_rows
        lanes = target.sme_bits // 32
        # Reuse both packed axes in ZA and finish the full column panel
        # before moving to the next group of output columns.
        if any(n.op == 'matmul' and min(n.shape) >= 2 * lanes and shifted_rows(n.args[1])
               for n in kernel.nodes):
            yield TuningConfig(Schedule(matrix_engine='sme', tile=(2 * lanes, 2 * lanes, 32),
                tile_order='column-major', k_pipeline=True, load_ahead=1, reduction_unroll=4), backend)
    small = _vector_sized_fp32_schedule(kernel, target)
    if small is not None:
        yield TuningConfig(small, backend)
    from .sme_matvec import is_matvec
    if is_matvec(kernel) and 'sve' in target.features and target.sve_bits:
        yield TuningConfig(Schedule(matrix_engine='sve',
            tile=(4, 4 * (target.sve_bits // 32), 1), math_mode='fast'), backend)
    from .fp64_default import serial_schedule
    fused = serial_schedule(kernel, target)
    if fused is not None:
        yield TuningConfig(fused, backend)
    if _default_bf16_mode(kernel, target) == 'sme-standard':
        yield from _iteration_seeds(kernel, target, backend, bf16_mode='sme-standard')
    from .pointwise_linear import coalesced_kernel
    original = tuple(_iteration_seeds(kernel, target, backend))
    flat = coalesced_kernel(kernel, target)
    if flat is not None:
        preferred = next(_iteration_seeds(flat, target, backend), None)
        if preferred in original:
            yield preferred
            yield from (config for config in original if config != preferred)
            return
    yield from original


def _default_bf16_mode(kernel, target):
    """Prefer native BF16 pair accumulation; explicit schedules stay unchanged."""
    required = {'sme', 'sve', 'sve2', 'sme-b16f32'}
    if (not required <= set(target.features) or not target.sme_bits or not target.sve_bits
            or not kernel.is_concrete):
        return 'strict'
    from .region_sme import has_region_products
    if has_region_products(kernel):
        products = [n for n in kernel.semantic_nodes if n.op in ('matmul', 'batched_matmul')]
        if any(n.args[0].dtype.value == 'bf16' for n in products):
            return 'sme-standard'
    products = [n for n in kernel.nodes
                if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    if (len(products) == 1 and products[0].op == 'matmul'
            and all(n.dtype.value == 'bf16' and len(n.shape) == 2 for n in products[0].args)):
        return 'sme-standard'
    return 'strict'


def _iteration_seeds(kernel, target, backend, *, bf16_mode='strict'):
    """Prefer independent vector chains or ZA reuse without changing precision."""
    from .sme_matvec import default_seed as matvec_seed
    matvec = matvec_seed(kernel, target)
    if matvec is not None:
        yield TuningConfig(matvec, backend)
    seeds = tuple(_seeds(kernel, target, backend, bf16_mode, 'contiguous'))
    products = [node for node in kernel.nodes
                if node.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    if (len(products) == 1 and products[0].op == 'matmul'
            and len(products[0].shape) == 2 and products[0].shape[1] == 1
            and products[0].args[0].dtype.value == 'f32' and target.sve_bits):
        preferred = next((i for i, config in enumerate(seeds)
            if config.schedule.matrix_engine == 'sve'
            and config.schedule.tile == (1, target.sve_bits // 8, 1)
            and config.schedule.vector_loop == 'masked'), None)
        if preferred is not None:
            yield seeds[preferred]
            yield from (config for i, config in enumerate(seeds) if i != preferred)
            return
    if (_wide_reduction(kernel, target) or _grouped_pointwise_exp(kernel, target)
            or _grouped_pointwise_trig(kernel, target)):
        preferred = next((index for index, config in enumerate(seeds)
            if config.schedule.matrix_engine == 'sve'
            and config.schedule.tile == (1, target.sve_bits // 8, 1)
            and config.schedule.vector_loop == 'masked'), None)
        if preferred is not None:
            yield seeds[preferred]
            yield from (config for index, config in enumerate(seeds) if index != preferred)
            return
    products = [n for n in kernel.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    if not seeds or len(products) != 1 or seeds[0].schedule.matrix_engine != 'sme':
        yield from seeds
        return
    dot, base = products[0], seeds[0].schedule
    if not all(dot.shape) or not dot.args[0].shape[-1]:
        yield from seeds
        return
    from .block_planner import rank_matrix_schedules
    eligible = [index for index, config in enumerate(seeds)
                if replace(config.schedule, tile=base.tile) == base]
    ranked = rank_matrix_schedules(kernel, [seeds[i].schedule for i in eligible], target)
    preferred = eligible[ranked[0]] if ranked else 0
    yield seeds[preferred]
    yield from (config for index, config in enumerate(seeds) if index != preferred)


def _grouped_pointwise_trig(kernel, target):
    from .sve_trigonometry import grouped_trig_anchor
    anchor = grouped_trig_anchor(kernel)
    if anchor is None or 'sve' not in target.features or not target.sve_bits:
        return False
    shape = kernel.outputs[0].shape
    return (all(type(n) is int and n > 0 for n in shape)
            and shape[-1] >= 4 * (target.sve_bits // 32))


def _default_schedule(kernel, *, compiler, target, backend, allow_host_queries=True,
                      column_exports=False, workers=1):
    """Select the ordinary JIT policy without exploring unused tuning choices.

    Rank the existing serial geometries using output shape, vector width and
    resource pressure, then stop at the first legal lowering. No timing search or pipeline
    counterparts are constructed. FP64 plain products prefer ordered FMA and
    BF16 products prefer standard BF16 pair accumulation on capable SME targets.
    Plain vector-sized FP32 GEMM prefers non-streaming SVE with ordered FMAs.
    Plain FP32 GEMV permits grouped reduction; explicit schedules retain their
    arithmetic contract.
    Reject oversized workspace and unsupported paths.
    """
    from .region_sme import has_region_products
    from .int8_pack_regions import select_schedule as select_int8_preparation
    from .sve_loop_rotation import select_schedule as select_loop_rotation
    structured_matrix = has_region_products(kernel)
    seen = set()
    for config in _default_seeds(kernel, target, backend, workers=workers):
        config = replace(config, schedule=select_int8_preparation(kernel, config.schedule, target))
        config = replace(config, schedule=select_loop_rotation(kernel, config.schedule, target))
        if structured_matrix and config.schedule.matrix_engine == 'sme':
            from .block_policy import DEFAULT_POLICY
            config = replace(config, schedule=replace(config.schedule,
                workspace_reuse=True, state_rotation=True, _block_policy=DEFAULT_POLICY,
                _block_automatic=True, _column_exports=column_exports))
        if config in seen:
            continue
        seen.add(config)
        try:
            estimate = compiler.inspect(kernel, backend=backend, schedule=config.schedule, target=target)
        except (ValueError, NotImplementedError):
            continue
        if estimate.workspace_bytes <= 1 << 30:
            if (config.schedule.matrix_engine == 'sve' and config.schedule.state_rotation
                    and not config.schedule.workspace_reuse):
                pooled = replace(config.schedule, workspace_reuse=True)
                try:
                    compact = compiler.inspect(kernel, backend=backend, schedule=pooled, target=target)
                except (ValueError, NotImplementedError):
                    pass
                else:
                    if compact.workspace_bytes < estimate.workspace_bytes:
                        config, estimate = replace(config, schedule=pooled), compact
            from .pointwise_groups import select_schedule
            grouped = select_schedule(kernel, config.schedule, target)
            if grouped != config.schedule:
                try:
                    checked = compiler.inspect(kernel, backend=backend, schedule=grouped, target=target)
                except (ValueError, NotImplementedError):
                    pass
                else:
                    if checked.workspace_bytes <= 1 << 30:
                        return grouped
            from .cache_local_pointwise import select_schedule as select_local
            local = (select_local(kernel, config.schedule, target, backend)
                     if allow_host_queries else config.schedule)
            if local != config.schedule:
                try:
                    checked = compiler.inspect(kernel, backend=backend, schedule=local, target=target)
                except (ValueError, NotImplementedError):
                    pass
                else:
                    if checked.workspace_bytes <= 1 << 30:
                        return local
            return config.schedule
    fallback = Schedule()
    try:
        estimate = compiler.inspect(kernel, backend=backend, schedule=fallback, target=target)
    except (ValueError, NotImplementedError):
        return None
    return fallback if estimate.workspace_bytes <= 1 << 30 else None


def _shifted_field_reads(kernel, shape):
    """Count distinct full-output FP64 streams, including shifts of one field."""
    if kernel.outputs[0].dtype.value != 'f64':
        return 0
    from .access_analysis import AccessAnalysis
    analysis = AccessAnalysis()
    fields = {}
    for node in kernel.nodes:
        if node.op != 'index' or node.shape != shape:
            continue
        view = analysis.view(node)
        if (view is None or len(view.leaf.shape) != len(shape)
                or any(axis.input_axis != i or axis.multiplier != 1
                       for i, axis in enumerate(view.axes))):
            continue
        fields.setdefault(view.leaf, set()).add(view.origin)
    if not any(len(offsets) > 1 for offsets in fields.values()):
        return 0
    return sum(map(len, fields.values()))


def _pointwise_work_floor(kernel, lanes, workers):
    """Amortize dispatch over vector arithmetic or distinct shifted reads."""
    original = max(65536, 2048 * lanes * workers)
    if len(kernel.outputs) != 1:
        return original
    shape = kernel.outputs[0].shape
    if shape and original > 65536 and math.prod(shape) >= 65536:
        streams = _shifted_field_reads(kernel, shape)
        if streams:
            # Each FP64 stream takes twice the vectors of a baseline FP32 read.
            reads = 2 * streams
            return max(65536, (original + reads - 1) // reads)
    allowed = {'input', 'constant', 'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'fma'}
    if not shape or any(node.op not in allowed or node.dtype.value != 'f32' for node in kernel.nodes):
        return original
    # Count shared DAG nodes once; scalar/broadcast-only work is not per output.
    # Constant divisors may fold into cheaper instructions, so do not count them.
    expensive = sum(node.shape == shape and (node.op == 'sqrt' or
                    (node.op == 'div' and node.args[1].op != 'constant')) for node in kernel.nodes)
    factor = max(1, 2 * expensive)
    return min(original, max(262144, (original + factor - 1) // factor))


def _default_pointwise_parallel(kernel, schedule, *, compiler, target, backend, workers):
    """Count partial ZA tiles when amortizing a previously serial transpose."""
    selected = _base_pointwise_parallel(kernel, schedule, compiler=compiler, target=target,
                                       backend=backend, workers=workers)
    lanes = (target.sve_bits or 0) // 32
    from .sme_materialize import is_transpose, transpose_seed
    if (selected.threads != 1 or workers <= 2 or not lanes
            or schedule.matrix_engine not in ('sve', 'sme') or not is_transpose(kernel)):
        return selected
    seed = transpose_seed(kernel, target)
    if seed is None:
        return selected
    tile_lanes = target.sme_bits // 32
    m, n = kernel.outputs[0].shape
    # A partial tile still traverses the ZA slice loops. Keep the original
    # startup floor, but count those tiles rather than only their live elements.
    tile_work = ((m + tile_lanes - 1) // tile_lanes
                 * ((n + tile_lanes - 1) // tile_lanes) * tile_lanes * tile_lanes)
    if tile_work < max(262144, 16384 * lanes):
        return selected
    vector = Schedule(matrix_engine='sve', tile=(1, lanes, 1))
    budget = 1 << ((workers - 1).bit_length() - 1)
    while budget >= 4:
        candidate = _full_budget_pointwise_parallel(kernel, vector, compiler=compiler,
            target=target, backend=backend, workers=budget)
        if candidate.threads > 1 and candidate.task_axis == 0:
            candidate = replace(candidate, matrix_engine='sme', tile=seed.tile)
            try:
                estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
            except (ValueError, NotImplementedError):
                budget //= 2
                continue
            if estimate.workspace_bytes == 0:
                return candidate
        budget //= 2
    return selected


def _base_pointwise_parallel(kernel, schedule, *, compiler, target, backend, workers):
    """Use bounded teams for substantial arithmetic or terminal transpose work."""
    if workers <= 1:
        return schedule
    selected = _full_budget_pointwise_parallel(kernel, schedule, compiler=compiler,
        target=target, backend=backend, workers=workers)
    lanes = (target.sve_bits or 0) // 32
    if selected.threads != 1 or workers <= 2 or not lanes or schedule.matrix_engine != 'sve':
        return selected
    from .pointwise_groups import eligible
    from .sme_materialize import is_transpose
    transpose = is_transpose(kernel)
    if not transpose and not eligible(kernel):
        return selected
    shape = kernel.outputs[0].shape
    streams = [node for node in kernel.inputs if node.shape]
    if (math.prod(shape) < max(262144, 16384 * lanes)
            or (not transpose and (len(streams) != 1 or streams[0].shape != shape
                or not any(node.op not in ('input', 'constant') for node in kernel.nodes)))):
        return selected
    if transpose:
        schedule = Schedule(matrix_engine='sve', tile=(1, lanes, 1))
    # Preserve full-team decisions and the existing per-worker work floor.
    budget = 1 << ((workers - 1).bit_length() - 1)
    while budget >= 2:
        candidate = _full_budget_pointwise_parallel(kernel, schedule, compiler=compiler,
            target=target, backend=backend, workers=budget)
        if candidate.threads > 1:
            return candidate
        budget //= 2
    return selected


def _full_budget_pointwise_parallel(kernel, schedule, *, compiler, target, backend, workers):
    """Partition substantial independent output work without changing arithmetic."""
    from .partition import POINTWISE
    from .sme_materialize import is_transpose
    if schedule.matrix_engine == 'sme' and is_transpose(kernel) and target.sve_bits:
        vector = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1))
        parallel = _default_pointwise_parallel(kernel, vector, compiler=compiler,
            target=target, backend=backend, workers=workers)
        return parallel if parallel.threads > 1 else schedule
    if schedule.matrix_engine != 'sve' or not target.sve_bits:
        return schedule
    allowed = (POINTWISE - {'after'}) | {'input', 'constant', 'arange', 'index', 'transpose', 'reshape'}
    if any(node.op not in allowed for node in kernel.nodes):
        return schedule
    shape = kernel.outputs[0].shape
    if (not shape or any(node.shape != shape for node in kernel.outputs)
            or any(type(size) is not int or size <= 0 for size in shape)):
        return schedule
    lanes = target.sve_bits // 32
    # Amortize pool dispatch over thousands of vector iterations per worker.
    if math.prod(shape) < _pointwise_work_floor(kernel, lanes, workers):
        return schedule
    for axis, extent in enumerate(shape):
        if extent < workers:
            continue
        alignment = lanes if axis == len(shape) - 1 else 1
        rows = ((extent + workers - 1) // workers + alignment - 1) // alignment * alignment
        candidate = replace(schedule, threads=workers, task_axis=axis,
                            task_rows=rows, task_policy='static')
        # Independent trig groups improve serial work but have not shown
        # consistent complete-call gains with the worker pool already active.
        if _grouped_pointwise_trig(kernel, target) and schedule.tile == (1, 4 * lanes, 1):
            candidate = replace(candidate, tile=(1, lanes, 1))
        try:
            estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
        except (ValueError, NotImplementedError):
            continue
        if estimate.workspace_bytes <= 1 << 30:
            return candidate
    return schedule


def _align_vector_output_tasks(kernel, previous, *, compiler, target, backend):
    """Avoid sub-vector task padding without more than doubling task width."""
    from .sme_matvec import is_matvec
    lanes = (target.sve_bits or 0) // 32
    if (not is_matvec(kernel) or previous.matrix_engine != 'sve'
            or previous.threads <= 1 or previous.shared_packing
            or previous.task_policy != 'static' or len(previous.task_shape) != 2
            or previous.task_shape[1] != 0 or not lanes
            or not lanes <= 2 * previous.task_shape[0] < 2 * lanes):
        return previous
    candidate = replace(previous, task_shape=(lanes, 0))
    if lanes >= kernel.outputs[0].shape[0]:
        return previous
    try:
        old = compiler.inspect(kernel, schedule=previous, target=target, backend=backend)
        new = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return previous
    return candidate if new.workspace_bytes < old.workspace_bytes <= 1 << 30 else previous


def _balanced_panel_region(shape, tile, workers, offsets, cache, itemsize):
    """Balance independent output panels in units of the native matrix tile."""
    m, n = shape
    height, width = tile[:2]
    if m % height or n % width or m < height * workers:
        return None
    # A rectangular assignment is useful when translated reads reuse both
    # axes and a worker can revisit its region without streaming through L2.
    if not cache or not offsets or len(next(iter(offsets))) != 2:
        return None
    ys, xs = zip(*offsets)
    if (max(ys)-min(ys)+1)*(max(xs)-min(xs)+1) != len(offsets):
        return None
    worker_bytes = (2 * m * n * itemsize + workers - 1) // workers
    limit = 3 * cache if len(offsets) >= 2 * height else 3 * cache // 4
    if worker_bytes > limit:
        return None
    candidates = []
    for row_parts in range(1, workers+1):
        if workers % row_parts:
            continue
        col_parts = workers // row_parts
        if m % (height * row_parts) or n % (width * col_parts):
            continue
        rows, cols = m // row_parts, n // col_parts
        row_tiles, col_tiles = rows // height, cols // width
        candidates.append((row_tiles + col_tiles, col_parts, rows, cols))
    if not candidates:
        return None
    _, col_parts, rows, cols = min(candidates)
    return (rows, cols) if col_parts > 1 else None


def _parallel_schedule(kernel, schedule, *, compiler, target, backend, workers):
    """Use a supplied pool for substantial independent products or output slices.

    This is bounded geometry selection, not measured tuning. Keep the serial
    numerical and packing policy, and let the existing lowerer prove legality.
    """
    if workers <= 1 or schedule.threads != 1 or schedule.matrix_engine not in ('sme', 'sve'):
        return schedule
    from .sme_matvec import matches as matvec_matches, is_matvec
    if matvec_matches(kernel, schedule, target):
        vector = Schedule(matrix_engine='sve', tile=(1, 4*(target.sve_bits//32), 1))
        parallel = _default_parallel_schedule(kernel, vector, compiler=compiler,
            target=target, backend=backend, workers=workers)
        if parallel.threads <= 1:
            return schedule
        # Retain the vector policy's work floor, but prepare contiguous-K
        # operands in ZA inside independent output-owning tasks.
        lanes = target.sme_bits // 32
        rows = kernel.outputs[0].shape[0]
        width = ((rows + parallel.threads * lanes - 1) // (parallel.threads * lanes)) * lanes
        if width >= rows:
            return parallel
        candidate = replace(schedule, threads=parallel.threads, task_shape=(width, 0),
                            task_policy='static', shared_packing=False)
        try:
            estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
        except (ValueError, NotImplementedError):
            return parallel
        return candidate if estimate.workspace_bytes <= 1 << 30 else parallel
    products = [n for n in kernel.nodes
                if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    if not products:
        # A serial matrix schedule can cover a whole affine output domain.
        # Disjoint row bands still parallelize when their input halos overlap.
        if schedule.matrix_engine == 'sme' and len(kernel.outputs) == 1:
            shape = kernel.outputs[0].shape
            if len(shape) == 2 and shape[0] >= workers and target.sve_bits:
                from .access_analysis import AccessAnalysis
                reads = AccessAnalysis().reads(kernel.outputs[0]) or ()
                origins = {}
                for read in reads:
                    if read.node.shape == shape:
                        origins.setdefault(read.view.leaf, set()).add(read.view.origin)
                if any(len(offsets) > 1 for offsets in origins.values()):
                    from .cache_locality import private_l2_bytes
                    offsets = next(iter(origins.values())) if len(origins) == 1 else ()
                    panel = _balanced_panel_region(shape, schedule.tile, workers, offsets,
                                                   private_l2_bytes(target), kernel.outputs[0].dtype.itemsize)
                    if panel is not None:
                        tiled = replace(schedule, threads=workers, task_shape=panel,
                                        task_policy='static')
                        try:
                            budget = compiler.inspect(kernel, schedule=tiled, target=target, backend=backend)
                        except (ValueError, NotImplementedError):
                            pass
                        else:
                            if budget.workspace_bytes <= 1 << 30:
                                return tiled
                    rows = math.ceil(shape[0] / workers)
                    if rows >= schedule.tile[0]:
                        rows = math.ceil(rows / schedule.tile[0]) * schedule.tile[0]
                        base = schedule
                    else:
                        lanes = target.sve_bits // (8 * kernel.outputs[0].dtype.itemsize)
                        row_tile = schedule.tile[0]
                        bands = math.ceil(shape[0] / row_tile)
                        col_parts = math.ceil(workers / bands)
                        column_tile = schedule.tile[1]
                        if col_parts > 1 and shape[1] < col_parts * column_tile:
                            # Divide a short row band into whole vector panels.
                            width = next((w for w in range(column_tile, 0, -lanes)
                                          if shape[1] % w == 0 and w * col_parts <= shape[1]), 0)
                            if width:
                                tiled = replace(schedule, threads=workers,
                                    tile=(row_tile, width, schedule.tile[2]),
                                    task_shape=(row_tile, width), task_policy='static')
                                try:
                                    budget = compiler.inspect(kernel, schedule=tiled, target=target, backend=backend)
                                except (NotImplementedError, ValueError):
                                    pass
                                else:
                                    if budget.workspace_bytes <= 1 << 30:
                                        return tiled
                        width = column_tile * max(1, shape[1] // (column_tile * col_parts))
                        offset_count = max(map(len, origins.values()))
                        tasks = bands * math.ceil(shape[1] / width)
                        # Distinct offsets approximate vector register pressure.
                        # At low pressure a partial final wave can outweigh tiling.
                        prefer_tiles = offset_count > 32 or (backend == 'c' and tasks % workers == 0)
                        # When one complete ZA tile fills a row band, dense
                        # weight reuse can pay for leaving a partial wave idle.
                        full_row = (backend == 'c' and width == shape[1] and width == column_tile
                                    and offset_count > 2 * lanes and 4 * tasks >= workers)
                        if col_parts > 1 and ((prefer_tiles and lanes <= width < shape[1]) or full_row):
                            tiled = replace(schedule, threads=workers, task_shape=(row_tile, width),
                                            task_policy='static')
                            try:
                                budget = compiler.inspect(kernel, schedule=tiled, target=target, backend=backend)
                            except (NotImplementedError, ValueError):
                                pass
                            else:
                                if budget.workspace_bytes <= 1 << 30:
                                    return tiled
                        base = Schedule(matrix_engine='sve', tile=(1, 4 * lanes, 1),
                                        math_mode=schedule.math_mode)
                    candidate = replace(base, threads=workers, task_rows=rows, task_policy='static')
                    try:
                        estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
                    except (ValueError, NotImplementedError):
                        pass
                    else:
                        if estimate.workspace_bytes <= 1 << 30:
                            return candidate
        selected = _default_pointwise_parallel(kernel, schedule, compiler=compiler,
            target=target, backend=backend, workers=workers)
        if selected != schedule:
            return selected
        from .composition_schedule import independent_reduction_schedule
        return independent_reduction_schedule(kernel, schedule, compiler=compiler,
            target=target, backend=backend, workers=workers)
    if len(products) != 1:
        return schedule
    dot = products[0]
    if dot.args[0].dtype.value == 'f64':
        if schedule.matrix_engine == 'sme':
            from .fp64_default import parallel_schedule
            return parallel_schedule(kernel, schedule, compiler=compiler, target=target,
                                     backend=backend, workers=workers)
        if (schedule.matrix_engine != 'sve' or not target.sve_bits
                or dot.op != 'matmul' or kernel.outputs != (dot,)):
            return schedule
        m, n = dot.shape
        k = dot.args[0].shape[-1]
        # Amortize pool entry; column ownership avoids repeated RHS packing.
        if m*n*k < 32768 * workers * (target.sve_bits // 64):
            return schedule
        axis = 1 if (n + schedule.tile[1] - 1) // schedule.tile[1] >= workers else 0
        grain = schedule.tile[axis]
        extent = (m, n)[axis]
        width = ((extent + workers*grain - 1) // (workers*grain)) * grain
        if width >= extent:
            return schedule
        candidate = replace(schedule, threads=workers, task_policy='static',
                            task_shape=(0, width) if axis else (width, 0))
        try:
            estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
        except (ValueError, NotImplementedError):
            return schedule
        return candidate if estimate.workspace_bytes <= 1 << 30 else schedule
    work = math.prod(dot.shape) * dot.args[0].shape[-1]
    # Amortize pool dispatch and shared preparation over several compute tiles.
    grain = math.prod(schedule.tile)
    if schedule.matrix_engine == 'sve' and target.sve_bits:
        # A one-K SVE tile is too small to represent useful worker granularity.
        # Require at least 1024 vector-width MACs per worker across four grains.
        grain = max(grain, 256 * (target.sve_bits // 32))
    if work < 4 * workers * grain:
        return schedule
    shapes = gemm_task_shapes(kernel, schedule, threads=workers, waves=(1,))
    output_shape = kernel.outputs[0].shape

    def rank(shape):
        extents = tuple(width or size for width, size in zip(shape, output_shape))
        tasks = math.prod((size + width - 1) // width
                          for size, width in zip(output_shape, extents))
        return (-tasks, math.prod(extents), sum(extents), shape)

    # Transposed GEMV's output-contiguous reads usually bypass packing, so keep
    # its conditional preparation inside output-owning tasks as for FP32 SME.
    private_vector = (schedule.matrix_engine == 'sve' and is_matvec(kernel)
                      and dot.args[0].op == 'transpose')
    private_product = ((schedule.matrix_engine == 'sme' or private_vector) and dot.op == 'matmul'
                       and dot.args[0].dtype.value == dot.args[1].dtype.value == 'f32'
                       and kernel.outputs == (dot,))
    for shared in ((False, True) if private_product else (True, False)):
        for shape in sorted(shapes, key=rank):
            candidate = replace(schedule, threads=workers, task_shape=shape,
                                task_policy='static', shared_packing=shared)
            try:
                estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
            except (ValueError, NotImplementedError):
                continue
            if estimate.workspace_bytes <= 1 << 30:
                return (_align_vector_output_tasks(kernel, candidate, compiler=compiler,
                            target=target, backend=backend) if private_vector else candidate)
    return schedule


def _without_empty_preparation(kernel, schedule, *, compiler, target, backend):
    """Keep task-local scratch demand when there are no preparation producers."""
    if not schedule.shared_packing or schedule.threads <= 1:
        return schedule
    try:
        plan = compiler.inspect_preparation(kernel, schedule=schedule, target=target).to_dict()
        if plan['preparations']:
            return schedule
        private = replace(schedule, shared_packing=False, preparation_splits=1)
        estimate = compiler.inspect(kernel, schedule=private, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return schedule
    return private if estimate.workspace_bytes <= 1 << 30 else schedule


def _default_parallel_schedule(kernel, schedule, *, compiler, target, backend, workers,
                               allow_host_queries=True, cache_bytes=None):
    if (workers > 1 and schedule.threads == 1 and len(kernel.outputs) == 1 and
            len(kernel.outputs[0].shape) == 2 and any(n.op == 'loop_result' for n in kernel.nodes)):
        from .column_projection import project_columns, column_team
        rows, cols = kernel.outputs[0].shape
        if type(rows) is int and type(cols) is int and min(rows,cols) > 1:
            team = column_team(kernel, workers)
            if team > 1:
                width = (cols + team - 1) // team
                if project_columns(kernel, 0, width) is not None:
                    return replace(schedule, threads=team, task_axis=1, task_rows=width,
                                   task_policy='static')
    previous = _parallel_schedule(kernel, schedule, compiler=compiler, target=target,
                                  backend=backend, workers=workers)
    # Choose preparation before decomposing the final worker kernels. Large
    # FP32 tasks otherwise bypass the established streaming ZA packing path.
    if (previous.threads > 1 and previous.matrix_engine == 'sme'
            and len(kernel.outputs) == 1 and kernel.outputs[0].op == 'matmul'
            and kernel.outputs[0].args[0].dtype.value == 'f32'
            and all(n.op in {'input', 'matmul', 'transpose', 'index'} for n in kernel.nodes)):
        from .cache_locality import private_l2_bytes
        budget = (private_l2_bytes(target) if cache_bytes is None and allow_host_queries
                  else cache_bytes)
        dot = kernel.outputs[0]
        extent = tuple(min(width or size, size)
                       for width, size in zip(previous.task_shape, dot.shape))
        # Packing a separate RHS panel is not amortized by cache-resident
        # small tasks. This uses task geometry, not named matrix dimensions.
        if budget and len(extent) == 2 and 4 * dot.args[0].shape[-1] * sum(extent) > budget:
            prepared = _default_serial_preparation(kernel, schedule, compiler=compiler,
                target=target, backend=backend, allow_host_queries=allow_host_queries,
                cache_bytes=cache_bytes)
            if prepared != schedule:
                previous = _parallel_schedule(kernel, prepared, compiler=compiler,
                    target=target, backend=backend, workers=workers)
    previous = _without_empty_preparation(kernel, previous, compiler=compiler,
                                         target=target, backend=backend)
    if allow_host_queries or cache_bytes is not None:
        from .cache_gemm import select_schedule
        previous = select_schedule(kernel, previous, compiler=compiler, target=target, backend=backend,
                                   cache_bytes=cache_bytes, allow_host_queries=allow_host_queries)
    if previous.threads > 1 and not previous.shared_packing:
        # A rectangular partition may already take destination strides in every child.
        layout = previous.child_schedule().output_layout
        if layout != previous.output_layout:
            previous = replace(previous, output_layout=layout)
    return previous


def _default_serial_preparation(kernel, schedule, *, compiler, target, backend,
                                allow_host_queries=True, cache_bytes=None,
                                serial_grid=False, allow_panels=True):
    """Prefer local RHS panels and coalesced packing for serial products."""
    if schedule.threads != 1 or schedule.matrix_engine != 'sme' or not target.sme_bits:
        return schedule
    products = [node for node in kernel.nodes
                if node.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    if len(products) != 1:
        return schedule
    dot = products[0]
    if dot.op == 'matmul' and dot.args[0].dtype.value == 'f64':
        from .fp64_streaming_preparation import select_schedule
        return select_schedule(kernel, schedule, compiler=compiler, target=target, backend=backend)
    if dot.op != 'matmul' or dot.args[0].dtype.value not in ('f32', 'bf16', 'f16') or len(dot.shape) != 2:
        return schedule
    if dot.args[0].dtype.value == 'f32':
        from .sme_hybrid import select_schedule
        hybrid = select_schedule(kernel, schedule, compiler=compiler, target=target, backend=backend)
        if hybrid is not None:
            return hybrid
    m, n = dot.shape
    k = dot.args[0].shape[-1]
    lanes = target.sme_bits // 32
    if any(type(size) is not int or size <= 0 for size in (m, n, k)):
        return schedule
    native_bf16 = dot.args[0].dtype.value == 'bf16' and schedule.bf16_mode == 'sme-standard'
    plain_schedule = (kernel.outputs == (dot,) and schedule.math_mode == 'strict'
                      and not (schedule.tile_group or schedule.panel_rows or schedule.panel_columns
                               or schedule.cache_block or schedule.direct_rhs or schedule.k_pipeline))
    # With only one row tile, each RHS panel has one consumer. Prepare
    # consecutive column tiles in the same scratch and keep the LHS across them.
    single_row_tile = (allow_panels and plain_schedule and (native_bf16 or dot.args[0].dtype.value == 'f16')
                       and m <= min(lanes, schedule.tile[0]) and n >= 2 * schedule.tile[1]
                       and k >= 2 * lanes
                       and all(node.op in {'input', 'transpose', 'index', 'matmul'}
                               for node in kernel.nodes))
    if not single_row_tile and min(m, n, k) < 2 * lanes:
        return schedule
    if native_bf16 and not plain_schedule:
        return schedule
    alternatives = ()
    if dot.args[0].dtype.value == 'f16' or native_bf16:
        # Transpose K-contiguous words through ZA without changing their bits.
        # Raw products have no scale boundary at tile K: consume one full stream.
        bk = schedule.tile[2]
        tile = (*schedule.tile[:2], ((k + bk - 1) // bk) * bk)
        candidate = replace(schedule, za_pack=True, tile=tile)
        if single_row_tile:
            candidate = replace(candidate, panel_columns=tile[1])
        elif (kernel.outputs == (dot,) and schedule.math_mode == 'strict'
                and not (schedule.tile_group or schedule.panel_columns
                         or schedule.panel_rows or schedule.cache_block)):
            from .cache_locality import output_group, private_l2_bytes
            budget = (private_l2_bytes(target) if cache_bytes is None and allow_host_queries
                      else cache_bytes)
            group = output_group(tile, (m, n, k), budget)
            if group:
                candidate = replace(candidate, tile_group=group)
    elif dot.args[0].dtype.value == 'bf16':
        if schedule.bf16_mode != 'strict' or schedule.math_mode != 'strict':
            return schedule
        # Exact widening already materializes B; lay it out in compute panels.
        candidate = replace(schedule, pack_rhs=True)
    else:
        from .cache_locality import fp32_preparation, private_l2_bytes
        budget = (private_l2_bytes(target) if cache_bytes is None and allow_host_queries
                  else cache_bytes)
        shape = (m, n, k)
        raw = (kernel.outputs == (dot,) and schedule.output_layout == 'contiguous'
               and schedule.reduction_unroll == 1 and not schedule.k_pipeline and not schedule.tile_group
               and all(node.op in ('input', 'transpose') for node in dot.args))
        full, preferred, depth = fp32_preparation(schedule.tile, shape, lanes, budget,
            serial_grid=serial_grid and kernel.outputs == (dot,), allow_panels=allow_panels and raw)

        def packed(tile, panel_depth=0):
            if tile is None:
                return schedule
            return replace(schedule, tile=tile, za_pack=True, pack_rhs=True, streaming_packing=True,
                           _fp32_panel_depth=panel_depth)

        candidate = packed(preferred, depth)
        fallback = packed(full)
        if fallback != candidate:
            alternatives = (fallback,)
    for proposed in (candidate, *alternatives):
        if proposed == schedule:
            continue
        try:
            estimate = compiler.inspect(kernel, schedule=proposed, target=target, backend=backend)
        except (ValueError, NotImplementedError):
            continue
        if estimate.workspace_bytes <= 1 << 30:
            return proposed
    return schedule


def _default_stage_geometry(stages, compiler, target, backend, recorded_tiles=None, *, private=()):
    """Choose geometry for matrix stages and their private input layouts."""
    from .int8_pack_regions import select_schedule as select_int8_preparation
    from .sme_column_output import transposed_product
    from .window_input import transpose_schedule
    result = []
    if recorded_tiles is not None and len(recorded_tiles) != len(stages):
        raise ValueError("recorded tile count differs from reconstructed stages")
    for index, stage in enumerate(stages):
        baseline = stage.schedule
        if baseline.matrix_engine != 'sme':
            if (baseline.matrix_engine == 'sve' and baseline.threads == 1 and baseline.math_mode == 'strict'
                    and all(i in private for i in stage.outputs)):
                proposed = transpose_schedule(stage.kernel, target)
                if proposed is not None and (recorded_tiles is None or proposed.tile == recorded_tiles[index]):
                    stage = replace(stage, schedule=proposed)
            result.append(stage)
            continue
        seen = set()
        selected = baseline
        outputs = stage.kernel.outputs
        product = transposed_product(outputs[0]) if len(outputs) == 1 and outputs[0].op == 'transpose' else None
        from .sve_matvec import permuted_schedule
        column = permuted_schedule(stage.kernel, target, baseline.output_layout)
        if (column is not None and baseline.math_mode == 'strict' and baseline.threads == 1
                and (recorded_tiles is None or recorded_tiles[index] == column.tile)):
            result.append(replace(stage, schedule=column))
            continue
        for config in _default_seeds(stage.kernel, target, backend):
            if config.schedule.matrix_engine != 'sme':
                continue
            schedule = select_int8_preparation(stage.kernel,
                replace(baseline, tile=config.schedule.tile), target)
            # Move layout decisions out of long reductions, keeping ZA accumulation ordered.
            if product is not None and product.args[0].shape[1] >= schedule.tile[2]:
                m, n = product.shape
                lanes = target.sme_bits // 32
                # Fill contiguous rows of the destination before moving on to
                # the next column panel. A square grid reuses both operands.
                tile = schedule.tile
                if min(m, n) >= 2 * lanes:
                    tile = (2 * lanes, 2 * lanes, tile[2])
                schedule = replace(schedule, tile=tile, tile_order='column-major',
                                   reduction_unroll=4, load_ahead=1, k_pipeline=True)
            if recorded_tiles is not None and schedule.tile != recorded_tiles[index]:
                continue
            if schedule in seen:
                continue
            seen.add(schedule)
            if schedule == baseline:
                break  # The completed stage already passed baseline inspection.
            try:
                estimate = compiler.inspect(stage.kernel, schedule=schedule, target=target, backend=backend)
            except (ValueError, NotImplementedError):
                continue
            if estimate.workspace_bytes <= 1 << 30:
                selected = schedule
                break
        result.append(stage if selected == baseline else replace(stage, schedule=selected))
    return tuple(result)


def _selection_choices(values, kernel, bf16_mode):
    if (not isinstance(values, (tuple, list))
            or any(type(v) is not int or v < 1 or v > 2**30 or v & (v - 1) for v in values)
            or len(set(values)) != len(values)):
        raise ValueError('selection_blocks requires unique ordered positive powers of two through 2**30')
    values = tuple(values)
    if values:
        selected = [n for n in kernel.semantic_nodes
                    if n.op in ('order_values', 'order_indices') and n.attr('k') is not None]
        if not selected or bf16_mode != 'strict':
            raise ValueError('selection_blocks requires a strict topk expression')
        if any(n.attr('k') > min(values) for n in selected):
            raise ValueError('selection_blocks must each be at least every topk k')
    return values


def _selection_seeds(target, backend, output_layout, blocks):
    if 'sve' in target.features and target.sve_bits:
        for block in (0, *blocks):
            yield TuningConfig(Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1),
                output_layout=output_layout, selection_block=block), backend)


def _pipeline_products(products, *, distance=1):
    """Require a nonempty steady loop, not only pipeline prologue/drain."""
    groups = {'f32': 1, 'i8': 4, 'f16': 2, 'bf16': 2}
    for dot in products:
        if (dot.op not in ('matmul', 'batched_matmul', 'block_scaled_matmul') or
                not all(dot.shape) or dot.args[0].dtype.value not in groups):
            return False
        k = dot.args[0].shape[-1]
        if dot.op == 'block_scaled_matmul':
            k = min(k, dot.attr('block')[2])
        width = groups[dot.args[0].dtype.value]
        if (k + width - 1) // width < 4 + distance:
            return False
    return bool(products)


def _pipeline_counterparts(rows, products, target):
    if len(products) != 1 or not _pipeline_products(products) or not target.sme_bits:
        return ()
    eligible = [TuningConfig.from_dict(row['configuration']) for row in rows
                if row['status'] == 'eligible']
    serial = [c for c in eligible if c.schedule.matrix_engine == 'sme' and c.schedule.threads == 1]
    lanes = target.sme_bits // 32
    chosen = []
    # Geometry coverage, not a latency prediction; retain every ordinary twin.
    for m, n in ((2, 2), (1, 4), (1, 2), (1, 1)):
        match = next((c for c in serial if c.schedule.tile[:2] == (m * lanes, n * lanes)), None)
        if match is not None:
            chosen.append(match)
        if len(chosen) == 2:
            break
    counterparts = []
    for base in chosen:
        counterparts.append(base)
        for shared in (False, True):
            launches = [c for c in eligible if c.schedule.threads > 1
                        and c.schedule.task_policy == 'static'
                        and c.schedule.shared_packing == shared
                        and replace(c.schedule, threads=1, task_policy='dynamic', task_shape=(),
                                    shared_packing=False, preparation_splits=1) == base.schedule]
            if launches:
                counterparts.append(next((c for c in launches if c.schedule.task_shape), launches[0]))
    return tuple(counterparts)


def _pipeline_aheads(base, products, target, *, first_geometry):
    # A second carried group is one bounded search alternative, not a default.
    # Count the freshly loaded group too; leave headroom for addresses/epilogues.
    lanes = target.sme_bits // 32
    vectors = sum(base.schedule.tile[:2]) // lanes
    if first_geometry and 3 * vectors <= 16 and _pipeline_products(products, distance=2):
        return (0, 2)
    return (0,)


def plan_schedules(kernel, *, compiler, target, backend='llvm', threads=1,
                   bf16_mode='strict', output_layout='contiguous', workspace_limit=1 << 30,
                   task_waves=None, search_space='basic', preparation_splits=(1,), za_export_rows=(1,),
                   selection_blocks=()):
    """Discover legal serial/parallel schedules without compiling or executing.

    `compiler.inspect` performs actual lowering and source generation. Rejected
    configurations remain in the plan. Scalar execution is an explicit recorded
    fallback only when no Arm configuration is eligible. No precision, reduction
    order, memory placement or global compiler default is changed.
    Nonempty task_waves adds shape-aware static/dynamic grids with private and
    shared preparation after existing candidates. Omission preserves old plans.
    resource-aware specializes FP32 GEMM discovery with four SME dataflows,
    serial SVE alternatives and bounded static grids; other expressions retain
    basic discovery. Its default is one task wave, at most 39 rank-two FP32
    candidates. Broadcast batches add batch-only and mixed batch/M/N grids.
    Explicit preparation_splits expands shared SME grids for a single FP32
    product. It requires task geometry; defaults preserve previous plans.
    za_export_rows expands SME output dataflows for a single raw INT8/FP16/BF16
    product. SVE alternatives remain once; ordinary plans remain unchanged.
    Nonempty selection_blocks enables a focused top-k search over full sorting
    and the supplied bounded schedules. It uses one vector geometry rather than
    redundant generic vector-loop choices; omission preserves existing plans.
    """
    if not isinstance(kernel, Kernel) or not kernel.is_concrete:
        raise ValueError('schedule discovery requires a concrete Kernel; bind symbolic inputs first')
    if not isinstance(target, Target): raise TypeError('expected Target')
    if backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
    if type(threads) is not int or threads < 1: raise ValueError('threads must be a positive integer')
    if search_space not in ('basic', 'resource-aware'): raise ValueError('invalid search_space')
    selection_blocks = _selection_choices(selection_blocks, kernel, bf16_mode)
    products = [n for n in kernel.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    za_export_rows = _za_export_choices(za_export_rows)
    if za_export_rows != (1,) and (len(products) != 1 or products[0].op not in ('matmul', 'batched_matmul')
            or products[0].args[0].dtype.value not in ('i8', 'f16', 'bf16')):
        raise ValueError('za_export_rows requires one raw INT8/FP16/BF16 matrix product')
    if (za_export_rows != (1,) and products[0].args[0].dtype.value == 'bf16'
            and bf16_mode != 'sme-standard'):
        raise ValueError('za_export_rows for BF16 requires explicit sme-standard')
    resource_fp32 = (search_space == 'resource-aware' and len(products) == 1
                     and products[0].args[0].dtype.value == 'f32'
                     and products[0].op in ('matmul', 'batched_matmul'))
    task_waves = _task_waves(((1,) if resource_fp32 else ()) if task_waves is None else task_waves)
    preparation_splits = _preparation_split_choices(preparation_splits, threads)
    if selection_blocks and (search_space != 'basic' or preparation_splits != (1,) or za_export_rows != (1,) or task_waves):
        raise ValueError('selection_blocks cannot be combined with matrix-specific discovery options')
    if preparation_splits != (1,) and (len(products) != 1
            or products[0].args[0].dtype.value != 'f32' or len(products[0].shape) != 2 or not task_waves):
        raise ValueError('preparation_splits requires one FP32 matrix product and nonempty task_waves')
    if type(workspace_limit) is not int or workspace_limit < 0:
        raise ValueError('workspace_limit must be a nonnegative integer')
    if bf16_mode not in ('strict', 'sme-standard'): raise ValueError('invalid BF16 numerical mode')
    if bf16_mode == 'sme-standard':
        if not any(n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')
                   and n.args[0].dtype.value == 'bf16' for n in kernel.semantic_nodes):
            raise ValueError('sme-standard discovery requires at least one BF16 matrix product')
    Schedule(output_layout=output_layout)
    rows, seen, selection_sources = [], set(), {}

    def inspect(config):
        key = _json(config.to_dict())
        if key in seen: return
        seen.add(key)
        row = dict(configuration=config.to_dict())
        try:
            estimate = compiler.inspect(kernel, backend=backend, schedule=config.schedule, target=target)
        except (ValueError, NotImplementedError) as error:
            row.update(status='unsupported', reason=str(error))
        else:
            row['estimate'] = estimate.to_dict()
            row['status'] = 'eligible' if estimate.workspace_bytes <= workspace_limit else 'workspace-skipped'
            if selection_blocks and row['status'] == 'eligible':
                # Only selection changes: task mapping and launch policy stay fixed.
                launch = config.schedule.to_dict()
                launch.pop('selection_block', None)
                identity = _json(dict(launch=launch, estimate=row['estimate']))
                if identity in selection_sources:
                    row.update(status='source-equivalent', equivalent_to=selection_sources[identity])
                else:
                    selection_sources[identity] = len(rows)
        rows.append(row)

    seeds = tuple(_selection_seeds(target, backend, output_layout, selection_blocks) if selection_blocks else
                  _resource_fp32_seeds(target,backend,output_layout) if resource_fp32 else
                  _seeds(kernel, target, backend, bf16_mode, output_layout, za_export_rows))
    from .int8_pack_regions import select_schedule as select_int8_preparation
    seeds = tuple(replace(config, schedule=select_int8_preparation(kernel, config.schedule, target))
                  for config in seeds)
    # Put serial paths first so a bounded search cannot discard all direct paths.
    for config in seeds: inspect(config)
    if threads > 1:
        if not resource_fp32:
            for config in seeds:
                for policy in ('caller', 'static', 'dynamic'):
                    inspect(TuningConfig(replace(config.schedule, threads=threads, task_policy=policy), backend))
        for config in seeds:
            if resource_fp32 and config.schedule.matrix_engine != 'sme': continue
            for shape in gemm_task_shapes(kernel, config.schedule, threads=threads, waves=task_waves):
                for shared in (False, True):
                    for policy in (('static',) if resource_fp32 else ('static', 'dynamic')):
                        splits = preparation_splits if shared and config.schedule.matrix_engine == 'sme' else (1,)
                        for split in splits:
                            inspect(TuningConfig(replace(config.schedule, threads=threads,
                                task_shape=shape, task_policy=policy, shared_packing=shared,
                                preparation_splits=split), backend))
    originals = rows[:]
    counterparts = _pipeline_counterparts(originals, products, target)
    pipeline_rows = {}
    for base in counterparts:
        aheads = _pipeline_aheads(base, products, target,
            first_geometry=base.schedule.tile[:2] == counterparts[0].schedule.tile[:2])
        for ahead in aheads:
            config = replace(base, schedule=replace(base.schedule, k_pipeline=True,
                                                   reduction_unroll=4, load_ahead=ahead))
            start = len(rows)
            inspect(config)
            if len(rows) > start:
                pipeline_rows.setdefault(_json(base.to_dict()), []).append(rows[-1])
    if pipeline_rows:
        # Keep all ordinary serial paths first and put parallel variants beside
        # their ordinary twins, so bounded tuning can see both implementations.
        rows = []
        serial_pipeline = []
        for row in originals:
            config = TuningConfig.from_dict(row['configuration'])
            if config.schedule.threads > 1 and serial_pipeline:
                rows.extend(serial_pipeline)
                serial_pipeline = []
            rows.append(row)
            piped = pipeline_rows.get(_json(config.to_dict()))
            if piped is not None:
                if config.schedule.threads == 1:
                    serial_pipeline.extend(piped)
                else:
                    rows.extend(piped)
        rows.extend(serial_pipeline)
    if bf16_mode == 'strict' and not any(row['status'] == 'eligible' for row in rows):
        for block in (0, *selection_blocks):
            inspect(TuningConfig(Schedule(bf16_mode=bf16_mode, output_layout=output_layout,
                                          selection_block=block), backend))
    return SchedulePlan(dict(version=1, kernel=kernel.to_dict(include_sources=False), target=target.to_dict(),
        toolchain=compiler.identity, backend=backend, threads=threads, bf16_mode=bf16_mode,
        output_layout=output_layout, workspace_limit=workspace_limit, candidates=rows,
        pipeline_discovery=dict(version=3, reduction_unroll=4, max_geometries=2,
                                max_candidates=9, load_aheads=[0, 2], operand_vector_budget=16,
                                candidates=sum(map(len, pipeline_rows.values()))),
        **({'task_geometry': dict(version=2, waves=list(task_waves),
                                 batch_rank=len(products[0].shape)-2)}
           if task_waves and len(products) == 1 and products[0].op == 'batched_matmul' else
           {'task_geometry': dict(version=1, waves=list(task_waves))} if task_waves else {}),
        **({'search_space': dict(name=search_space, version=1, fp32_dataflows=resource_fp32)}
           if search_space != 'basic' else {}),
        **({'preparation_splits': list(preparation_splits)} if preparation_splits != (1,) else {}),
        **({'za_export_rows': list(za_export_rows)} if za_export_rows != (1,) else {}),
        **({'selection_blocks': list(selection_blocks)} if selection_blocks else {}),
        compilation_performed=False, execution_performed=False, performance_predicted=False))


def _source_schedule_plan(kernel, *, compiler, target, backend='llvm', threads=1,
                          output_layout='contiguous', workspace_limit=1 << 30):
    """Offer existing Arm dataflows through ordinary source/grid tuning.

    Keep the original reference and every original candidate. Interleave the
    extension so bounded tuning can see both families; ordering is coverage,
    not a latency prediction. Explicit low-level discovery remains unchanged.
    """
    from .compilation_reuse import compilation_scope
    from .region_resources import region_resource_alternatives
    options = dict(compiler=compiler, target=target, backend=backend, threads=threads,
                   output_layout=output_layout, workspace_limit=workspace_limit)
    products = [n for n in kernel.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    extension = {}
    if len(products) == 1 and products[0].op in ('matmul', 'batched_matmul'):
        dtype = products[0].args[0].dtype.value
        if dtype == 'f32':
            extension = dict(search_space='resource-aware')
        elif dtype in ('i8', 'f16'):
            extension = dict(za_export_rows=(1, 2, 4))
    with compilation_scope(compiler, max_entries=32, lowering=True):
        basic = plan_schedules(kernel, **options)
        if not extension:
            return region_resource_alternatives(basic, kernel, compiler, target)
        expanded = plan_schedules(kernel, **options, **extension)
    report, extra = basic.report, expanded.report
    reference = next((r for r in report['candidates'] if r['status'] == 'eligible'), None)
    old_keys = {_json(row['configuration']) for row in report['candidates']}
    additions = [r for r in extra['candidates'] if _json(r['configuration']) not in old_keys]
    if not additions:
        return region_resource_alternatives(basic, kernel, compiler, target)
    rows, seen = [], set()

    def append(row):
        key = _json(row['configuration'])
        if key not in seen:
            seen.add(key)
            rows.append(row)

    if reference is not None:
        append(reference)
    for index in range(max(len(report['candidates']), len(additions))):
        if index < len(additions):
            append(additions[index])
        if index < len(report['candidates']):
            append(report['candidates'][index])
    report['automatic_portfolio'] = dict(version=1, policy='reference-first-interleaved',
        baseline_candidates=len(report['candidates']), added_candidates=len(additions),
        extension=extension, baseline_pipeline=report['pipeline_discovery'],
        extension_pipeline=extra['pipeline_discovery'])
    report['candidates'] = rows
    report['pipeline_discovery'] = dict(version=4,
        candidates=sum(bool(row['configuration']['schedule'].get('k_pipeline')) for row in rows),
        components='automatic_portfolio')
    with compilation_scope(compiler, max_entries=32, lowering=True):
        return region_resource_alternatives(SchedulePlan(report), kernel, compiler, target)


def _composition_alternatives(plan, kernel, compiler, target, pool, inputs=None, outputs=None):
    from .compilation_reuse import compilation_scope
    # Stage inspection and aggregate/shared estimates often emit the same child.
    # Reuse only within this discovery call, retaining at most 32 emissions.
    with compilation_scope(compiler, max_entries=32, lowering=True):
        from .region_resources import region_resource_alternatives
        plan = region_resource_alternatives(plan, kernel, compiler, target)
        from .worker_discovery import _joint_worker_alternatives
        from .packed_fanout import packed_operand_alternatives
        plan = _plan_composition_alternatives(plan, kernel, compiler, target, pool, inputs, outputs)
        plan = _source_partition_resources(plan, kernel, compiler, target, pool)
        plan = packed_operand_alternatives(plan, kernel, compiler, target, pool, inputs, outputs)
        plan = _joint_worker_alternatives(plan, kernel, compiler, target, pool, inputs, outputs)
        from .shared_demand_selection import shared_demand_alternatives
        plan = shared_demand_alternatives(plan, kernel, compiler, target, pool, inputs, outputs)
        from .composition_producers import shared_producer_alternatives
        return shared_producer_alternatives(plan, kernel, compiler, target, pool, inputs, outputs)


def _source_partition_resources(plan, kernel, compiler, target, pool):
    """Retain Arm product strategies across a required typed/effect boundary."""
    report = plan.report
    if pool is None or 'automatic_portfolio' not in report:
        return plan
    from .composition import ExpressionPartition
    from .transforms import common_subexpressions
    from .tuning import _composition_plan
    canonical = common_subexpressions(kernel)
    products = tuple(i for i, n in enumerate(canonical.nodes)
                     if n.op in ('matmul', 'batched_matmul'))
    if len(products) != 1 or not target.sve_bits:
        return plan
    vector = Schedule(matrix_engine='sve', tile=(1, 2*(target.sve_bits//32), 1),
                      output_layout=report['output_layout'], workspace_reuse=True)
    families, direct = {}, set()
    for row in report['candidates']:
        config = TuningConfig.from_dict(row['configuration'])
        schedule = config.schedule
        if (config.partition is not None or schedule.threads != 1
                or not (schedule.streaming_packing or schedule.za_export_rows > 1)):
            continue
        family = (schedule.streaming_packing, schedule.za_export_rows, schedule.k_pipeline)
        families.setdefault(family, schedule)
        if row['status'] == 'eligible':
            direct.add(family)
    previous = report['candidates']
    identities = {_json(row['configuration']) for row in previous}
    additions = []
    for family, schedule in families.items():
        if family in direct:
            continue
        config = TuningConfig(schedule, report['backend'], ExpressionPartition(vector, products))
        key = _json(config.to_dict())
        if key in identities:
            continue
        identities.add(key)
        row = dict(configuration=config.to_dict())
        try:
            composition = _composition_plan(config, compiler, canonical, target, pool)
            estimate = composition.compilation_estimate
        except (ValueError, NotImplementedError) as error:
            row.update(status='unsupported', reason=str(error))
        else:
            row.update(estimate=estimate.to_dict(), stages=len(composition.stages),
                status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped')
        additions.append(row)
        if len(additions) == 4:
            break
    if not additions:
        return plan
    position = next((i+1 for i, row in enumerate(previous) if row['status'] == 'eligible'), 0)
    report['candidates'] = previous[:position] + additions + previous[position:]
    report['automatic_partitions'] = dict(version=1, candidates=len(additions),
        max_candidates=4, materialize=list(products), policy='retain-product-dataflow-across-boundary')
    return SchedulePlan(report)


def _select_scratch_alternatives(rows, limit=4, *, separate_preparation=True):
    """Keep memory-feasible representatives of each layout/preparation family."""
    families = {}
    for index, row in enumerate(rows):
        if row['status'] != 'eligible':
            continue
        partition = row['configuration']['partition']
        key = (bool(partition.get('column_major')),
               bool(partition.get('reuse_preparations')) if separate_preparation else False)
        families.setdefault(key, []).append(index)
    for family in families.values():
        family.sort(key=lambda i: (rows[i]['estimate']['workspace_bytes'], i))
    selected = []
    while len(selected) < limit:
        round_indices = [indices.pop(0) for _, indices in sorted(families.items()) if indices]
        if not round_indices:
            break
        selected.extend(round_indices[:limit-len(selected)])
        if not separate_preparation:
            break
    return tuple(rows[i] for i in selected)


def _plan_composition_alternatives(plan, kernel, compiler, target, pool, inputs=None, outputs=None):
    from .composition import ExpressionPartition
    from .transforms import common_subexpressions
    from .tuning import _composition_plan
    report = plan.report
    canonical = common_subexpressions(kernel)
    products = tuple(i for i, n in enumerate(canonical.nodes)
                     if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul'))
    if (pool is None or not products
            or not target.sme_bits or not target.sve_bits
            or any(canonical.nodes[i].args[0].dtype.value not in ('f32', 'f16', 'i8', 'bf16') for i in products)
            or (len(products) == 1 and canonical.outputs == (canonical.nodes[products[0]],))):
        return plan
    rows, identities, rewrites, layout_rejections = [], set(), [], []
    existing = {_json(row['configuration']) for row in report['candidates']}
    lanes = target.sme_bits // 32
    vector = Schedule(matrix_engine='sve', tile=(1, 2*(target.sve_bits//32), 1),
                      output_layout=report['output_layout'], workspace_reuse=True)
    scratch_rows = []
    window_rows = []
    pipeline_rows = []

    def reinspect(composition, preparation, *, bounded=False):
        from .runtime import Compiler
        from .composition_preparation import _inspect_composition_bindings, _inspect_composition_preparations
        if type(compiler) is not Compiler:
            return _inspect_composition_preparations(composition, inputs, outputs=outputs,
                hoist_single=True, bounded_lookahead=bounded, compiler=compiler)
        # Only scratch offsets and preparation timing change; stage IR stays read-only.
        programs = {i: p for i, (p, _) in preparation.programs}
        return _inspect_composition_bindings(composition, inputs, outputs, programs,
            hoist_single=True, bounded_lookahead=bounded)

    def add_window(composition, configuration, preparation):
        if not preparation.layout.early_preparation_executions:
            return
        from .composition_preparation import _preparation_estimate
        bounded = reinspect(composition, preparation, bounded=True)
        # The total includes ordinary fallback storage, not just the packing arena.
        if bounded.workspace_bytes >= preparation.workspace_bytes or not any(g.ready_after for g in bounded.layout.groups):
            return
        choice = replace(configuration, partition=replace(configuration.partition,
            reuse_preparations=True, _bounded_preparation=True))
        estimate = _preparation_estimate(bounded, composition, compiler)
        choices = pipeline_rows if configuration.schedule.k_pipeline else window_rows
        choices.append(dict(configuration=choice.to_dict(), estimate=estimate.to_dict(),
            stages=len(composition.stages)+len(bounded.layout.groups),
            saved_preparation_executions=bounded.saved_preparation_executions,
            early_preparation_executions=bounded.layout.early_preparation_executions,
            window_bytes_saved=preparation.workspace_bytes-bounded.workspace_bytes,
            status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped'))

    def add_shared(composition, configuration):
        if inputs is None:
            return
        from .composition_preparation import _inspect_composition_preparations, _preparation_estimate
        preparation = _inspect_composition_preparations(composition, inputs, outputs=outputs, hoist_single=True,
                                                        compiler=compiler)
        if preparation.layout.groups:
            shared = replace(configuration, partition=replace(configuration.partition, reuse_preparations=True))
            estimate = _preparation_estimate(preparation, composition, compiler)
            rows.append(dict(configuration=shared.to_dict(), estimate=estimate.to_dict(),
                stages=len(composition.stages)+len(preparation.layout.groups),
                saved_preparation_executions=preparation.saved_preparation_executions,
                early_preparation_executions=preparation.layout.early_preparation_executions,
                status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped'))
            return preparation

    def add_scratch(composition, configuration, preparation=None):
        # Evaluate complete combinations before applying the bounded search cap.
        reused = replace(composition, _reuse_scratch=True)
        if reused.workspace_bytes >= composition.workspace_bytes:
            return
        choice = replace(configuration, partition=replace(configuration.partition, _reuse_scratch=True))
        estimate = reused.compilation_estimate
        row = dict(configuration=choice.to_dict(), estimate=estimate.to_dict(),
            stages=len(reused.stages), scratch_bytes_saved=composition.workspace_bytes-reused.workspace_bytes,
            status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped')
        choices = pipeline_rows if configuration.schedule.k_pipeline else scratch_rows
        choices.append(row)
        if preparation is None:
            return
        from .composition_preparation import _preparation_estimate
        combined = reinspect(reused, preparation)
        add_window(reused, choice, combined)
        if not combined.layout.groups or combined.workspace_bytes >= preparation.workspace_bytes:
            return
        choice = replace(choice, partition=replace(choice.partition, reuse_preparations=True))
        estimate = _preparation_estimate(combined, reused, compiler)
        choices.append(dict(configuration=choice.to_dict(), estimate=estimate.to_dict(),
            stages=len(reused.stages)+len(combined.layout.groups),
            saved_preparation_executions=combined.saved_preparation_executions,
            early_preparation_executions=combined.layout.early_preparation_executions,
            scratch_bytes_saved=preparation.workspace_bytes-combined.workspace_bytes,
            status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped'))

    # Bounded compiler-owned alternatives, not a Cartesian product of pass toggles.
    families = [(2, False), (4, False)]
    if _pipeline_products(tuple(canonical.nodes[i] for i in products)):
        families.append((2, True))
    for width, pipelined in families:
        matrix = Schedule(matrix_engine='sme', tile=(lanes, width*lanes, 32),
                          output_layout=report['output_layout'], bf16_mode=report['bf16_mode'],
                          k_pipeline=pipelined, reduction_unroll=4 if pipelined else 1)
        for boundaries in (products, ()):
            config = TuningConfig(matrix, report['backend'], ExpressionPartition(vector, boundaries))
            row = dict(configuration=config.to_dict())
            try:
                composition = _composition_plan(config, compiler, canonical, target, pool)
                estimate = composition.compilation_estimate
            except (ValueError, NotImplementedError) as error:
                row.update(status='unsupported', reason=str(error))
            else:
                direct = composition.direct_schedule
                if direct is not None:
                    replacement = TuningConfig(direct, report['backend'])
                    key = _json(replacement.to_dict())
                    rewrites.append(dict(partition=config.to_dict(), direct=replacement.to_dict(),
                                         action='reuse-direct' if key in existing else 'add-direct'))
                    if key in existing:
                        continue
                    existing.add(key)
                    row = dict(configuration=replacement.to_dict(), stages=1)
                    try:
                        estimate = compiler.inspect(kernel, schedule=direct, backend=report['backend'], target=target)
                    except (ValueError, NotImplementedError) as error:
                        row.update(status='unsupported', reason=str(error))
                    else:
                        row.update(estimate=estimate.to_dict(),
                            status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped')
                    rows.append(row)
                    continue
                signature = _json([dict(kernel=s.kernel.to_dict(include_sources=False),
                    schedule=s.schedule.to_dict(), inputs=s.inputs, outputs=s.outputs) for s in composition.stages])
                if signature in identities:
                    continue
                identities.add(signature)
                row.update(estimate=estimate.to_dict(), stages=len(composition.stages),
                           status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped')
            rows.append(row)
            if row['status'] in ('eligible', 'workspace-skipped'):
                preparation = add_shared(composition, config)
                add_scratch(composition, config, preparation)
                from .composition_layout import _column_export_candidates
                rejected = []
                layout_sets = _column_export_candidates(composition, inputs, outputs, rejections=rejected,
                                                        compiler=compiler, alternatives=True)
                if rejected:
                    layout_rejections.append(dict(configuration=config.to_dict(), rejected=rejected,
                                                  retained=sorted({i for layout in layout_sets for i in layout})))
                for layouts in layout_sets:
                    layout_config = TuningConfig(matrix, report['backend'],
                        ExpressionPartition(vector, boundaries, column_major=layouts))
                    layout_row = dict(configuration=layout_config.to_dict())
                    try:
                        layout_plan = _composition_plan(layout_config, compiler, canonical, target, pool)
                        estimate = layout_plan.compilation_estimate
                    except (ValueError, NotImplementedError) as error:
                        layout_row.update(status='unsupported', reason=str(error))
                    else:
                        layout_row.update(estimate=estimate.to_dict(), stages=len(layout_plan.stages),
                            status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped')
                    rows.append(layout_row)
                    if layout_row['status'] in ('eligible', 'workspace-skipped'):
                        preparation = add_shared(layout_plan, layout_config)
                        add_scratch(layout_plan, layout_config, preparation)
    # Put a partition alternative beside the first eligible direct candidate so
    # a bounded search sees both execution strategies before parallel variants.
    selected_scratch = _select_scratch_alternatives(scratch_rows)
    selected_windows = _select_scratch_alternatives(window_rows, limit=2)
    # Keep the established non-pipelined families and add at most one complete
    # pipeline/preparation/placement choice per output-layout family.
    selected_pipelines = _select_scratch_alternatives(pipeline_rows, limit=2,
                                                     separate_preparation=False)
    # Small search budgets should see all retained joint families, not only the
    # first ordinary-layout family. Keep the first original alternative ahead.
    position = next((i+1 for i, row in enumerate(rows) if row['status'] == 'eligible'), 0)
    rows[position:position] = (*selected_scratch, *selected_windows, *selected_pipelines)
    previous = report['candidates']
    position = next((i+1 for i, row in enumerate(previous) if row['status'] == 'eligible'), len(previous))
    report['candidates'] = previous[:position] + rows + previous[position:]
    report['expression_partitions'] = dict(version=12, workers=len(pool.cpus), candidates=len(rows),
                                         storage_placement='interference-compaction',
                                         layouts=dict(version=1, max_per_partition=2,
                                             propagation='private-column-guards'),
                                         pipeline_placements=dict(version=1, max_candidates=2,
                                             candidates=len(selected_pipelines), considered=len(pipeline_rows),
                                             selection='lower-total-workspace-per-layout-family'),
                                         preparation_windows=dict(version=1, max_candidates=2,
                                             candidates=len(selected_windows), considered=len(window_rows),
                                             selection='lower-total-workspace-per-layout-family'),
                                         scratch_placements=dict(version=2, max_candidates=4,
                                             candidates=len(selected_scratch), considered=len(scratch_rows),
                                             selection='workspace-feasible-layout-preparation-families'),
                                         pipeline_families=sum(p for _, p in families),
                                         direct_rewrites=rewrites, layout_rejections=layout_rejections)
    return SchedulePlan(report)


def tune_auto(kernel, inputs, *, compiler, reference, rtol, atol, environment,
              backend='llvm', pool=None, target=None, bf16_mode='strict',
              output_layout='contiguous', workspace_limit=1 << 30, database=None,
              task_waves=None, search_space='basic', preparation_splits=(1,), za_export_rows=(1,),
              selection_blocks=(), **options):
    """Discover configurations, then use ordinary correctness-checked tuning.

    A supplied pool sets the maximum thread budget. Serial alternatives remain;
    matrix searches compare bounded joint worker/layout/preparation choices.
    Confirmation against the first eligible serial path is enabled by default.
    The returned TuningResult supports the normal save/restore/AOT workflow.
    Discovery is preparation-only and never runs on the selected call path.
    An explicit TuningDatabase enables exact-context reuse with numerical checks.
    Cache hits still perform discovery, but do not repeat the timing search.
    With an explicit pool, matrix expressions also compare a bounded set of
    legal SME/SVE partitions. BF16 SME products still require explicit
    sme-standard consent. The complete graph is timed, including packing.
    """
    if not isinstance(environment, dict) or not environment or _PLAN_KEY in environment:
        raise ValueError('supply a nonempty environment without the reserved discovery key')
    if database is not None and (not isinstance(database, TuningDatabase) or
                                 database._format != TuningDatabase._format):
        raise TypeError('an explicit TuningDatabase is required')
    forbidden = {'configurations', 'proposer', 'threads'} & set(options)
    if forbidden: raise ValueError('automatic search options conflict: ' + ', '.join(sorted(forbidden)))
    concrete, configs, discovered = _discover_auto(kernel, inputs, compiler=compiler, pool=pool,
        target=target, backend=backend, bf16_mode=bf16_mode, output_layout=output_layout,
        workspace_limit=workspace_limit, task_waves=task_waves, search_space=search_space,
        preparation_splits=preparation_splits, za_export_rows=za_export_rows,
        selection_blocks=selection_blocks, outputs=options.get('outputs'))
    options.setdefault('policy', ConfirmationPolicy(reference_index=0))
    tuner = tune if database is None else tune_cached
    cache = {} if database is None else {'database': database}
    return tuner(concrete, inputs, configs, compiler=compiler, reference=reference,
        rtol=rtol, atol=atol, environment={**environment, _PLAN_KEY: discovered},
        pool=pool, target=target, workspace_limit=workspace_limit, **cache, **options)


def _discover_auto(kernel, inputs, *, compiler, pool=None, target=None, backend='llvm',
                   bf16_mode='strict', output_layout='contiguous', workspace_limit=1 << 30,
                   task_waves=None, search_space='basic', preparation_splits=(1,),
                   za_export_rows=(1,), selection_blocks=(), outputs=None):
    """One discovery implementation shared by ordinary and isolated searches."""
    concrete = kernel.bind(inputs)
    target = target or Target.host()
    plan = plan_schedules(concrete, compiler=compiler, target=target, backend=backend,
        threads=len(pool.cpus) if pool is not None else 1, bf16_mode=bf16_mode,
        output_layout=output_layout, workspace_limit=workspace_limit, task_waves=task_waves,
        search_space=search_space, preparation_splits=preparation_splits, za_export_rows=za_export_rows,
        selection_blocks=selection_blocks)
    plan = _composition_alternatives(plan, concrete, compiler, target, pool, inputs, outputs)
    configs = plan.configurations
    if not configs:
        reasons = '; '.join(row.get('reason', row['status']) for row in plan.report['candidates'])
        raise NotImplementedError('no eligible schedule: ' + reasons)
    return concrete, configs, plan.report
