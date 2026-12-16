"""Bounded-tensor-storage attention assembled from generated SME/SVE kernels."""

from dataclasses import dataclass, replace
from itertools import product
import math

import numpy as np

from aks.ir import Kernel, as_tensor, input_tensor, select
from aks.schedule import Schedule
from aks.types import DType
from .attention_wiring import _forward_wiring, _forward_regions


def _shape(value):
    value = tuple(value)
    if len(value) < 2 or any(type(n) is not int or n < 0 or n > 2147483647 for n in value):
        raise ValueError('attention shapes require concrete nonnegative INT32 extents and rank >= 2')
    return value


def _kernel(kind, m, n, d, dv, dtype, scale, masked, causal, first, last):
    name = f'attention_{kind}_{m}_{n}_{int(first)}_{int(last)}'
    if kind == 'score':
        q, k = input_tensor('q', (m, d), dtype), input_tensor('k', (n, d), dtype)
        return Kernel(name, (q @ k.T) * scale)
    if kind == 'value':
        return Kernel(name, input_tensor('v', (n, dv), dtype).cast('f32'))
    if kind == 'empty':
        neg_inf = input_tensor('neg_inf', ())
        return Kernel(name, (as_tensor(0, 'f32').broadcast_to((m, dv)), neg_inf.broadcast_to((m, 1))))
    if kind in {'normalize', 'score_normalize'}:
        scores = (input_tensor('q', (m, d), dtype) @ input_tensor('k', (n, d), dtype).T) * scale \
            if kind == 'score_normalize' else input_tensor('scores', (m, n))
        neg_inf = input_tensor('neg_inf', ())
        active = input_tensor('mask', (m, n), 'bool') if masked else as_tensor(True, 'bool')
        if causal:
            rows = input_tensor('rows', (m, 1), 'i32')
            columns = input_tensor('columns', (1, n), 'i32')
            active = active & ~(rows < columns)
        scores = select(active, scores, neg_inf) if masked or causal else scores
        maximum = scores.max(1, keepdims=True)
        if not first:
            previous_m = input_tensor('previous_m', (m, 1))
            previous_l = input_tensor('previous_l', (m, 1))
            previous_nan = ~((previous_m > neg_inf) | (previous_m < -neg_inf))
            maximum = select(previous_nan, previous_m, select(previous_m > maximum, previous_m, maximum))
        # Empty-support rows use a zero shift, so exp(-inf) is zero, not NaN.
        shift = select(maximum > neg_inf, maximum, 0)
        probability = (scores - shift).exp()
        denominator = probability.sum(1, keepdims=True)
        alpha = None
        if not first:
            alpha = (previous_m - shift).exp()
            denominator = denominator + previous_l * alpha
        outputs = [probability, maximum, denominator]
        if alpha is not None: outputs.append(alpha)
        if last: outputs.append(maximum + denominator.log())
        return Kernel(name, outputs)
    if kind == 'accumulate':
        probability = input_tensor('probability', (m, n))
        value = input_tensor('value', (n, dv))
        output = probability @ value
        if not first:
            previous_o = input_tensor('previous_o', (m, dv))
            alpha = input_tensor('alpha', (m, 1))
            output = output + previous_o * alpha
        if last:
            denominator = input_tensor('denominator', (m, 1))
            output = output / select(denominator > 0, denominator, 1)
        return Kernel(name, output)
    raise ValueError('unknown attention stage')


@dataclass(frozen=True)
class AttentionKernel:
    key: tuple
    kernel: Kernel
    schedule: Schedule
    estimate: object


@dataclass(frozen=True)
class AttentionPlan:
    query_shape: tuple
    key_shape: tuple
    value_shape: tuple
    batch_shape: tuple
    dtype: DType
    tile: tuple
    scale: float
    masked: bool
    causal: bool
    backend: str
    target: object
    workers: int
    kernels: tuple
    parallelism: str = 'tiles'
    separated_kernels: tuple = ()
    _default_score_schedule: Schedule | None = None

    def fused_score(self, m, n, first, last):
        return any(s.key == ('score_normalize', m, n, first, last) for s in self.kernels)

    @property
    def output_shape(self): return (*self.batch_shape, self.query_shape[-2], self.value_shape[-1])

    @property
    def lse_shape(self): return (*self.batch_shape, self.query_shape[-2])

    def tiles(self):
        m, n = self.query_shape[-2], self.key_shape[-2]
        for batch in product(*(range(size) for size in self.batch_shape)):
            for row in range(0, m, self.tile[0]):
                for column in range(0, max(1, n), self.tile[1]):
                    yield batch, row, column, min(self.tile[0], m-row), min(self.tile[1], n-column), column == 0, column+self.tile[1] >= n

    def kinds(self, n):
        if n == 0: return ('empty',)
        return ('score', 'normalize', 'accumulate') if self.dtype == DType.F32 else ('score', 'value', 'normalize', 'accumulate')

    @property
    def buffer_specs(self):
        m = min(self.tile[0], self.query_shape[-2])
        n = min(self.tile[1], self.key_shape[-2])
        dv = self.value_shape[-1]
        specs = [('scores', (m, n), 'f4'), ('probability', (m, n), 'f4'),
                 ('m0', (m, 1), 'f4'), ('m1', (m, 1), 'f4'),
                 ('l0', (m, 1), 'f4'), ('l1', (m, 1), 'f4'), ('alpha', (m, 1), 'f4'),
                 ('o0', (m, dv), 'f4'), ('o1', (m, dv), 'f4'), ('neg_inf', (), 'f4')]
        if self.dtype != DType.F32: specs.append(('value', (n, dv), 'f4'))
        if self.separated_kernels and not any(s.key[0] == 'score' for s in self.kernels):
            specs = [s for s in specs if s[0] != 'scores']
        if self.causal:
            specs.extend((('rows', (self.query_shape[-2],), 'i4'), ('columns', (self.key_shape[-2],), 'i4')))
        return tuple(specs)

    @property
    def buffer_layout(self):
        from aks.runtime import workspace_layout
        return workspace_layout(math.prod(shape)*np.dtype(dtype).itemsize for _, shape, dtype in self.buffer_specs)

    @property
    def scratch_bytes(self): return max((k.estimate.workspace_bytes for k in self.kernels), default=0)

    @property
    def member_workspace_bytes(self): return (self.buffer_layout[1] + self.scratch_bytes + 7)//8*8

    @property
    def region_count(self): return max(1, min(self.workers, (self.query_shape[-2]+self.tile[0]-1)//self.tile[0]))

    @property
    def workspace_bytes(self):
        return self.member_workspace_bytes * (self.region_count if self.parallelism == 'regions' else 1)

    @property
    def call_count(self):
        batches = math.prod(self.batch_shape)
        rows = (self.query_shape[-2]+self.tile[0]-1)//self.tile[0]
        columns = max(1, (self.key_shape[-2]+self.tile[1]-1)//self.tile[1])
        calls = rows * columns * len(self.kinds(self.key_shape[-2]))
        for spec in self.kernels:
            kind, m, _, first, last = spec.key
            if kind == 'score_normalize':
                row_count = self.query_shape[-2] // self.tile[0] if m == self.tile[0] else 1
                column_count = 1 if first or last else columns - 2
                calls -= row_count * column_count
        return batches * calls

    def build(self, compiler, *, pool, workspace_limit=None):
        return CompiledAttention(self, _build_kernels(self, compiler, pool, workspace_limit), pool)


def _build_kernels(plan, compiler, pool, workspace_limit):
    from aks.pool import NativePool
    if not isinstance(pool, NativePool): raise TypeError('attention requires a NativePool')
    if len(pool.cpus) != plan.workers: raise ValueError('attention worker budget differs from pool')
    if workspace_limit is not None:
        if type(workspace_limit) is not int or workspace_limit < 0:
            raise ValueError('attention workspace_limit must be nonnegative')
        if plan.workspace_bytes > workspace_limit: raise ValueError('attention workspace exceeds workspace_limit')
    children = {}
    with pool._borrow():
        for spec in plan.kernels:
            current = compiler.inspect(spec.kernel, schedule=spec.schedule, backend=plan.backend, target=plan.target)
            if current != spec.estimate: raise ValueError('attention compilation differs from inspection')
            child = compiler.build(spec.kernel, schedule=spec.schedule, backend=plan.backend, target=plan.target,
                                   **({'pool': pool} if spec.schedule.threads > 1 else {}))
            child._check_target(pool.target)
            if child.workspace_bytes != spec.estimate.workspace_bytes:
                raise ValueError('attention workspace differs from inspection')
            children[spec.key] = child
    return children


def plan_attention(query_shape, key_shape, value_shape, *, compiler, target, dtype='f32',
                   tile=(64, 64), scale=None, masked=False, causal=False, workers=1,
                   backend='llvm', matrix_schedule=None, accumulation_schedule=None, vector_schedule=None,
                   parallelism='tiles'):
    """Plan online-softmax forward attention with FP32 outputs and saved logsumexp.

    Mask semantics: True participates. Causality is top-left aligned. No
    dropout. Non-FP32 values are explicitly converted to FP32 before P @ V;
    Q @ K follows the caller's matrix precision contract.
    """
    q, k, v = map(_shape, (query_shape, key_shape, value_shape))
    if q[-1] != k[-1] or k[-2] != v[-2]: raise ValueError('attention matrix dimensions differ')
    batch = np.broadcast_shapes(q[:-2], k[:-2], v[:-2])
    dtype = DType(dtype)
    if dtype not in {DType.F32, DType.F16, DType.BF16}: raise ValueError('attention supports FP32, FP16 or BF16 inputs')
    tile = tuple(tile)
    if len(tile) != 2 or any(type(n) is not int or n < 1 for n in tile):
        raise ValueError('attention tile requires positive query/key sizes')
    if type(masked) is not bool or type(causal) is not bool: raise TypeError('attention mask options must be boolean')
    if type(workers) is not int or workers < 1: raise ValueError('attention workers must be positive')
    if parallelism not in ('tiles', 'regions'): raise ValueError('attention parallelism must be tiles or regions')
    if backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
    if scale is None:
        if q[-1] == 0: raise ValueError('zero head dimension requires an explicit scale')
        scale = 1 / math.sqrt(q[-1])
    if (type(scale) not in (int, float) or not math.isfinite(scale) or abs(scale) > np.finfo('f4').max or
            (scale != 0 and abs(scale) < 2**-149)):
        raise ValueError('attention scale must be finite and representable in FP32')
    feature = {DType.F32: 'sme-f32f32', DType.F16: 'sme-f16f32', DType.BF16: 'sme-b16f32'}[dtype]
    target.require('sve', 'sve2', 'sme', 'sme-f32f32', feature)
    if target.sve_bits is None or target.sme_bits is None:
        raise ValueError('attention requires verified SME and SVE lengths')
    lanes = target.sme_bits // 32
    inner_workers = workers if parallelism == 'tiles' else 1
    default_matrix = Schedule(matrix_engine='sme', tile=(lanes, lanes*2, 32),
        threads=inner_workers, task_rows=lanes if inner_workers > 1 else 0, output_layout='strided')
    default_score = default_matrix if matrix_schedule is None else None
    matrix_schedule = matrix_schedule or default_matrix
    accumulation_schedule = accumulation_schedule or default_matrix
    vector_schedule = vector_schedule or Schedule(matrix_engine='sve', tile=(1, target.sve_bits//16, 1),
                                                  output_layout='strided', workspace_reuse=True)
    for schedule, engine in ((matrix_schedule, 'sme'), (accumulation_schedule, 'sme'), (vector_schedule, 'sve')):
        if (not isinstance(schedule, Schedule) or schedule.matrix_engine != engine or
                schedule.output_layout != 'strided' or schedule.math_mode != 'strict' or
                schedule.threads not in (1, inner_workers)):
            raise ValueError('attention schedules require strict math, strided outputs, correct engine and worker budget')
    expected_mode = 'sme-standard' if dtype == DType.BF16 else 'strict'
    if matrix_schedule.bf16_mode != expected_mode or accumulation_schedule.bf16_mode != 'strict':
        raise ValueError('BF16 score products require explicit sme-standard mode; FP32 accumulation requires strict mode')
    # Only shape variants are compiled; batch/query/key positions remain bindings.
    row_sizes = {min(tile[0], q[-2])} if q[-2] else set()
    if q[-2] % tile[0]: row_sizes.add(q[-2] % tile[0])
    columns = max(1, (k[-2]+tile[1]-1)//tile[1])
    column_variants = {(min(tile[1], k[-2]), True, columns == 1)}
    if columns > 1: column_variants.add((k[-2] % tile[1] or tile[1], False, True))
    if columns > 2: column_variants.add((tile[1], False, False))
    specs = []
    for m in sorted(row_sizes):
        for n, first, last in sorted(column_variants):
            kinds = ('empty',) if n == 0 else (('score', 'normalize', 'accumulate') if dtype == DType.F32
                                              else ('score', 'value', 'normalize', 'accumulate'))
            for kind in kinds:
                # Score/value do not depend on the recurrence position.
                flags = (first, last) if kind in {'normalize', 'accumulate'} else (False, False)
                key = kind, m, n, *flags
                if any(s.key == key for s in specs): continue
                kernel = _kernel(kind, m, n, q[-1], v[-1], dtype, float(scale), masked, causal, *flags)
                schedule = (matrix_schedule if kind == 'score' else accumulation_schedule
                            if kind == 'accumulate' else vector_schedule)
                estimate = compiler.inspect(kernel, schedule=schedule, target=target, backend=backend)
                specs.append(AttentionKernel(key, kernel, schedule, estimate))
    return AttentionPlan(q, k, v, batch, dtype, tile, float(scale), masked, causal, backend, target, workers,
                         tuple(specs), parallelism, _default_score_schedule=default_score)


def _fuse_score_regions(plan, compiler, *, widen_default=False):
    """Construct an inspected candidate; legality alone does not select it.

    Keep original specifications for exact backward score recomputation and
    paired comparison. The candidate reuses generic SME row lowering and the
    same normalization expression as the separated implementation.
    """
    if plan.separated_kernels:
        return plan
    scores = {s.key[1:3]: s for s in plan.kernels if s.key[0] == 'score'}
    if widen_default and (plan._default_score_schedule is None or
                          any(s.schedule != plan._default_score_schedule for s in scores.values())):
        return plan
    fused = {}
    widened = False
    for spec in plan.kernels:
        kind, m, n, first, last = spec.key
        if kind != 'normalize':
            continue
        score = scores[m, n]
        schedule = score.schedule
        if n > schedule.tile[1]:
            if not widen_default:
                continue
            lanes = plan.target.sme_bits // 32
            width = (n + lanes - 1) // lanes * lanes
            # Only column geometry changes; four FP32 ZA tiles bound the search.
            if (schedule.tile[0] // lanes) * (width // lanes) > 4:
                continue
            schedule = replace(schedule, tile=(schedule.tile[0], width, schedule.tile[2]))
        kernel = _kernel('score_normalize', m, n, plan.query_shape[-1], plan.value_shape[-1],
                         plan.dtype, plan.scale, plan.masked, plan.causal, first, last)
        try:
            estimate = compiler.inspect(kernel, schedule=schedule, target=plan.target, backend=plan.backend)
        except (ValueError, NotImplementedError):
            continue
        key = ('score_normalize', m, n, first, last)
        fused[spec.key] = AttentionKernel(key, kernel, schedule, estimate)
        widened |= schedule != score.schedule
    if not fused or (widen_default and not widened):
        return plan
    required_scores = {s.key[1:3] for s in plan.kernels if s.key[0] == 'normalize' and s.key not in fused}
    specs = tuple(fused.get(s.key, s) for s in plan.kernels
                  if s.key[0] != 'score' or s.key[1:3] in required_scores)
    return replace(plan, kernels=specs, separated_kernels=plan.kernels)


@dataclass(frozen=True)
class CompiledAttention:
    plan: AttentionPlan
    children: dict
    pool: object

    @property
    def workspace_bytes(self): return self.plan.workspace_bytes

    def prepare(self, q, k, v, *, mask=None, outputs=None, workspace=None,
                policy='auto', buffer_checks='python', dispatch='ctypes', execution=None, _row_range=None):
        from aks.graph import _overlap
        from aks.output_layout import validate_output_view
        from aks.parallel import ParallelExecutable
        from aks.composition import PreparedComposition
        from .attention_loop import TileLoops
        plan = self.plan
        if execution is None: execution = 'regions' if plan.parallelism == 'regions' else 'graph'
        if execution not in ('graph', 'loop', 'regions'): raise ValueError('attention execution must be graph, loop or regions')
        if _row_range is not None and execution != 'loop': raise ValueError('row range requires loop execution')
        if execution in ('loop', 'regions') and policy != 'auto':
            raise ValueError('compact attention preserves member policies; use policy=auto')
        if execution == 'regions' and plan.parallelism != 'regions':
            raise ValueError('region execution requires a regions attention plan')
        loops = TileLoops(plan) if execution == 'loop' else None
        for array, shape in zip((q, k, v), (plan.query_shape, plan.key_shape, plan.value_shape)):
            if type(array) is not np.ndarray or array.shape != shape or array.dtype != np.dtype(plan.dtype.numpy_name):
                raise ValueError('attention input shape or dtype differs from plan')
            if not array.flags.aligned or any(s % array.itemsize for s in array.strides):
                raise ValueError('attention inputs must have aligned element strides')
        inputs = [q, k, v]
        if plan.masked:
            if type(mask) is not np.ndarray or mask.dtype != np.dtype('bool'):
                raise ValueError('attention mask must be a boolean array')
            inputs.append(mask)
            mask_view = np.broadcast_to(mask, (*plan.batch_shape, plan.query_shape[-2], plan.key_shape[-2]))
        elif mask is not None:
            raise ValueError('attention plan does not accept a mask')
        outputs = ((np.empty(plan.output_shape, 'f4'), np.empty(plan.lse_shape, 'f4'))
                   if outputs is None else tuple(outputs))
        if len(outputs) != 2: raise ValueError('attention returns output and logsumexp')
        for array, shape in zip(outputs, (plan.output_shape, plan.lse_shape)):
            if type(array) is not np.ndarray or array.shape != shape or array.dtype != np.dtype('f4'):
                raise ValueError('attention output shape or dtype mismatch')
            validate_output_view(array)
            if any(_overlap(array, a) for a in inputs): raise ValueError('attention outputs must not overlap inputs')
        if _overlap(*outputs): raise ValueError('attention outputs must not overlap')
        required_workspace = plan.member_workspace_bytes if _row_range is not None else self.workspace_bytes
        if workspace is None: workspace = np.empty((required_workspace+7)//8, 'u8').view('u1')
        if (type(workspace) is not np.ndarray or workspace.dtype != np.dtype('u1') or
                not workspace.flags.c_contiguous or not workspace.flags.writeable or
                workspace.ctypes.data % 8 or workspace.nbytes < required_workspace):
            raise ValueError('attention workspace must be writable contiguous 8-byte-aligned uint8 storage')
        if any(_overlap(workspace, a) for a in (*inputs, *outputs)):
            raise ValueError('attention workspace must not overlap tensors')
        storage = workspace.reshape(-1)
        if execution == 'regions':
            regions = []
            for index, (begin, end) in enumerate(_forward_regions(plan)):
                start = index*plan.member_workspace_bytes
                region = self.prepare(q, k, v, mask=mask, outputs=outputs,
                    workspace=storage[start:start+plan.member_workspace_bytes], execution='loop',
                    _row_range=(begin, end), buffer_checks=buffer_checks)
                regions.append(region.graph)
            graph = self.pool.prepare_regions(regions, buffer_checks=buffer_checks, dispatch=dispatch)
            graph._retain_buffer_metadata((workspace, *inputs, *outputs))
            return PreparedComposition(graph, outputs)
        offsets, size = plan.buffer_layout
        buffers = {name: np.ndarray(shape, dtype=dtype, buffer=storage, offset=offset)
                   for (name, shape, dtype), offset in zip(plan.buffer_specs, offsets)}
        buffers['neg_inf'][...] = -np.inf
        if plan.causal:
            buffers['rows'][...] = np.arange(plan.query_shape[-2], dtype='i4')
            buffers['columns'][...] = np.arange(plan.key_shape[-2], dtype='i4')
        scratch = storage[size:size+plan.scratch_bytes]
        calls = []

        def append(kind, m, n, first, last, values, destinations):
            flags = (first, last) if kind in {'normalize', 'score_normalize', 'accumulate'} else (False, False)
            child = self.children[(kind, m, n, *flags)]
            values = {node.attr('name'): values[node.attr('name')] for node in child.kernel.inputs}
            prepare = child.prepare_launch if type(child) is ParallelExecutable else child.prepare
            call = prepare(**values, outputs=destinations, workspace=scratch[:child.workspace_bytes])
            if loops is None: calls.append(call)
            else: loops.append(call)

        def external(view, source, **kwargs):
            return view if loops is None else loops.external(view, source, **kwargs)

        with self.pool._borrow():
            wiring_inputs = dict(q=q, k=k, v=v)
            if plan.masked: wiring_inputs.update(mask=mask, mask_view=mask_view)
            emit = _forward_wiring(plan, wiring_inputs, outputs, buffers, append, external)
            # Reused storage makes this an ordered tile program, including zero-sized cases.
            if loops is None:
                for tile in plan.tiles(): emit(*tile)
                graph = self.pool.prepare_graph(calls, dependencies=tuple((i-1, i) for i in range(1, len(calls))),
                    policy=policy, buffer_checks=buffer_checks, dispatch=dispatch)
            else:
                graph = self.pool.prepare_loop(loops.forward_tiles(emit, _row_range), buffer_checks=buffer_checks, dispatch=dispatch)
            graph._retain_buffer_metadata((workspace, *inputs, *outputs))
        return PreparedComposition(graph, outputs)
