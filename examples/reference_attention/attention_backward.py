"""Tiled attention derivatives with probability recomputation and broadcast reduction."""

from dataclasses import dataclass, replace
import math

import numpy as np

from .attention import AttentionPlan, AttentionKernel, _build_kernels
from aks.ir import Kernel, as_tensor, input_tensor, select
from aks.schedule import Schedule
from aks.types import DType
from .attention_wiring import _backward_wiring, _backward_regions


def _kernel(kind, m, n, plan):
    d, dv = plan.query_shape[-1], plan.value_shape[-1]
    name = f'attention_backward_{kind}_{m}_{n}'
    if kind in {'zeroq', 'zerok', 'zerov'}:
        zero = as_tensor(0, 'f32')
        shape = {'zeroq': plan.query_shape, 'zerok': plan.key_shape, 'zerov': plan.value_shape}[kind]
        return Kernel(name, zero.broadcast_to(shape))
    if kind in {'zeroqt', 'zerokt', 'zerovt'}:
        shape = (m, d) if kind == 'zeroqt' else (n, dv if kind == 'zerovt' else d)
        return Kernel(name, as_tensor(0, 'f32').broadcast_to(shape))
    if kind in {'query', 'key', 'value'}:
        shape = (m, d) if kind == 'query' else (n, dv if kind == 'value' else d)
        return Kernel(name, input_tensor('x', shape, plan.dtype).cast('f32'))
    if kind == 'delta':
        output, gradient = input_tensor('output', (m, dv)), input_tensor('gradient', (m, dv))
        return Kernel(name, (output * gradient).sum(1, keepdims=True))
    if kind == 'dp':
        gradient, value = input_tensor('gradient', (m, dv)), input_tensor('value', (n, dv))
        return Kernel(name, gradient @ value.T)
    if kind in {'probability', 'score_probability'}:
        scores = ((input_tensor('q', (m, d), plan.dtype) @ input_tensor('k', (n, d), plan.dtype).T) * plan.scale
                  if kind == 'score_probability' else input_tensor('scores', (m, n)))
        dp = input_tensor('dp', (m, n))
        lse, delta = input_tensor('lse', (m, 1)), input_tensor('delta', (m, 1))
        neg_inf = input_tensor('neg_inf', ())
        active = input_tensor('mask', (m, n), 'bool') if plan.masked else as_tensor(True, 'bool')
        if plan.causal:
            active = active & ~(input_tensor('rows', (m, 1), 'i32') < input_tensor('columns', (1, n), 'i32'))
        # -inf LSE denotes an empty-support row. NaN LSE is not suppressed.
        empty = ~(lse > neg_inf) & (lse < -neg_inf)
        shift = select(empty, 0, lse)
        probability = select(active & ~empty, (scores-shift).exp(), 0)
        ds = probability * (dp-delta) * plan.scale
        return Kernel(name, (probability, ds))
    if kind == 'dq':
        ds, key = input_tensor('ds', (m, n)), input_tensor('key', (n, d))
        return Kernel(name, ds @ key)
    if kind == 'dk':
        ds, query = input_tensor('ds', (m, n)), input_tensor('query', (m, d))
        return Kernel(name, ds.T @ query)
    if kind == 'dv':
        probability, gradient = input_tensor('probability', (m, n)), input_tensor('gradient', (m, dv))
        return Kernel(name, probability.T @ gradient)
    if kind in {'addq', 'addk', 'addv'}:
        shape = (m, d) if kind == 'addq' else (n, dv if kind == 'addv' else d)
        current, partial = input_tensor('current', shape), input_tensor('partial', shape)
        return Kernel(name, current + partial)
    raise ValueError('unknown attention backward stage')


@dataclass(frozen=True)
class AttentionBackwardPlan:
    forward: AttentionPlan
    kernels: tuple
    separated_kernels: tuple = ()

    def fused_score(self, m, n):
        return any(s.key == ('score_probability', m, n) for s in self.kernels)

    @property
    def target(self): return self.forward.target

    @property
    def backend(self): return self.forward.backend

    @property
    def workers(self): return self.forward.workers

    @property
    def buffer_specs(self):
        p = self.forward
        m, n = min(p.tile[0], p.query_shape[-2]), min(p.tile[1], p.key_shape[-2])
        d, dv = p.query_shape[-1], p.value_shape[-1]
        specs = [(name, (m, n), 'f4') for name in ('scores', 'dp', 'probability', 'ds')]
        if self.separated_kernels and not any(s.key[0] == 'score' for s in self.kernels):
            specs = [s for s in specs if s[0] != 'scores']
        specs.extend((('delta', (m, 1), 'f4'), ('partial', (max(m, n), max(d, dv)), 'f4'), ('neg_inf', (), 'f4')))
        if p.dtype != DType.F32:
            specs.extend((('query', (m, d), 'f4'), ('key', (n, d), 'f4'), ('value', (n, dv), 'f4')))
        if p.causal:
            specs.extend((('rows', (p.query_shape[-2],), 'i4'), ('columns', (p.key_shape[-2],), 'i4')))
        return tuple(specs)

    @property
    def buffer_layout(self):
        from aks.runtime import workspace_layout
        return workspace_layout(math.prod(shape)*np.dtype(dtype).itemsize for _, shape, dtype in self.buffer_specs)

    @property
    def scratch_bytes(self): return max((s.estimate.workspace_bytes for s in self.kernels), default=0)

    @property
    def member_workspace_bytes(self): return (self.buffer_layout[1] + self.scratch_bytes + 7)//8*8

    @property
    def region_counts(self):
        p = self.forward
        return tuple(max(1, min(p.workers, (size+tile-1)//tile)) for size, tile in
                     ((p.query_shape[-2], p.tile[0]), (p.key_shape[-2], p.tile[1])))

    @property
    def workspace_bytes(self):
        return self.member_workspace_bytes * (sum(self.region_counts) if self.forward.parallelism == 'regions' else 1)

    @property
    def call_count(self):
        p = self.forward
        rows = math.prod(p.batch_shape) * ((p.query_shape[-2]+p.tile[0]-1)//p.tile[0])
        columns = (p.key_shape[-2]+p.tile[1]-1)//p.tile[1]
        half = p.dtype != DType.F32
        saved = 0
        for spec in self.kernels:
            if spec.key[0] == 'score_probability':
                _, m, n = spec.key
                rm = p.query_shape[-2] // p.tile[0] if m == p.tile[0] else 1
                cn = p.key_shape[-2] // p.tile[1] if n == p.tile[1] else 1
                saved += math.prod(p.batch_shape) * rm * cn
        return 3 + (rows*((1+half)+columns*(9+2*half)) if columns else 0) - saved

    def build(self, compiler, *, pool, workspace_limit=None):
        return CompiledAttentionBackward(self, _build_kernels(self, compiler, pool, workspace_limit), pool)


def plan_attention_backward(forward, *, compiler, matrix_schedule=None, vector_schedule=None):
    """Derivative of scaled masked attention; FP32 gradients match original shapes.

    The score recomputation uses the forward plan's exact kernels/schedules.
    Gradient products use FP32 even when the original inputs were half types.
    This is an explicit backward operator, not automatic differentiation.
    """
    from .attention_loop import TileLoops
    if not isinstance(forward, AttentionPlan): raise TypeError('backward requires an AttentionPlan')
    p, lanes = forward, forward.target.sme_bits // 32
    forward_specs = p.separated_kernels or p.kernels
    inner_workers = p.workers if p.parallelism == 'tiles' else 1
    matrix_schedule = matrix_schedule or next((s.schedule for s in p.kernels if s.key[0] == 'accumulate'),
        Schedule(matrix_engine='sme', tile=(lanes, lanes*2, 32), threads=inner_workers,
                 task_rows=lanes if inner_workers > 1 else 0, output_layout='strided'))
    vector_schedule = vector_schedule or next((s.schedule for s in forward_specs if s.key[0] in {'normalize', 'empty'}),
        Schedule(matrix_engine='sve', tile=(1, p.target.sve_bits//16, 1), output_layout='strided', workspace_reuse=True))
    for schedule, engine in ((matrix_schedule, 'sme'), (vector_schedule, 'sve')):
        if (not isinstance(schedule, Schedule) or schedule.matrix_engine != engine or schedule.math_mode != 'strict' or
                schedule.output_layout != 'strided' or schedule.bf16_mode != 'strict' or
                schedule.threads not in (1, p.workers if p.parallelism == 'tiles' else 1)):
            raise ValueError('backward schedules require strict FP32, strided outputs and the matching engine/worker budget')
    specs, seen = [], set()

    def add(kind, m, n):
        key = kind, m, n
        if key in seen: return
        seen.add(key)
        kernel = _kernel(kind, m, n, p)
        schedule = matrix_schedule if kind in {'dp', 'dq', 'dk', 'dv'} else vector_schedule
        estimate = compiler.inspect(kernel, schedule=schedule, target=p.target, backend=p.backend)
        specs.append(AttentionKernel(key, kernel, schedule, estimate))

    # Zeroing is a generated stage, executed on every replay, not a Python fill.
    for kind in ('zeroq', 'zerok', 'zerov'): add(kind, 0, 0)
    if p.parallelism == 'regions':
        for count, start, m in TileLoops.groups(p.query_shape[-2], p.tile[0]):
            add('zeroqt', m, 0)
        for count, start, n in TileLoops.groups(p.key_shape[-2], p.tile[1]):
            add('zerokt', 0, n)
            add('zerovt', 0, n)
    for score in (s for s in forward_specs if s.key[0] == 'score'):
        _, m, n, _, _ = score.key
        specs.append(AttentionKernel(('score', m, n), score.kernel, score.schedule, score.estimate))
        add('delta', m, 0)
        if p.dtype != DType.F32:
            add('query', m, 0)
            add('key', 0, n)
            add('value', 0, n)
        for kind in ('dp', 'probability', 'dq', 'dk', 'dv'): add(kind, m, n)
        add('addq', m, 0)
        add('addk', 0, n)
        add('addv', 0, n)
    return AttentionBackwardPlan(p, tuple(specs))


def _fuse_backward_scores(plan, compiler):
    """Inspect generic multi-output epilogues, preserving score schedules."""
    if plan.separated_kernels:
        return plan
    scores = {s.key[1:]: s for s in plan.kernels if s.key[0] == 'score'}
    fused = {}
    for spec in plan.kernels:
        if spec.key[0] != 'probability': continue
        _, m, n = spec.key
        score = scores[m, n]
        kernel = _kernel('score_probability', m, n, plan.forward)
        try:
            estimate = compiler.inspect(kernel, schedule=score.schedule, target=plan.target, backend=plan.backend)
        except (ValueError, NotImplementedError):
            continue
        fused[m, n] = AttentionKernel(('score_probability', m, n), kernel, score.schedule, estimate)
    if not fused: return plan
    specs = tuple(fused[s.key[1:]] if s.key[0] == 'probability' and s.key[1:] in fused else s
                  for s in plan.kernels if s.key[0] != 'score' or s.key[1:] not in fused)
    return replace(plan, kernels=specs, separated_kernels=plan.kernels)


@dataclass(frozen=True)
class CompiledAttentionBackward:
    plan: AttentionBackwardPlan
    children: dict
    pool: object

    @property
    def workspace_bytes(self): return self.plan.workspace_bytes

    def prepare(self, q, k, v, output, logsumexp, gradient, *, mask=None, outputs=None, workspace=None,
                policy='auto', buffer_checks='python', dispatch='ctypes', execution=None, _owned=None, _limits=None):
        from aks.composition import PreparedComposition
        from aks.graph import _overlap
        from aks.output_layout import validate_output_view
        from aks.parallel import ParallelExecutable
        from .attention_loop import TileLoops
        plan, p = self.plan, self.plan.forward
        if execution is None: execution = 'regions' if p.parallelism == 'regions' else 'graph'
        if execution not in ('graph', 'loop', 'regions'): raise ValueError('backward execution must be graph, loop or regions')
        if _owned is not None and (execution != 'loop' or _owned not in ('q', 'kv')):
            raise ValueError('owned backward must be a query or key/value loop')
        if execution == 'regions' and p.parallelism != 'regions':
            raise ValueError('region execution requires a regions forward plan')
        if execution in ('loop', 'regions') and policy != 'auto':
            raise ValueError('compact backward preserves member policies; use policy=auto')
        loops = TileLoops(p) if execution == 'loop' else None
        inputs = [q, k, v, output, logsumexp, gradient]
        contracts = ((p.query_shape, p.dtype.numpy_name), (p.key_shape, p.dtype.numpy_name),
                     (p.value_shape, p.dtype.numpy_name), (p.output_shape, 'f4'), (p.lse_shape, 'f4'), (p.output_shape, 'f4'))
        for array, (shape, dtype) in zip(inputs, contracts):
            if type(array) is not np.ndarray or array.shape != shape or array.dtype != np.dtype(dtype):
                raise ValueError('attention backward input/saved state shape or dtype differs from plan')
            if not array.flags.aligned or any(s % array.itemsize for s in array.strides):
                raise ValueError('attention backward inputs require aligned element strides')
        if p.masked:
            if type(mask) is not np.ndarray or mask.dtype != np.dtype('bool'):
                raise ValueError('attention backward requires a boolean mask')
            inputs.append(mask)
            mask_view = np.broadcast_to(mask, (*p.batch_shape, p.query_shape[-2], p.key_shape[-2]))
        elif mask is not None:
            raise ValueError('attention backward plan does not accept a mask')
        shapes = p.query_shape, p.key_shape, p.value_shape
        outputs = tuple(np.empty(s, 'f4') for s in shapes) if outputs is None else tuple(outputs)
        if len(outputs) != 3: raise ValueError('attention backward returns dQuery, dKey, dValue')
        for i, (array, shape) in enumerate(zip(outputs, shapes)):
            if type(array) is not np.ndarray or array.shape != shape or array.dtype != np.dtype('f4'):
                raise ValueError('attention gradient shape or dtype mismatch')
            validate_output_view(array)
            if any(_overlap(array, a) for a in (*inputs, *outputs[:i])):
                raise ValueError('attention gradients must not overlap inputs, saved state or other gradients')
        required_workspace = plan.member_workspace_bytes if _owned is not None else plan.workspace_bytes
        if workspace is None: workspace = np.empty((required_workspace+7)//8, 'u8').view('u1')
        if (type(workspace) is not np.ndarray or workspace.dtype != np.dtype('u1') or not workspace.flags.writeable or
                not workspace.flags.c_contiguous or workspace.ctypes.data % 8 or workspace.nbytes < required_workspace):
            raise ValueError('backward workspace must be writable contiguous 8-byte-aligned uint8 storage')
        if any(_overlap(workspace, a) for a in (*inputs, *outputs)):
            raise ValueError('backward workspace must not overlap tensors')
        storage = workspace.reshape(-1)
        if execution == 'regions':
            regions = []
            for owned, limits in _backward_regions(plan):
                start = len(regions)*plan.member_workspace_bytes
                region = self.prepare(q, k, v, output, logsumexp, gradient, mask=mask, outputs=outputs,
                    workspace=storage[start:start+plan.member_workspace_bytes], execution='loop',
                    _owned=owned, _limits=limits, buffer_checks=buffer_checks)
                regions.append(region.graph)
            graph = self.pool.prepare_regions(regions, buffer_checks=buffer_checks, dispatch=dispatch)
            graph._retain_buffer_metadata((workspace, *inputs, *outputs))
            return PreparedComposition(graph, outputs)
        offsets, size = plan.buffer_layout
        buffers = {name: np.ndarray(shape, dtype, buffer=storage, offset=offset)
                   for (name, shape, dtype), offset in zip(plan.buffer_specs, offsets)}
        buffers['neg_inf'][...] = -np.inf
        if p.causal:
            buffers['rows'][...] = np.arange(p.query_shape[-2], dtype='i4')
            buffers['columns'][...] = np.arange(p.key_shape[-2], dtype='i4')
        scratch, calls = storage[size:size+plan.scratch_bytes], []

        def append(kind, m, n, values, destinations):
            child = self.children[kind, m, n]
            prepare = child.prepare_launch if type(child) is ParallelExecutable else child.prepare
            values = {node.attr('name'): values[node.attr('name')] for node in child.kernel.inputs}
            call = prepare(**values, outputs=destinations, workspace=scratch[:child.workspace_bytes])
            if loops is None: calls.append(call)
            else: loops.append(call)

        def external(view, source, **kwargs):
            return view if loops is None else loops.external(view, source, **kwargs)

        with self.pool._borrow():
            wiring_inputs = dict(q=q, k=k, v=v, output=output, logsumexp=logsumexp, gradient=gradient)
            if p.masked: wiring_inputs.update(mask=mask, mask_view=mask_view)
            emit = _backward_wiring(plan, wiring_inputs, outputs, buffers, append, external, loops, _owned, _limits)
            if loops is None:
                for tile in p.tiles(): emit(*tile)
                graph = self.pool.prepare_graph(calls, dependencies=tuple((i-1, i) for i in range(1, len(calls))),
                                               policy=policy, buffer_checks=buffer_checks, dispatch=dispatch)
            else:
                body = loops.tiles(emit, row_range=_limits if _owned == 'q' else None,
                                   column_range=_limits if _owned == 'kv' else None)
                graph = self.pool.prepare_loop(body, buffer_checks=buffer_checks, dispatch=dispatch)
            graph._retain_buffer_metadata((workspace, *inputs, *outputs))
        return PreparedComposition(graph, outputs)
