"""Metadata-only packing preflight using the runtime's Attention stage wiring.

Inputs are read-only, and outputs/private workspaces are declared disjoint.
The ordinary runtime must validate those ownership contracts before execution.
These descriptors are never passed to PreparedLoop or native array bindings.
"""

from dataclasses import dataclass

import numpy as np

from aks.arm import lower_sme, lower_sve
from .attention import AttentionPlan
from .attention_backward import AttentionBackwardPlan
from .attention_loop import TileLoops, _external_deltas
from .attention_wiring import _forward_wiring, _backward_wiring, _forward_regions, _backward_regions
from aks.ir import Kernel
from aks.loop_preparation import _walk, LoopPreparationPlan, RegionPreparationPlan
from aks.preparation import validate_preparations
from aks.preparation_lifetime import _PreparationCall, _PreparationUse, _plan_preparation_lifetimes
from aks.tensor_metadata import _TensorView


@dataclass(frozen=True)
class _Binding:
    deltas: tuple


@dataclass(frozen=True)
class _Call:
    program: object
    inputs: tuple
    outputs: tuple
    workspace: _TensorView


class _MetadataLoops(TileLoops):
    def external(self, view, source, *, row=False, column=False, trailing=2, parent=None):
        delta = _external_deltas(self.rank, source, row=row, column=column, trailing=trailing)
        self.bindings[id(view)] = view, _Binding(delta)
        return view


def _span(view, binding, active):
    return view.storage, view.bounds(() if binding is None else binding.deltas, active)


def _overlap(left, right):
    a, (lo, hi) = left
    b, (start, stop) = right
    return a == b and lo < hi and start < stop and lo < stop and start < hi


def _inspect_body(body):
    walked = tuple(_walk(body))
    writes, calls = {}, []
    for _, node, ancestors, active in walked:
        effects = [_span(view, binding, active) for view, binding in zip(node.call.outputs, node.outputs)]
        effects.append(_span(node.call.workspace, None, {}))
        for path, _ in ancestors: writes.setdefault(path, []).extend(effects)
    for path, node, ancestors, active in walked:
        program = node.call.program
        if program is None or not ancestors or any(not loop.count for _, loop in ancestors): continue
        regions = []
        for region in program.preparations:
            used = tuple(i for i, tensor in enumerate(program.kernel.inputs)
                         if tensor in Kernel('operand', region.operand).inputs)
            sources = tuple(_span(node.call.inputs[i], node.inputs[i], active) for i in used) if region.size else ()
            moving = tuple(any(node.inputs[i] is not None and node.inputs[i].deltas[loop.axis] for i in used)
                           for _, loop in ancestors)
            written = tuple(any(_overlap(source, write) for source in sources for write in writes.get(scope, ()))
                            for scope, _ in ancestors)
            regions.append(_PreparationUse(region.size, moving, written))
        calls.append(_PreparationCall(path, tuple(loop.count for _, loop in ancestors),
                                      program.workspace_bytes, tuple(regions)))
    return _plan_preparation_lifetimes(calls)


@dataclass(frozen=True)
class _AttentionPreparation:
    execution: str
    members: tuple

    @property
    def workspace_bytes(self): return sum(m.workspace_bytes for m in self.members)

    @property
    def hoisted_regions(self): return sum(m.hoisted_regions for m in self.members)

    def verify(self, bound):
        """Fail before stage construction when runtime placement differs."""
        if self.execution == 'regions':
            if type(bound) is not RegionPreparationPlan: raise ValueError('expected independent region preparation')
            plans = bound._plans
        else:
            if type(bound) is not LoopPreparationPlan: raise ValueError('expected loop preparation')
            plans = (bound,)
        if len(plans) != len(self.members): raise ValueError('preparation region count differs from preflight')
        for expected, actual in zip(self.members, plans):
            if (actual.write_scope != 'loop' or expected.workspace_bytes != actual.workspace_bytes or
                    expected.hoisted_regions != actual.hoisted_regions or
                    expected.saved_preparation_executions != actual.saved_preparation_executions or
                    tuple((e.path, e.destinations, e.offset) for e in expected.entries) !=
                    tuple((e.path, e.destinations, e.offset) for e in actual._entries)):
                raise ValueError('bound preparation placement differs from metadata preflight')


def _inspect_attention_preparations(plan, inputs, *, execution='loop', outputs=None):
    """Describe extra storage without allocating tensors or building binaries."""
    if type(plan) not in (AttentionPlan, AttentionBackwardPlan): raise TypeError('expected Attention plan')
    backward = type(plan) is AttentionBackwardPlan
    p = plan.forward if backward else plan
    if execution not in ('loop', 'regions') or (execution == 'regions' and p.parallelism != 'regions'):
        raise ValueError('preparation preflight requires a matching compact execution')
    contracts = [('q', p.query_shape, p.dtype.numpy_name), ('k', p.key_shape, p.dtype.numpy_name),
                 ('v', p.value_shape, p.dtype.numpy_name)]
    if backward:
        contracts += [('output', p.output_shape, 'f4'), ('logsumexp', p.lse_shape, 'f4'),
                      ('gradient', p.output_shape, 'f4')]
    expected_names = {name for name, _, _ in contracts} | ({'mask'} if p.masked else set())
    if set(inputs) != expected_names: raise ValueError('preflight inputs differ from Attention contract')
    views = {}
    for name, shape, dtype in contracts:
        a = inputs[name]
        if type(a) is not np.ndarray or a.shape != shape or a.dtype != np.dtype(dtype):
            raise ValueError('preflight input shape or dtype differs from Attention plan')
        views[name] = _TensorView(name, a.shape, a.strides, a.itemsize)
    if p.masked:
        mask = inputs['mask']
        if type(mask) is not np.ndarray or mask.dtype != np.dtype('bool'): raise ValueError('preflight mask must be boolean')
        views['mask'] = _TensorView('mask', mask.shape, mask.strides, mask.itemsize)
        views['mask_view'] = views['mask'].broadcast_to((*p.batch_shape, p.query_shape[-2], p.key_shape[-2]))
    shapes = (p.query_shape, p.key_shape, p.value_shape) if backward else (p.output_shape, p.lse_shape)
    if outputs is None:
        destinations = tuple(_TensorView.contiguous(f'destination-{i}', shape, 4) for i, shape in enumerate(shapes))
    else:
        outputs = tuple(outputs)
        if len(outputs) != len(shapes): raise ValueError('preflight output count differs from Attention plan')
        destinations = []
        for i, (a, shape) in enumerate(zip(outputs, shapes)):
            if type(a) is not np.ndarray or a.shape != shape or a.dtype != np.dtype('f4'):
                raise ValueError('preflight output shape or dtype differs from Attention plan')
            destinations.append(_TensorView(f'destination-{i}', a.shape, a.strides, a.itemsize))
        destinations = tuple(destinations)
    programs, specs = {}, {s.key: s for s in plan.kernels}
    for key, spec in specs.items():
        if spec.schedule.threads != 1:
            programs[key] = None
            continue
        program = (lower_sme if spec.schedule.matrix_engine == 'sme' else lower_sve)(spec.kernel, spec.schedule, p.target)
        if program.workspace_bytes != spec.estimate.workspace_bytes:
            raise ValueError('preparation preflight workspace differs from inspected kernel')
        if (tuple((n.attr('name'), n.shape, n.dtype) for n in program.kernel.inputs) !=
                tuple((n.attr('name'), n.shape, n.dtype) for n in spec.kernel.inputs)):
            raise ValueError('preparation preflight changed kernel input ABI')
        if program.preparations: validate_preparations(program)
        programs[key] = program
    if execution == 'regions':
        ranges = tuple(_backward_regions(plan)) if backward else tuple((None, r) for r in _forward_regions(p))
    else:
        ranges = ((None, None),)
    members = []
    for owned, limits in ranges:
        loops = _MetadataLoops(p)
        offsets, size = plan.buffer_layout
        buffers = {name: _TensorView.contiguous('workspace', shape, np.dtype(dtype).itemsize, offset)
                   for (name, shape, dtype), offset in zip(plan.buffer_specs, offsets)}
        scratch = _TensorView.contiguous('workspace', (plan.scratch_bytes,), 1, size)

        def call(key, values, results):
            spec = specs[key]
            ordered = tuple(values[n.attr('name')] for n in spec.kernel.inputs)
            if tuple(a.shape for a in ordered) != tuple(n.shape for n in spec.kernel.inputs):
                raise ValueError('preflight input wiring shape differs from kernel')
            if tuple(a.shape for a in results) != tuple(n.shape for n in spec.kernel.outputs):
                raise ValueError('preflight output wiring shape differs from kernel')
            loops.append(_Call(programs[key], ordered, results, scratch[:spec.estimate.workspace_bytes]))

        if backward:
            def append(kind, m, n, values, results): call((kind, m, n), values, results)
            emit = _backward_wiring(plan, views, destinations, buffers, append, loops.external, loops, owned, limits)
            body = loops.tiles(emit, row_range=limits if owned == 'q' else None,
                               column_range=limits if owned == 'kv' else None)
        else:
            def append(kind, m, n, first, last, values, results):
                flags = (first, last) if kind in {'normalize', 'score_normalize', 'accumulate'} else (False, False)
                call((kind, m, n, *flags), values, results)
            emit = _forward_wiring(p, views, destinations, buffers, append, loops.external)
            body = loops.forward_tiles(emit, limits)
        members.append(_inspect_body(body))
    return _AttentionPreparation(execution, tuple(members))


def _with_attention_preparations(variants, inputs, outputs):
    """Keep reference/fusion choices first; add at most one packing choice each."""
    from aks.program_preparation import _PackingVariant
    result = list(variants)
    for variant in variants:
        if variant.execution not in ('loop', 'regions'): continue
        preparation = _inspect_attention_preparations(variant.plan, inputs,
                                                       execution=variant.execution, outputs=outputs)
        if preparation.hoisted_regions:
            result.append(_PackingVariant(variant, preparation))
    return tuple(result)
