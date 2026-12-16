"""Backward Attention alternatives on the shared complete-program tuner."""

from dataclasses import dataclass, replace

from .attention_backward import AttentionBackwardPlan, _fuse_backward_scores
from .attention_preparation import _with_attention_preparations
from aks.program_tuning import _tune_program
from aks.tuning_selection import ConfirmationPolicy


@dataclass(frozen=True)
class _BackwardVariant:
    plan: AttentionBackwardPlan
    execution: str

    @property
    def workspace_bytes(self): return self.plan.workspace_bytes

    def to_dict(self):
        p = self.plan
        return dict(kind='attention-backward', version=1, execution=self.execution,
                    tile=p.forward.tile, parallelism=p.forward.parallelism, workers=p.workers,
                    buffer_specs=p.buffer_specs, call_count=p.call_count,
                    kernels=[dict(key=s.key, kernel=s.kernel.to_dict(include_sources=False),
                                  schedule=s.schedule.to_dict(), estimate=s.estimate.to_dict()) for s in p.kernels])

    def prepare(self, compiler, pool, inputs, outputs, workspace):
        if len(pool.cpus) > self.plan.workers: pool = pool._worker_view(self.plan.workers)
        executable = self.plan.build(compiler, pool=pool, workspace_limit=workspace.nbytes)
        return executable.prepare(inputs['q'], inputs['k'], inputs['v'], inputs['output'],
            inputs['logsumexp'], inputs['gradient'], mask=inputs.get('mask'), outputs=outputs,
            workspace=workspace, execution=self.execution, buffer_checks='native', dispatch='native')


@dataclass(frozen=True)
class _BackwardProgram:
    plan: AttentionBackwardPlan
    execution: str
    variants: tuple
    mask_shape: tuple | None

    @property
    def workers(self): return self.plan.workers

    @property
    def target(self): return self.plan.target

    @property
    def input_specs(self):
        p = self.plan.forward
        specs = [(name, shape, p.dtype.numpy_name) for name, shape in
                 (('q', p.query_shape), ('k', p.key_shape), ('v', p.value_shape))]
        specs.extend((('output', p.output_shape, 'f4'), ('logsumexp', p.lse_shape, 'f4'),
                      ('gradient', p.output_shape, 'f4')))
        if p.masked: specs.append(('mask', self.mask_shape, 'bool'))
        return tuple(specs)

    @property
    def output_specs(self):
        p = self.plan.forward
        return tuple((shape, 'f4') for shape in (p.query_shape, p.key_shape, p.value_shape))

    def to_dict(self, *, include_sources=False):
        p = self.plan.forward
        return dict(kind='attention-backward', version=1, query=p.query_shape, key=p.key_shape,
                    value=p.value_shape, dtype=p.dtype.value, scale=p.scale, causal=p.causal, masked=p.masked,
                    inputs=tuple((name, shape, str(dtype)) for name, shape, dtype in self.input_specs),
                    outputs=self.output_specs, backend=p.backend, execution=self.execution,
                    derivative='saved-output-lse-fp32-broadcast-reduction-v1',
                    score_recomputation='original-forward-schedule', mutation='read-only-inputs')


def tune_attention_backward(plan, q, k, v, output, logsumexp, gradient, *, compiler, pool,
                            reference, rtol, atol, environment, mask=None, outputs=None,
                            database=None, execution=None, **options):
    """Compare complete backward programs without changing forward precision.

    The supplied saved output/LSE and gradient are read-only. References are
    dQ/dK/dV for the current inputs. Candidate fusion preserves the original
    score schedule; preparation, confirmation and caching share forward tuning's
    resource, numerical and ownership rules. Compact programs also consider
    per-submission packing with its full retained workspace budget.
    """
    if not isinstance(plan, AttentionBackwardPlan): raise TypeError('expected AttentionBackwardPlan')
    if plan.forward.masked != (mask is not None): raise ValueError('mask differs from backward plan')
    if execution is None: execution = 'regions' if plan.forward.parallelism == 'regions' else 'graph'
    if execution not in ('graph', 'loop', 'regions') or (execution == 'regions' and plan.forward.parallelism != 'regions'):
        raise ValueError('invalid backward execution mode')
    if plan.separated_kernels:
        plan = replace(plan, kernels=plan.separated_kernels, separated_kernels=())
    fused = _fuse_backward_scores(plan, compiler)
    variants = (_BackwardVariant(plan, execution),)
    if fused is not plan: variants += (_BackwardVariant(fused, execution),)
    values = dict(q=q, k=k, v=v, output=output, logsumexp=logsumexp, gradient=gradient)
    if mask is not None: values['mask'] = mask
    if outputs is not None: outputs = tuple(outputs)
    variants = _with_attention_preparations(variants, values, outputs)
    options.setdefault('policy', ConfirmationPolicy(reference_index=0))
    from .attention_workers import _region_worker_alternatives
    policy = options['policy']
    if policy is not None and not isinstance(policy, ConfirmationPolicy): raise TypeError('expected ConfirmationPolicy')
    if policy is not None: policy.validate_space(len(variants), options.get('max_candidates', 8))
    variants = _region_worker_alternatives(variants, values, outputs, pool,
        reference_index=0 if policy is None else policy.reference_index)
    program = _BackwardProgram(plan, execution, variants, getattr(mask, 'shape', None))
    return _tune_program(program, values, compiler=compiler, pool=pool, reference=reference,
        rtol=rtol, atol=atol, environment=environment, outputs=outputs, database=database, **options)
