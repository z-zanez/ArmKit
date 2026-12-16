"""Compiler-owned forward Attention alternatives on the common program tuner."""

from dataclasses import dataclass, replace

from .attention import AttentionPlan, _fuse_score_regions
from .attention_preparation import _with_attention_preparations
from aks.program_tuning import _tune_program
from aks.tuning_selection import ConfirmationPolicy


@dataclass(frozen=True)
class _AttentionVariant:
    plan: AttentionPlan
    execution: str

    @property
    def workspace_bytes(self): return self.plan.workspace_bytes

    def to_dict(self):
        p = self.plan
        return dict(kind='attention-forward', version=1, execution=self.execution,
                    tile=p.tile, parallelism=p.parallelism, workers=p.workers,
                    buffer_specs=p.buffer_specs, call_count=p.call_count,
                    kernels=[dict(key=s.key, kernel=s.kernel.to_dict(include_sources=False),
                                  schedule=s.schedule.to_dict(), estimate=s.estimate.to_dict()) for s in p.kernels])

    def prepare(self, compiler, pool, inputs, outputs, workspace):
        if len(pool.cpus) > self.plan.workers: pool = pool._worker_view(self.plan.workers)
        executable = self.plan.build(compiler, pool=pool, workspace_limit=workspace.nbytes)
        return executable.prepare(inputs['q'], inputs['k'], inputs['v'], mask=inputs.get('mask'),
            outputs=outputs, workspace=workspace, execution=self.execution,
            buffer_checks='native', dispatch='native')


@dataclass(frozen=True)
class _AttentionProgram:
    plan: AttentionPlan
    execution: str
    variants: tuple
    mask_shape: tuple | None

    @property
    def workers(self): return self.plan.workers

    @property
    def target(self): return self.plan.target

    @property
    def input_specs(self):
        p = self.plan
        specs = [(name, shape, p.dtype.numpy_name) for name, shape in
                 (('q', p.query_shape), ('k', p.key_shape), ('v', p.value_shape))]
        if p.masked: specs.append(('mask', self.mask_shape, 'bool'))
        return tuple(specs)

    @property
    def output_specs(self): return ((self.plan.output_shape, 'f4'), (self.plan.lse_shape, 'f4'))

    def to_dict(self, *, include_sources=False):
        p = self.plan
        return dict(kind='online-attention-forward', version=1, query=p.query_shape, key=p.key_shape,
                    value=p.value_shape, dtype=p.dtype.value, scale=p.scale, causal=p.causal, masked=p.masked,
                    inputs=tuple((name, shape, str(dtype)) for name, shape, dtype in self.input_specs),
                    outputs=self.output_specs, backend=p.backend,
                    recurrence='ordered-key-tiles-fp32-v1', execution=self.execution,
                    exceptional_reference='signed-infinity-without-nan', mutation='read-only-inputs')


def _attention_variants(plan, execution, compiler):
    variants = (_AttentionVariant(plan, execution),)
    for widen_default in (False, True):
        fused = _fuse_score_regions(plan, compiler, widen_default=widen_default)
        if fused is not plan:
            variants += (_AttentionVariant(fused, execution),)
    return variants


def tune_attention(plan, q, k, v, *, compiler, pool, reference, rtol, atol, environment,
                   mask=None, outputs=None, database=None, execution=None, **options):
    """Select complete forward executions without new fusion/pass switches.

    The supplied plan fixes precision, recurrence tiles and expert schedules.
    Region execution also compares smaller outer worker budgets within the
    supplied pool; ordinary plan.build retains its exact worker contract.
    Candidate generation considers separated and legally fused score regions;
    compiler-default score schedules may widen within ZA capacity without
    changing those contracts. Optional ProgramTuningDatabase hits
    prepare and numerically verify only the recorded winner, without timing.
    Compact executions also consider loop-invariant per-submission packing,
    budgeting both retained original scratch and extra preparation storage.
    References describe output and LSE for current inputs; -inf empty-row LSE
    is supported. Input/output aliases and NaN references are not accepted.
    """
    if not isinstance(plan, AttentionPlan): raise TypeError('expected AttentionPlan')
    if plan.masked != (mask is not None): raise ValueError('mask differs from Attention plan')
    if execution is None: execution = 'regions' if plan.parallelism == 'regions' else 'graph'
    if execution not in ('graph', 'loop', 'regions') or (execution == 'regions' and plan.parallelism != 'regions'):
        raise ValueError('invalid Attention execution mode')
    if plan.separated_kernels:
        plan = replace(plan, kernels=plan.separated_kernels, separated_kernels=())
    variants = _attention_variants(plan, execution, compiler)
    values = dict(q=q, k=k, v=v)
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
    program = _AttentionProgram(plan, execution, variants, getattr(mask, 'shape', None))
    return _tune_program(program, values, compiler=compiler, pool=pool, reference=reference,
        rtol=rtol, atol=atol, environment=environment, outputs=outputs, database=database, **options)
