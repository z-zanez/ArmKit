"""Explainable complete-call estimates from lowered stages, not source sizes.

Counts are proven IR bounds; calibrated coefficients and their composition
are empirical estimates. Allocation sizes never stand in for cache traffic.
"""
from dataclasses import dataclass
import hashlib
import json
import math

from .arm_work import MATRIX_OPS, ZA_READS, ZA_STORES, memory_operation

FEATURE_VERSION = 'stage-resource-v2'
SCALAR_OPS = frozenset(('if', 'if_value', 'if_values', 'for', 'reduce', 'reduce_group',
                        'load', 'store', 'workspace_load', 'workspace_store',
                        'reference_vector_read', 'reference_vector_write'))
MATRIX_KIND = dict(zip(('arm_mopa', 'arm_mopa_f16', 'arm_mopa_bf16',
                        'arm_mopa_i8', 'arm_f64_mopa'),
                       ('matrix_f32', 'matrix_f16', 'matrix_bf16', 'matrix_i8', 'matrix_f64')))


def category(op):
    if op in MATRIX_OPS:
        return MATRIX_KIND[op]
    if op in ZA_READS:
        return 'za_read'
    if op in ZA_STORES:
        return 'za_store'
    if op in ('arm_stream', 'arm_tile'):
        return op[4:]
    if memory_operation(op):
        return 'memory_issue'
    if 'predicate' in op or op in ('arm_any', 'arm_f64_all_true'):
        return 'predicate'
    if op.startswith('arm_'):
        if any(word in op for word in ('exp', 'log', 'div', 'sqrt', 'sin', 'cos', 'tanh', 'pow')):
            return 'vector_special'
        if any(word in op for word in ('convert', 'cast', 'cvt', 'unpack', 'zip', 'uzp', 'trn')):
            return 'vector_convert'
        if 'za_' in op:
            return 'za_other'
        return 'vector_alu'
    if op in ('load', 'store', 'workspace_load', 'workspace_store'):
        return 'scalar_memory'
    if op in ('reference_vector_read', 'reference_vector_write'):
        return 'state_vector'
    return 'scalar_control'


@dataclass(frozen=True)
class CandidateFeatures:
    stages: tuple
    demands: dict
    unknown: tuple
    storage: dict

    def to_dict(self):
        return dict(version=FEATURE_VERSION, stages=list(self.stages), demands=self.demands,
                    unknown=list(self.unknown), storage=self.storage,
                    evidence='lowered-ir-bounds', units='wave-weighted-ir-operations')


def execution_path(features):
    return dict(matrix_kinds=sorted(name.split(':', 1)[1]
        for name, bounds in features.demands.items() if ':matrix_' in name and bounds[1]),
        stage_roles=sorted({stage['role'] for stage in features.stages}),
        owner_prepared=bool(features.storage.get('cache_windows')))


def extract(plan):
    work = plan.get('candidate_work', plan['lowered_work'])
    if work.get('frontier') != 'emission-ir-v1':
        raise ValueError('cost features require the actual emission frontier')
    workers = plan['workers']
    preparation = plan.get('preparation') or {}
    axes = preparation.get('domain_axes', ())
    owners = math.prod(plan['physical_grid'][a] for a in axes) if axes else None
    stages, demands, unknown = [], {}, []
    for i, stage in enumerate(work['stages']):
        role = stage['role']
        invocations = stage['invocations']
        # Owner-local preparation and its consumers execute in the same owner
        # task. Independent stage waves would incorrectly count parallelism.
        tasks = owners if owners is not None else invocations
        scale = math.ceil(tasks / workers) / tasks if tasks else 0.
        counts = {}
        operations = stage['operations']
        if operations is None:
            unknown.append(f'{i}:{role}:operations')
        else:
            for op, value in operations.items():
                if not op.startswith('arm_') and op not in SCALAR_OPS:
                    continue
                key = role + ':' + category(op)
                if value['upper'] is None:
                    unknown.append(f'{i}:{op}')
                    continue
                bounds = counts.setdefault(key, [0., 0.])
                bounds[0] += value['lower'] * scale
                bounds[1] += value['upper'] * scale
            for key, bounds in counts.items():
                total = demands.setdefault(key, [0., 0.])
                total[0] += bounds[0]
                total[1] += bounds[1]
        stages.append(dict(role=role, invocations=invocations, owner_tasks=tasks,
                           waves=math.ceil(tasks / workers), demands=counts,
                           storage_access=stage.get('storage_access')))
    # Dispatch is charged once per physical owner task, not once per logical
    # program when owner-local preparation has grouped those programs.
    tasks = owners if owners is not None else plan['compute_tasks']
    waves = math.ceil(tasks / workers)
    demands['launch:waves'] = [waves, waves]
    demands['launch:call'] = [1., 1.]
    cache = plan['private_cache_bytes']
    cache_windows = []
    for stage in work['stages']:
        access = stage.get('storage_access') or {}
        if access.get('prepared_scope') != 'owner':
            continue
        if access['unresolved_accesses']:
            unknown.append('compute:cache-access-window')
            continue
        windows = [r['private_accessed_bytes'] for r in access['regions']
                   if r['kind'] in ('arm_stream', 'vector_phase')]
        if not windows or not cache:
            unknown.append('compute:cache-access-window')
            continue
        window = access['prepared_reservation_bytes'] + max(windows)
        # Capacity pressure is an empirical reuse feature, not miss traffic.
        # It combines accessed phase slots with the owner-retained operands;
        # the unused private allocation envelope never enters this term.
        pressure = max(0., 1. - cache / window) if window else 0.
        capacity = preparation.get('unshared_packed_bytes', 0)
        load = math.ceil(owners / workers) / owners if owners else 0.
        value = capacity * pressure * load
        total = demands.setdefault('compute:prepared_revisit_pressure', [0., 0.])
        total[0] += value
        total[1] += value
        cache_windows.append(dict(owner_retained_bytes=access['prepared_reservation_bytes'],
            phase_accessed_bytes=max(windows), capacity_pressure=pressure,
            selected_read_capacity_bytes=capacity, wave_weight=load, actual_cache_traffic=False))
    storage = dict(allocation_bytes=plan['memory']['workspace_bytes'],
                   private_reservation_bytes=plan['active_worker_workspace_bytes'],
                   private_cache_bytes=plan['private_cache_bytes'],
                   prepared_packed_bytes=preparation.get('prepared_packed_bytes', 0),
                   cache_windows=cache_windows,
                   source_matrix_expressions=plan.get('source_matrix_expressions'),
                   placement='caller-unspecified',
                   allocation_is_cache_footprint=False)
    return CandidateFeatures(tuple(stages), demands, tuple(unknown), storage)


@dataclass(frozen=True)
class TargetPerformanceProfile:
    data: dict

    def __post_init__(self):
        d = self.data
        if d.get('feature_version') != FEATURE_VERSION:
            raise ValueError('performance profile feature version differs')
        if not d.get('evidence') or not d.get('context'):
            raise ValueError('performance profile requires evidence and context')
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
               for v in d['ns_per_unit'].values()):
            raise ValueError('invalid calibrated cost')
        margin = d['pairwise_log_error']
        if not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin < 0:
            raise ValueError('invalid pairwise prediction margin')
        if 'exact_matrix_log_margin' in d:
            exact_margin = d['exact_matrix_log_margin']
            if (not isinstance(exact_margin, (int, float)) or not math.isfinite(exact_margin)
                    or not 0 < exact_margin <= margin):
                raise ValueError('invalid exact-matrix switching margin')
        fraction = d.get('bounded_work_fraction')
        if fraction is not None and (not isinstance(fraction, (int, float))
                or not math.isfinite(fraction) or not 0 <= fraction <= 1):
            raise ValueError('invalid bounded work interpolation')
        cache_fraction = d.get('cache_capacity_fraction', 1.)
        if (not isinstance(cache_fraction, (int, float)) or not math.isfinite(cache_fraction)
                or not 0 < cache_fraction <= 1):
            raise ValueError('invalid calibrated cache capacity')

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class CostEstimate:
    lower_ns: float
    upper_ns: float | None
    components: dict
    unknown: tuple
    profile_digest: str
    predicted_ns: float | None = None

    def to_dict(self):
        return dict(lower_ns=self.lower_ns, upper_ns=self.upper_ns,
                    components=self.components, unknown=list(self.unknown),
                    profile_digest=self.profile_digest, evidence='empirical-stage-model',
                    formal_time_bounds=False, predicted_ns=self.predicted_ns)


def estimate(features, profile):
    unknown = list(features.unknown)
    components = {}
    low = high = 0.
    demands = dict(features.demands)
    fraction = profile.data.get('cache_capacity_fraction', 1.)
    if fraction != 1. and features.storage['cache_windows']:
        capacity = features.storage['private_cache_bytes'] * fraction
        pressure = sum(w['selected_read_capacity_bytes'] * w['wave_weight'] *
                       max(0., 1. - capacity / (w['owner_retained_bytes'] + w['phase_accessed_bytes']))
                       for w in features.storage['cache_windows'])
        demands['compute:prepared_revisit_pressure'] = [pressure, pressure]
    coverage = profile.data.get('coverage')
    if coverage:
        paths=coverage.get('execution_paths')
        if paths is not None and execution_path(features) not in paths:
            unknown.append('coverage:execution-path')
        count = features.storage.get('source_matrix_expressions')
        if 'source_matrix_expressions' in coverage and (count is None or
                not coverage['source_matrix_expressions'][0] <= count <= coverage['source_matrix_expressions'][1]):
            unknown.append('coverage:source-matrix-expressions')
        matrix = sum(v[1] for n, v in demands.items() if ':matrix_' in n)
        if 'matrix_work' in coverage and not coverage['matrix_work'][0] <= matrix <= coverage['matrix_work'][1]:
            unknown.append('coverage:matrix-work')
        if coverage.get('owner_prepared') and not features.storage['cache_windows']:
            unknown.append('coverage:owner-prepared')
        for name, bounds in coverage.get('ratios', {}).items():
            ratio = demands.get(name, [0., 0.])[1] / matrix if matrix else float('inf')
            if not bounds[0] <= ratio <= bounds[1]:
                unknown.append('coverage:' + name)
    for name, bounds in demands.items():
        if not bounds[1]:
            continue
        coefficient = profile.data['ns_per_unit'].get(name)
        if coefficient is None:
            unknown.append(name)
            continue
        part = [coefficient * bounds[0], coefficient * bounds[1]]
        components[name] = part
        low += part[0]
        high += part[1]
    return CostEstimate(low, None if unknown else high, components,
                        tuple(unknown), profile.digest,
                        None if unknown or 'bounded_work_fraction' not in profile.data else
                        low + profile.data['bounded_work_fraction'] * (high - low))


def choose(estimates, anchor, profile):
    """Compare full-call estimates; never turn missing work into a free term."""
    baseline = estimates.get(anchor)
    if (baseline is None or baseline.profile_digest != profile.digest
            or baseline.upper_ns is None or baseline.lower_ns <= 0):
        return anchor
    margin = math.exp(profile.data['pairwise_log_error'])
    if baseline.predicted_ns is not None:
        # The interpolation and margin are validated predictions, not bounds
        # on runtime. Unknown work still prevents a comparison entirely.
        def exact_accumulation(value):
            terms = {name: bounds for name, bounds in value.components.items()
                     if name.startswith('compute:matrix_') or name == 'compute:za_read'}
            return (any(name.startswith('compute:matrix_') and bounds[1] > 0
                        for name, bounds in terms.items())
                    and all(bounds[0] == bounds[1] for bounds in terms.values()))

        choices = [(value.predicted_ns, key) for key, value in estimates.items()
                   if value.profile_digest == profile.digest
                   and value.predicted_ns is not None and value.upper_ns is not None
                   and value.predicted_ns * (math.exp(profile.data.get('exact_matrix_log_margin',
                       profile.data['pairwise_log_error'])) if exact_accumulation(baseline)
                       and exact_accumulation(value) else margin) < baseline.predicted_ns]
        return min(choices)[1] if choices else anchor
    choices = [(value.upper_ns, key) for key, value in estimates.items()
               if value.profile_digest == profile.digest
               and value.upper_ns is not None and value.upper_ns * margin < baseline.lower_ns]
    return min(choices)[1] if choices else anchor
