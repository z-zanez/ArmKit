"""Opt-in GEMM cost calibration from validated public tuning reports."""

from fractions import Fraction
import math
from pathlib import Path
import json
import re

import numpy as np

from .ir import Kernel
from .tuning import TuningConfig, _package_identity, _validate_report
from .tuning_proposals import TuningRequest, TuningProposal, _KEY, _digest, _json, _request


_FEATURES = ('entry', 'sme_entry', 'worker_stages', 'caller_tasks',
             'worker_tasks_per_worker', 'preparation_capacity_per_worker',
             'sme_matrix_work', 'sve_matrix_work')
_BATCH_FEATURES = (*_FEATURES[:6], 'preparation_executions_per_worker',
                   'preparation_byte_budget_per_worker', *_FEATURES[6:])


def _contract(template):
    products = [n for n in template.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    if any(n.op == 'batched_matmul' for n in products):
        if len(products) != 1: raise ValueError('batch calibration requires one matrix product')
        return 2, _BATCH_FEATURES, len(products[0].shape) + 1
    return 1, _FEATURES, 3


def _profile_shape(profile, version):
    matrix = profile['matrix']
    return [*matrix['batch_shape'], *matrix['shape']] if version == 2 else matrix['shape']


def _features(profile, version=1):
    if profile.get('version') != version:
        raise NotImplementedError('rank-two cost calibration and batch execution profile versions must match')
    workers = profile['workers']
    preparation = sum(max(max((t['preparation_capacity_bytes'] for t in g['tasks']), default=0),
                          sum(t['preparation_capacity_bytes'] for t in g['tasks']) / workers)
                      for g in profile['groups'])
    sme = profile['schedule']['matrix_engine'] == 'sme'
    policy = profile['policy']
    work = profile['ideal_matrix_operations_per_worker']
    extra = []
    if version == 2:
        def critical(field):
            total = 0
            for group in profile['groups']:
                values = [task[field] for task in group['tasks']]
                if policy == 'dynamic':
                    total += max(max(values, default=0), sum(values) / workers)
                else:
                    per, remaining = divmod(len(values), workers)
                    loads = []
                    for worker in range(workers):
                        start = per * worker + min(worker, remaining)
                        loads.append(sum(values[start:start+per+(worker < remaining)]))
                    total += max(loads, default=0)
            return float(total)
        preparation, work = critical('preparation_capacity_bytes'), critical('logical_operations')
        extra = [critical('preparation_executions'), critical('preparation_byte_budget')]
    return [1., float(sme), float(profile['worker_stages']),
            float(profile['task_count']) if policy == 'caller' else 0.,
            profile['task_count'] / workers if policy not in ('serial', 'caller') else 0.,
            preparation, *extra, float(work) if sme else 0., float(work) if not sme else 0.]


def _fit(x, y):
    # Enumerate the active faces of the small nonnegative phase model. The
    # historical offline study remains frozen and independent of this API.
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    weighted = x / y[:, None]
    scale = weighted.max(axis=0)
    scale[scale == 0] = 1
    design = weighted / scale
    best, error = np.zeros(x.shape[1]), float(len(x))
    for mask in range(1, 1 << x.shape[1]):
        indices = [i for i in range(x.shape[1]) if mask & (1 << i)]
        values = np.linalg.lstsq(design[:, indices], np.ones(len(x)), rcond=None)[0]
        if (values < -1e-10).any():
            continue
        candidate = np.zeros(x.shape[1])
        candidate[indices] = np.maximum(values, 0)
        residual = design @ candidate - 1
        loss = float(residual @ residual)
        if loss < error:
            best, error = candidate, loss
    gradient = design.T @ (design @ best - 1)
    tolerance = 1e-7 * max(1, len(x))
    if (gradient < -tolerance).any() or np.max(np.abs(best * gradient)) > tolerance:
        raise RuntimeError('cost fit failed nonnegative optimality checks')
    return (best / scale).tolist()


def _report_request(report):
    _validate_report(report)
    context = json.loads(_json(report['context']))
    saved = context['environment'].pop(_KEY, None)
    options = {k: report['rounds_requested' if k == 'rounds' else k]
               for k in ('rounds', 'repetitions', 'warmups', 'workspace_limit', 'max_seconds')}
    options['max_candidates'] = saved['hard_max_candidates'] if saved else report['max_candidates']
    return TuningRequest(_json(_request(context, [r['configuration'] for r in report['candidates']],
        rtol=report['rtol'], atol=report['atol'], timing=report['timing'],
        parallel_entry=report.get('parallel_entry', 'native'), storage=report.get('workspace_policy'),
        policy=report.get('selection_policy'), preflight=report.get('preflight_policy'),
        batch_policy=report.get('batch_policy'), options=options)))


def _layout(signature, *, version=1):
    shape, strides = signature['shape'], signature['strides']
    if (len(shape) != len(strides) or any(type(n) is not int or n < 0 for n in shape)
            or any(type(s) is not int for s in strides)):
        raise ValueError('invalid calibration buffer layout')
    if any(n == 0 or (version == 1 and n == 1) for n in shape):
        return signature  # Degenerate strides are shape-dependent, not a general layout class.
    span, axes = np.dtype(signature['dtype']).itemsize, []
    order = (lambda i: (abs(strides[i]), shape[i] != 1, i)) if version == 2 else (lambda i: (abs(strides[i]), i))
    for axis in sorted(range(len(shape)), key=order):
        stride = strides[axis]
        ratio = Fraction(abs(stride), span)
        axes.append([axis, (stride > 0) - (stride < 0), ratio.numerator, ratio.denominator])
        if stride and (version == 1 or shape[axis] != 1):
            span = abs(stride) * shape[axis]
    return dict(dtype=signature['dtype'], rank=len(shape), axes=axes,
                **(dict(singleton_axes=[i for i, n in enumerate(shape) if n == 1]) if version == 2 else {}))


def _domain(template, data, *, version=1):
    context = json.loads(_json(data['context']))
    inputs = context['inputs']
    if set(inputs) != {n.attr('name') for n in template.inputs}:
        raise ValueError('program template input mismatch')
    bindings = {}
    for node in template.inputs:
        spec = inputs[node.attr('name')]
        if len(spec['shape']) != len(node.shape) or spec['dtype'] != np.dtype(node.dtype.numpy_name).str:
            raise ValueError('program template type mismatch')
        for symbolic, actual in zip(node.shape, spec['shape']):
            if type(actual) is not int or actual < 0:
                raise ValueError('invalid program extent')
            if isinstance(symbolic, str):
                if bindings.setdefault(symbolic, actual) != actual:
                    raise ValueError('program template dimension mismatch')
            elif symbolic != actual:
                raise ValueError('program template extent mismatch')
    actual_kernel = template.specialize(bindings)
    if actual_kernel.to_dict(include_sources=False) != context['kernel']:
        raise ValueError('program template expression mismatch')
    if len(context['outputs']) != len(actual_kernel.outputs):
        raise ValueError('program template output mismatch')
    for spec, node in zip(context['outputs'], actual_kernel.outputs):
        if spec['shape'] != list(node.shape) or spec['dtype'] != np.dtype(node.dtype.numpy_name).str:
            raise ValueError('program template output mismatch')
    context['kernel'] = template.to_dict(include_sources=False)
    context['inputs'] = {n: _layout(s, version=version) for n, s in inputs.items()}
    context['outputs'] = [_layout(s, version=version) for s in context['outputs']]
    if 'bindings' in context:
        context['bindings'] = _binding_domain(context['bindings'], version=version)
    context.pop('host', None)
    context['environment'].pop(_KEY, None)
    return dict(context=context, timing=data['timing'], parallel_entry=data['parallel_entry'],
        rtol=data['rtol'], atol=data['atol'], workspace_policy=data['workspace_policy'],
        batch_policy=data['batch_policy'], repetitions=data['search']['repetitions'],
        warmups=data['search']['warmups'])


def _binding_domain(bindings, *, version=1):
    """Generalize shape classes without erasing exact or partial input aliases."""
    if (type(bindings) is not dict or set(bindings) != {'views', 'storage_bytes'}
            or type(bindings['views']) is not list or type(bindings['storage_bytes']) is not list
            or any(type(size) is not int or size < 0 for size in bindings['storage_bytes'])):
        raise ValueError('invalid calibration binding layout')
    from .program_bundle import _view_extent
    groups, normalized = {}, []
    for view in bindings['views']:
        if (type(view) is not dict or set(view) != {'dtype', 'shape', 'strides', 'writeable', 'storage', 'offset'}
                or type(view['storage']) is not int or not 0 <= view['storage'] < len(bindings['storage_bytes'])
                or type(view['offset']) is not int or view['offset'] < 0 or type(view['writeable']) is not bool):
            raise ValueError('invalid calibration binding view')
        layout = _layout(view, version=version)
        low, high = _view_extent(view)
        if low < 0 or high > bindings['storage_bytes'][view['storage']]:
            raise ValueError('calibration binding exceeds storage')
        groups.setdefault(view['storage'], []).append(view)
        normalized.append(dict(storage=view['storage'], writeable=view['writeable'], layout=layout))
    if list(groups) != list(range(len(bindings['storage_bytes']))):
        raise ValueError('calibration storage IDs must follow binding order')
    for views in groups.values():
        first = views[0]
        # Partially overlapping and differently indexed views do not have a
        # proven shape-independent alias class. Retain their complete extents.
        if any(any(view[key] != first[key] for key in ('dtype', 'shape', 'strides', 'offset'))
               for view in views[1:]):
            return dict(kind='exact-binding-layout', bindings=bindings)
        if _view_extent(first) != (0, bindings['storage_bytes'][first['storage']]):
            raise ValueError('calibration storage extent is not canonical')
    return dict(kind='shape-normalized-bindings', views=normalized)


def _finite_vector(value, size):
    return (isinstance(value, list) and len(value) == size
            and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in value))


class CalibratedGemmModel:
    """Frozen model; predictions prune only after domain and validation checks.

    Use fit(template, reports, compiler=...) with actual tuning reports, then
    pass model.proposer(compiler) to tune_proposed. No fitting, profiling or
    prediction occurs on the prepared executable's call path.
    """

    def __init__(self, artifact):
        artifact = json.loads(_json(artifact))
        if (not isinstance(artifact, dict) or type(artifact.get('version')) is not int
                or artifact['version'] not in (1, 2)
                or artifact.get('kind') != 'public-gemm-phase-cost'
                or not isinstance(artifact.get('template'), dict)):
            raise ValueError('invalid calibrated model format')
        try:
            template = Kernel.from_json(_json(artifact['template']))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('invalid calibrated model template') from exc
        version, features, shape_length = _contract(template)
        if (type(artifact.get('version')) is not int or artifact['version'] != version
                or artifact.get('kind') != 'public-gemm-phase-cost'
                or artifact.get('features') != list(features) or not artifact.get('domains')):
            raise ValueError('invalid calibrated model format')
        identities = artifact.get('reports')
        if (not isinstance(identities, list) or not identities or len(set(identities)) != len(identities)
                or any(not isinstance(s, str) or re.fullmatch('[0-9a-f]{64}', s) is None for s in identities)):
            raise ValueError('invalid calibration report identities')
        threshold = artifact['max_relative_error']
        if type(threshold) not in (int, float) or not 0 < threshold < 1:
            raise ValueError('max_relative_error must be between zero and one')
        domains = set()
        for entry in artifact['domains']:
            key = _json((entry['domain'], entry['backend']))
            if key in domains or entry['backend'] not in ('c', 'llvm') or not entry['candidates']:
                raise ValueError('invalid or duplicate calibration domain')
            if entry['domain']['context']['kernel'] != artifact['template']:
                raise ValueError('calibration domain template mismatch')
            domains.add(key)
            if not _finite_vector(entry['coefficients'], len(features)):
                raise ValueError('invalid calibrated coefficients')
            candidates = set()
            for candidate in entry['candidates']:
                config = _json(candidate['configuration'])
                configuration = candidate['configuration']
                TuningConfig.from_dict(configuration)
                if configuration['backend'] != entry['backend']:
                    raise ValueError('calibration backend mismatch')
                if config in candidates:
                    raise ValueError('duplicate calibrated candidate')
                candidates.add(config)
                for name, length in (('features', len(features)), ('shape', shape_length)):
                    low, high = candidate[name + '_lower'], candidate[name + '_upper']
                    if (not _finite_vector(low, length) or not _finite_vector(high, length)
                            or any(a > b for a, b in zip(low, high))):
                        raise ValueError('invalid calibrated bounds')
                for key in ('validation_relative_error', 'training_relative_error', 'sample_relative_spread'):
                    value = candidate[key]
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError('invalid calibration error')
                shapes = candidate['training_shapes']
                if (not shapes or any(not _finite_vector(s, shape_length) or any(type(v) is not int for v in s) for s in shapes)
                        or type(candidate['shape_count']) is not int
                        or candidate['shape_count'] != len({_json(s) for s in shapes})):
                    raise ValueError('invalid calibration shape coverage')
                shape_values = np.asarray(shapes)
                if (shape_values.min(axis=0).tolist() != candidate['shape_lower']
                        or shape_values.max(axis=0).tolist() != candidate['shape_upper']
                        or not candidate['reports'] or not set(candidate['reports']) <= set(identities)):
                    raise ValueError('calibration bounds or provenance mismatch')
        self._text = _json(artifact)

    @property
    def data(self):
        return json.loads(self._text)

    @property
    def digest(self):
        return _digest(self.data)

    @classmethod
    def fit(cls, template, reports, *, compiler, max_relative_error=0.35):
        if not isinstance(template, Kernel):
            raise TypeError('calibration requires an explicit Kernel template')
        if type(max_relative_error) not in (int, float) or not 0 < max_relative_error < 1:
            raise ValueError('max_relative_error must be between zero and one')
        version, feature_names, _ = _contract(template)
        groups, identities = {}, set()
        implementation = _package_identity()
        for report in reports:
            request = _report_request(report)
            if request.data['context']['package'] != implementation:
                raise ValueError('calibration implementation differs from measured package; use its recorded installation')
            identity = _digest(report)
            if identity in identities:
                raise ValueError('duplicate calibration report')
            identities.add(identity)
            domain = _domain(template, request.data, version=version)
            profiles = request.gemm_profiles(compiler)
            for row, profile in zip(report['candidates'], profiles):
                if row['status'] != 'measured' or profile is None:
                    continue
                vector = _features(profile, version)
                if not _finite_vector(vector, len(feature_names)):
                    raise ValueError('invalid calibration resource features')
                backend = row['configuration']['backend']
                groups.setdefault(_json((domain, backend)), []).append(dict(
                    configuration=row['configuration'], features=vector, shape=_profile_shape(profile, version),
                    ns=row['median_ns'], samples=row['samples_ns'], report_sha256=identity))
        if not groups:
            raise ValueError('no measured GEMM candidates for calibration')
        domains = []
        for key, rows in sorted(groups.items()):
            domain, backend = json.loads(key)
            coefficients = _fit([r['features'] for r in rows], [r['ns'] for r in rows])
            errors = [None] * len(rows)
            shapes = sorted({tuple(r['shape']) for r in rows})
            if len(shapes) >= 3:
                for shape in shapes:
                    training = [r for r in rows if tuple(r['shape']) != shape]
                    fitted = _fit([r['features'] for r in training], [r['ns'] for r in training])
                    for i, row in enumerate(rows):
                        if tuple(row['shape']) == shape:
                            errors[i] = abs(float(np.dot(row['features'], fitted)) / row['ns'] - 1)
            candidates = []
            for config in sorted({_json(r['configuration']) for r in rows}):
                indices = [i for i, row in enumerate(rows) if _json(row['configuration']) == config]
                selected = [rows[i] for i in indices]
                vectors = np.asarray([r['features'] for r in selected])
                shape_values = np.asarray([r['shape'] for r in selected])
                training_shapes = sorted({tuple(r['shape']) for r in selected})
                candidates.append(dict(configuration=json.loads(config),
                    features_lower=vectors.min(axis=0).tolist(), features_upper=vectors.max(axis=0).tolist(),
                    shape_lower=shape_values.min(axis=0).tolist(), shape_upper=shape_values.max(axis=0).tolist(),
                    shape_count=len(training_shapes), training_shapes=training_shapes,
                    validation_relative_error=max((errors[i] if errors[i] is not None else 1.) for i in indices),
                    training_relative_error=max(abs(float(np.dot(r['features'], coefficients)) / r['ns'] - 1)
                                                for r in selected),
                    sample_relative_spread=max(abs(s / r['ns'] - 1) for r in selected for s in r['samples']),
                    reports=sorted({r['report_sha256'] for r in selected})))
            domains.append(dict(domain=domain, backend=backend, coefficients=coefficients, candidates=candidates))
        return cls(dict(version=version, kind='public-gemm-phase-cost', features=list(feature_names),
            template=template.to_dict(include_sources=False), max_relative_error=max_relative_error,
            reports=sorted(identities), domains=domains, defaults_changed=False,
            performance_accepted=False, validation=('leave-one-batch-shape-out-development' if version == 2
                                                   else 'leave-one-matrix-shape-out-development')))

    def propose(self, request, *, compiler):
        if not isinstance(request, TuningRequest):
            raise TypeError('expected TuningRequest')
        model, data = self.data, request.data
        version, feature_names = model['version'], model['features']
        scores, reasons = [], set()
        try:
            domain = _domain(Kernel.from_json(_json(model['template'])), data, version=version)
        except ValueError:
            return TuningProposal(request.digest, self.digest, (None,) * len(data['configurations']),
                                  reason='unknown-program-family')
        entries = {entry['backend']: entry for entry in model['domains'] if entry['domain'] == domain}
        if not entries:
            return TuningProposal(request.digest, self.digest, (None,) * len(data['configurations']),
                                  reason='uncalibrated-context')
        profiles = request.gemm_profiles(compiler)
        for config, profile in zip(data['configurations'], profiles):
            entry = entries.get(config['backend'])
            candidate = next((c for c in entry['candidates'] if c['configuration'] == config), None) if entry else None
            reason, score = None, None
            if candidate is None or profile is None:
                reason = 'uncalibrated-candidate'
            elif profile.get('version') != version:
                reason = 'uncalibrated-profile-version'
            elif candidate['shape_count'] < 3:
                reason = 'insufficient-shape-coverage'
            elif max(candidate[k] for k in ('validation_relative_error', 'training_relative_error',
                                            'sample_relative_spread')) > model['max_relative_error']:
                reason = 'uncertain-cost-model'
            else:
                features = _features(profile, version)
                if not _finite_vector(features, len(feature_names)):
                    raise ValueError('invalid proposal resource features')
                if any(v < low or v > high
                       for name, values in (('features', features), ('shape', _profile_shape(profile, version)))
                       for v, low, high in zip(values, candidate[name + '_lower'], candidate[name + '_upper'])):
                    reason = 'calibration-extrapolation'
                else:
                    score = float(np.dot(features, entry['coefficients']))
                    if not math.isfinite(score) or score <= 0:
                        score, reason = None, 'invalid-model-prediction'
            if reason:
                reasons.add(reason)
            scores.append(score)
        return TuningProposal(request.digest, self.digest, tuple(scores), applicable=not reasons,
                              reason=','.join(sorted(reasons)) if reasons else 'calibrated-public-gemm-cost')

    def proposer(self, compiler):
        return lambda request: self.propose(request, compiler=compiler)

    def save(self, path):
        with Path(path).open('x', encoding='utf-8') as stream:
            json.dump(dict(sha256=self.digest, model=self.data), stream, indent=2, allow_nan=False)
            stream.write('\n')

    @classmethod
    def load(cls, path):
        envelope = json.loads(Path(path).read_text(encoding='utf-8'))
        if _digest(envelope['model']) != envelope['sha256']:
            raise ValueError('calibrated model checksum mismatch')
        return cls(envelope['model'])
