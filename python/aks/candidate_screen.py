"""Source-work screening before expensive lowering, without timing kernels."""
import math

from .source_tile_work import source_cost, work_score

POLICY = 'source-work-and-reduction-diversity-v2'
REFINEMENT_LIMIT = 3


def metrics(work, specs, tensors, tiles, resources):
    lanes = max(1, resources.target.sme_bits // 32)
    padded = 0
    capacity = 0
    for matrix in work['matrices']:
        rows, columns, depth = matrix['shape']
        half = matrix.get('dtype', 'f32') in ('f16', 'bf16')
        group = 2 if half else 1
        volume = (math.ceil(rows / lanes) * lanes * math.ceil(columns / lanes) * lanes
                  * math.ceil(depth / group) * group)
        padded += (volume - rows * columns * depth) * matrix['invocations'] * (4 // group)
        itemsize = 2 if half else 4
        capacity = max(capacity, (rows + columns) * depth * itemsize + rows * columns * 4)
    trips = tuple(math.ceil(tensors[spec.tensor].shape[spec.axis] / tiles[name])
                  for name, spec in specs.items() if spec.kind == 'reduction')
    return dict(work_score=work_score(work, lanes) + padded,
                matrix_live_capacity=capacity, reduction_trips=trips)


def shortlist(records):
    valid = [record for record in records if record['status'] == 'profiled']
    if not valid or records[0]['status'] != 'profiled':
        return [0]
    best = min(valid, key=lambda record: (record['work_score'], record['index']))
    compact = min(valid, key=lambda record: (
        math.prod(record['reduction_trips']), record['matrix_live_capacity'],
        record['work_score'], record['index']))
    return list(dict.fromkeys((0, best['index'], compact['index'])))


def screen(entry, bound, ranked, specs, tensors, resources, *, initial=None, source_profiles=None):
    from .frontend import FrontendError
    from .grid_context import grid_scope
    fn = entry.function
    records, traces = [], dict(initial or {})
    profiles = {} if source_profiles is None else source_profiles
    for index, row in enumerate(ranked):
        record = dict(index=index, tiles=row['tiles'])
        try:
            if index not in traces:
                selected = bound.signature.bind(*bound.args, **bound.kwargs)
                selected.arguments.update(row['tiles'])
                arguments, _, schema = fn._bind_artifact(selected.args, selected.kwargs)
                grid = entry._resolve(schema)
                with grid_scope(grid):
                    traced = fn._trace_bound(arguments)
                traces[index] = arguments, grid, traced
            arguments, grid, traced = traces[index]
            if index not in profiles:
                profiles[index] = source_cost(traced[0], grid)
            work = profiles[index]
            record.update(status='profiled', **metrics(work, specs, tensors, row['tiles'], resources))
        except (ValueError, TypeError, NotImplementedError, FrontendError) as error:
            record.update(status='unknown', reason=str(error) or type(error).__name__)
        records.append(record)
    selected = shortlist(records)
    report = dict(policy=POLICY, records=records, selected_indices=selected,
                  refinement_limit=REFINEMENT_LIMIT, units='analytical-work-not-time',
                  matrix_capacity_is_cache_traffic=False)
    return report, traces
