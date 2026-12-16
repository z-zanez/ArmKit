"""Explicit resource pruning using the compiler's actual lowering, not timing guesses."""

from dataclasses import asdict, dataclass

from .runtime import CompilationEstimate
from .tuning_order import prepare_search_order
from .tuning_workspace import workspace_available


@dataclass(frozen=True)
class PreflightPolicy:
    max_source_bytes: int | None = None
    max_tasks: int | None = None

    def __post_init__(self):
        for name in ('max_source_bytes', 'max_tasks'):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f'{name} must be None or a nonnegative integer')

    def to_dict(self):
        return asdict(self)

    def rejection(self, estimate, workspace_available):
        if not isinstance(estimate, CompilationEstimate):
            raise TypeError('compiler.inspect must return CompilationEstimate')
        if estimate.workspace_bytes > workspace_available: return 'workspace'
        if self.max_source_bytes is not None and estimate.source_bytes > self.max_source_bytes: return 'source'
        if self.max_tasks is not None and estimate.task_count > self.max_tasks: return 'tasks'
        return None


def validate_preflight(report):
    policy = PreflightPolicy(**report['preflight_policy'])
    rows = report['candidates']
    ref = report.get('selection_policy', {}).get('reference_index')
    if ref is not None and (type(ref) is not int or not 0 <= ref < len(rows)):
        raise ValueError('invalid reference index')
    order, _ = prepare_search_order(report.get('search_order'), len(rows), report['max_candidates'], ref)
    shared = report.get('workspace_policy')
    retained = shared['capacity_bytes'] if shared is not None else 0
    for index in order:
        row = rows[index]
        if type(row.get('build_attempted')) is not bool:
            raise ValueError('missing build-attempt evidence')
        if 'preflight' not in row:
            if row['status'] not in ('unsupported', 'budget-skipped') or row['build_attempted']:
                raise ValueError('missing preflight estimate')
            continue
        estimate = CompilationEstimate(**row['preflight'])
        available = workspace_available(shared, report['workspace_limit'], retained)
        reason = policy.rejection(estimate, available)
        if reason:
            expected = 'workspace-skipped' if reason == 'workspace' else 'resource-skipped'
            if row['status'] != expected or row.get('preflight_reason') != reason or row['build_attempted']:
                raise ValueError('resource pruning evidence mismatch')
        elif row['status'] in ('measured', 'binary-equivalent'):
            if not row['build_attempted'] or row['workspace_bytes'] != estimate.workspace_bytes:
                raise ValueError('compiled workspace disagrees with preflight')
            if shared is None and row['status'] == 'measured': retained += estimate.workspace_bytes
        elif row['status'] not in ('unsupported', 'budget-skipped'):
            raise ValueError('unexpected post-preflight status')
        elif row['build_attempted'] != (row['status'] == 'unsupported'):
            raise ValueError('invalid post-preflight build evidence')
    if retained != report['retained_workspace_bytes']:
        raise ValueError('retained workspace disagrees with preflight')
