"""Small public scheduling contract; instruction choices remain compiler-owned."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class BlockPolicy:
    """Configure block reuse and loop pipelining independently of arithmetic.

    Logical block extents remain source-function parameters. ``local`` confines
    reuse to one program; ``none`` also disables loop-invariant hoisting and
    early packed snapshots. Pipeline depth bounds simultaneously prepared
    operand groups, not threads. It is an upper bound, not a demand for prefetch.
    """

    reuse: str = 'auto'
    pipeline: str | int = 'auto'

    def __post_init__(self):
        if self.reuse not in {'auto', 'local', 'none'}:
            raise ValueError('reuse must be auto, local or none')
        if self.pipeline != 'auto' and (type(self.pipeline) is not int or not 1 <= self.pipeline <= 4):
            raise ValueError('pipeline must be auto or a depth from 1 through 4')

    def to_dict(self):
        return {'reuse': self.reuse, 'pipeline': self.pipeline}


DEFAULT_POLICY = BlockPolicy()


def apply(schedule, policy, *, automatic=False):
    """Carry public constraints without discarding an expert's matrix geometry."""
    if not isinstance(policy, BlockPolicy):
        raise TypeError('policy must be BlockPolicy')
    if schedule.matrix_engine not in {'sme', 'sve'}:
        return schedule
    changes = dict(_block_policy=policy, _block_automatic=automatic or schedule._block_automatic)
    if policy.reuse != 'auto' and schedule.shared_packing:
        changes.update(shared_packing=False, preparation_splits=1)
    return replace(schedule, **changes)
