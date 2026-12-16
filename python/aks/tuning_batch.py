"""Opt-in native batch calibration with a shared repetition count for all candidates."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class NativeBatchPolicy:
    min_duration_ns: int = 2_000_000
    max_repetitions: int = 65536

    def __post_init__(self):
        if type(self.min_duration_ns) is not int or not 1 <= self.min_duration_ns <= 1_000_000_000:
            raise ValueError('min_duration_ns must be an integer in [1, 1000000000]')
        if type(self.max_repetitions) is not int or not 1 <= self.max_repetitions <= 1 << 20:
            raise ValueError('max_repetitions must be an integer in [1, 1048576]')

    def to_dict(self):
        return asdict(self)


def validate_batch_policy(policy, objective, repetitions):
    if policy is None:
        return
    if not isinstance(policy, NativeBatchPolicy):
        raise TypeError('expected NativeBatchPolicy')
    if objective != 'native':
        raise ValueError('batch calibration requires the native objective')
    if repetitions > policy.max_repetitions:
        raise ValueError('initial repetitions exceed native batch limit')


def validate_calibration(report):
    if 'batch_policy' not in report:
        if 'calibration' in report:
            raise ValueError('calibration requires a native batch policy')
        return
    policy = NativeBatchPolicy(**report['batch_policy'])
    if report['schema'] != 4:
        raise ValueError('native batch policy requires report schema 4')
    initial = report['repetitions']
    if type(initial) is not int or not 1 <= initial <= policy.max_repetitions:
        raise ValueError('invalid initial calibration repetitions')
    record = report['calibration']
    indices = [r['index'] for r in report['candidates'] if r['status'] == 'measured']
    if not indices or record['candidate_indices'] != indices or not record['rounds']:
        raise ValueError('calibration candidate coverage')
    count = initial
    for index, row in enumerate(record['rounds']):
        values = row['samples_ns']
        if (type(row['repetitions']) is not int or row['repetitions'] != count
                or len(values) != len(indices)
                or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in values)):
            raise ValueError('invalid calibration samples or repetitions')
        reached = min(values) * count >= policy.min_duration_ns
        terminal = reached or count == policy.max_repetitions
        if terminal != (index == len(record['rounds']) - 1):
            raise ValueError('calibration stopped at the wrong round')
        if not terminal:
            count = min(count * 2, policy.max_repetitions)
    reason = 'target-duration' if reached else 'max-repetitions'
    if type(record['repetitions']) is not int or record['repetitions'] != count or record['reason'] != reason:
        raise ValueError('calibration outcome mismatch')
