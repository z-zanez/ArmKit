"""Prespecified, balanced confirmation; not a guarantee against future regressions."""

from dataclasses import asdict, dataclass
import math
import statistics


@dataclass(frozen=True)
class ConfirmationPolicy:
    reference_index: int
    min_speedup: float = 1.03
    alpha: float = .05
    rounds: int = 64

    def __post_init__(self):
        if type(self.reference_index) is not int or self.reference_index < 0:
            raise ValueError('reference_index must be a nonnegative integer')
        if type(self.rounds) is not int or not 32 <= self.rounds <= 4096 or self.rounds % 4:
            raise ValueError('confirmation rounds must be a multiple of four in [32, 4096]')
        for name in ('min_speedup', 'alpha'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'{name} must be finite')
            object.__setattr__(self, name, float(value))
        if self.min_speedup < 1 or not 0 < self.alpha < .5:
            raise ValueError('min_speedup must be >= 1 and alpha must be in (0, .5)')

    def to_dict(self):
        return asdict(self)

    def validate_space(self, count, max_candidates):
        if self.reference_index >= min(count, max_candidates):
            raise ValueError('reference configuration must fit the candidate budget')


def confirmation_order(index):
    return ['reference', 'candidate'] if index % 4 in (0, 3) else ['candidate', 'reference']


def confirmation_summary(reference, candidate, policy):
    if len(reference) != len(candidate) or len(reference) > policy.rounds:
        raise ValueError('invalid confirmation sample count')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (*reference, *candidate)):
        raise ValueError('invalid confirmation samples')
    ratios = [r / c for r, c in zip(reference, candidate)]
    if any(not math.isfinite(v) or v <= 0 for v in ratios):
        raise ValueError('invalid confirmation ratios')
    blocks = [statistics.median(ratios[i:i + 4]) for i in range(0, len(ratios) - 3, 4)]
    wins = sum(value > policy.min_speedup for value in blocks)
    # Exact upper tail for independent Bernoulli(1/2) signs. Grouping balances
    # launch order; it does not establish independence of timing blocks.
    tail = sum(math.comb(len(blocks), k) for k in range(wins, len(blocks) + 1)) / (2 ** len(blocks))
    complete = len(reference) == policy.rounds
    return {'method': 'balanced-block-sign-v1', 'block_ratios': blocks,
            'wins': wins, 'blocks': len(blocks), 'sign_tail': tail,
            'complete': complete, 'accepted': complete and tail <= policy.alpha}
