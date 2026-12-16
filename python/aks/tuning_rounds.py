"""Complete paired rounds shared by single-kernel and whole-program searches."""

import math


def paired_order(count, index):
    """Historical rotation retained for persisted reports."""
    order = list(range(count))
    offset = index % count
    order = order[offset:] + order[:offset]
    return order if (index // count) % 2 == 0 else order[::-1]


def balanced_order(count, index):
    order = list(range(count))
    offset = (index // 2) % count
    order = order[offset:] + order[:offset]
    return order if index % 2 == 0 else order[::-1]


def report_order(report, count, index):
    scheme = report.get('order_scheme', 'rotating-block-v1')
    if scheme == 'rotating-block-v1':
        return paired_order(count, index)
    if scheme == 'adjacent-reverse-v1':
        return balanced_order(count, index)
    raise ValueError('unknown tuning measurement order scheme')


def paired_rounds(indices, rounds, *, measure, expired, check_context, order=balanced_order):
    indices = tuple(indices)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('paired rounds require distinct candidate indices')
    samples, orders = {i: [] for i in indices}, []
    for iteration in range(rounds):
        if expired(): break
        check_context()
        current = [indices[i] for i in order(len(indices), iteration)]
        for index in current:
            value = measure(index)
            if not math.isfinite(value) or value <= 0:
                raise RuntimeError('timer returned a nonpositive or nonfinite measurement')
            samples[index].append(value)
        orders.append(current)
        check_context()
    if len(orders) < 2:
        raise TimeoutError('budget exhausted before two complete paired rounds; no winner selected')
    return samples, orders
