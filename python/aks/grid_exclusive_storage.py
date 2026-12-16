"""Mutually exclusive owner preparations under a hard storage budget."""
import math

from .grid_preparation_guards import _value_key, index_preparation_scopes, scope_guards, simplify


def exclusive(left, right):
    if left is None or right is None:
        return False
    return all(any((name, not value) in b for name, value in a) for a in left for b in right)


def compact(kernel, records, ranges, offsets, extent, domain_axes):
    """Reuse only allocations whose emitted preparation guards cannot coincide."""
    if not domain_axes:
        return offsets, extent
    scopes = scope_guards(kernel)
    sizes = {start: end - start for start, end in ranges}
    groups = {}
    aliases = index_preparation_scopes(records) if any(r.duplicate for r in records) else None
    for record in records:
        group = groups.setdefault(offsets[record.base], dict(size=sizes[record.base], clauses=[]))
        if group['size'] != sizes[record.base]:
            return offsets, extent
        if record.scalar_index is not None:
            # Scalar preparation scratch may already overlap the compute tail.
            group['clauses'].append(())
        else:
            source_scopes = aliases[_value_key(record)] if aliases is not None else (record.scope,)
            for scope in source_scopes:
                group['clauses'].extend(scopes.get(scope, [()]))
    banks, placement = [], {}
    for offset, group in sorted(groups.items(), key=lambda item: (-item[1]['size'], item[0])):
        clauses = simplify(group['clauses'])
        selected = next((bank for bank in banks if all(exclusive(clauses, p) for p in bank['guards'])), None)
        if selected is None:
            selected = dict(size=group['size'], guards=[], offsets=[])
            banks.append(selected)
        selected['guards'].append(clauses)
        selected['offsets'].append(offset)
    total = 0
    for bank in banks:
        total = (total + 63) // 64 * 64
        for offset in bank['offsets']:
            placement[offset] = total
        total += bank['size']
    if total >= extent:
        return offsets, extent
    return {original: placement[offset] for original, offset in offsets.items()}, total


def validate(plan):
    """Cross-check actual overlaps against the final adapter's Boolean guards."""
    from .grid_shared_domain import ordered_reads
    reads = ordered_reads(plan)
    if not plan.domain_axes or len(plan.preparation_guards) != len(reads):
        raise ValueError('exclusive preparation requires guarded owner-local execution')
    spans = []
    for read in reads:
        axes = (*read.axes, *((-1,) if read.iteration else ()))
        count = math.prod(n for a, n in zip(axes, read.grid) if a not in plan.domain_axes)
        end = read.base + read.bytes * count
        if read.base < 0 or end > plan.domain_bytes:
            raise ValueError('exclusive preparation exceeds its owner workspace')
        spans.append((read.base, end))
    overlap = False
    for i, (begin, end) in enumerate(spans):
        for j in range(i):
            other_begin, other_end = spans[j]
            if begin < other_end and other_begin < end:
                overlap = True
                if not exclusive(plan.preparation_guards[i], plan.preparation_guards[j]):
                    raise ValueError('overlapping preparations can execute together')
    if not overlap:
        raise ValueError('exclusive preparation has no shared storage')
    return plan
