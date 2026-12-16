"""Buffer access windows for cost diagnostics, separate from allocation size.

These are conservative slot-granularity footprints of lowered regions, not
cache misses or physical traffic. Unresolved references remain explicit.
"""
from .workspace import ADDRESS_ARGUMENT, ADDRESS_OPERATIONS
from .arm_work import MATRIX_OPS


def union_bytes(ranges):
    end = total = 0
    for start, stop in sorted(ranges):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def access_windows(program):
    captured = getattr(program, 'storage_analysis', None)
    if captured is not None:
        return captured
    allocations = tuple(program.allocations)
    roots = {name: {offset} for name, offset, _, _ in program.workspace_references}
    direct = set()
    regions = []
    accesses = {}
    position = 0

    def ranges(bases):
        return [(base, base + size) for base, size, _ in allocations if base in bases]

    def visit(block, path=()):
        nonlocal position
        used, unknown, matrix = set(), 0, False
        for index, ins in enumerate(block):
            position += 1
            ordinal = position
            if ins.op == 'constant' and ins.result is not None and ins.result.dtype == 'bool' and ins.attrs.get('value') is True:
                direct.add(ins.result.name)
            nested, unresolved, product = visit(ins.body, path + (index,)) if ins.body else (set(), 0, False)
            if ins.result is not None and ins.op in ADDRESS_OPERATIONS:
                roots[ins.result.name] = set().union(*(roots.get(v.name, set()) for v in ins.args))
            current = set()
            address = ADDRESS_ARGUMENT.get(ins.op)
            bypass = (ins.op in {'arm_packed_load', 'arm_integer_load', 'arm_half_load'}
                      and len(ins.args) > 3 and ins.args[3].name in direct)
            if address is not None and not bypass:
                current = roots.get(ins.args[address].name, set())
                if not current:
                    unresolved += 1
            elif 'workspace' in ins.attrs:
                base = ins.attrs['workspace']
                current = {base} if any(a == base for a, _, _ in allocations) else set()
                if not current:
                    unresolved += 1
            for base in current:
                use = accesses.setdefault(base, [ordinal, ordinal, 0])
                use[0] = min(use[0], ordinal)
                use[1] = max(use[1], ordinal)
                use[2] += 1
            current |= nested
            product |= ins.op in MATRIX_OPS
            if ins.body and ins.op in ('for', 'arm_stream', 'arm_tile', 'vector_phase'):
                regions.append(dict(path=list(path + (index,)), kind=ins.op,
                                    contains_matrix=product, slots=sorted(current),
                                    accessed_bytes=union_bytes(ranges(current)),
                                    unresolved_accesses=unresolved))
            used |= current
            unknown += unresolved
            matrix |= product
        return used, unknown, matrix

    used, unknown, _ = visit((*program.setup, *program.body))
    slots = [dict(offset=base, size=size, pinned=pinned,
                  first_use=accesses[base][0], last_use=accesses[base][1],
                  syntactic_accesses=accesses[base][2])
             for base, size, pinned in allocations if base in accesses]
    return dict(version=1, slots=slots, regions=regions,
                accessed_bytes=union_bytes(ranges(used)),
                unresolved_accesses=unknown, allocation_bytes=program.workspace_bytes,
                tracked_references=len(program.workspace_references),
                allocation_count=len(allocations),
                scope='lowered-slot-access-windows', actual_cache_traffic=False,
                ordinal_is_dynamic_time=False)


def shared_access_windows(program, shared_map, shared_bytes, domain_axes):
    """Capture access ownership before shared packing erases private relocation data."""
    report = access_windows(program)
    shared = set(shared_map)
    allocations = {}
    for base, size, _ in program.allocations:
        allocations[base] = max(size, allocations.get(base, 0))
    for slot in report['slots']:
        slot['scope'] = ('owner-prepared' if domain_axes else 'grid-prepared') if slot['offset'] in shared else 'worker-private'
    for region in report['regions']:
        region['private_accessed_bytes'] = union_bytes(
            (base, base + allocations[base]) for base in region['slots'] if base not in shared)
        region['prepared_accessed_bytes'] = union_bytes(
            (base, base + allocations[base]) for base in region['slots'] if base in shared)
    report['prepared_scope'] = 'owner' if domain_axes else 'grid'
    report['prepared_reservation_bytes'] = shared_bytes
    report['coordinates'] = 'before-shared-relocation'
    return report
