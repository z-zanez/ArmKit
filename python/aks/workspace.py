"""Buffer-granularity liveness and interference allocation for shared loop IR."""

from dataclasses import replace
from itertools import combinations


ADDRESS_ARGUMENT = {
    'workspace_load': 0, 'workspace_store': 0, 'pack_store': 0,
    'pack_store4': 0, 'pack_copy4bytes': 0, 'pack_store16bytes': 0, 'pack_store8halfs': 0,
    'arm_workspace_load': 1, 'arm_workspace_load_i32': 1,
    'arm_workspace_store': 1, 'arm_workspace_store_i32': 1,
    'arm_za_workspace_load_horizontal': 1, 'arm_za_workspace_store_vertical': 1,
    'arm_za_workspace_store_horizontal': 1,
    'arm_workspace_store_half_bits': 1,
    'arm_packed_load': 1, 'arm_integer_load': 1, 'arm_half_load': 1,
    'arm_load_i8': 1, 'arm_load_f16': 1, 'arm_load_bf16': 1,
    'arm_f64_panel_load': 1, 'arm_f64_panel_store': 1,
}
ADDRESS_OPERATIONS = {'add', 'sub', 'mul', 'idiv', 'rem', 'cast', 'select', 'if_value'}
LOOPS = {'for', 'reduce', 'reduce_group'}


def rotation_layout(buffers, pairs):
    """Place distinct rotating tensor pairs before smaller control storage."""
    identity = {base: base for base in buffers}
    groups = sorted({tuple(sorted(pair)) for pair in pairs})
    seen = set()
    for a, b in groups:
        if a == b or a not in buffers or b not in buffers or a in seen or b in seen:
            raise ValueError('invalid rotation buffer pair')
        if not buffers[a]['size'] or buffers[a]['size'] != buffers[b]['size']:
            raise ValueError('rotation buffers must have equal nonzero capacity')
        seen.update((a, b))
    if not groups or any(v['pinned'] or v['size'] % 64 for v in buffers.values()):
        return identity
    ordered = [b for pair in sorted(groups, key=lambda p: (-buffers[p[0]]['size'], p)) for b in pair]
    ordered += sorted(buffers.keys() - seen)
    offsets, end = {}, 0
    for base in ordered:
        offsets[base] = end
        end += buffers[base]['size']
    if end > max((base + row['size'] for base, row in buffers.items()), default=0):
        return identity
    return offsets


def plan_workspace(program, buffers, *, rotation_pairs=()):
    """Rewrite annotated bases after solving loop-carried buffer liveness.

    workspace_begin marks a complete overwrite, not a partial store. Ordinary
    stores still use the allocation and cannot kill other live contents.
    Input packing and opaque matrix scratch remain live for the whole call.
    """
    enabled = program.schedule.workspace_reuse
    roots, uses, definitions, accesses = {}, {}, {}, set()
    instructions = program.setup + program.body
    direct_flags = set()

    def references(block):
        for ins in block:
            if (ins.op == 'constant' and ins.result is not None
                    and ins.result.dtype == 'bool' and ins.attrs.get('value') is True):
                direct_flags.add(ins.result.name)
            ref = ins.attrs.get('_workspace_base')
            if ins.op == 'constant' and ref is not None:
                roots[ins.result.name] = {ref}
            references(ins.body)
            if ins.result is not None and ins.op in ADDRESS_OPERATIONS:
                roots[ins.result.name] = set().union(*(roots.get(v.name, set()) for v in ins.args))
            current = set()
            # These loads select either an input or workspace. A proven direct
            # input load has no workspace address to track or keep alive.
            direct = (ins.op in {'arm_packed_load', 'arm_integer_load', 'arm_half_load'}
                      and ins.args[3].name in direct_flags)
            if ins.op in ADDRESS_ARGUMENT and not direct:
                current = roots.get(ins.args[ADDRESS_ARGUMENT[ins.op]].name, set())
                if not current: raise ValueError('untracked workspace address: ' + ins.op)
            elif ins.op in {'arm_gather', 'arm_scatter_store'} and 'workspace' in ins.attrs:
                if ref is None: raise ValueError('untracked indexed workspace address')
                current = {ref}
            if ins.op == 'workspace_begin':
                definitions[id(ins)] = {ins.attrs['buffer']}
            elif ins.op == 'workspace_touch':
                current = set(ins.attrs['buffers'])
            elif ins.op == 'arm_gather' and ins.attrs.get('dynamic_workspace'):
                current = roots.get(ins.args[4].name, set())
                if not current: raise ValueError('untracked dynamic gather address')
            uses[id(ins)] = set(current)
            accesses.update(current)
            if (current | definitions.get(id(ins), set())) - buffers.keys():
                raise ValueError('workspace reference lacks an allocation')

    if enabled: references(instructions)
    edges = set()
    previous_clique = set()

    def clique(values):
        nonlocal previous_clique
        # A lifetime marker can survive after all accesses to its buffer vanish.
        # Such an allocation receives no storage and cannot constrain live ones.
        current = values & accesses
        added = current - previous_clique
        # Pairs wholly in the previous clique already exist, even across regions
        # and fixed-point iterations. Retain only one set, not a history cache.
        for base in added:
            edges.update((base, other) if base < other else (other, base)
                         for other in current if other != base)
        previous_clique = current

    def live_block(block, after):
        live = set(after)
        for ins in reversed(block):
            outside = live.copy()
            if ins.op in LOOPS:
                while True:
                    before = outside | live_block(ins.body, live)
                    if before == live: break
                    live = before
            elif ins.op == 'while':
                split = ins.attrs['condition_count']
                live = set()
                while True:
                    body_live = live_block(ins.body[split:], live)
                    before = live_block(ins.body[:split], outside | body_live)
                    if before == live: break
                    live = before
            elif ins.op in {'if', 'if_value'}:
                live |= live_block(ins.body, outside)
            elif ins.op == 'if_values':
                split = ins.attrs['then_count']
                live = live_block(ins.body[:split], outside) | live_block(ins.body[split:], outside)
            elif ins.op in ('arm_tile', 'arm_stream'):
                live = live_block(ins.body, outside)
            elif ins.body:
                raise ValueError('unknown workspace control region: ' + ins.op)
            current, killed = uses[id(ins)], definitions.get(id(ins), set())
            clique(live | current | killed)
            live = (live - killed) | current
        return live

    offsets = {base: base for base in buffers}
    size, report = program.workspace_bytes, None
    if not enabled and rotation_pairs:
        grouped = rotation_layout(buffers, rotation_pairs)
        if grouped != offsets:
            offsets = grouped
            report = dict(version=1, policy='distinct-rotation-pairs', original_bytes=size, allocated_bytes=size,
                          allocations=[dict(base=b, offset=offsets[b], size=v['size'], pinned=v['pinned'],
                                            accessed=bool(v['size'])) for b, v in sorted(buffers.items())],
                          interference=[list(pair) for pair in combinations(sorted(buffers), 2)])
    if enabled:
        live_block(instructions, set())
        pinned = {base for base in accesses if buffers[base]['pinned']}
        for base in pinned:
            edges.update(tuple(sorted((base, other))) for other in accesses if other != base)
        adjacent = {base: set() for base in buffers}
        for a, b in edges:
            adjacent[a].add(b)
            adjacent[b].add(a)
        offsets, end = {}, 0
        for base in sorted(pinned):
            position = base if pinned == accesses else (end + 63) // 64 * 64
            offsets[base] = position
            end = position + buffers[base]['size']
        ordered = sorted(accesses - pinned, key=lambda b: (-buffers[b]['size'], b))
        for base in ordered:
            length, position = buffers[base]['size'], 0
            occupied = sorted((offsets[b], offsets[b] + buffers[b]['size'])
                              for b in adjacent[base] if b in offsets and buffers[b]['size'])
            for start, stop in occupied:
                if position + length <= start: break
                if position < stop: position = (stop + 63) // 64 * 64
            offsets[base] = position
        for base in buffers: offsets.setdefault(base, 0)
        size = max((offsets[b] + buffers[b]['size'] for b in accesses), default=0)
        # A heuristic must never require more scratch than the original plan.
        if size > program.workspace_bytes:
            offsets = {base: base for base in buffers}
            size = program.workspace_bytes
        from .storage_placement import compact_offsets
        offsets = compact_offsets({b: buffers[b]['size'] for b in accesses}, adjacent,
                                  offsets, fixed=pinned)
        size = max((offsets[b] + buffers[b]['size'] for b in accesses), default=0)
        for a, b in edges:
            if buffers[a]['size'] and buffers[b]['size'] and not (
                    offsets[a] + buffers[a]['size'] <= offsets[b] or
                    offsets[b] + buffers[b]['size'] <= offsets[a]):
                raise ValueError('overlapping live workspace allocations')
        report = dict(version=1, original_bytes=program.workspace_bytes, allocated_bytes=size,
                      allocations=[dict(base=b, offset=offsets[b], size=v['size'], pinned=v['pinned'],
                                        accessed=b in accesses) for b, v in sorted(buffers.items())],
                      interference=[list(pair) for pair in sorted(edges)])

    relocations = []

    def rewrite(block):
        result = []
        for ins in block:
            if ins.op in {'workspace_begin', 'workspace_touch'}: continue
            attrs = dict(ins.attrs)
            base = attrs.pop('_workspace_base', None)
            unit = attrs.pop('_workspace_unit', 1)
            addend = attrs.pop('_workspace_addend', 0)
            if base is not None:
                if ins.op == 'constant':
                    attrs['value'] = offsets[base] // unit + addend
                    relocations.append((ins.result.name, offsets[base], unit, addend))
                else: attrs['workspace'] = offsets[base]
            if ins.op in {'while', 'if_values'}:
                boundary = 'condition_count' if ins.op == 'while' else 'then_count'
                split = attrs[boundary]
                first = rewrite(ins.body[:split])
                body = first + rewrite(ins.body[split:])
                attrs[boundary] = len(first)
            else: body = rewrite(ins.body)
            result.append(replace(ins, attrs=attrs, body=body))
        return result

    return replace(program, setup=rewrite(program.setup), body=rewrite(program.body),
                   workspace_bytes=size, workspace_plan=report,
                   preparations=tuple(replace(region, buffer=offsets[region.buffer]) for region in program.preparations),
                   allocations=tuple((offsets[base], row['size'] if not enabled or base in accesses else 0,
                                      row['pinned']) for base, row in sorted(buffers.items())),
                   workspace_references=tuple(relocations))
