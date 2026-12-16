"""Select scalar preparation and shared-ZA mode boundaries as one plan."""
from .vector_phases import walk


def lower(program, target, rebuild):
    if ('sme-fa64' not in target.features or not program.sve_bits
            or program.sve_bits != target.sve_bits or target.sve_bits != target.sme_bits):
        return program
    original = tuple(walk(program.body))
    # Only speculate a second lowering for costly integer preparation in an
    # existing shared-ZA program. Plain integer/SVE kernels keep their path.
    if (not any(i.op == 'arm_integer_trunc_div' for i in original)
            or not any(i.op == 'arm_stream' and i.attrs == {'shared_za': True} for i in original)):
        return program
    from .uniform_integer import preparation_scope
    from .retained_streams import lower as coalesce
    allowed = None
    # One initial plan and at most one restricted rebuild: an incompatible
    # sibling must not discard independently legal regions. Never splice SSA
    # from separate lowerings or loosen ZA ownership to recover a selection.
    for attempt in range(2):
        with preparation_scope(allowed) as origins:
            candidate = rebuild()
        marked = {i.result for i in walk(candidate.body) if i.attrs.get('uniform_integer')}
        if not marked or candidate.workspace_bytes > program.workspace_bytes:
            return program
        selected = coalesce(candidate, target, require_uniform=True)
        covered = {i.result for stream in walk(selected.body) if stream.attrs.get('retained_loop')
                   for i in walk(stream.body) if i.attrs.get('uniform_integer')}
        # A selected loop's zero/single-trip fallback shares these SSA values.
        if marked <= covered:
            return selected
        if attempt or not marked <= origins.keys():
            return program
        # An expression used inside and outside selected regions is excluded
        # everywhere. The second proof must still cover every emitted marker.
        allowed = ({origins[v] for v in marked & covered}
                   - {origins[v] for v in marked - covered})
        if not allowed:
            return program
