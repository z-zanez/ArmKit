"""Jointly choose demand-guarded captures and a closed, peeled ZA lifetime."""
from .vector_phases import walk


def lower(program, target, rebuild):
    if ('sme-fa64' not in target.features or not program.sve_bits
            or program.sve_bits != target.sve_bits or target.sve_bits != target.sme_bits):
        return program
    instructions = tuple(walk(program.body))
    if (not any(i.attrs.get('invariant_product') for i in instructions)
            or not any(i.attrs.get('resident_state') == 'load' for i in instructions)):
        return program
    from .loop_capture_entry import preparation_scope
    from .za_stream_lifetimes import lower as retain
    allowed = None
    for attempt in range(2):
        try:
            with preparation_scope(allowed):
                candidate = rebuild()
        except (ValueError, NotImplementedError):
            # A valid preceding lowering must survive an unsupported candidate.
            # Unexpected compiler failures remain visible to the caller.
            return program
        guards = [i for i in walk(candidate.body) if i.attrs.get('lazy_loop_capture')]
        marked = {i.attrs.get('capture_entry_origin') for i in guards}
        if not marked or None in marked or candidate.workspace_bytes > program.workspace_bytes:
            return program
        selected = retain(candidate,target,peel_entry=True,origins=marked)
        covered = {i.attrs.get('capture_entry_origin') for i in walk(selected.body)
                   if i.attrs.get('retained_lifetime')}
        # Every occurrence of a selected class must be transformed. A matching
        # sibling's success cannot justify guarded entry in an unselected loop.
        remaining = {i.attrs.get('capture_entry_origin') for i in walk(selected.body)
                     if i.op=='for' and i.attrs.get('capture_entry_origin') in marked
                     and not i.attrs.get('resident_entry') and not i.attrs.get('resident_tail')}
        if marked <= covered and not remaining:
            return selected
        if attempt:
            return program
        allowed = (marked & covered) - remaining
        if not allowed:
            return program
