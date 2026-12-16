"""Join mutually exclusive private programs without losing either fallback."""
from dataclasses import replace

from .lowering import Instruction


def guarded_program(fallback, alternate, guard_setup, condition, opposite):
    """Reuse one opaque scratch arena; callers supply disjoint SSA namespaces.

    Both branches are finalized whole calls. Their input/output ABI agrees,
    and no prepared data survives the branch. Internal allocation interference
    is already resolved; different branches cannot execute concurrently.
    """
    if (fallback.kernel is not alternate.kernel or fallback.schedule != alternate.schedule
            or fallback.stride_count != alternate.stride_count
            or fallback.region_plan or alternate.region_plan):
        raise ValueError('guarded programs require identical private call contracts')
    guards = {ins.result:ins for ins in guard_setup if ins.result is not None}
    negative = guards.get(opposite)
    if (condition.dtype != 'bool' or opposite.dtype != 'bool' or negative is None
            or negative.op != 'logical_not' or negative.args != (condition,)):
        raise ValueError('guarded branches must have complementary conditions')
    immutable = {'constant', 'stride', 'eq', 'ne', 'lt', 'le', 'gt', 'ge',
                 'and', 'logical_and', 'logical_or', 'logical_not'}
    seen = set()
    for ins in guard_setup:
        if (ins.body or ins.op not in immutable or ins.result is None
                or any(arg not in seen for arg in ins.args)):
            raise ValueError('guarded selection must depend only on immutable descriptors')
        seen.add(ins.result)
    if condition not in seen:
        raise ValueError('missing guarded condition definition')

    def definitions(block):
        names = set()
        for ins in block:
            if 'workspace' in ins.attrs:
                raise ValueError('direct workspace attributes require explicit arena relocation')
            if ins.result is not None:
                names.add(ins.result.name)
            for key in ('iv', 'acc'):
                if key in ins.attrs:
                    names.add(ins.attrs[key].name)
            for key in ('accs', 'results'):
                names.update(value.name for value in ins.attrs.get(key, ()))
            names.update(definitions(ins.body))
        return names

    occupied = definitions(guard_setup)
    for program in (fallback, alternate):
        current = definitions(program.setup + program.body)
        if occupied.intersection(current):
            raise ValueError('guarded programs require disjoint SSA definitions')
        occupied.update(current)
    references = []
    names = set()
    for program in (fallback, alternate):
        for name, base, unit, addend in program.workspace_references:
            if name in names or base % unit:
                raise ValueError('guarded workspace references require unique aligned definitions')
            names.add(name)
            references.append((name, 0, unit, base//unit + addend))
    size = max(fallback.workspace_bytes, alternate.workspace_bytes)
    return replace(fallback, setup=[], body=guard_setup + [
        Instruction('if', args=(condition,), body=alternate.setup + alternate.body),
        Instruction('if', args=(opposite,), body=fallback.setup + fallback.body)],
        workspace_bytes=size, preparations=(), allocations=((0, size, True),) if size else (),
        workspace_references=tuple(references), workspace_plan=dict(
            version=1, policy='exclusive-private-programs', allocated_bytes=size,
            original_bytes=fallback.workspace_bytes + alternate.workspace_bytes,
            allocations=[dict(base=0, offset=0, size=size, pinned=True, accessed=True)] if size else [],
            interference=[],
            branch_bytes=[fallback.workspace_bytes, alternate.workspace_bytes]))
