"""Conservative effects and SSA dependencies for straight-line operand stages.

Memory aliases unless local address expressions prove disjoint physical ranges
in the same workspace. Unknown or conditional operations are not movable.
This is not an async-copy planner or a loop-carried lifetime proof.
"""

from dataclasses import dataclass, field

from .lowering import iter_values as _values
from .memory_regions import (ByteRange, integer_range, workspace_access, workspace_overwrite,
                             merge_byte_ranges, subtract_byte_ranges)
from .arm_work import MATRIX_OPS as _MOPAS


_PURE = frozenset(('constant', 'stride', 'add', 'sub', 'mul', 'idiv', 'rem',
    'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'and', 'or', 'select', 'logical_not',
    'arm_predicate', 'arm_full_predicate', 'arm_predicate_bytes', 'arm_predicate_halfs',
    'arm_zip_halfs', 'arm_splat', 'arm_f64_predicate', 'arm_f64_all_true', 'arm_index_i32'))
_LOADS = frozenset(('load', 'arm_packed_load', 'arm_load_i8', 'arm_load_f16',
                    'arm_load_bf16', 'arm_source_halfs', 'workspace_load',
                    'arm_workspace_load', 'arm_workspace_load_i32', 'arm_f64_load', 'arm_f64_panel_load', 'arm_gather'))
_STORES = frozenset(('arm_store', 'store4', 'workspace_store', 'pack_store', 'pack_store4',
    'pack_store16bytes', 'pack_store8halfs', 'arm_workspace_store', 'arm_workspace_store_i32',
    'arm_f64_store', 'arm_f64_panel_store'))


@dataclass(frozen=True)
class StageEffects:
    definitions: frozenset
    uses: frozenset
    reads: frozenset
    writes: frozenset
    workspace: object = field(default=None, compare=False, repr=False)
    live_reads: frozenset | None = None
    overwrites: tuple = ()


def effects(body, *, workspace=None, vector_bytes=None):
    """Summarize a supported straight-line region, including attribute operands."""
    if vector_bytes is not None and (type(vector_bytes) is not int or
            vector_bytes < 16 or vector_bytes > 256 or vector_bytes % 16):
        raise ValueError('pipeline vector width must be a supported byte length')
    capacity = getattr(workspace, 'workspace_bytes', None)
    if workspace is not None and (type(capacity) is not int or capacity < 0):
        raise ValueError('pipeline workspace requires a valid byte capacity')
    definitions, uses, reads, writes, known = set(), set(), set(), set(), {}
    live_reads, overwrites, predicates = set(), (), {}
    for ins in body:
        if ins.body:
            raise ValueError('pipeline dependency analysis requires straight-line stages')
        if ins.op in _LOADS:
            region = workspace_access(ins, known, capacity, vector_bytes) if workspace is not None else None
            reads.add(region if region is not None else 'memory')
            if workspace is not None:
                live_reads.update(subtract_byte_ranges(region, overwrites) if region is not None else ('memory',))
        elif ins.op in _MOPAS:
            reads.add('za')
            writes.add('za')
        elif ins.op == 'arm_za_zero':
            writes.add('za')
        elif ins.op in _STORES:
            region = workspace_access(ins, known, capacity, vector_bytes) if workspace is not None else None
            writes.add(region if region is not None else 'memory')
            if workspace is not None:
                definite = workspace_overwrite(ins, known, capacity, vector_bytes, predicates)
                if definite is not None:
                    overwrites = merge_byte_ranges((*overwrites, definite))
        elif ins.op not in _PURE:
            raise ValueError('pipeline dependency analysis has unknown effects: ' + ins.op)
        # Uses in predicates/address metadata are dependencies too, not constants.
        uses.update(set(_values((ins.args, ins.attrs))) - definitions)
        if ins.result is not None:
            if ins.result in definitions or ins.result in uses:
                raise ValueError('pipeline stage violates SSA definition order')
            definitions.add(ins.result)
            if workspace is not None:
                bounds = integer_range(ins, known)
                if bounds is not None:
                    known[ins.result] = bounds
                if vector_bytes is not None and ins.result.dtype == 'vpred':
                    if ins.op == 'arm_full_predicate':
                        predicates[ins.result] = vector_bytes
                    elif ins.op == 'arm_predicate':
                        active = known.get(ins.args[0])
                        if active is not None:
                            predicates[ins.result] = 4 * max(0, min(active[0], vector_bytes // 4))
    return StageEffects(*(frozenset(v) for v in (definitions, uses, reads, writes)), workspace=workspace,
                        live_reads=frozenset(live_reads) if workspace is not None else None,
                        overwrites=overwrites)


@dataclass(frozen=True)
class CarriedMemoryDependency:
    producer: int
    consumer: int
    region: ByteRange


def loop_carried_memory(stages):
    """Find workspace versions surviving into reads of the following iteration.

    Only same-workspace, proven physical accesses are accepted. Conditional
    stores retain earlier possible writers. This describes memory dependencies,
    not a legal schedule: SSA, anti/output dependencies and buffer rotation must
    still be checked before moving operations or reusing storage.
    """
    stages = tuple(stages)
    if not stages:
        return ()
    workspace = stages[0].workspace
    if workspace is None or any(stage.workspace is not workspace or stage.live_reads is None
                                for stage in stages):
        raise ValueError('loop memory analysis requires one proven workspace context')
    for stage in stages:
        if any(not isinstance(r, ByteRange) for r in (stage.reads | stage.writes) - {'za'}):
            raise ValueError('loop memory analysis cannot prove unknown memory aliases')
    incoming, covered = [], ()
    for consumer, stage in enumerate(stages):
        for region in sorted(stage.live_reads, key=lambda r: (r.start, r.stop)):
            incoming.extend((consumer, span) for span in subtract_byte_ranges(region, covered))
        covered = merge_byte_ranges((*covered, *stage.overwrites))
    outgoing, covered = [], ()
    for producer in reversed(range(len(stages))):
        stage = stages[producer]
        for region in sorted(stage.writes - {'za'}, key=lambda r: (r.start, r.stop)):
            outgoing.extend((producer, span) for span in subtract_byte_ranges(region, covered))
        covered = merge_byte_ranges((*covered, *stage.overwrites))
    dependencies = {}
    for producer, written in outgoing:
        for consumer, read in incoming:
            if written.overlaps(read):
                dependencies.setdefault((producer, consumer), []).append(
                    ByteRange(max(written.start, read.start), min(written.stop, read.stop)))
    return tuple(CarriedMemoryDependency(producer, consumer, region)
                 for (producer, consumer), regions in sorted(dependencies.items())
                 for region in merge_byte_ranges(regions))


def _conflict(a, b, same_workspace):
    if a == 'za' or b == 'za':
        return a == b
    if isinstance(a, ByteRange) and isinstance(b, ByteRange) and same_workspace:
        return a.overlaps(b)
    return True


def validate_reordering(first, second):
    """Prove two adjacent regions commute; neither region may depend on the other."""
    if (first.definitions & (second.uses | second.definitions) or
            second.definitions & first.uses):
        raise ValueError('pipeline stages have a scalar/value dependency')
    same = first.workspace is not None and first.workspace is second.workspace
    if first.workspace is None and second.workspace is None:
        conflict = (first.writes & (second.reads | second.writes) or second.writes & first.reads)
    else:
        conflict = (any(_conflict(a, b, same) for a in first.writes for b in second.reads | second.writes) or
                    any(_conflict(a, b, same) for a in second.writes for b in first.reads))
    if conflict:
        raise ValueError('pipeline stages have conflicting effects')


def operand_stage(body, **context):
    result = effects(body, **context)
    if result.writes or any(r != 'memory' and not isinstance(r, ByteRange) for r in result.reads):
        raise ValueError('pipeline operand stage must only read memory')
    return result


def accumulator_stage(body):
    result = effects(body)
    if result.reads - {'za'} or result.writes - {'za'}:
        raise ValueError('pipeline compute stage must only update ZA')
    return result
