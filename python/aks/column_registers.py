"""Candidate register-carried extrema across complete banked column exports."""
from .lowering import Instruction as I, reduction_identity


def export(l, row, count, body):
    _, records, _, prefix = l.column_rows[row]
    # Banked exports supply complete columns and unconditional predicates.
    # Their row evaluator retains the original ordered extrema operations.
    if prefix or l.column_guard is not None:
        raise ValueError('register-carried columns need unconditional exports')
    initials, setup = l.column_register_state, []
    if initials is None:
        initials = tuple(l.emit(setup, 'arm_splat', 'vf32',
            l.const(setup, reduction_identity(r['reduction']), 'f32')) for r in records)
    if len(initials) != len(records):
        raise ValueError('inconsistent column reduction state')
    l.column_register_state = tuple(r['out'] for r in records)
    l.column_register_records = records
    return setup + [I('reduce_group', args=tuple(r['update'] for r in records), attrs={
        'iv': row, 'extent': count, 'accs': tuple(r['acc'] for r in records),
        'results': l.column_register_state, 'initials': initials, 'unroll': False}, body=body)]


def finish(l, body):
    for record, value in zip(l.column_register_records, l.column_register_state):
        offset = l.binary(body, 'add', l.emit(body, 'idiv', 'i64', record['base'],
            l.const(body, 4)), record['col'])
        body.append(I('arm_workspace_store', args=(record['pg'], offset, value),
            attrs={'column_export_reduction': True}))
