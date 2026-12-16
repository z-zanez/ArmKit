"""Checked scalar atomics in the shared loop IR, not a public tensor API.

Buffers are caller-initialized contiguous ABI arguments. A future mutable frontend
must supply ownership and graph access metadata before exposing these effects.
"""

import math
from dataclasses import dataclass

from .lowering import Instruction, Value


ATOMIC_BOUNDS_STATUS = 0x30000001
ATOMIC_ALIGNMENT_STATUS = 0x30000002
ATOMIC_LAYOUT_STATUS = 0x30000003
ORDERS = frozenset(('relaxed', 'acquire', 'release', 'acq_rel', 'seq_cst'))
LOAD_ORDERS = frozenset(('relaxed', 'acquire', 'seq_cst'))
STORE_ORDERS = frozenset(('relaxed', 'release', 'seq_cst'))
FAILURE_ORDERS = {
    'relaxed': frozenset(('relaxed',)),
    'acquire': frozenset(('relaxed', 'acquire')),
    'release': frozenset(('relaxed',)),
    'acq_rel': frozenset(('relaxed', 'acquire')),
    'seq_cst': LOAD_ORDERS,
}
DTYPES = {'i32': 4, 'f32': 4, 'f64': 8}
RMW = frozenset(('add', 'exchange', 'and', 'or', 'xor', 'min', 'max'))
OPS = frozenset('atomic_' + op for op in (*RMW, 'load', 'store', 'cas', 'fence'))


@dataclass(frozen=True)
class BufferRef:
    """ABI storage identity, independent of the value read from that storage."""

    kind: str
    slot: int

    def __post_init__(self):
        if type(self.kind) is not str or self.kind not in {'input', 'output'}:
            raise ValueError('atomic buffer kind must be input or output')
        if type(self.slot) is not int or self.slot < 0:
            raise ValueError('atomic buffer slot must be a nonnegative integer')


@dataclass(frozen=True)
class AtomicBuffer:
    dtype: str
    count: int
    reads: bool
    writes: bool
    strides: tuple = ()


def buffer_ref(ins):
    kinds = tuple(kind for kind in ('input', 'output') if kind in ins.attrs)
    if len(kinds) != 1:
        raise ValueError('atomic access requires exactly one buffer identity')
    return BufferRef(kinds[0], ins.attrs[kinds[0]])


def atomic_instruction(operation, index=None, *values, result=None, output=None,
                       buffer=None,
                       order='acq_rel', failure_order=None):
    """Build one effect. CAS returns the old bits, not a success predicate."""
    if operation == 'fence':
        if index is not None or values or output not in (None, 0) or buffer is not None or failure_order is not None:
            raise ValueError('atomic fence has no address or values')
        instruction = Instruction('atomic_fence', result, attrs={'order': order})
    else:
        if buffer is not None and output is not None:
            raise ValueError('specify a buffer reference or an output slot, not both')
        if buffer is None: buffer = BufferRef('output', 0 if output is None else output)
        if not isinstance(buffer, BufferRef): raise TypeError('atomic buffer requires BufferRef')
        attrs = {buffer.kind: buffer.slot, 'order': order}
        if operation == 'cas':
            attrs['failure_order'] = failure_order if failure_order is not None else failure_order_for(order)
        elif failure_order is not None:
            raise ValueError('failure_order applies only to compare-exchange')
        instruction = Instruction('atomic_' + operation, result, (index, *values), attrs)
    validate_instruction(instruction)
    return instruction


def failure_order_for(order):
    return {'release': 'relaxed', 'acq_rel': 'acquire'}.get(order, order)


def validate_instruction(ins):
    if ins.op not in OPS or ins.body:
        raise ValueError('invalid atomic instruction')
    operation = ins.op.removeprefix('atomic_')
    expected = {'order'} if operation == 'fence' else {'order', buffer_ref(ins).kind}
    if operation == 'cas': expected.add('failure_order')
    if set(ins.attrs) != expected:
        raise ValueError('invalid atomic attributes')
    order = ins.attrs['order']
    if type(order) is not str or order not in ORDERS:
        raise ValueError('invalid atomic memory order')
    if operation == 'fence':
        if order == 'relaxed' or ins.args or ins.result is not None:
            raise ValueError('atomic fence requires acquire/release ordering and no result')
        return None
    arity = 1 if operation == 'load' else (3 if operation == 'cas' else 2)
    if len(ins.args) != arity or any(not isinstance(value, Value) for value in ins.args):
        raise TypeError('atomic operand arity or value type mismatch')
    if ins.args[0].dtype != 'i64':
        raise TypeError('atomic index must be an INT64 element offset')
    if operation == 'store':
        if ins.result is not None or order not in STORE_ORDERS:
            raise ValueError('atomic store has no result and cannot use acquire ordering')
        dtype = ins.args[1].dtype
    else:
        if not isinstance(ins.result, Value):
            raise TypeError('atomic read/modify operation requires an old-value result')
        dtype = ins.result.dtype
    if dtype not in DTYPES or any(value.dtype != dtype for value in ins.args[1:]):
        raise TypeError('atomics require matching INT32, FP32 or FP64 values')
    if operation == 'load' and order not in LOAD_ORDERS:
        raise ValueError('atomic load cannot use release ordering')
    if operation in {'and', 'or', 'xor', 'min', 'max'} and dtype != 'i32':
        raise TypeError('bitwise and min/max atomics require INT32')
    if operation == 'cas':
        failure = ins.attrs['failure_order']
        if type(failure) is not str or failure not in FAILURE_ORDERS[order]:
            raise ValueError('compare-exchange failure ordering exceeds success ordering')
    return dtype


def _walk(instructions):
    for ins in instructions:
        yield ins
        yield from _walk(ins.body)


def validate_program(program):
    """Resolve atomic storage and reject mixed plain accesses, including packing."""
    instructions = tuple(_walk((*program.setup, *program.body)))
    atomic = [ins for ins in instructions if ins.op.startswith('atomic_')]
    if not atomic: return {}
    if any(ins.op.startswith('atomic_') for ins in _walk(program.setup)):
        raise ValueError('atomic effects cannot be hoisted into preparation setup')
    if program.schedule.matrix_engine == 'sme':
        raise NotImplementedError('atomic effects require an ordinary scalar/SVE stage outside SME streaming')
    if program.schedule.math_mode != 'strict':
        raise ValueError('atomic effects require strict math')
    buffers = {}
    for ins in atomic:
        dtype = validate_instruction(ins)
        if dtype is None: continue
        ref = buffer_ref(ins)
        if ref.kind == 'output' and program.schedule.output_layout != 'contiguous':
            raise ValueError('output-backed atomic effects require contiguous output buffers')
        nodes = program.kernel.inputs if ref.kind == 'input' else program.kernel.outputs
        if ref.slot >= len(nodes):
            raise ValueError('atomic buffer slot is outside the kernel ABI')
        node = nodes[ref.slot]
        if node.dtype.value != dtype or any(type(dim) is not int for dim in node.shape):
            raise TypeError('atomic buffer must have a matching concrete element type')
        count = math.prod(node.shape)
        if count * DTYPES[dtype] > 2**63 - 1:
            raise ValueError('atomic buffer exceeds signed address range')
        # Singleton strides are irrelevant. Empty accesses fail their bounds
        # check before consulting stride metadata or forming a data pointer.
        strides = ()
        if ref.kind == 'input':
            start = sum(len(n.shape) for n in nodes[:ref.slot])
            if program.stride_count < start + len(node.shape):
                raise ValueError('atomic input is missing ABI stride metadata')
            strides = tuple((start + axis, math.prod(node.shape[axis + 1:]))
                            for axis, dim in enumerate(node.shape) if dim > 1)
        previous = buffers.get(ref)
        buffers[ref] = AtomicBuffer(dtype, count,
            ins.op != 'atomic_store' or bool(previous and previous.reads),
            ins.op != 'atomic_load' or bool(previous and previous.writes), strides)
    for ins in instructions:
        if ins.op in OPS: continue
        for kind in ('input', 'output'):
            if kind in ins.attrs and BufferRef(kind, ins.attrs[kind]) in buffers:
                raise ValueError('an atomic buffer cannot also have ordinary accesses in the same program')
    return buffers
