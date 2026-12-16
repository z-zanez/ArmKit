"""Checked non-atomic accesses to caller-owned contiguous reference storage."""

import math

from .atomic_memory import AtomicBuffer, BufferRef, buffer_ref, _walk
from .lowering import Instruction, Value


DTYPES = dict(bool=1, i8=1, u8=1, i32=4, f16=2, bf16=2, f32=4, f64=8)
VECTOR_TYPES = dict(f16='vf32', bf16='vf32', f32='vf32', i32='vi32', i8='vi32', u8='vi32', bool='vpred')
VECTOR_STORE_TYPES = {**VECTOR_TYPES, 'f16': 'vi32', 'bf16': 'vi32'}
VECTOR_OPS = frozenset(('reference_vector_read', 'reference_vector_write'))
OPS = frozenset(('reference_read', 'reference_write')) | VECTOR_OPS


def reference_instruction(operation, index, *values, result=None, buffer=None):
    if buffer is None: buffer = BufferRef('output', 0)
    if not isinstance(buffer, BufferRef): raise TypeError('reference access requires BufferRef')
    instruction = Instruction('reference_' + operation, result, (index, *values),
                              {buffer.kind: buffer.slot})
    validate_instruction(instruction)
    return instruction


def validate_instruction(ins):
    if ins.op not in OPS or ins.body:
        raise ValueError('invalid reference instruction')
    ref = buffer_ref(ins)
    if ins.op in VECTOR_OPS:
        write = ins.op == 'reference_vector_write'
        dtype = ins.attrs.get('storage')
        contiguous = ins.attrs.get('contiguous', False)
        unique = ins.attrs.get('unique', False)
        proven = ins.attrs.get('in_bounds', False)
        pair = ins.attrs.get('packed_pair', False)
        paired_half = ins.attrs.get('paired_half', False)
        word = ins.attrs.get('packed_word', False)
        halfword = ins.attrs.get('byte_halfword')
        origin = ins.attrs.get('origin_in_bounds', False)
        window = ins.attrs.get('reverse_window', False)
        reverse = ins.attrs.get('reverse', False)
        fields = ({'input', 'storage'} | ({'contiguous'} if contiguous is True else set())
                  | ({'unique'} if unique is True else set()) | ({'in_bounds'} if proven is True else set())
                   | ({'packed_pair'} if pair is True else set())
                   | ({'paired_half'} if paired_half is True else set())
                   | ({'packed_word'} if word is True else set())
                   | ({'byte_halfword'} if halfword in ('signed', 'unsigned') else set())
                   | ({'origin_in_bounds'} if origin is True else set()) | ({'reverse'} if reverse is True else set())
                   | ({'reverse_window'} if window is True else set()))
        if (type(contiguous) is not bool or ref.kind != 'input' or set(ins.attrs) != fields or
                type(unique) is not bool or type(proven) is not bool or dtype not in VECTOR_TYPES or
                (write and not (contiguous or unique)) or (unique and (not write or contiguous))
                or type(pair) is not bool or pair and (write or dtype not in {'f16', 'bf16'} or contiguous and not origin)
                or type(paired_half) is not bool or paired_half and (
                    not write or not contiguous or not proven or not origin or dtype not in {'f16', 'bf16'} or pair or word)
                or type(word) is not bool or word and (write or pair or dtype != 'i8' or contiguous and not origin)
                or halfword and (write or pair or word or dtype != 'u8' or not contiguous or reverse)
                or type(reverse) is not bool or reverse and (
                    write or not contiguous or origin or pair or word or dtype not in {'f32','i32'})
                or type(window) is not bool or window and (not reverse or not proven)
                or type(origin) is not bool or origin and not contiguous):
            raise ValueError('vector references require supported input storage')
        vector = 'vi32' if pair else (VECTOR_STORE_TYPES if write else VECTOR_TYPES)[dtype]
        expected = ('vpred', 'vi32', vector) + (('i64',) if contiguous else ())
        if paired_half:
            expected += ('vpred', 'vi32')
        if (len(ins.args) != len(expected) or any(not isinstance(v, Value) for v in ins.args) or
                tuple(v.dtype for v in ins.args) != expected or
                (ins.result is not None if write else
                 not isinstance(ins.result, Value) or ins.result.dtype != vector)):
            raise TypeError('invalid vector reference operands')
        return dtype
    if set(ins.attrs) != {ref.kind}:
        raise ValueError('ordinary reference access has no memory-order attributes')
    write = ins.op == 'reference_write'
    if len(ins.args) != (2 if write else 1) or any(not isinstance(v, Value) for v in ins.args):
        raise TypeError('reference operand arity or value type mismatch')
    if ins.args[0].dtype != 'i64': raise TypeError('reference index must be an INT64 element offset')
    if write:
        if ins.result is not None: raise ValueError('reference write has no value result')
        dtype = ins.args[1].dtype
    else:
        if not isinstance(ins.result, Value): raise TypeError('reference read requires a result')
        dtype = ins.result.dtype
    if dtype not in DTYPES: raise TypeError('unsupported reference storage type')
    return dtype


def validate_program(program):
    instructions = tuple(_walk((*program.setup, *program.body)))
    effects = [ins for ins in instructions if ins.op.startswith('reference_')]
    if not effects: return {}
    if any(ins.op.startswith('reference_') for ins in _walk(program.setup)):
        raise ValueError('reference effects cannot be hoisted into preparation setup')
    mixed = program.schedule.matrix_engine == 'sme' and program.sve_bits is not None
    if mixed:
        for region in instructions:
            if region.op in {'arm_stream', 'arm_tile'}:
                references = [ins for ins in _walk(region.body) if ins.op.startswith('reference_')]
                checked = (region.op == 'arm_stream' and all(region.attrs.get(key) is True
                    for key in ('shared_za', 'retained_loop', 'returns_status')))
                if references and (not checked or any(ins.op != 'reference_vector_read' for ins in references)):
                    raise NotImplementedError('reference effects require a checked streaming read region')
    if program.schedule.matrix_engine == 'sme' and not mixed:
        raise NotImplementedError('reference effects require a scalar/SVE stage outside SME streaming')
    if program.schedule.math_mode != 'strict':
        raise ValueError('reference effects require strict math')
    if (any(ins.op in VECTOR_OPS for ins in effects) and
            program.schedule.matrix_engine != 'sve' and not mixed):
        raise ValueError('vector reference accesses require SVE lowering')
    buffers = {}
    for ins in effects:
        dtype, ref = validate_instruction(ins), buffer_ref(ins)
        if ref.kind == 'output' and program.schedule.output_layout != 'contiguous':
            raise ValueError('output-backed reference effects require contiguous output buffers')
        nodes = program.kernel.inputs if ref.kind == 'input' else program.kernel.outputs
        if ref.slot >= len(nodes): raise ValueError('reference buffer slot is outside the kernel ABI')
        node = nodes[ref.slot]
        if node.dtype.value != dtype or any(type(dim) is not int for dim in node.shape):
            raise TypeError('reference buffer must have a matching concrete element type')
        count = math.prod(node.shape)
        if ins.op in VECTOR_OPS and count > 2147483647:
            raise ValueError('vector reference element count must fit INT32')
        if ins.attrs.get('packed_pair') and not 2 <= count <= 2**30:
            raise ValueError('paired reference byte displacement must fit INT32')
        if ins.attrs.get('paired_half') and (not program.sve_bits or count < program.sve_bits // 16):
            raise ValueError('paired half writes require two vectors of storage')
        if ins.attrs.get('packed_word') and not 4 <= count <= 2147483647:
            raise ValueError('packed byte-word displacement must fit INT32')
        if ins.attrs.get('byte_halfword') and count < 2:
            raise ValueError('packed byte pairs need at least two bytes')
        if count * DTYPES[dtype] > 2**63 - 1:
            raise ValueError('reference buffer exceeds signed address range')
        strides = ()
        if ref.kind == 'input':
            start = sum(len(n.shape) for n in nodes[:ref.slot])
            if program.stride_count < start + len(node.shape):
                raise ValueError('reference input is missing ABI stride metadata')
            strides = tuple((start + axis, math.prod(node.shape[axis + 1:]))
                            for axis, dim in enumerate(node.shape) if dim > 1)
        if ins.attrs.get('reverse_window'):
            lanes = program.sve_bits // 32 if program.sve_bits else 0
            if (lanes < 1 or lanes & (lanes - 1) or count <= 0 or count % lanes):
                raise ValueError('reverse reference window requires whole vector storage blocks')
        previous = buffers.get(ref)
        buffers[ref] = AtomicBuffer(dtype, count,
            ins.op in {'reference_read', 'reference_vector_read'} or bool(previous and previous.reads),
            ins.op in {'reference_write', 'reference_vector_write'} or bool(previous and previous.writes), strides)
    # Immutable loads/packing would invalidate the ordered snapshot contract.
    # Atomic/plain sharing requires explicit parallel ownership, not aliasing.
    for ins in instructions:
        if ins.op in OPS: continue
        for kind in ('input', 'output'):
            if kind in ins.attrs and BufferRef(kind, ins.attrs[kind]) in buffers:
                raise ValueError('a reference buffer cannot mix checked access with atomic or immutable access')
    return buffers
