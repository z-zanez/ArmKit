"""LLVM scalar-ABI isolation of closed, register-heavy SVE loops around SME calls."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from .lowering import Instruction, iter_values
from .sme_outline import ordinary_driver


# Cloning allocates fresh names in this order; set iteration breaks cache identity.
_DEFINITIONS = ('iv', 'acc', 'accs', 'results', 'phase')
_SCALARS = {'i64', 'i32', 'i8', 'u8', 'bool', 'f16', 'bf16', 'f32', 'f64'}
_REMATERIALIZE = {'constant', 'arm_predicate', 'arm_predicate_bytes', 'arm_predicate_halfs',
                  'arm_full_predicate', 'arm_splat', 'arm_splat_i32', 'arm_index_i32'}
_WORK_REUSE = ContextVar('aks_vector_phase_work_reuse', default=False)


@contextmanager
def work_reuse_scope():
    """Reuse work only where candidate inspection revisits emitted phases."""
    token = _WORK_REUSE.set(True)
    try:
        yield
    finally:
        _WORK_REUSE.reset(token)


def walk(block):
    for ins in block:
        yield ins
        yield from walk(ins.body)


def definitions(ins):
    if ins.result is not None:
        yield ins.result
    for key in _DEFINITIONS:
        yield from iter_values(ins.attrs.get(key))


def uses(ins):
    yield from iter_values(ins.args)
    for key, value in ins.attrs.items():
        if key not in _DEFINITIONS:
            yield from iter_values(value)


def _work_key(phase):
    from .lowering import Value
    from .outline_reuse import pattern

    # Bound key construction directly, without reflective traversal of every
    # dataclass __dict__. Names are canonicalized by pattern; types are not.
    pending, items, text = [phase], 131071, 8 << 20
    while pending:
        item = pending.pop()
        kind = type(item)
        children = ()
        if kind is Instruction:
            children = (item.op, item.result, item.args, item.attrs, item.body)
        elif kind is Value:
            children = (item.dtype,)
        elif kind is dict:
            if 2 * len(item) > items:
                return None
            children = (*item.keys(), *item.values())
        elif kind in (tuple, list):
            children = item
        elif kind is str:
            text -= 12 * len(item)
        elif kind is int:
            text -= item.bit_length() // 3 + 2
        elif kind not in (bool, float, type(None)):
            return None
        items -= len(children)
        if items < 0 or text < 0:
            return None
        pending.extend(children)
    try:
        key, _ = pattern(phase)
    except (TypeError, ValueError, AttributeError, RecursionError):
        return None
    return (key,) if len(key) <= 1 << 20 else None


def _minimum_work(phase):
    from .lowered_work import count_operations
    from .region_validation import memoize

    def analyze():
        work = count_operations(phase.body, count_key=lambda ins:
            'vector_results' if ins.result is not None and ins.result.dtype.startswith('v') else None)
        operations = work['operations']
        # Only guaranteed work amortizes an outlined call. Unknown control and
        # malformed carried state must not create a new execution-state boundary.
        return 0 if operations is None else operations.get('vector_results', {}).get('lower', 0)

    return (memoize('vector-phase-work-v1', lambda: _work_key(phase), analyze)
            if _WORK_REUSE.get() else analyze())


def phase_pressure(phase):
    """Estimate liveness and loop work, without claiming physical register counts."""
    from .register_pressure import structured_simd_liveness

    pressure = structured_simd_liveness(phase.body)
    minimum = _minimum_work(phase)
    if pressure is None:
        return 0, 0, minimum
    return pressure['simd_values'], pressure['predicate_values'], minimum


def _enough_work(phase):
    from .lowered_work import count_operations

    # A threshold needs no affine partitioning when coarse bounds already
    # prove either outcome. Ambiguous or unknown bounds retain full analysis.
    work = count_operations(phase.body, _partition_loops=False, _correlated_loops=False,
        count_key=lambda ins: 'vector_results' if ins.result is not None
        and ins.result.dtype.startswith('v') else None)
    if work['operations'] is not None:
        bounds = work['operations'].get('vector_results', dict(lower=0, upper=0))
        if bounds['lower'] >= 256:
            return True
        if bounds['upper'] is not None and bounds['upper'] < 256:
            return False
    return _minimum_work(phase) >= 256


def profitable(phase):
    from .register_pressure import structured_simd_liveness

    pressure = structured_simd_liveness(phase.body)
    # Low or unproved pressure cannot qualify, regardless of loop work.
    if pressure is None or (pressure['simd_values'] < 16 and pressure['predicate_values'] < 8):
        return False
    # Half of either SVE register file, and enough work to amortize a call.
    return _enough_work(phase)


def outline(program):
    instructions = tuple(walk([*program.setup, *program.body]))
    if not ordinary_driver(program) or not any(i.op == 'arm_stream' for i in instructions):
        return program
    if any(i.attrs.get('shared_za') for i in instructions):
        return program
    total_uses = Counter(v for ins in instructions for v in uses(ins))
    phase_count, selected = 0, False

    def transform(block, dominating):
        nonlocal phase_count, selected
        dominating = dict(dominating)
        output = []
        for ins in block:
            subtree = tuple(walk([ins]))
            eligible = ins.op == 'for' and any(
                i.result is not None and i.result.dtype.startswith('v') for i in subtree)
            eligible &= not any(i.op.startswith(('arm_za', 'arm_mopa', 'arm_f64_za', 'arm_f64_mopa', 'atomic_'))
                                or i.op in {'arm_stream', 'arm_tile', 'while'} for i in subtree)
            declared = {v for i in subtree for v in definitions(i)}
            local_uses = Counter(v for i in subtree for v in uses(i))
            eligible &= all(total_uses[v] == local_uses[v] for v in declared)
            free = tuple(dict.fromkeys(v for i in subtree for v in uses(i) if v not in declared))
            rematerialize, arguments, visited = [], {}, set()

            def capture(value):
                if value in visited:
                    return True
                visited.add(value)
                definition = dominating.get(value)
                if definition is not None and definition.op in _REMATERIALIZE:
                    if not all(capture(v) for v in uses(definition)):
                        return False
                    rematerialize.append(definition)
                    return True
                if value.dtype not in _SCALARS:
                    return False
                arguments.setdefault(value, None)
                return True

            eligible &= all(capture(v) for v in free)
            arguments = tuple(arguments)
            eligible &= len(arguments) <= 16
            if eligible:
                phase = Instruction('vector_phase', args=arguments,
                                    attrs={'name': f'aks_vector_phase_{phase_count}'},
                                    body=[*rematerialize, ins])
                phase_count += 1
                if profitable(phase):
                    selected = True
                    output.append(phase)
                else:
                    output.append(ins)
            elif ins.op in {'arm_stream', 'arm_tile'}:
                output.append(ins)
            elif ins.body:
                output.append(replace(ins, body=transform(ins.body, dominating)))
            else:
                output.append(ins)
            for value in definitions(ins):
                dominating[value] = ins
        return output

    setup = transform(program.setup, {})
    known = {v: ins for ins in program.setup for v in definitions(ins)}
    body = transform(program.body, known)
    return replace(program, setup=setup, body=body) if selected else program


def emit_llvm(emitter, ins):
    from .arm_codegen import ArmLLVMEmitter, _interval_predicates
    from .codegen import LLVM_TYPES

    name = ins.attrs['name']
    signature = 'ptr %inputs, ptr %outputs, ptr %strides, ptr noalias %workspace'
    signature += ''.join(f', {LLVM_TYPES[v.dtype]} %{v.name}' for v in ins.args)
    helper = ArmLLVMEmitter()
    helper.counter, helper.declarations = emitter.counter, set()
    helper.values = {v.name: '%' + v.name for v in ins.args}
    # The pre-coalescing phase program can differ from the final driver.
    if emitter._phase_analysis is None:
        program = emitter.phase_program
        emitter._phase_analysis = _interval_predicates(program), emitter.memory_buffers(program)
    helper.interval_predicates, memory_buffers = emitter._phase_analysis
    helper.lines = [f'define internal i32 @{name}({signature}) noinline nounwind '
                    '"target-features"="+sve,+sve2" {']
    helper.label('entry')
    helper.parameters(emitter.phase_program, memory_buffers)
    helper.block(ins.body)
    helper.emit_line('ret i32 0')
    helper.lines.append('}')
    emitter.phase_helpers.append('\n'.join(helper.lines))
    emitter.counter = helper.counter
    emitter.declarations.update(helper.declarations)
    args = 'ptr %inputs, ptr %outputs, ptr %strides, ptr %workspace'
    args += ''.join(f', {LLVM_TYPES[v.dtype]} {emitter.values[v.name]}' for v in ins.args)
    status = emitter.temp(f'call i32 @{name}({args})')
    ok = emitter.temp(f'icmp eq i32 {status}, 0')
    success, failure = emitter.name(), emitter.name()
    emitter.emit_line(f'br i1 {ok}, label %{success}, label %{failure}')
    emitter.label(failure)
    emitter.emit_line(f'ret i32 {status}')
    emitter.label(success)
