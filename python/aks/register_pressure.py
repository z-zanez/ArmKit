"""Conservative SSA liveness diagnostics for acyclic SIMD lowering regions.

Counts precede native CSE, instruction selection and allocation. They describe
live IR values, not physical registers or a guarantee that spilling is absent.
"""

from .lowering import Value, iter_values


def acyclic_simd_liveness(block):
    return _simd_liveness(block, loops=False)


def structured_simd_liveness(block, *, live_out=()):
    """Bounded-loop SSA pressure, including values retained across iterations.

    Loop-carried values are distinct from invariant captures: captures must
    survive the iteration even after their last local use. Branch alternatives
    are analyzed separately. Unknown regions fail closed. ZA storage is not
    part of the SIMD register file; this report does not predict native spills.
    """
    return _simd_liveness(block, loops=True, live_out=live_out)


def structured_register_liveness(block, *, live_out=(), explain=False):
    """Count explicit integer, SIMD and predicate SSA values separately.

    Integer address arithmetic, loop control and boolean conditions are included.
    Implicit ABI pointers and native rematerialization/allocation are not modeled.
    """
    return _simd_liveness(block, loops=True, live_out=live_out, integers=True, explain=explain)


def _simd_liveness(block, *, loops, live_out=(), integers=False, explain=False):
    samples = None
    if explain:
        from .register_lifetimes import LifetimeSamples
        samples = LifetimeSamples(block)
    peaks = dict(vector_values=0, scalar_float_values=0, predicate_values=0, simd_values=0)
    integer_types = {'bool', 'i8', 'u8', 'i32', 'i64'}
    if integers:
        peaks['integer_values'] = 0
    # Back-edge solving revisits nested regions with the same live-out set.
    # Cache only within this analysis call: IR may be rewritten between calls.
    summaries = {}
    visits = 0
    summary_weight = 0

    # Dtypes are immutable strings. Classify each once per invocation, then
    # count all banks in one pass instead of rescanning each live set.
    banks = dict.fromkeys(('f16', 'bf16', 'f32', 'f64'), 1)
    if integers:
        banks.update(dict.fromkeys(integer_types, 3))

    def tracked(value):
        if not isinstance(value, Value):
            return False
        dtype = value.dtype
        bank = banks.get(dtype)
        if bank is None:
            bank = 2 if dtype.startswith('vpred') else 0 if dtype.startswith('v') else -1
            banks[dtype] = bank
        return bank >= 0

    def values(items):
        return {value for value in iter_values(items) if tracked(value)}

    def record(live, instruction=None):
        if samples is not None and instruction is not None:
            samples.record(instruction, live)
        counts = [0, 0, 0, 0]
        for value in live:
            counts[banks[value.dtype]] += 1
        vectors, scalars, predicates, integer_count = counts
        current = (('vector_values', vectors), ('scalar_float_values', scalars),
                   ('predicate_values', predicates), ('simd_values', vectors+scalars))
        if integers:
            current += (('integer_values', integer_count),)
        for name, count in current:
            if count > peaks[name]:
                peaks[name] = count

    def walk(instructions, live, depth=0):
        nonlocal visits, summary_weight
        if depth > 64:
            raise ValueError('liveness nesting budget')
        # Instruction identities, rather than temporary slice identities, make
        # alternative-arm caching safe when Python reuses short-lived lists.
        # Acyclic analysis has no back-edge reuse. Bound retained references
        # as well as entries, so wide live sets cannot create a large memo.
        key = (tuple(id(ins) for ins in instructions), frozenset(live)) if (
            loops and len(instructions) + len(live) <= 65536) else None
        if key is not None and key in summaries:
            return summaries[key]
        live = set(live)
        record(live)
        for instruction in reversed(instructions):
            visits += 1
            if visits > 20000:
                raise ValueError('liveness instruction budget')
            outputs = values((instruction.result,))
            if instruction.op == 'if_values':
                results = instruction.attrs.get('results', ())
                count = len(results)
                split = instruction.attrs.get('then_count')
                if (len(instruction.args) != 1+2*count or not isinstance(split, int)
                        or not 0 <= split <= len(instruction.body)):
                    raise ValueError('malformed value branches')
                outputs |= values(results)
                after = live - outputs
                then = walk(instruction.body[:split], after | values(instruction.args[1:1+count]), depth+1)
                otherwise = walk(instruction.body[split:], after | values(instruction.args[1+count:]), depth+1)
                live = then | otherwise | values(instruction.args[:1])
            elif instruction.op == 'if_value':
                if len(instruction.args) != 3:
                    raise ValueError('malformed value branch')
                after = live - outputs
                then = walk(instruction.body, after | values(instruction.args[1:2]), depth+1)
                otherwise = after | values(instruction.args[2:])
                record(otherwise)
                live = then | otherwise | values(instruction.args[:1])
            elif loops and instruction.op in {'for', 'reduce', 'reduce_group'}:
                attrs = instruction.attrs
                accs = (attrs.get('acc'),) if instruction.op == 'reduce' else attrs.get('accs', ())
                results = (instruction.result,) if instruction.op == 'reduce' else attrs.get('results', ())
                initials = attrs.get('initials', (attrs.get('initial', 0),) * len(accs))
                # Scalar reduce uses a single initial, while plain for has no
                # carried state. Refuse malformed contracts rather than guess.
                if (len(accs) != len(results) or len(accs) != len(instruction.args)
                        or len(initials) != len(accs)
                        or any(not isinstance(v, Value) for v in (*accs, *results))):
                    raise ValueError('malformed carried loop')
                extent = attrs.get('extent')
                if not (type(extent) is int and extent >= 0 or isinstance(extent, Value)):
                    raise ValueError('unknown loop extent')
                after = live - values(results)
                carry = values(accs)
                local = carry | (values(attrs.get('iv')) if integers else set())
                controls = values((attrs.get('iv'), extent, attrs.get('step', 1))) if integers else set()
                bounds = (values((extent, attrs.get('start', 0), attrs.get('step', 1)))
                          if integers else values(extent))
                if extent == 0:
                    live = after | values(initials) | (bounds if integers else set())
                else:
                    # Solve the back edge. Each iteration only adds captures;
                    # no trip-count expansion or cross-branch flattening.
                    header = set()
                    while True:
                        before = walk(instruction.body,
                            after | values(instruction.args) | (header - local) | controls, depth+1)
                        merged = header | before
                        if merged == header or extent == 1: break
                        header = merged
                    live = after | (merged - local) | values(initials) | bounds
            elif loops and instruction.op == 'if':
                if len(instruction.args) != 1: raise ValueError('malformed conditional')
                live |= walk(instruction.body, live, depth+1) | values(instruction.args)
            elif instruction.body or instruction.op in {'for', 'while', 'reduce', 'reduce_group', 'if', 'arm_stream', 'arm_tile'}:
                raise ValueError('cyclic or unsupported region')
            else:
                metadata = (values({name: value for name, value in instruction.attrs.items()
                    if name not in {'iv', 'acc', 'accs', 'results', 'phase'}}) if integers else set())
                live = (live - outputs) | values(instruction.args) | metadata
            record(live, instruction)
        result = frozenset(live)
        weight = 0 if key is None else len(key[0]) + len(key[1]) + len(result)
        if key is not None and weight <= 65536:
            # Keep admitting recent regions after the budget fills. Permanently
            # disabling reuse would restore exponential work for a later nest.
            while summaries and (len(summaries) >= 256 or summary_weight + weight > 65536):
                oldest = next(iter(summaries))
                previous = summaries.pop(oldest)
                summary_weight -= len(oldest[0]) + len(oldest[1]) + len(previous)
            summaries[key] = result
            summary_weight += weight
        return result

    try:
        incoming = walk(block, values(live_out))
    except ValueError:
        return None
    scope = ('structured' if loops else 'acyclic') + '-pre-allocation-ssa-' + ('register-' if integers else '') + 'liveness'
    result = dict(scope=scope, **peaks,
                live_in=tuple(sorted(incoming, key=lambda value: (value.name, value.dtype))),
                physical_register_count=False)
    if samples is not None:
        result['lifetimes'] = samples.report()
    return result
