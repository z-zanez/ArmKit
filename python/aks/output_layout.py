"""Output-view contracts and shared lowering for explicit strided destinations."""

from dataclasses import replace


def kernel_abi(schedule):
    return 3 if schedule.output_layout == 'strided' else 2


def strided_outputs(executable):
    if hasattr(executable, 'schedule'):
        return executable.schedule.output_layout == 'strided'
    return getattr(executable, 'metadata', {}).get('metadata', {}).get('abi', 2) == 3


def validate_output_view(array):
    """Prove element-disjoint storage for dense permutations and padded slices.

    This sufficient proof intentionally rejects unusual interleaved layouts that
    cannot be proved disjoint by ordering their absolute byte strides.
    """
    if not array.flags.aligned or not array.flags.writeable:
        raise ValueError('outputs must be aligned and writable')
    if any(s % array.itemsize for s in array.strides):
        raise ValueError('strides must be whole elements')
    if any(not n for n in array.shape):
        return
    span = array.itemsize
    for stride, extent in sorted((abs(s), n) for n, s in zip(array.shape, array.strides) if n > 1):
        if stride < span:
            raise ValueError('output layout must have provably non-overlapping elements')
        span += (extent - 1) * stride
        if span > (1 << 63) - 1:
            raise ValueError('output layout span exceeds signed address range')


def _scatter_output_supported(lowerer, node):
    # SVE scatter is not legal in ordinary SME streaming mode without FA64.
    return lowerer.schedule.matrix_engine == 'sve' and node.dtype.value in {
        'f32', 'i32', 'f16', 'bf16', 'i8', 'u8', 'bool'}


def lower_output_views(lowerer, body):
    """Rewrite stores, leaving all tensor computations and workspace untouched."""
    from .lowering import Instruction
    if lowerer.schedule.output_layout != 'strided':
        return body
    slots, slot = [], lowerer.stride_count
    for node in lowerer.kernel.outputs:
        slots.append(slot)
        slot += len(node.shape)
    lowerer.stride_count = slot

    def offset(output, linear, emitted):
        node = lowerer.kernel.outputs[output]
        known = getattr(lowerer, 'output_coordinate_cache', {}).get(linear)
        # Reuse coordinates only for the exact emitted value and output shape.
        # A renamed address from loop versioning simply uses the general path.
        indices = (known[1] if known is not None and known[0] == node.shape
                   else lowerer.unravel(node.shape, linear, emitted))
        result = lowerer.const(emitted, 0)
        for axis, index in enumerate(indices):
            stride = lowerer.emit(emitted, 'stride', 'i64', slot=slots[output] + axis)
            term = lowerer.emit(emitted, 'mul', 'i64', index, stride)
            result = lowerer.emit(emitted, 'add', 'i64', result, term)
        return result

    axes = set()

    def rewrite(instructions, direct=False):
        result = []
        for ins in instructions:
            if 'output' not in ins.attrs or ins.op not in {
                'store', 'arm_store', 'arm_store_i32', 'arm_store_byte',
                'arm_store_half', 'arm_store_bfloat', 'arm_store_bool'}:
                result.append(replace(ins, body=rewrite(ins.body, direct)) if ins.body else ins)
                continue
            output = ins.attrs['output']
            if ins.op == 'store':
                position = offset(output, ins.args[0], result)
                result.append(replace(ins, args=(position, ins.args[1])))
                continue
            predicate, linear, vector = ins.args
            node = lowerer.kernel.outputs[output]
            position = offset(output, linear, result)
            # Adjacent columns still use the original predicated vector store.
            if not node.shape:
                result.append(replace(ins, args=(predicate, position, vector)))
                continue
            axis = ins.attrs.get('vector_axis', len(node.shape) - 1)
            axes.add((output, axis))
            if direct:
                result.append(replace(ins, args=(predicate, position, vector)))
                continue
            stride = lowerer.emit(result, 'stride', 'i64', slot=slots[output] + axis)
            contiguous = lowerer.emit(result, 'eq', 'bool', stride, lowerer.const(result, 1))
            result.append(Instruction('if', args=(contiguous,), body=[
                replace(ins, args=(predicate, position, vector))]))
            noncontiguous = lowerer.emit(result, 'logical_not', 'bool', contiguous)
            slow, lanes, active_body = [], [], []
            lane_vector = vector
            if node.dtype.value == 'bool':
                lane_vector = lowerer.emit(slow, 'arm_predicate_to_integer', 'vi32', predicate, vector)
            lane = lowerer.value('i64')
            chosen = lowerer.emit(lanes, 'arm_lane_predicate', 'vpred', predicate, lane)
            active = lowerer.emit(lanes, 'arm_any', 'bool', chosen)
            displacement = lowerer.emit(active_body, 'mul', 'i64', lane, stride)
            address = lowerer.emit(active_body, 'add', 'i64', position, displacement)
            value = lowerer.emit(active_body, 'arm_extract', 'f32' if node.dtype.floating else 'i32', chosen, lane_vector)
            value = lowerer.cast(active_body, value, node.dtype.value)
            active_body.append(Instruction('store', args=(address, value), attrs={'output': output}))
            lanes.append(Instruction('if', args=(active,), body=active_body))
            slow.append(Instruction('for', attrs={'iv': lane, 'extent': lowerer.lanes}, body=lanes))
            if _scatter_output_supported(lowerer, node):
                # All lane displacements must fit signed 32-bit indices; the
                # vector base remains a full-width offset into the output view.
                count = max(1, lowerer.lanes - 1)
                scatter, guard = [], []
                low = lowerer.emit(guard, 'ge', 'bool', stride, lowerer.const(guard, -(2**31 // count)))
                high = lowerer.emit(guard, 'le', 'bool', stride, lowerer.const(guard, (2**31 - 1) // count))
                fits = lowerer.emit(guard, 'logical_and', 'bool', low, high)
                index = lowerer.emit(scatter, 'arm_index_i32', 'vi32', lowerer.const(scatter, 0, 'i32'),
                                     lowerer.cast(scatter, stride, 'i32'))
                scatter.append(Instruction('arm_output_scatter_store', args=(predicate, position, index, vector),
                                           attrs={'output': output, 'storage': node.dtype.value}))
                outside = []
                too_wide = lowerer.emit(outside, 'logical_not', 'bool', fits)
                slow = [*guard, Instruction('if', args=(fits,), body=scatter), *outside,
                        Instruction('if', args=(too_wide,), body=slow)]
            result.append(Instruction('if', args=(noncontiguous,), body=slow))
        return result
    fallback = rewrite(body)
    def walk(items):
        for instruction in items:
            yield instruction
            yield from walk(instruction.body)
    items = tuple(walk(body))
    # Stores inside an accumulation loop obstruct the compact reduction path.
    # Ordinary pointwise stores do not justify duplicating the numerical body.
    producer_stores = any(ins.op in {'reduce', 'reduce_group'} and any(
        'output' in child.attrs and child.op.startswith('arm_store')
        for child in walk(ins.body)) for ins in items)
    if (lowerer.schedule.matrix_engine != 'sve' or not axes
            or not producer_stores
            or any(ins.op in {'while', 'arm_stream', 'arm_tile'} for ins in items)
            or len(items) > 2048):
        return fallback
    from .sme_panel import clone_region
    guard = []
    all_direct = lowerer.const(guard, True, 'bool')
    for output, axis in sorted(axes):
        stride = lowerer.emit(guard, 'stride', 'i64', slot=slots[output] + axis)
        direct = lowerer.emit(guard, 'eq', 'bool', stride, lowerer.const(guard, 1))
        all_direct = lowerer.emit(guard, 'logical_and', 'bool', all_direct, direct)
    indirect = lowerer.emit(guard, 'logical_not', 'bool', all_direct)
    fast = clone_region(lowerer, rewrite(body, True))
    return guard + [Instruction('if', args=(all_direct,), body=fast),
                    Instruction('if', args=(indirect,), body=fallback)]
