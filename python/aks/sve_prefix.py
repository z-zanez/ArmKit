"""A bounded, predicated native entry for coordinate-local vector graphs."""
from dataclasses import replace
from .lowering import Instruction, Value


def capacity(program):
    """Prove that truncating output coordinates cannot change retained results."""
    from .output_fusion import _POINTWISE
    kernel, schedule = program.kernel, program.schedule
    if (schedule.matrix_engine != 'sve' or schedule.threads != 1
            or schedule.memory != 'caller' or schedule.output_layout != 'contiguous'
            or schedule.math_mode != 'strict' or not program.sve_bits
            or program.internal_inputs or schedule.regions):
        return None
    shape = kernel.outputs[0].shape
    if len(shape) != 1 or not 0 < shape[0] < 2**31:
        return None
    if any(n.shape != shape or n.dtype.value == 'f64' for n in kernel.outputs):
        return None
    if any(n.dtype.value not in {'f32', 'i32'} for n in kernel.inputs):
        return None
    allowed = _POINTWISE - {'arange', 'broadcast_to'} | {'fma', 'bitcast'}
    for node in kernel.nodes:
        if node.op not in allowed:
            return None
        # A table read retains its original table domain; all varying reads
        # use exactly the output coordinate, with no cross-lane dependencies.
        if node.op == 'index':
            if node.shape or node.args[0].op != 'input':
                return None
        elif node.op == 'gather':
            if node.args[0].op != 'input':
                return None
        elif node.op != 'input' and node.shape not in ((), (1,), shape):
            return None
    return shape[0]


def lower(program):
    if capacity(program) is None:
        return None
    from .target import Target
    from .sve_reduction import _OUTPUT_STORES
    from .sve_affine_reads import AffineReadLowerer
    from .output_fusion import root_output_groups as output_groups
    target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=program.sve_bits)
    # This entry neither allocates nor reuses materialized storage. Direct
    # loads still use the shared packed/direct instruction representation.
    schedule = replace(program.schedule, workspace_reuse=False)
    lowerer = AffineReadLowerer(program.kernel, schedule, target)
    lowerer.read_axes = set()
    count = Value('aks_count', 'i64')
    groups = output_groups(program.kernel.outputs, {})
    def vector(group, col, body):
        remaining = lowerer.binary(body, 'sub', count, col)
        pg = lowerer.emit(body, 'arm_predicate', 'vpred', remaining)
        cache = {}
        for output_id, output in group:
            value = lowerer.vector_expression(output, (col,), 0, pg, body, cache)
            body.append(Instruction(_OUTPUT_STORES[output.dtype.value],
                args=(pg, col, value), attrs={'output': output_id}))

    def traversal():
        body = []
        for group in groups:
            if capacity(program) <= 4 * lowerer.lanes:
                # Bounded straight-line tiles avoid hoisting a large bank of
                # uniform temporaries across every trip of a tiny loop.
                for start in range(0, capacity(program), lowerer.lanes):
                    col = lowerer.const(body, start)
                    active = lowerer.binary(body, 'lt', col, count, 'bool')
                    vectors = []
                    vector(group, col, vectors)
                    body.append(Instruction('if', args=(active,), body=vectors))
            else:
                vectors = []
                chunk = lowerer.value('i64')
                width = lowerer.const(body, lowerer.lanes)
                rounded = lowerer.binary(body, 'add', count, lowerer.const(body, lowerer.lanes - 1))
                trips = lowerer.binary(body, 'idiv', rounded, width)
                col = lowerer.binary(vectors, 'mul', chunk, width)
                vector(group, col, vectors)
                body.append(Instruction('for', attrs={'iv': chunk, 'extent': trips}, body=vectors))
        return body

    lowerer.contiguous_reads = True
    contiguous = traversal()
    guard = []
    condition = lowerer.const(guard, True, 'bool')
    order = {node: i for i, node in enumerate(lowerer.kernel.nodes)}
    for node, axis in sorted(lowerer.read_axes, key=lambda item: (order[item[0]], item[1])):
        stride = lowerer.view_stride(node, axis, guard)
        unit = lowerer.binary(guard, 'eq', stride, lowerer.const(guard, 1), 'bool')
        condition = lowerer.binary(guard, 'and', condition, unit, 'bool')
    lowerer.contiguous_reads = False
    strided = traversal()
    opposite = lowerer.emit(guard, 'logical_not', 'bool', condition)
    body = guard + [Instruction('if', args=(condition,), body=contiguous),
                    Instruction('if', args=(opposite,), body=strided)]
    result = lowerer.make_program(body)
    result.sve_bits = program.sve_bits
    return result


def batch_c():
    return '''
typedef struct {
    void **inputs, **outputs;
    const int64_t *strides;
    void *workspace;
    int64_t count;
} aks_prefix_row;
int aks_kernel_prefix_batch(const aks_prefix_row *rows, int64_t size) {
    if (size < 0) return -1;
    for (int64_t i = 0; i < size; ++i) {
        const aks_prefix_row *r = &rows[i];
        int status = aks_kernel_prefix(r->inputs, r->outputs, r->strides, r->workspace, r->count);
        if (status) return status;
    }
    return 0;
}
'''


def batch_llvm():
    return '''
%aks_prefix_row = type { ptr, ptr, ptr, ptr, i64 }
define i32 @aks_kernel_prefix_batch(ptr %rows, i64 %size) "target-features"="+sve" {
entry:
    %negative = icmp slt i64 %size, 0
    br i1 %negative, label %invalid, label %header
invalid:
    ret i32 -1
header:
    %i = phi i64 [0, %entry], [%next, %advance]
    %active = icmp slt i64 %i, %size
    br i1 %active, label %body, label %done
body:
    %row = getelementptr %aks_prefix_row, ptr %rows, i64 %i
    %inputs = load ptr, ptr %row
    %outptr = getelementptr %aks_prefix_row, ptr %row, i32 0, i32 1
    %outputs = load ptr, ptr %outptr
    %strideptr = getelementptr %aks_prefix_row, ptr %row, i32 0, i32 2
    %strides = load ptr, ptr %strideptr
    %workptr = getelementptr %aks_prefix_row, ptr %row, i32 0, i32 3
    %workspace = load ptr, ptr %workptr
    %countptr = getelementptr %aks_prefix_row, ptr %row, i32 0, i32 4
    %count = load i64, ptr %countptr
    %status = call i32 @aks_kernel_prefix(ptr %inputs, ptr %outputs, ptr %strides, ptr %workspace, i64 %count)
    %failed = icmp ne i32 %status, 0
    br i1 %failed, label %error, label %advance
error:
    ret i32 %status
advance:
    %next = add i64 %i, 1
    br label %header
done:
    ret i32 0
}
'''
