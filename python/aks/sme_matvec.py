"""Register-local transpose followed by ordered vector GEMV accumulation."""
from dataclasses import replace

from .lowering import Instruction
from .schedule import Schedule


def is_matvec(kernel):
    return (len(kernel.outputs)==1 and kernel.outputs[0].op=='matmul'
            and kernel.outputs[0].dtype.value=='f32'
            and all(a.dtype.value=='f32' for a in kernel.outputs[0].args)
            and len(kernel.outputs[0].shape)==2 and kernel.outputs[0].shape[1]==1
            and sum(n.op == 'matmul' for n in kernel.nodes) == 1
            and all(n.op in {'input','index','transpose','matmul'} for n in kernel.nodes))


def _column_expression(kernel):
    """Remove unit axes around one column product and its pointwise consumers."""
    if len(kernel.outputs) != 1:
        return None
    root = kernel.outputs[0]
    if (root.dtype.value != 'f32' or not kernel.is_concrete
            or sum(d != 1 for d in root.shape) != 1 or not all(root.shape)):
        return None
    dots = [n for n in kernel.nodes if n.op == 'matmul']
    if len(dots) != 1 or dots[0].shape != (max(root.shape), 1):
        return None
    from functools import lru_cache
    from .access_analysis import AccessAnalysis
    from .composition import _matrix_input_view
    from .ir import Kernel
    dot = dots[0]
    analysis = AccessAnalysis()

    def operand(node):
        view = _matrix_input_view(node, (), ())
        value = node if view is None else view
        if value.dtype.value != 'f32':
            return None
        if value.op == 'cast' and value.args[0].dtype.value in {'i8','u8','f16','bf16'}:
            return value if analysis.view(value.args[0]) is not None else None
        return value if analysis.view(value) is not None else None

    @lru_cache(None)
    def project(node):
        if node.op in {'input','constant'} and not node.shape and node.dtype.value == 'f32':
            return node
        if tuple(d for d in node.shape if d != 1) != dot.shape[:1]:
            return None
        if node is dot:
            args = tuple(operand(arg) for arg in dot.args)
            return None if any(a is None for a in args) else replace(dot, args=args)
        if node.op in {'reshape', 'transpose'}:
            return project(node.args[0])
        if node.op in {'add', 'sub', 'mul'}:
            args = tuple(project(arg) for arg in node.args)
            return None if any(a is None for a in args) else replace(node, args=args, type=dot.type)
        if node.op in {'index', 'input'}:
            return operand(node if node.shape == dot.shape else node.reshape(dot.shape))
        return None

    output = project(root)
    if output is None:
        return None
    column = Kernel(kernel.name, output, locations=kernel.locations)
    if column.inputs != kernel.inputs:
        return None
    return column


def matches(kernel, schedule, target):
    if not target.sme_bits or not target.sve_bits:
        return False
    lanes = target.sme_bits//32
    if schedule != Schedule(matrix_engine='sme',tile=(lanes,lanes,1),
                            output_layout=schedule.output_layout):
        return False
    return is_matvec(kernel) or (schedule.output_layout == 'contiguous'
                                 and _column_expression(kernel) is not None)


def default_seed(kernel, target):
    if (not target.sme_bits or not target.sve_bits
            or not {'sme','sve','sve2'} <= set(target.features)):
        return None
    column = kernel if is_matvec(kernel) else _column_expression(kernel)
    if column is None:
        return None
    a = next(n for n in column.nodes if n.op == 'matmul').args[0]
    lanes = target.sme_bits//32
    if a.shape[0] < lanes or a.shape[1] < lanes:
        return None
    # A sliced or reshaped operand can still expose the innermost physical
    # axis. This is a scheduling hint only. The runtime checks the true stride.
    from .access_analysis import AccessAnalysis
    view = AccessAnalysis().view(a.args[0] if a.op == 'cast' else a)
    if view is None:
        return None
    k = view.stride(1)
    if k.multiplier != 1 or any(dim != 1 for dim in view.leaf.shape[k.input_axis+1:]):
        return None
    return Schedule(matrix_engine='sme',tile=(lanes,lanes,1))


def lower_matvec(kernel, schedule, target):
    from .sve_matvec import SVEMatvecLowerer
    from .arm import ArmVectorLowerer
    from .sme_operand_fusion import OperandExpression
    target.require('sme','sve','sve2')
    if not matches(kernel,schedule,target):
        raise ValueError('plain FP32 GEMV and register-transpose schedule required')
    original = kernel
    if not is_matvec(kernel):
        kernel = _column_expression(kernel)
    vector_schedule = Schedule(matrix_engine='sve',tile=(1,4*(target.sve_bits//32),1),
                               output_layout=schedule.output_layout)
    class ColumnLowerer(SVEMatvecLowerer):
        """Load affine views directly, widening only the active lanes."""
        def __init__(self, kernel, schedule, target):
            ArmVectorLowerer.__init__(self, kernel, schedule, target.sve_bits // 32)
            self.output = self.kernel.outputs[0]
            self.dot = next(n for n in self.kernel.nodes if n.op == 'matmul')
            self.packing_lanes = self.lanes

        def load_view(self, node, indices, varying_axis, predicate, body):
            source = node.args[0] if node.op == 'cast' else node
            value = OperandExpression.load_view(self, source, indices, varying_axis, predicate, body)
            if self.schedule.matrix_engine == 'sme' and varying_axis >= 0:
                body[-1].attrs['unit_stride'] = True
            if not source.dtype.floating:
                value = self.emit(body, 'arm_i32_to_f32', 'vf32', predicate, value)
            return value

    driver = ColumnLowerer if any(n.op == 'cast' for n in kernel.nodes) else SVEMatvecLowerer
    old = driver(kernel,vector_schedule,target)
    fallback = old.lower()
    # The streaming region performs vector FMA and ZA movement, not MOPA.
    lanes = target.sme_bits//32
    l = driver(kernel,Schedule(matrix_engine='sve',tile=(1,lanes,1),
        output_layout=schedule.output_layout),replace(target,sve_bits=target.sme_bits))
    l.schedule, l.counter = schedule, old.counter
    a, x = l.dot.args
    m, k = a.shape
    if not m or not k:
        return replace(fallback,kernel=original,schedule=schedule,sve_bits=target.sve_bits)
    guard = []
    source = a.args[0] if a.op == 'cast' else a
    forward = l.direct_view(source,1,guard)
    l.contiguous_fp32_reads = set()
    for node in l.kernel.nodes:
        if node.op in {'add','sub','mul'}:
            for arg in node.args:
                if arg.shape and arg.op in {'index','transpose','input'}:
                    l.contiguous_fp32_reads.add((arg, 0))
                    forward = l.binary(guard,'and',forward,l.direct_view(arg,0,guard),'bool')
    l.direct_read_views = {node for node, _ in l.contiguous_fp32_reads}
    other = l.emit(guard,'logical_not','bool',forward)
    rows, panels, load_rows, consume = [], [], [], []
    group, block, rr, kk = (l.value('i64') for _ in range(4))
    row = l.binary(rows,'mul',group,l.const(rows,lanes))
    height = l.minimum(rows,l.const(rows,lanes),l.binary(rows,'sub',l.const(rows,m),row))
    pm = l.emit(rows,'arm_predicate','vpred',height)
    first_k = l.binary(panels,'mul',block,l.const(panels,lanes))
    width = l.minimum(panels,l.const(panels,lanes),l.binary(panels,'sub',l.const(panels,k),first_k))
    pk = l.emit(panels,'arm_predicate','vpred',width)
    current_row = l.binary(load_rows,'add',row,rr)
    if a.op == 'cast':
        values = l.load_view(a,(current_row,first_k),1,pk,load_rows)
        load_rows.append(Instruction('arm_za_write',args=(pk,rr,values),attrs={'tile':0}))
    else:
        leaf, _ = l.view(a)
        offset = l.view_offset(a,(current_row,first_k),load_rows)
        address = l.binary(load_rows,'mul',offset,l.const(load_rows,4))
        bits = l.emit(load_rows,'arm_source_words','vi32',pk,address,input=l.inputs[leaf])
        load_rows.append(Instruction('arm_za_write_i32',args=(pk,rr,bits),attrs={'tile':0}))
    panels.append(Instruction('for',attrs={'iv':rr,'extent':height,'unroll_count':4},body=load_rows))
    vector_a = l.emit(consume,'arm_za_read_vertical_f32','vf32',pm,kk,tile=0,inactive_lanes='unused')
    current_k = l.binary(consume,'add',first_k,kk)
    zero = l.const(consume,0)
    vector_x = l.load_view(x,(current_k,zero),-1,pm,consume)
    outer_acc, outer_result = l.value('vf32'), l.value('vf32')
    acc, result = l.value('vf32'), l.value('vf32')
    update = l.emit(consume,'arm_fma','vf32',pm,acc,vector_a,vector_x,streaming=True)
    panels.append(Instruction('reduce_group',args=(update,),attrs=dict(
        iv=kk,extent=width,accs=(acc,),results=(result,),initials=(outer_acc,),unroll_count=4),body=consume))
    rows.append(Instruction('reduce_group',args=(result,),attrs=dict(
        iv=block,extent=(k+lanes-1)//lanes,accs=(outer_acc,),results=(outer_result,)),body=panels))
    value = outer_result
    if l.output is not l.dot:
        value = l.epilogue(l.output, row, l.const(rows, 0), pm, outer_result, rows, {})
    rows.append(Instruction('arm_store',args=(pm,row,value),attrs={'output':0,'vector_axis':0}))
    region = [Instruction('for',attrs={'iv':group,'extent':(m+lanes-1)//lanes},body=rows)]
    fast = l.make_program([Instruction('arm_stream',body=l.prologue + region)],workspace_bytes=0)
    # Fallback storage remains part of the ABI, but its preparation executes
    # only when the matrix's logical K stride is not one.
    body = guard+[Instruction('if',args=(forward,),body=fast.body),
                  Instruction('if',args=(other,),body=fallback.setup+fallback.body)]
    return replace(fallback,kernel=original,schedule=schedule,body=body,setup=[],sve_bits=target.sve_bits)
