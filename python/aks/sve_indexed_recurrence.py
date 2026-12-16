"""Register-carried ordered row recurrences proved from ordinary indexed loops."""
from dataclasses import dataclass, replace

from .access_analysis import AccessAnalysis
from .control_flow import loop_key, loop_region
from .ir import Kernel
from .lowering import Instruction

_POINTWISE = {'input','constant','arange','add','sub','mul','div','sqrt','abs',
              'minimum','maximum','select','lt','le','gt','ge','eq','ne',
              'logical_and','logical_or','logical_xor','logical_not','cast','fma',
              'log','tanh','exp'}
_VIEWS = {'index','reshape','transpose','broadcast_to'}


@dataclass(frozen=True)
class Recurrence:
    initials: tuple
    iteration: object
    updates: tuple
    carries: tuple
    reads: tuple
    exports: tuple
    rows: int
    width: int


def affine(node, iteration, width, trips):
    """Return coefficients of iteration, lane, constant; reject INT32 overflow."""
    if node is iteration:
        value = (1,0,0)
    elif node.op == 'arange' and node.shape == (width,):
        value = (0,node.attr('step'),node.attr('start'))
    elif node.op == 'constant' and node.dtype.value == 'i32' and not node.shape:
        value = (0,0,node.attr('value'))
    elif node.op in {'add','sub','mul'}:
        a,b = (affine(arg,iteration,width,trips) for arg in node.args)
        if a is None or b is None:
            return None
        if node.op == 'add': value = tuple(x+y for x,y in zip(a,b))
        elif node.op == 'sub': value = tuple(x-y for x,y in zip(a,b))
        elif a[:2] == (0,0): value = tuple(a[2]*x for x in b)
        elif b[:2] == (0,0): value = tuple(b[2]*x for x in a)
        else: return None
    else:
        return None
    corners = [value[0]*step+value[1]*lane+value[2]
               for step in (0,trips-1) for lane in (0,width-1)]
    return value if min(corners)>=-2**31 and max(corners)<2**31 else None


def plan(kernel):
    if any(n.op not in _POINTWISE | _VIEWS | {'loop_result'}
           or n.dtype.value not in {'f32','i32','bool'}
           or any(type(d) is not int for d in n.shape)
           or (n.op == 'input' and n.dtype.value == 'bool') for n in kernel.nodes):
        return None
    loops = [n for n in kernel.nodes if n.op == 'loop_result']
    if not loops or not 1 <= len(kernel.outputs) <= 8:
        return None
    loop = loops[0]
    count = loop.attr('state_count')
    if (not 1 <= count <= 4 or any(loop_key(n) != loop_key(loop) for n in loops)
            or dict(loop.attrs).get('region_name') is not None
            or loop.args[0].op != 'constant'):
        return None
    flats = loop.args[1:count+1]
    if any(n.op != 'reshape' or len(n.shape) != 1 for n in flats):
        return None
    initials = tuple(n.args[0] for n in flats)
    initial = initials[0]
    if (len(initial.shape) != 2 or initial.dtype.value != 'f32'
            or any(n.type != initial.type for n in initials)):
        return None
    rows,width = initial.shape
    if (any(type(d) is not int for d in initial.shape) or rows < 2 or width < 1
            or rows*width >= 2**31 or loop.args[0].attr('value') != rows-1):
        return None
    region = loop_region(loop)
    if any(n.op not in _POINTWISE | _VIEWS | {'gather','scatter'} for n in region.nodes):
        return None
    params = {n.attr('name'):n for n in region.inputs}
    states = {params.get(f'state_{i}'):i for i in range(count)}
    iteration = params.get('iteration')
    for i,update in enumerate(region.outputs):
        if (update.op != 'scatter' or update.args[0] is not params.get(f'state_{i}')
                or update.attr('reduction') != 'replace'
                or update.args[3].op != 'constant' or update.args[3].attr('value') is not True
                or update.args[2].shape != (width,)
                or affine(update.args[1],iteration,width,rows-1) != (width,1,width)):
            return None
    replacements = {params[f'capture_{i}']:arg for i,arg in enumerate(loop.args[count+1:])
                    if f'capture_{i}' in params}
    def remap(n):
        if n not in replacements:
            replacements[n] = replace(n,args=tuple(remap(a) for a in n.args)) if n.args else n
        return replacements[n]
    values = tuple(remap(update.args[2]) for update in region.outputs)
    nodes = Kernel('recurrence_proof',values).nodes
    if count>2 and any(n.op in {'exp','tanh'} for n in nodes):
        return None
    reads,carries = [],[]
    analysis = AccessAnalysis()
    for n in nodes:
        if n.dtype.value not in {'f32','i32','bool'}:
            return None
        if n.op != 'gather':
            if n.op not in _POINTWISE | _VIEWS:
                return None
            continue
        source,index,mask,_ = n.args
        coefficients = affine(index,iteration,width,rows-1)
        if mask.op != 'constant' or mask.attr('value') is not True or coefficients is None:
            return None
        if source in states:
            if n.shape != (width,) or coefficients != (width,1,0):
                return None
            carries.append((n,states[source]))
            continue
        if source.op == 'reshape' and len(source.args[0].shape) == 2:
            source = source.args[0]
            a,b,c = coefficients
            if (source.shape[1] != width or a != width or b != 1 or c % width
                    or c//width < 0 or c//width+rows-2 >= source.shape[0]):
                return None
            reads.append((n,source,c//width))
        elif len(source.shape) == 1 and not n.shape:
            a,b,c = coefficients
            if a != 1 or b or c < 0 or c+rows-2 >= source.shape[0]:
                return None
            reads.append((n,source,c))
        else:
            return None
        if (analysis.reads(source) is None
                or iteration in Kernel('capture_dependency',source).nodes):
            return None
    carry_nodes = {n for n,_ in carries}
    if not carries or any(any(a in states for a in n.args) and n not in carry_nodes for n in nodes):
        return None
    # Every observer sees the matching completed row, never another time step.
    exports,seen = [],set()
    def output(n):
        if n in seen: return True
        seen.add(n)
        if n.op == 'reshape' and n.args[0] in loops and n.shape == initial.shape:
            exports.append((n,n.args[0].attr('output_index')))
            return True
        if n in loops or n.op not in _POINTWISE | _VIEWS:
            return False
        dependent = any(value in loops for value in Kernel('observer_proof',n).nodes)
        if dependent and (n.op in _VIEWS or n.shape != initial.shape):
            return False
        return all(output(a) for a in n.args) if dependent else analysis.reads(n) is not None
    if (any(n.shape not in {initial.shape,(rows-1,width)} or n.dtype.value != 'f32' for n in kernel.outputs)
            or not all(output(n) for n in kernel.outputs) or not exports
            or any(analysis.reads(n) is None for n in initials)):
        return None
    # Pure captures outside gathers must also have an affine read proof.
    stop = carry_nodes | {n for n,_,_ in reads} | {iteration}
    def check(n):
        if n in stop: return True
        if n.op in _VIEWS or n.op == 'input': return analysis.reads(n) is not None
        return all(check(a) for a in n.args)
    if not all(check(value) for value in values): return None
    return Recurrence(initials,iteration,values,tuple(carries),tuple(reads),tuple(exports),rows,width)


def lower(kernel,schedule,target):
    if (schedule.matrix_engine != 'sve' or schedule.vector_loop != 'masked'
            or schedule.math_mode != 'strict' or schedule.regions):
        return None
    selection = plan(kernel)
    if selection is None: return None
    from .sve_affine_reads import AffineReadLowerer
    l = AffineReadLowerer(kernel,schedule,target)
    if l.materialized or l.workspace_bytes:
        return None
    l.read_axes = set()
    def traversal():
        nonlinear = any(n.op in {'exp','tanh'} for n in Kernel('updates',selection.updates).nodes)
        vectors = (selection.width+l.lanes-1)//l.lanes
        groups = min(2,vectors) if nonlinear and len(selection.initials)<=2 else 1
        complete,remainder = divmod(vectors,groups)
        body = traversal_group(groups,complete,0)
        if remainder:
            body.extend(traversal_group(remainder,1,complete*groups*l.lanes))
        return body

    def traversal_group(groups,extent,offset):
        chunks,step = [],[]
        chunk,iteration = l.value('i64'),l.value('i64')
        base = l.binary(chunks,'mul',chunk,l.const(chunks,l.lanes*groups))
        if offset:
            base = l.binary(chunks,'add',base,l.const(chunks,offset))
        all_initials,all_carries,all_results,all_updates = [],[],[],[]
        chains = []
        for group in range(groups):
            col = base if group==0 else l.binary(chunks,'add',base,l.const(chunks,group*l.lanes))
            chain = []
            initial,carries,results,updates = vector_chain(chunks,chain,col,iteration)
            all_initials.extend(initial)
            all_carries.extend(carries)
            all_results.extend(results)
            all_updates.extend(updates)
            chains.append(chain)
        from itertools import zip_longest
        step.extend(ins for stage in zip_longest(*chains) for ins in stage if ins is not None)
        if len(all_initials)==1:
            chunks.append(Instruction('reduce',all_results[0],tuple(all_updates),
                {'iv':iteration,'acc':all_carries[0],'extent':selection.rows-1,'initial':all_initials[0]},step))
        else:
            chunks.append(Instruction('reduce_group',args=tuple(all_updates),attrs={
                'iv':iteration,'extent':selection.rows-1,'accs':tuple(all_carries),'results':tuple(all_results),
                'initials':tuple(all_initials),'unroll':False},body=step))
        return [Instruction('for',attrs={'iv':chunk,'extent':extent},body=chunks)]

    def vector_chain(chunks,step,col,iteration):
        pg = l.emit(chunks,'arm_predicate','vpred',l.binary(chunks,'sub',l.const(chunks,selection.width),col))
        zero = l.const(chunks,0)
        initial = tuple(l.vector_expression(n,(zero,col),1,pg,chunks,{}) for n in selection.initials)
        def store(values,row,body,*,producer_row=None,shared=None):
            indices = (row,col)
            cache = dict(shared or {})
            cache.update({l.group_key(n,indices,1):values[state] for n,state in selection.exports})
            for i,n in enumerate(kernel.outputs):
                if n.shape == (selection.rows-1,selection.width):
                    if producer_row is None: continue
                    coordinates = (producer_row,col)
                else:
                    coordinates = indices
                result = l.vector_expression(n,coordinates,1,pg,body,cache)
                offset = l.output_offset(n.shape,coordinates,body)
                body.append(Instruction('arm_store',args=(pg,offset,result),attrs={'output':i}))
        store(initial,zero,chunks)
        shared = {}
        if len(initial)>1:
            from .sve_broadcast_reuse import retained_vectors
            roots = tuple(source for _,source,_ in selection.reads)
            for n in retained_vectors(roots,(selection.rows-1,selection.width)):
                l.vector_expression(n,(zero,col),1,pg,chunks,shared)
        carries = tuple(l.value('vf32') for _ in initial)
        results = tuple(l.value('vf32') for _ in initial)
        cache = {l.group_key(n,(col,),0):carries[state] for n,state in selection.carries}
        row_values = {}
        for n,source,offset in selection.reads:
            if len(initial)>1 and offset in row_values:
                row = row_values[offset]
            else:
                row = l.binary(step,'add',iteration,l.const(step,offset))
                row_values[offset] = row
            indices,axis = ((row,col),1) if len(source.shape)==2 else ((row,),-1)
            value = l.vector_expression(source,indices,axis,pg,step,shared if len(initial)>1 else {})
            cache[l.group_key(n,(col,) if n.shape else (),0 if n.shape else -1)] = value
        l.region_values[selection.iteration] = l.cast(step,iteration,'i32')
        updates = tuple(l.vector_expression(n,(col,),0,pg,step,cache) for n in selection.updates)
        store(updates,l.binary(step,'add',iteration,l.const(step,1)),step,
              producer_row=row_values.get(0,iteration),shared=shared)
        return initial,carries,results,updates
    l.contiguous_reads = True
    direct = traversal()
    guard = []
    condition = l.const(guard,True,'bool')
    order = {n:i for i,n in enumerate(kernel.nodes)}
    for n,axis in sorted(l.read_axes,key=lambda item:(order[item[0]],item[1])):
        stride = l.view_stride(n,axis,guard)
        condition = l.binary(guard,'and',condition,l.binary(guard,'eq',stride,l.const(guard,1),'bool'),'bool')
    opposite = l.emit(guard,'logical_not','bool',condition)
    l.contiguous_reads = False
    indirect = traversal()
    if l.materialized or l.workspace_bytes or l.packed_views:
        raise AssertionError('register recurrence must not materialize private arrays')
    return l.make_program(guard+[Instruction('if',args=(condition,),body=direct),
                                Instruction('if',args=(opposite,),body=indirect)])
