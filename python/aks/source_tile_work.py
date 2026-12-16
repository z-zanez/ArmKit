"""Bounded source work for candidate discovery, not a latency prediction."""
from collections import Counter
from math import prod
from .control_flow import loop_key,loop_region
from .grid_intervals import Bounds,evaluate,domain
from .reference_views import VIEW_OPS
from .source_memory import memory_shape

REDUCTIONS = frozenset(('sum', 'max', 'min', 'argmax', 'argmin'))

class _UnsupportedSourceWork(ValueError):
    """The traced graph/grid falls outside the source work model's domain."""


def source_cost(graph,grid):
    totals=Counter();matrices=[];scanned=0
    ignored={'input','buffer_input','constant','constant_table','after','memory_token',
             'memory_anchor','reshape','transpose','broadcast_to','index','axis_extent','axis_indices','arange'}|VIEW_OPS
    def visit(graph,bindings,references,factor,depth=0):
        nonlocal scanned
        if depth>16:raise _UnsupportedSourceWork('source nesting budget')
        values={};refs={};done=set()
        for node in graph.nodes:
            scanned+=1
            if scanned>8192:raise _UnsupportedSourceWork('source graph budget')
            args=[values[a] for a in node.args]
            span=None
            if node.op in ('input','buffer_input'):
                span=bindings.get(node.attr('name'))
                if node.op=='buffer_input':refs[node]=references.get(node.attr('name'),())
            elif node.op in VIEW_OPS:
                refs[node]=refs[node.args[0]]+(node,)
            elif node.op=='axis_extent':
                size=node.args[0].shape[node.attr('axis')]
                span=Bounds(size,size) if type(size) is int and 0<=size<=2147483647 else domain(node.dtype)
            elif node.op=='after':span=args[1]
            elif node.op=='loop_result':
                key=loop_key(node)
                if key not in done:
                    done.add(key)
                    trips=args[0]
                    if trips is None or trips.low!=trips.high:raise _UnsupportedSourceWork('nonconstant loop bound')
                    count=max(0,trips.low);states=node.attr('state_count')
                    local={f'capture_{i}':v for i,v in enumerate(args[states+1:])}
                    local.update((f'state_{i}',None) for i in range(states))
                    local['iteration']=Bounds(0,max(0,count-1))
                    captures={f'capture_{i}':refs[a] for i,a in enumerate(node.args[states+1:]) if a in refs}
                    totals['loop_iterations']+=factor*count
                    if count:visit(loop_region(node),local,captures,factor*count,depth+1)
            elif node.op in ('conditional_result','while_result'):
                raise _UnsupportedSourceWork('unsupported dynamic control')
            else:
                span=evaluate(node,args)
            values[node]=span
            if node.op in ('matmul','batched_matmul'):
                dtype=node.args[0].dtype.value
                if dtype not in ('f32','f16','bf16') or any(a.dtype.value!=dtype for a in node.args):
                    raise _UnsupportedSourceWork('source work requires matching FP32 or half matrix operands')
                m,n=node.shape[-2:];k=node.args[0].shape[-1]
                batch=prod(node.shape[:-2])
                totals['matrix_fmas']+=factor*batch*m*n*k
                record=dict(shape=(m,n,k),invocations=factor*batch)
                if dtype!='f32':record['dtype']=dtype
                matrices.append(record)
            elif node.op in ('memory_read','memory_write'):
                elements=prod(memory_shape(node.args[2:]))
                totals[node.op+'_capacity_bytes']+=factor*elements*node.args[1].dtype.itemsize
                chain=refs.get(node.args[1])
                if chain is None:raise _UnsupportedSourceWork('unresolved reference')
                for view in chain:
                    if view.op=='buffer_reshape':continue
                    divisions=sum(s!=1 for s in view.shape[1:])
                    totals['view_division_elements']+=factor*elements*divisions
                    totals['view_remap_elements']+=factor*elements
            elif node.op not in ignored and node.op!='loop_result':
                # Reductions consume their input domain. Indexed reductions
                # still compare input values even though their output is I32.
                values_node = node.args[0] if node.op in REDUCTIONS else node
                size=prod(values_node.shape)
                totals['tensor_elements_'+('float' if values_node.dtype.floating else 'integer')]+=factor*size
    visit(graph,{}, {},prod(grid))
    if not matrices:raise _UnsupportedSourceWork('no source matrix work')
    return dict(counts=dict(totals),matrices=matrices,visited_nodes=scanned,
                reduction_volume='input-elements-v1',
                scope='source tensor work and masked-access capacities before grouping/lowering; not machine counts, traffic or latency')


def work_score(profile, lanes):
    """Integer-scaled analytical work; its units are not hardware cycles."""
    counts=profile['counts']
    allowed={'loop_iterations','matrix_fmas','memory_read_capacity_bytes',
             'memory_write_capacity_bytes','view_division_elements','view_remap_elements',
             'tensor_elements_float','tensor_elements_integer'}
    if profile.get('reduction_volume') not in (None, 'input-elements-v1'):
        raise ValueError('unsupported source reduction volume')
    if (type(lanes) is not int or lanes<1 or set(counts)-allowed
            or any(type(v) is not int or v<0 for v in counts.values())
            or type(profile['visited_nodes']) is not int or not 0<profile['visited_nodes']<=8192
            or not profile['matrices']):
        raise ValueError('invalid source work profile')
    fmas=weighted=0
    for matrix in profile['matrices']:
        dtype=matrix.get('dtype','f32')
        if (len(matrix['shape'])!=3 or any(type(n) is not int or n<0 for n in matrix['shape'])
                or type(matrix['invocations']) is not int or matrix['invocations']<0
                or dtype not in ('f32','f16','bf16')):
            raise ValueError('invalid source matrix work')
        count=prod(matrix['shape'])*matrix['invocations']
        fmas+=count
        # Half outer products consume two reduction elements per instruction.
        weighted+=count*(4 if dtype=='f32' else 2)
    if counts.get('matrix_fmas',0)!=fmas:raise ValueError('source matrix work differs')
    vector=counts.get('tensor_elements_float',0)+counts.get('tensor_elements_integer',0)
    memory=counts.get('memory_read_capacity_bytes',0)+counts.get('memory_write_capacity_bytes',0)
    return weighted+lanes*(4*vector+memory)


def source_order(records, ranked_count, lanes):
    """Keep the default anchor, then retain bounded source-ranked alternatives."""
    if (type(ranked_count) is not int or not 1<=ranked_count<=16
            or len(records)!=min(8,ranked_count)):
        raise ValueError('invalid source prefilter extent')
    for index,row in enumerate(records):
        if row['shape_rank']!=index or not row['tiles'] or any(type(v) is not int or v<1 for v in row['tiles'].values()):
            raise ValueError('invalid source prefilter geometry')
        if row['status']=='profiled':
            if row['score']!=work_score(row['profile'],lanes):raise ValueError('source score differs')
        elif row['status']!='unknown' or not row.get('reason'):
            raise ValueError('invalid source prefilter status')
    profiled=[i for i,r in enumerate(records) if i and r['status']=='profiled']
    ordered=[0]+sorted(profiled,key=lambda i:(records[i]['score'],i))
    return ordered+[i for i in range(ranked_count) if i not in ordered]


def prefilter(function, grid_function, bound, ranked, lanes):
    """Trace at most eight geometries; retain graphs for normal plan inspection.

    This only changes which complete candidates a measured search considers.
    Explicit bindings and untuned compilation remain authoritative.
    """
    from .frontend import FrontendError
    from .grid_context import grid_scope
    records=[];traces={}
    for index,row in enumerate(ranked[:8]):
        selected=bound.signature.bind(*bound.args,**bound.kwargs)
        selected.arguments.update(row['tiles'])
        record=dict(shape_rank=index,tiles=row['tiles'])
        try:
            arguments,_,schema=function._bind_artifact(selected.args,selected.kwargs)
            grid=grid_function._resolve(schema)
            with grid_scope(grid):traced=function._trace_bound(arguments)
            traces[index]=(arguments,grid,traced)
            profile=source_cost(traced[0],grid)
        except (ValueError,TypeError,NotImplementedError,FrontendError) as error:
            # Speculative geometries may have source errors. If selected by
            # normal inspection, its existing error/recovery behavior applies.
            record.update(status='unknown',reason=str(error) or type(error).__name__)
        else:
            record.update(status='profiled',profile=profile,score=work_score(profile,lanes))
        records.append(record)
    # Unknown/default-only work cannot justify changing the candidate order.
    if records[0]['status']!='profiled' or sum(r['status']=='profiled' for r in records)<2:
        return None,traces
    return records,traces


def validate_source_portfolio(portfolio,limit,lanes):
    """Validate the bounded prefix and stopping rule without executing source."""
    ranked=portfolio['ranked_count'];records=portfolio['source_prefilter']
    order=source_order(records,ranked,lanes);considered=portfolio['considered']
    if ([r['shape_rank'] for r in considered]!=order[:len(considered)]
            or portfolio['inspection_limit']!=16 or not 1<=len(considered)<=ranked
            or records[0]['status']!='profiled'
            or sum(r['status']=='profiled' for r in records)<2):
        raise ValueError('invalid source candidate order')
    for row in considered:
        index=row['shape_rank']
        if index<len(records) and row['tiles']!=records[index]['tiles']:
            raise ValueError('source candidate geometry differs')
    supported=sum(row['status']=='inspected' for row in considered)
    if (supported>limit or supported==limit and considered[-1]['status']!='inspected'
            or supported<limit and len(considered)!=ranked):
        raise ValueError('invalid source candidate stopping rule')
