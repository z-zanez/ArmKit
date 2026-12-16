"""Use the reduction axis for narrow costly tails of independent columns."""
from .lowering import Instruction


def count(lowerer, nodes):
    from .sve_reduction_group import _PURE
    first=nodes[0]
    shape=first.args[0].shape
    if (getattr(lowerer,'compact_filling',None)
            or len(shape)!=2 or first.attr('axis')!=0 or shape[0]<2*lowerer.lanes
            or shape[1]<=lowerer.lanes
            or any(n.dtype.value not in {'f32','i32'} for n in nodes)):
        return 0
    tail=shape[1]%lowerer.lanes
    if not 0<tail<=lowerer.lanes//4:
        return 0
    # Ordered horizontal sums serialize lane accumulation; short reductions
    # cannot amortize that cost even with expensive source arithmetic.
    if shape[0]<4*lowerer.lanes and any(n.op=='sum' and n.dtype.floating
            and dict(n.attrs).get('order')!='reassociated' for n in nodes):
        return 0
    filling=lowerer.filling_materialized
    visited=set()
    weights={'pow':32,'exp':16,'log':16,'tanh':16,'div':8,'sqrt':8}
    cost=0
    def pure(node):
        nonlocal cost
        if node in visited:
            return True
        visited.add(node)
        if node in lowerer.materialized and node not in filling:
            return True
        if node.op not in _PURE | {'gather'}:
            return False
        if node.shape==shape:
            cost+=weights.get(node.op,0)
        return all(pure(arg) for arg in node.args)
    return tail if all(pure(n.args[0]) for n in nodes) and cost>=16*tail else 0


def lower(lowerer,nodes,tail,body):
    from .sve_reduction_group import horizontal_values
    groups=[]
    for node in nodes:
        if groups and groups[-1][0].dtype.floating==node.dtype.floating:
            groups[-1].append(node)
        else:
            groups.append([node])
    inner=[]
    index=lowerer.value('i64')
    column=lowerer.binary(inner,'add',index,lowerer.const(inner,nodes[0].args[0].shape[1]-tail))
    previous=getattr(lowerer,'direct_read_views',())
    reads=set(previous)
    pending=[node.args[0] for node in nodes]
    while pending:
        node=pending.pop()
        if node in reads:
            continue
        reads.add(node)
        pending.extend(node.args)
    # A few tail columns cannot amortize packing a second full input layout.
    lowerer.direct_read_views=reads
    try:
        for group in groups:
            values=horizontal_values(lowerer,tuple(group),(column,),inner)
            for node,value in zip(group,values):
                coordinates=(lowerer.const(inner,0),column) if node.attr('keepdims') else (column,)
                lowerer.materialized_store(node,coordinates,value,inner)
    finally:
        lowerer.direct_read_views=previous
    body.append(Instruction('for',attrs={'iv':index,'extent':tail,
                                        'horizontal_column_tail':True},body=inner))
