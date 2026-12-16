"""Prove alias-safe affine pointwise views before binding a native call."""
from itertools import product

from aks.indexing import index_map
from aks.integer import INTEGER_OPS

POINTWISE={'add','sub','mul','div','fma','pow','lt','gt','le','ge','eq','ne',
    'select','cast','exp','log','sqrt','tanh','sin','cos','floor','ceil','trunc',
    'round_even','abs','logical_and','logical_or','logical_xor','logical_not'} | INTEGER_OPS


def affine_reads(kernel):
    """Return each output's input-coordinate maps; unknown operations reject."""
    inputs={node:i for i,node in enumerate(kernel.inputs)}
    result=[]
    try:
        for output in kernel.outputs:
            rank=len(output.shape);zero=(0,)*(rank+1)
            reads=[];seen=set()
            def walk(node,coordinates):
                key=node,coordinates
                if key in seen:return
                seen.add(key)
                if any(type(n) is not int for n in node.shape):raise ValueError
                if node.op=='input':reads.append((inputs[node],coordinates));return
                if node.op in {'constant','arange','constant_table'}:return
                if node.op=='index':
                    mapping=index_map(node.args[0].shape,node.attr('index'))
                    coords=[]
                    for axis,offset,step in mapping:
                        value=list(zero if axis is None else tuple(step*x for x in coordinates[axis]))
                        value[0]+=offset;coords.append(tuple(value))
                    walk(node.args[0],tuple(coords));return
                if node.op=='transpose':
                    axes=node.attr('axes')
                    walk(node.args[0],tuple(coordinates[axes.index(i)] for i in range(len(axes))));return
                if node.op=='reshape':
                    source=node.args[0]
                    original=[n for n in source.shape if n!=1]
                    changed=[n for n in node.shape if n!=1]
                    if original!=changed:raise ValueError
                    active=iter(c for c,n in zip(coordinates,node.shape) if n!=1)
                    walk(source,tuple(zero if n==1 else next(active) for n in source.shape));return
                if node.op not in POINTWISE|{'broadcast_to'}:raise ValueError
                for arg in node.args:
                    if len(arg.shape)>len(coordinates):raise ValueError
                    tail=coordinates[len(coordinates)-len(arg.shape):] if arg.shape else ()
                    walk(arg,tuple(zero if n==1 else c for n,c in zip(arg.shape,tail)))
            walk(output,tuple(tuple([0]+[int(i==j) for j in range(rank)]) for i in range(rank)))
            result.append(tuple(reads))
    except (ValueError,KeyError,StopIteration):
        return None
    return tuple(result)


def intervals(offset,shape,strides,itemsize):
    """Compact exact byte intervals, including padding and reversed views."""
    if any(n==0 for n in shape):return ()
    axes=[]
    for n,stride in zip(shape,strides):
        if n<=1 or stride==0:continue
        if stride<0:offset+=(n-1)*stride;stride=-stride
        axes.append((stride,n))
    axes.sort();width=itemsize
    while axes and axes[0][0]<=width:
        stride,n=axes.pop(0);width+=(n-1)*stride
    count=1
    for _,n in axes:count*=n
    if count>100000:return None
    spans=sorted((offset+sum(i*s for i,(s,_) in zip(indices,axes)),width)
        for indices in product(*(range(n) for _,n in axes)))
    merged=[]
    for begin,length in spans:
        end=begin+length
        if merged and begin<=merged[-1][1]:merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:merged.append((begin,end))
    return tuple(merged)


def disjoint(a,b):
    if a is None or b is None:return False
    i=j=0
    while i<len(a) and j<len(b):
        if a[i][1]<=b[j][0]:i+=1
        elif b[j][1]<=a[i][0]:j+=1
        else:return False
    return True


def safe_alias(kernel,reads,output_index,input_index,input_layout,output_layout):
    """Layouts are (base byte address, shape, byte strides, element size).

    Every overlapping read must read its own output element. Reads by other
    outputs must be disjoint, so output ordering and vector width do not matter.
    """
    if reads is None:return False
    ibase,ishape,istrides,isize=input_layout
    obase,oshape,ostrides,osize=output_layout
    if tuple(oshape)!=kernel.outputs[output_index].shape or tuple(ishape)!=kernel.inputs[input_index].shape:return False
    if isize!=osize:return False
    writes=intervals(obase,oshape,ostrides,osize)
    if writes is None:return False
    for root,accesses in enumerate(reads):
        for source,coordinates in accesses:
            if source!=input_index:continue
            shape=kernel.outputs[root].shape
            offset=ibase+sum(c[0]*stride for c,stride in zip(coordinates,istrides))
            strides=tuple(sum(c[axis+1]*stride for c,stride in zip(coordinates,istrides)) for axis in range(len(shape)))
            if root==output_index and offset==obase and all(n<=1 or a==b for n,a,b in zip(shape,strides,ostrides)):
                continue
            if not disjoint(writes,intervals(offset,shape,strides,isize)):return False
    return True
