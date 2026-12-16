"""Fuse coordinate-local outputs with an all/any check over the same grid."""
from dataclasses import dataclass
from math import prod

from .lowering import Instruction


@dataclass(frozen=True)
class CheckedOutputs:
    reduction: object
    condition: object
    producers: tuple
    reduction_output: int
    reads: tuple


def plan(kernel):
    reductions=[n for n in kernel.nodes if n.op in {'sum','min','max'}]
    if len(reductions)!=1 or not 2<=len(kernel.outputs)<=8:return None
    reduction=reductions[0]
    if reduction not in kernel.outputs or reduction.op not in {'min','max'} or reduction.shape!=():return None
    if reduction.dtype.value not in {'i32','f32'}:return None
    value=reduction.args[0]
    if value.op=='reshape':value=value.args[0]
    if value.op!='cast' or value.args[0].dtype.value!='bool':return None
    condition=value.args[0]
    shape=condition.shape
    if not shape or shape[-1]<=1 or any(type(n) is not int or n<=0 for n in shape):return None
    if prod(reduction.args[0].shape)!=prod(shape):return None
    producers=tuple((i,n) for i,n in enumerate(kernel.outputs) if n is not reduction)
    if any(n.shape!=shape or n.dtype.value!='f32' for _,n in producers):return None
    dependent={reduction:True}
    def depends(node):
        if node not in dependent:dependent[node]=any(depends(a) for a in node.args)
        return dependent[node]
    if any(depends(n) for _,n in producers):return None
    return CheckedOutputs(reduction,condition,producers,kernel.outputs.index(reduction),
                          (condition,*(n for _,n in producers)))


def lower(lowerer,selection):
    shape=selection.condition.shape
    width=shape[-1];chunks=(width+lowerer.lanes-1)//lowerer.lanes
    outer=[];body=[]
    index=lowerer.value('i64')
    row=lowerer.emit(body,'idiv','i64',index,lowerer.const(body,chunks))
    lane_group=lowerer.emit(body,'rem','i64',index,lowerer.const(body,chunks))
    col=lowerer.binary(body,'mul',lane_group,lowerer.const(body,lowerer.lanes))
    coordinates=(*lowerer.unravel(shape[:-1],row,body),col)
    pg=lowerer.emit(body,'arm_predicate','vpred',lowerer.binary(body,'sub',lowerer.const(body,width),col))
    full=lowerer.emit(outer,'arm_predicate','vpred',lowerer.const(outer,lowerer.lanes))
    empty=lowerer.emit(outer,'arm_predicate','vpred',lowerer.const(outer,0))
    cache={}
    for output,node in selection.producers:
        value=lowerer.vector_expression(node,coordinates,len(shape)-1,pg,body,cache)
        address=lowerer.output_offset(shape,coordinates,body)
        body.append(Instruction('arm_store',args=(pg,address,value),attrs={'output':output}))
    condition=lowerer.vector_expression(selection.condition,coordinates,len(shape)-1,pg,body,cache)
    active=(lowerer.emit(body,'arm_logical_not','vpred',pg,condition) if selection.reduction.op=='min'
            else lowerer.emit(body,'arm_logical_and','vpred',full,pg,condition))
    acc,result=lowerer.value('vpred'),lowerer.value('vpred')
    update=lowerer.emit(body,'arm_logical_or','vpred',full,acc,active)
    outer.append(Instruction('reduce_group',args=(update,),attrs={
        'iv':index,'extent':prod(shape[:-1])*chunks,'accs':(acc,),'results':(result,),'initials':(empty,)},body=body))
    value=lowerer.emit(outer,'arm_any','bool',result)
    if selection.reduction.op=='min':value=lowerer.emit(outer,'logical_not','bool',value)
    value=lowerer.cast(outer,value,selection.reduction.dtype.value)
    outer.append(Instruction('store',args=(lowerer.const(outer,0),value),attrs={'output':selection.reduction_output}))
    return outer
