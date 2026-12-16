"""Localize ragged column states and captures under the original loop condition."""
import math
from dataclasses import replace
from .ir import Kernel, _rebuild, arange, as_tensor, gather, scatter, input_tensor, select
from .control_flow import while_loop
from .indexing import decode_index, index_map
from .partition import POINTWISE, _broadcast_axis, _reduction_axis


class ColumnSlice:
    def __init__(self,start,stop):
        self.start,self.stop=start,stop
        self.memo={}

    def part(self,node,axis):
        key=node,axis
        if key in self.memo:
            return self.memo[key]
        attrs=dict(node.attrs)
        if node.op=='input':
            slices=[slice(None)]*len(node.shape)
            slices[axis]=slice(self.start,self.stop)
            value=node[tuple(slices)]
        elif node.op=='arange':
            value=arange(attrs['start']+self.start*attrs['step'],
                         attrs['start']+self.stop*attrs['step'],attrs['step'])
        elif node.op in POINTWISE-{'after'}:
            args=tuple(arg if (mapped:=_broadcast_axis(node,arg,axis)) is None
                       else self.part(arg,mapped) for arg in node.args)
            if node.op=='broadcast_to':
                shape=list(node.shape);shape[axis]=self.stop-self.start
                attrs['shape']=tuple(shape)
            value=_rebuild(node.op,args,attrs,node.dtype)
        elif node.op in {'sum','min','max'}:
            value=_rebuild(node.op,(self.part(node.args[0],_reduction_axis(node,axis)),),attrs,node.dtype)
        elif node.op=='transpose':
            value=self.part(node.args[0],attrs['axes'][axis]).transpose(*attrs['axes'])
        elif node.op=='index':
            source=node.args[0]
            mapped=[(i,start,step) for i,(out,start,step) in enumerate(index_map(source.shape,attrs['index'])) if out==axis]
            if len(mapped)!=1:
                raise NotImplementedError('ambiguous indexed column')
            source_axis,start,step=mapped[0]
            if start or step!=1 or node.shape[axis]!=source.shape[source_axis]:
                raise NotImplementedError('partial indexed column')
            value=self.part(source,source_axis)[decode_index(attrs['index'])]
        elif node.op=='reshape':
            from .sve_reduction import unit_reshape_axes
            mapping=unit_reshape_axes(node.args[0].shape,node.shape)
            source_axis=None if mapping is None else next((i for i,j in mapping.items() if j==axis),None)
            if source_axis is None:
                raise NotImplementedError('column reshape changes coordinate groups')
            shape=list(node.shape);shape[axis]=self.stop-self.start
            value=self.part(node.args[0],source_axis).reshape(tuple(shape))
        elif node.op=='gather':
            value=self.column_gather(node,axis)
        else:
            raise NotImplementedError('unsupported column slice')
        expected=list(node.shape);expected[axis]=self.stop-self.start
        if value.shape!=tuple(expected):
            raise NotImplementedError('column slice changed other dimensions')
        self.memo[key]=replace(value,source=node.source)
        return self.memo[key]

    def column_gather(self,node,axis):
        source,index,mask,fallback=node.args
        if source.op!='reshape' or len(source.args[0].shape)!=2 or axis!=len(node.shape)-1:
            raise NotImplementedError('gather is not a flattened matrix')
        matrix=source.args[0]
        height,width=matrix.shape
        if node.shape[axis]!=width or index.op!='add' or math.prod(matrix.shape)>2**31-1:
            raise NotImplementedError('gather changes column coordinates')
        row=None
        for product,column in (index.args,index.args[::-1]):
            while column.op=='reshape' and math.prod(column.shape)==width:
                column=column.args[0]
            if not (column.op=='arange' and column.shape==(width,) and column.attr('start')==0
                    and column.attr('step')==1 and product.op=='mul'):
                continue
            for candidate,scale in (product.args,product.args[::-1]):
                if (scale.op=='constant' and scale.attr('value')==width
                        and _broadcast_axis(node,candidate,axis) is None):
                    row=candidate
        if row is None:
            raise NotImplementedError('gather does not preserve each column')
        from .reference_ranges import interval
        bounds=interval(row,{})
        if bounds is None or not (-2**31<=bounds.low*width and (bounds.high+1)*width-1<2**31):
            raise NotImplementedError('gather index may wrap before bounds checks')
        size=self.stop-self.start
        selected=self.part(matrix,1).reshape((height*size,))
        projected=row*size+arange(size)
        def part_or_whole(value):
            mapped=_broadcast_axis(node,value,axis)
            return value if mapped is None else self.part(value,mapped)
        return gather(selected,projected,mask=part_or_whole(mask),other=part_or_whole(fallback))


def body_tiles(region,lanes):
    outputs=region.outputs
    if (not outputs or any(len(n.shape) not in (1,2) or n.dtype.value not in {'f32','i32'}
                         or any(type(d) is not int for d in n.shape)
                         or math.prod(n.shape)>2**31-1 for n in outputs)
            or len({n.shape[-1] for n in outputs})!=1):
        return None
    width=outputs[0].shape[-1]
    if not lanes<width<=4*lanes or not 0<width%lanes<=lanes//4:
        return None
    allowed=(POINTWISE-{'after'})|{'input','constant','arange','reshape','transpose','index','gather','sum','min','max'}
    if (any(n.op not in allowed or any(type(d) is not int for d in n.shape) for n in region.nodes)
            or not any(n.op in {'pow','exp','log','tanh'} and len(n.shape)==2 and n.shape[0]>=2*lanes for n in region.nodes)
            or not any(n.op in {'sum','min','max'} and n.attr('axis')==0 for n in region.nodes)):
        return None
    rewrites=[ColumnSlice(first,min(first+lanes,width)) for first in range(0,width,lanes)]
    try:
        parts=[tuple(rewrite.part(node,len(node.shape)-1) for node in outputs) for rewrite in rewrites]
    except NotImplementedError:
        return None
    return tuple(zip(rewrites,parts))


def _bind(region,bindings,substitutions=()):
    mapping=dict(substitutions)
    for node in region.nodes:
        if node in mapping:
            continue
        mapping[node]=(bindings[node.attr('name')] if node.op=='input' else
                       replace(node,args=tuple(mapping[a] for a in node.args)))
    return tuple(mapping[n] for n in region.outputs)


def _assemble(shape,dtype,parts,bounds):
    width=shape[-1]
    result=as_tensor(0,dtype).broadcast_to((math.prod(shape),))
    for value,(first,last) in zip(parts,bounds):
        index=arange(first,last)
        if len(shape)==2:index=arange(shape[0]).reshape(shape[0],1)*width+index
        result=scatter(result,index,value)
    return result.reshape(shape)


def split_while(node,lanes):
    from .control_flow import regions
    condition,region=(value for _,value in regions(node))
    plan=body_tiles(region,lanes)
    if plan is None:
        return None
    count=node.attr('state_count')
    from .loop_condition_tiles import extrema
    condition_extrema=extrema(condition,region,node.args[:count])
    bounds=tuple((rewrite.start,rewrite.stop) for rewrite,_ in plan)
    states={p.attr('name'):p for p in region.inputs if p.attr('name').startswith('state_')}
    templates=[]
    captures=list(node.args[count:])
    local_captures=[]
    for rewrite,outputs in plan:
        first,last=rewrite.start,rewrite.stop
        substitutions={}
        for name,p in states.items():
            view=rewrite.memo.get((p,len(p.shape)-1))
            if view is not None:
                substitutions[view]=input_tensor('local_'+name,view.shape,p.dtype)
        # Capture local views once at entry, not through a full-width snapshot.
        capture_names={}
        for p in region.inputs:
            name=p.attr('name')
            if not name.startswith('capture_'):
                continue
            for (source,axis),view in rewrite.memo.items():
                if source!=p:
                    continue
                local_name=f'local_capture_{len(captures)}'
                substitutions[view]=input_tensor(local_name,view.shape,p.dtype)
                slices=[slice(None)]*len(p.shape)
                slices[axis]=slice(first,last)
                capture_names[local_name]=len(captures)
                captures.append(node.args[count+int(name[8:])][tuple(slices)])
        projected=Kernel('column_body',outputs)
        bindings={p.attr('name'):p for p in projected.inputs}
        projected=Kernel('column_body',_bind(projected,bindings,substitutions))
        if any(p.attr('name').startswith('state_') for p in projected.inputs):
            return None
        from .loop_inactive import specialize
        templates.append(specialize(projected))
        local_captures.append(capture_names)
    initials=tuple(value[(slice(None),)*(len(value.shape)-1)+(slice(first,last),)]
                   for first,last in bounds for value in node.args[:count])
    def captured(parameters):
        return {f'capture_{i}':p for i,p in enumerate(parameters[len(initials):])}
    def predicate(*parameters):
        bindings=captured(parameters)
        # Preserve global trip counts, including inactive-state arithmetic.
        for p in condition.inputs:
            name=p.attr('name')
            if name.startswith('state_'):
                i=int(name[6:])
                bindings[name]=_assemble(p.shape,p.dtype,[parameters[t*count+i] for t in range(len(bounds))],bounds)
        reductions={}
        for reduction,i in condition_extrema.items():
            parts=[_rebuild(reduction.op,(parameters[t*count+i],),dict(reduction.attrs),reduction.dtype)
                   for t in range(len(bounds))]
            value=parts[0]
            for part in parts[1:]:
                test=value>part if reduction.op=='max' else value<part
                value=select(test,value,part)
            reductions[reduction]=value
        return _bind(condition,bindings,reductions)[0]
    def advance(*parameters):
        values=[]
        for t,template in enumerate(templates):
            bindings=captured(parameters)
            bindings.update({f'local_state_{i}':parameters[t*count+i] for i in range(count)})
            bindings.update({name:parameters[len(initials)+i] for name,i in local_captures[t].items()})
            values.extend(_bind(template,bindings))
        return tuple(values)
    result=while_loop(predicate,initials,advance,captures=captures)
    return tuple(_assemble(value.shape,value.dtype,[result[t*count+i] for t in range(len(bounds))],bounds)
                 for i,value in enumerate(node.args[:count]))
