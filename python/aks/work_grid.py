"""Sum known Cartesian launch coordinates without expanding runtime grids.

Only planner-owned scalar coordinates are substituted in a diagnostic copy.
Synthetic loops and casts retain original operation labels and never reach
code generation. Unknown tensor data and unsupported control keep bounds.
"""
from dataclasses import replace
from math import prod

from .lowering import Instruction,Value


def sum_coordinate_work(program,domain,*,invocations,scalar_inputs,max_nodes=20000,count_key=None):
    from .lowered_work import _scalar,count_operations
    if not domain or invocations==0:return None
    if prod(domain.values())!=invocations:
        raise ValueError('coordinate domain differs from invocation count')
    inputs={i:node.attr('name') for i,node in enumerate(program.kernel.inputs)
            if node.attr('name') in domain}
    if not inputs:return None
    block=(*program.setup,*program.body)
    occupied=set();scanned=[0]
    def collect(instructions,depth=0):
        if depth>64:raise ValueError('coordinate nesting budget')
        for ins in instructions:
            scanned[0]+=1
            if scanned[0]>max_nodes:raise ValueError('coordinate scan budget')
            occupied.update(v.name for v in (*ins.args,*ins.attrs.get('results',()),
                *ins.attrs.get('accs',()),ins.result,ins.attrs.get('iv'),ins.attrs.get('acc'))
                if isinstance(v,Value))
            collect(ins.body,depth+1)
    try:collect(block)
    except ValueError:return None
    variables={}
    for name in dict.fromkeys(inputs.values()):
        serial=len(variables)
        while '_aks_work_coordinate_'+str(serial) in occupied:serial+=1
        value=Value('_aks_work_coordinate_'+str(serial),'i64')
        occupied.add(value.name);variables[name]=value
    labels={};replaced=[0]
    def rewrite(instructions,outer,definitions):
        known=dict(outer);definitions=dict(definitions);result=[]
        for ins in instructions:
            changed=ins
            if (ins.op=='load' and ins.attrs.get('input') in inputs
                    and len(ins.args)==1 and known.get(ins.args[0])==(0,0)
                    and getattr(ins.result,'dtype',None) in ('i32','i64')):
                changed=replace(ins,op='cast',args=(variables[inputs[ins.attrs['input']]],),attrs={})
                labels[id(changed)]=ins;replaced[0]+=1
            if ins.body:
                local=dict(known)
                if ins.op in ('for','reduce','reduce_group'):
                    iv=ins.attrs.get('iv');extent=ins.attrs.get('extent')
                    bound=(extent,extent) if type(extent) is int else known.get(extent)
                    if iv is not None:local[iv]=(0,bound[1]-1) if bound is not None and bound[1]>0 else None
                    for v in (*ins.attrs.get('accs',()),ins.attrs.get('acc')):
                        if v is not None:local[v]=None
                # Branch values never escape this rewrite's address proof.
                if ins.op=='if_values':
                    split=ins.attrs.get('then_count',len(ins.body))
                    body=rewrite(ins.body[:split],local,definitions)+rewrite(ins.body[split:],local,definitions)
                else:body=rewrite(ins.body,local,definitions)
                changed=replace(changed,body=body)
            result.append(changed)
            if ins.result is not None:
                known[ins.result]=None if ins.body else _scalar(ins,known,definitions,{},scalar_inputs)
                definitions[ins.result]=ins
            for v in ins.attrs.get('results',()):known[v]=None
        return result
    rewritten=rewrite(block,{}, {})
    if not replaced[0]:return None
    for name,iv in reversed(tuple(variables.items())):
        wrapper=Instruction('for',attrs={'iv':iv,'extent':domain[name]},body=rewritten)
        labels[id(wrapper)]=None;rewritten=[wrapper]
    def classify(ins):
        original=labels.get(id(ins),ins)
        if original is None:return None
        return original.op if count_key is None else count_key(original)
    result=count_operations(rewritten,scalar_inputs=scalar_inputs,max_nodes=max_nodes,
        _partition_extents=True,count_key=classify)
    if result['operations'] is None:return None
    # Coordinates absent from this stage still repeat its complete execution.
    repeats=invocations//prod(domain[name] for name in variables)
    result['operations']={name:dict(lower=v['lower']*repeats,
        upper=None if v['upper'] is None else v['upper']*repeats)
        for name,v in result['operations'].items()}
    return dict(result,coordinate_loads=replaced[0],coordinate_domain=dict(domain))
