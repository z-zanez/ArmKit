"""Complete-column extrema fusion for structured matrix-chain programs."""
from dataclasses import replace
from types import MethodType

from . import region_epilogue as re
from .ir import Kernel, input_tensor
from .lowering import Instruction as I, Value, reduction_identity
from .vector_phases import definitions, walk


def remap(value, mapping):
    if isinstance(value, Value):
        return mapping.get(value, value)
    if isinstance(value, tuple):
        return tuple(remap(v, mapping) for v in value)
    if isinstance(value, list):
        return [remap(v, mapping) for v in value]
    if isinstance(value, dict):
        return {k: remap(v, mapping) for k,v in value.items()}
    return value


def clone(block, fresh):
    mapping = {v: fresh(v.dtype) for ins in walk(block) for v in definitions(ins)}
    def visit(items):
        return [replace(i, result=remap(i.result,mapping), args=remap(i.args,mapping),
                        attrs=remap(i.attrs,mapping), body=visit(i.body)) for i in items]
    return visit(block)


def column_row(self, body, row, ri, tile_info):
    original = list(body)
    self.saved_output_row(original,row,ri,tile_info)
    row_definition = next(i for i in body if i.result == row)
    if row_definition.op != 'add' or row_definition.args[1] != ri:
        raise ValueError('column export needs an ordered row base')
    records, prefix = [], []
    for segment,(tile,col,valid,pg) in enumerate(tile_info):
        if segment*self.lanes >= self.dot.shape[1]:
            continue
        if valid is None:
            valid = self.binary(prefix,'lt',col,self.const(prefix,self.dot.shape[1]),'bool')
        active, generated = [], []
        # Reuse the typed row evaluator, including workspace-backed scalar
        # captures and integer/boolean masks. The generic FP32 epilogue would
        # interpret synthetic child inputs as entries in the parent's ABI.
        self.output_segments(generated,row,ri,[(tile,col,valid,pg)],grouped_exp=False)
        updates, accs, results = [], [], []
        for ins in generated:
            if ins.op != 'arm_store':
                active.append(ins)
                continue
            index = ins.attrs['output']
            _,offset,result = ins.args
            if index not in self.shared_export_indices:
                offset = self.binary(active,'add',self.emit(active,'idiv','i64',self.epilogue_outputs[index],self.const(active,4)),offset)
                active.append(I('arm_workspace_store',args=(pg,offset,result),attrs={'column_export_value': True}))
            for source_index,reduction,base in self.column_specs:
                if source_index != index:
                    continue
                acc,out,merged = (self.value('vf32') for _ in range(3))
                update = self.emit(active,'arm_maximum' if reduction.op == 'max' else 'arm_minimum','vf32',pg,acc,result)
                accs.append(acc)
                updates.append(update)
                results.append(merged)
                records.append(dict(acc=acc,out=out,update=merged,col=col,pg=pg,valid=valid,
                                    base=base,reduction=reduction))
        if results:
            body.append(I('if_values',args=(valid,*updates,*accs),
                          attrs={'results':tuple(results),'then_count':len(active)},body=active))
        else:
            body.append(I('if',args=(valid,),body=active))
    self.column_rows[ri] = row_definition.args[0], records, original, prefix


def column_loop(self, row, count, body):
    row_base,records,original,prefix = self.column_rows[row]
    suffix, initials = [], []
    subsequent = self.binary(prefix,'ne',row_base,self.const(prefix,0),'bool')
    for record in records:
        pg,col,base,valid = (record[k] for k in ('pg','col','base','valid'))
        identity = self.emit(prefix,'arm_splat','vf32',self.const(prefix,reduction_identity(record['reduction']),'f32'))
        offset = self.binary(prefix,'add',self.emit(prefix,'idiv','i64',base,self.const(prefix,4)),col)
        load, initial = [], self.value('vf32')
        value = self.emit(load,'arm_workspace_load','vf32',pg,offset,splat=False)
        use_saved = self.binary(prefix,'and',subsequent,valid,'bool')
        prefix.append(I('if_value',initial,(use_saved,value,identity),body=load))
        initials.append(initial)
        suffix.append(I('if',args=(valid,),body=[I('arm_workspace_store',args=(pg,offset,record['out']),
                                                   attrs={'column_export_reduction': True})]))
    fused = prefix + [I('reduce_group',args=tuple(r['update'] for r in records),
        attrs={'iv':row,'extent':count,'accs':tuple(r['acc'] for r in records),
               'results':tuple(r['out'] for r in records),'initials':tuple(initials),'unroll':False},body=body)] + suffix
    if self.column_guard is not None:
        fallback = clone([self.saved_export_loop(row,count,original)],self.value)
        control = []
        guard = self.binary(control,'ne',self.column_guard,self.const(control,0),'bool')
        otherwise = self.emit(control,'logical_not','bool',guard)
        fused = control + [I('if',args=(guard,),body=fused),I('if',args=(otherwise,),body=fallback)]
    return I('for',attrs={'iv':self.value('i64'),'extent':1,'column_export':True},body=fused)


def plain_plan(driver, groups, start, excluded):
    product = groups[start][0]
    if (product.op != 'matmul' or product.dtype.value != 'f32' or len(product.shape) != 2
            or not all(product.shape) or product in excluded or product in driver.resident_matrices
            or driver.target.sve_bits != driver.target.sme_bits):
        return None
    left,right = (input_tensor(name,n.shape,n.dtype) for name,n in zip(('left','right'),product.args))
    cls = {'f32':re.FloatEpilogue,'f16':re.HalfEpilogue,'bf16':re.BFloatEpilogue}.get(left.dtype.value)
    if cls is None:
        return None
    try:
        child = cls(Kernel('column_export',left@right),driver.product_schedule(product),driver.target)
    except (ValueError,NotImplementedError):
        return None
    child.value = driver.value
    return re.Epilogue(product,{product},(product,),child,left,right,{},excluded)


def select(driver,groups,start,outputs,excluded):
    from .epilogue_dependencies import independent_expression
    plan = re.plan_epilogue(driver,groups,start,outputs,excluded)
    if plan is None:
        plan = plain_plan(driver,groups,start,excluded)
    if plan is None:
        return None
    child = plan.child
    schedule = child.schedule
    if (schedule.cache_block
            or schedule.panel_rows or schedule.panel_columns or schedule.direct_rhs
            or schedule.za_export_rows != 1 or schedule.outline_tiles):
        return None
    if any(n.op in {'exp','log','tanh'} for n in plan.selected):
        return None
    reduction = None
    pending = {n for group in groups[start:] for n in group}
    for group in groups[start+1:]:
        if all(n.op in {'max','min'} for n in group):
            reduction = group
            break
        if any(n not in plan.selected and not independent_expression(driver,n,pending) for n in group):
            break
    if not reduction or any(n in excluded or n in driver.materialized or n.dtype.value != 'f32'
            or n.attr('axis') != 0 or n.args[0] not in plan.exports for n in reduction):
        return None
    if len(reduction)*(schedule.tile[1]//child.lanes) > 8:
        return None
    return plan,reduction



def lower(driver,groups,start,outputs,*,once=(),retained=(),destinations=()):
    chosen = select(driver,groups,start,outputs,set(once)|set(retained)) if (
        driver.region_vectorize and hasattr(driver,'matrix_schedule')) else None
    if chosen is None:
        return None
    plan,reductions = chosen
    from .column_banks import eligible, configure
    banked = eligible(driver, plan)
    if not getattr(driver, 'original_schedule', driver.schedule)._column_exports:
        from .epilogue_dependencies import private_indexed_operand
        pending = {n for group in groups[start:] for n in group}
        if not banked and not any(private_indexed_operand(driver, operand, pending) for operand in plan.product.args):
            return None
    if banked:
        configure(driver, plan)
        if plan.product.args[0].dtype.value == 'bf16' and plan.product.shape[1] > 4 * plan.child.lanes:
            from .lowering_decisions import record
            record(driver, 'wide_bfloat_columns', plan.product)
    body = []
    plan.prepare(driver,body,destinations)
    if any(s != 'f32' for s in plan.child.epilogue_storage):
        raise ValueError('column reduction unexpectedly rounded its source')
    child = plan.child
    if not hasattr(child,'output'):
        child.output = child.kernel.outputs[0]
    child.column_specs = []
    for node in reductions:
        driver.reserve_materialized(node)
        driver.reductions[node] = driver.materialized[node][0]//4
        body.append(driver.workspace_begin(node))
        base = driver.workspace_base(body,driver.materialized[node][0])
        child.column_specs.append((plan.exports.index(node.args[0]),node,base))
    child.column_guard = None
    if plan.product.args[0].dtype.value == 'bf16':
        guard = driver.emit(body,'arm_column_export_guard','bool')
        child.column_guard = driver.emit(body,'cast','i64',guard)
    child.column_rows = {}
    child.saved_output_row,child.saved_export_loop = child.output_row,child.za_output_loop
    child.output_row = MethodType(column_row,child)
    child.za_output_loop = MethodType(column_loop,child)
    extra = [spec[2] for spec in child.column_specs]
    if child.column_guard is not None:
        extra.append(child.column_guard)
    plan.captures = tuple(dict.fromkeys((*plan.captures,*extra)))
    old = driver.materialized.get(plan.product)
    if old is None:
        driver.materialized[plan.product] = plan.output_slot
    driver.row_epilogue = plan
    try:
        body += driver.materialize_matrix(plan.product)
    finally:
        driver.row_epilogue = None
        if plan.product not in plan.exports or old is None:
            if old is None:
                driver.materialized.pop(plan.product,None)
            else:
                driver.materialized[plan.product] = old
    if child.column_guard is not None:
        fallback = driver.binary(body,'eq',child.column_guard,driver.const(body,0),'bool')
        body.append(I('if',args=(fallback,),body=driver.materialize_reductions(reductions)))
    return body,plan.selected|set(reductions)
