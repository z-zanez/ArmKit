"""Transpose contiguous packed words without crossing a streaming boundary."""
import math

from .lowering import Instruction


def plan(driver, operand, axis):
    from .masked_bounds import in_bounds
    from .packed_reference_words import plan as word_plan
    lanes = driver.lanes
    terms = 4 if operand.dtype.value == 'i8' else 2
    if ('sve2' not in driver.target.features
            or driver.target.sme_bits != driver.target.sve_bits or len(operand.shape) != 2
            or lanes > 16 or lanes & (lanes-1)
            or operand.shape[axis] < lanes or operand.shape[1-axis]//terms < lanes):
        return None
    selected = word_plan(driver,operand,axis)
    if selected is None:
        return None
    read, source, *_ = selected
    # Traversal changes cannot alter which error precedes descriptor validation.
    if not in_bounds(read.args[2],read.args[-2],math.prod(source.shape)):
        return None
    return selected


def transpose(driver, values, body):
    lanes = len(values)
    # Each perfect shuffle exchanges one row-index bit with a lane-index bit.
    for _ in range(lanes.bit_length()-1):
        result = []
        for row in range(lanes//2):
            a,b = values[row],values[row+lanes//2]
            result.extend(driver.emit(body,'arm_zip_i32','vi32',a,b,half=half) for half in (0,1))
        values = result
    return values


def pack(driver,child,operand,axis,destination):
    selected = plan(driver,operand,axis)
    if selected is None:
        return None
    from .sve_reference import read_vector
    from .packed_reference_words import word_format
    read,source,mapping,vector_axis = selected
    terms, attributes = word_format(read.dtype.value)
    lanes = driver.lanes
    extent,reduction = operand.shape[axis],operand.shape[1-axis]
    panel,block = driver.value('i64'),driver.value('i64')
    outer,body = [],[]
    first = driver.binary(outer,'mul',panel,driver.const(outer,lanes))
    group = driver.binary(body,'mul',block,driver.const(body,lanes))
    start = driver.binary(body,'mul',group,driver.const(body,terms))
    count = driver.minimum(body,driver.const(body,lanes),
        driver.binary(body,'sub',driver.const(body,reduction//terms),group))
    pg = driver.emit(body,'arm_predicate','vpred',count)
    zero = driver.emit(body,'arm_splat_i32','vi32',driver.const(body,0,'i32'))
    from .packed_tile_mask import row_values
    values = row_values(driver,selected,axis,extent,first,start,pg,zero,body)
    if values is None:
        values = []
        for row in range(lanes):
            current = driver.binary(body,'add',first,driver.const(body,row))
            valid = driver.emit(body,'lt','bool',current,driver.const(body,extent))
            row_body,active_body = [],[]
            logical = (current,start) if axis==0 else (start,current)
            coordinates = tuple(driver.const(row_body,0) if i is None else logical[i] for i in mapping)
            mask_node = read.args[-2]
            mask = driver.expression(mask_node,driver.broadcast_indices(row_body,coordinates,mask_node.shape),row_body,{})
            index_node = read.args[2]
            origin = driver.expression(index_node,driver.broadcast_indices(active_body,coordinates,index_node.shape),active_body,{})
            index = driver.emit(active_body,'arm_index_i32','vi32',origin,driver.const(active_body,terms,'i32'))
            origin = driver.cast(active_body,origin,'i64')
            loaded,active,result = (driver.value('vi32') for _ in range(3))
            active_body.append(Instruction('reference_vector_read',loaded,(pg,index,zero,origin),
                {'input':driver.buffer_refs[source].slot,**attributes,
                 'contiguous':True,'origin_in_bounds':True,'in_bounds':True}))
            row_body.append(Instruction('if_value',active,(mask,loaded,zero),body=active_body))
            body.append(Instruction('if_value',result,(valid,active,zero),body=row_body))
            values.append(result)
    columns = transpose(driver,values,body)
    full = driver.emit(body,'arm_full_predicate','vpred')
    for column,value in enumerate(columns):
        valid = driver.emit(body,'lt','bool',driver.const(body,column),count)
        stores = []
        packed_group = driver.binary(stores,'add',group,driver.const(stores,column))
        address = child.offset(stores,panel,packed_group,driver.const(stores,0),driver.const(stores,0),destination)
        address = driver.emit(stores,'idiv','i64',address,driver.const(stores,4))
        stores.append(Instruction('arm_workspace_store_i32',args=(full,address,value)))
        body.append(Instruction('if',args=(valid,),body=stores))
    outer.append(Instruction('for',attrs={'iv':block,'extent':(reduction//terms+lanes-1)//lanes},body=body))
    if reduction%terms:
        pg = driver.emit(outer,'arm_predicate','vpred',driver.binary(outer,'sub',driver.const(outer,extent),first))
        final_k = driver.const(outer,reduction-reduction%terms)
        logical = (first,final_k) if axis==0 else (final_k,first)
        coordinates = tuple(driver.const(outer,0) if i is None else logical[i] for i in mapping)
        value = read_vector(driver,read,coordinates,vector_axis,pg,outer)
        if terms == 2:
            bits = driver.emit(outer,'arm_half_bits','vi32',pg,value,storage=read.dtype.value)
        else:
            byte = driver.emit(outer,'arm_splat_i32','vi32',driver.const(outer,255,'i32'))
            bits = driver.emit(outer,'arm_integer_bit_and','vi32',pg,value,byte)
            for term in range(1,reduction%terms):
                current = driver.const(outer,reduction-reduction%terms+term)
                logical = (first,current) if axis==0 else (current,first)
                coords = tuple(driver.const(outer,0) if i is None else logical[i] for i in mapping)
                value = read_vector(driver,read,coords,vector_axis,pg,outer)
                value = driver.emit(outer,'arm_integer_bit_and','vi32',pg,value,byte)
                shift = driver.emit(outer,'arm_splat_i32','vi32',driver.const(outer,8*term,'i32'))
                value = driver.emit(outer,'arm_integer_shift_left','vi32',pg,value,shift)
                bits = driver.emit(outer,'arm_integer_bit_or','vi32',pg,bits,value)
        zero = driver.emit(outer,'arm_splat_i32','vi32',driver.const(outer,0,'i32'))
        full = driver.emit(outer,'arm_full_predicate','vpred')
        bits = driver.emit(outer,'arm_integer_select','vi32',full,pg,bits,zero)
        address = child.offset(outer,panel,driver.const(outer,reduction//terms),driver.const(outer,0),driver.const(outer,0),destination)
        address = driver.emit(outer,'idiv','i64',address,driver.const(outer,4))
        outer.append(Instruction('arm_workspace_store_i32',args=(full,address,bits)))
    return [Instruction('for',attrs={'iv':panel,'extent':(extent+lanes-1)//lanes},body=outer)]
