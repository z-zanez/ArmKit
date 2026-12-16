"""Track already-computed first/last rows of a pure predicate."""
from functools import wraps


def scoped(method):
    @wraps(method)
    def run(driver, *args, **kwargs):
        previous = getattr(driver, '_predicate_bounds', {})
        aliases = getattr(driver, '_predicate_aliases', {})
        epoch = getattr(driver, '_predicate_epoch', 0)
        driver._predicate_bounds = dict(previous)
        driver._predicate_aliases = dict(aliases)
        try:
            return method(driver, *args, **kwargs)
        finally:
            changed = getattr(driver, '_predicate_epoch', 0) != epoch
            driver._predicate_bounds = {} if changed else previous
            driver._predicate_aliases = {} if changed else aliases
    return run


def invalidate(driver):
    driver._predicate_epoch = getattr(driver, '_predicate_epoch', 0) + 1
    driver._predicate_bounds = {}
    driver._predicate_aliases = {}


def key(driver, root):
    from .sve_reduction_group import _PURE
    aliases = getattr(driver, '_predicate_aliases', {})
    memo = {}
    def visit(node):
        if node in memo: return memo[node]
        if node in aliases: return aliases[node]
        typed = node.shape, node.dtype.value
        if node.op == 'input':
            storage = driver.materialized.get(node)
            result = ('private', typed, storage) if storage is not None else ('input', node)
        elif node.op not in _PURE:
            result = None
        else:
            children = tuple(visit(a) for a in node.args)
            result = None if None in children else (node.op, typed, repr(node.attrs), children)
        memo[node] = result
        return result
    return visit(root)


def alias(driver, source, destination):
    table = getattr(driver, '_predicate_aliases', None)
    if table is not None:
        value = key(driver, source)
        if value is not None: table[destination] = value


def remember(driver, nodes):
    from .active_rows import _row
    table = getattr(driver, '_predicate_bounds', None)
    if table is None: return
    for node in nodes:
        if node.op not in {'min','max'} or node.dtype.value != 'i32' or node.attr('axis') != 0:
            continue
        source = node.args[0]
        if source.op != 'select' or len(source.shape) != 2 or not all(source.shape):
            continue
        predicate, row, other = source.args
        height, width = source.shape
        if not 0 < height < 2**31:
            continue
        if predicate.shape != source.shape or not _row(row,height) or other.op != 'constant':
            continue
        sentinel = other.attr('value')
        if (node.op == 'min' and sentinel < height-1 or node.op == 'max' and sentinel > 0):
            continue
        identity = key(driver,predicate)
        if identity is not None:
            table[identity] = {**table.get(identity,{}), node.op:node}


def match(driver,node):
    if node.op not in {'min','max'} or node.dtype.value != 'f32' or node.attr('axis') != 0:
        return None
    source=node.args[0]
    if source.op != 'select' or len(source.shape)!=2 or not all(source.shape): return None
    predicate, _, fallback = source.args
    if fallback.shape not in {(),(source.shape[1],),(1,source.shape[1])}: return None
    identity=key(driver,predicate)
    bounds=getattr(driver,'_predicate_bounds',{}).get(identity,{})
    return bounds or None


def recorded(method):
    @wraps(method)
    def run(driver, nodes, *args, **kwargs):
        result = method(driver, nodes, *args, **kwargs)
        remember(driver, (nodes,) if hasattr(nodes, 'op') else nodes)
        return result
    return run


def lower(driver, node):
    from .lowering import Instruction, reduction_identity
    bounds = match(driver, node)
    if not bounds or set(bounds) != {'min','max'} or not driver.region_vectorize:
        return None
    source = node.args[0]
    height, width = source.shape
    if height < 2 * driver.lanes:
        return None
    from .sve_reduction_group import _PURE
    pending, seen = [source], set()
    while pending:
        part = pending.pop()
        if part in seen: continue
        seen.add(part)
        if part in driver.materialized and part not in driver.filling_materialized: continue
        if part.op not in _PURE | {'gather'}: return None
        pending.extend(part.args)
    predicate_key = key(driver, source.args[0])
    cached = tuple(driver.filling_materialized)
    # Every cached producer remains fully initialized, including skipped rows.
    for value in cached:
        if (value.op != 'select' or value.shape != source.shape or value.dtype.value != 'f32'
                or key(driver,value.args[0]) != predicate_key
                or value.args[2].shape not in {(),(width,),(1,width)}):
            return None
        pending, seen = [value.args[2]], set()
        while pending:
            part = pending.pop()
            if part in seen: continue
            if part in cached: return None
            seen.add(part)
            pending.extend(part.args)
    from .select_math import costly
    from .ir import Kernel
    if not costly(Kernel('masked_value',source.args[1]).nodes,source.shape):
        return None
    outer = []
    def choose(op,a,b):
        flag=driver.binary(outer,op,a,b,'bool')
        return driver.emit(outer,'select','i64',flag,a,b)
    zero, end = driver.const(outer,0), driver.const(outer,height)
    from .sve_integer_reduce import horizontal_values
    low, high = horizontal_values(driver, (
        bounds['min'].reshape(width).min(0), bounds['max'].reshape(width).max(0)), (), outer)
    low, high = driver.cast(outer,low,'i64'), driver.cast(outer,high,'i64')
    high = driver.binary(outer,'add',high,driver.const(outer,1))
    low = choose('lt',choose('gt',low,zero),end)
    high = choose('gt',choose('lt',high,end),low)
    count = driver.binary(outer,'sub',high,low)
    prefix = driver.binary(outer,'gt',low,zero,'bool')
    suffix = driver.binary(outer,'lt',high,end,'bool')
    chunk, nested = driver.value('i64'), []
    column=driver.binary(nested,'mul',chunk,driver.const(nested,driver.lanes))
    pg=driver.emit(nested,'arm_predicate','vpred',driver.binary(nested,'sub',driver.const(nested,width),column))

    def broadcast(value,body):
        if not value.shape: indices,axis=(),-1
        elif len(value.shape)==1: indices,axis=(column,),0
        else: indices,axis=(driver.const(body,0),column),1
        return driver.vector_expression(value,indices,axis,pg,body,{})

    for value in cached:
        fallback=broadcast(value.args[2],nested)
        base=driver.workspace_base(nested,driver.materialized[value][0],unit=4)
        for first,extent in ((zero,low),(high,driver.binary(outer,'sub',end,high))):
            iv,body=driver.value('i64'),[]
            row=driver.binary(body,'add',first,iv)
            offset=driver.binary(body,'add',driver.binary(body,'mul',row,driver.const(body,width)),column)
            offset=driver.binary(body,'add',base,offset)
            body.append(Instruction('arm_workspace_store',args=(pg,offset,fallback)))
            nested.append(Instruction('for',attrs={'iv':iv,'extent':extent},body=body))
    fallback=broadcast(source.args[2],nested)
    initial=driver.emit(nested,'arm_splat','vf32',driver.const(nested,reduction_identity(node),'f32'))
    operation='arm_minimum' if node.op=='min' else 'arm_maximum'

    def include(flag, accumulator):
        body=[]
        value=driver.emit(body,operation,'vf32',pg,accumulator,fallback)
        result=driver.value('vf32')
        nested.append(Instruction('if_values',args=(flag,value,accumulator),
            attrs={'results':(result,),'then_count':len(body)},body=body))
        return result

    initial=include(prefix,initial)
    iv,accumulator,result=driver.value('i64'),driver.value('vf32'),driver.value('vf32')
    inner=[]
    row=driver.binary(inner,'add',low,iv)
    value=driver.vector_expression(source,(row,column),1,pg,inner,{})
    update=driver.emit(inner,operation,'vf32',pg,accumulator,value)
    nested.append(Instruction('reduce',result,(update,),
        {'iv':iv,'acc':accumulator,'extent':count,'initial':initial},inner))
    result=include(suffix,result)
    offset=driver.binary(nested,'add',column,driver.workspace_base(nested,driver.materialized[node][0],unit=4))
    nested.append(Instruction('arm_workspace_store',args=(pg,offset,result)))
    outer.append(Instruction('for',attrs={'iv':chunk,'extent':(width+driver.lanes-1)//driver.lanes},body=nested))
    return outer
