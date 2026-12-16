"""Two-lane arithmetic for independent FP64 loop states."""

from .lowering import Instruction


def uses_indirect_fma(body):
    """Check that a loaded integer actually supplies an address to an FP64 load."""
    if not any(ins.op == 'pair64_fma' for ins in body):
        return False
    indices = set()
    for ins in body:
        if ins.op == 'reference_read':
            if ins.result.dtype == 'i32':
                indices.add(ins.result)
            elif ins.result.dtype == 'f64' and ins.args[0] in indices:
                return True
        elif (ins.op in {'cast', 'add', 'sub', 'mul'} and ins.result.dtype in {'i32', 'i64'}
              and any(value in indices for value in ins.args)):
            indices.add(ins.result)
    return False


def pointwise_updates(lowerer, sources, destinations):
    """Use adjacent independent lanes for small register-sized state groups."""
    shape = destinations[0].shape
    if len(shape) != 1 or shape[0] % 2 or shape[0] // 2 * len(sources) > 16:
        return None
    bases = tuple(lowerer.materialized[d][0] for d in destinations)
    body = [Instruction('workspace_touch', attrs={'buffers': bases})]
    for lane in range(0, shape[0], 2):
        ops, cache = [], {}
        ids = [(lowerer.const(ops, index, 'i64'),) for index in (lane, lane + 1)]
        values = [[lowerer.expression(s, coords, ops, cache) for coords in ids] for s in sources]
        defs = {i.result: i for i in ops if i.result is not None}
        pairs = {}

        def pack(a, b):
            if (a, b) not in pairs:
                x, y = defs.get(a), defs.get(b)
                if x and y and x.op == y.op and x.op in {'add', 'sub', 'mul', 'fma'} and a.dtype == 'f64':
                    args = [pack(i, j) for i, j in zip(x.args, y.args)]
                    v = lowerer.emit(ops, 'pair64_' + x.op, 'v2f64', *args)
                else:
                    v = lowerer.emit(ops, 'pair64_pack', 'v2f64', a, b)
                pairs[a, b] = v
            return pairs[a, b]

        packed = [pack(a, b) for a, b in values]
        for d, v in zip(destinations, packed):
            for j, coords in enumerate(ids):
                scalar = lowerer.value('f64')
                ops.append(Instruction('pair64_extract', scalar, (v,), {'lane': j}))
                lowerer.materialized_store(d, coords, scalar, ops)
        body.extend(ops)
    return body


def c_line(ins):
    ty='__attribute__((vector_size(16))) double'
    args=[v.name for v in ins.args]
    if ins.op=='pair64_extract':
        return f'double {ins.result.name} = {args[0]}[{ins.attrs["lane"]}];'
    if ins.op=='pair64_pack':
        expr='{'+', '.join(args)+'}'
    elif ins.op=='pair64_fma':
        expr = '{' + ', '.join('__builtin_fma(' + ', '.join(f'{v}[{i}]' for v in args) + ')'
                               for i in range(2)) + '}'
    else:
        operator={'pair64_add':'+','pair64_sub':'-','pair64_mul':'*'}[ins.op]
        expr=f'{args[0]} {operator} {args[1]}'
    return f'{ty} {ins.result.name} = {expr};'


def llvm_value(driver,ins):
    args=[driver.values[v.name] for v in ins.args]
    ty='<2 x double>'
    if ins.op=='pair64_extract':
        return driver.temp(f'extractelement {ty} {args[0]}, i32 {ins.attrs["lane"]}')
    if ins.op=='pair64_pack':
        lo=driver.temp(f'insertelement {ty} poison, double {args[0]}, i32 0')
        return driver.temp(f'insertelement {ty} {lo}, double {args[1]}, i32 1')
    if ins.op=='pair64_fma':
        driver.declarations.add(f'declare {ty} @llvm.fma.v2f64({ty}, {ty}, {ty})')
        return driver.temp(f'call {ty} @llvm.fma.v2f64(' + ', '.join(f'{ty} {a}' for a in args) + ')')
    opcode={'pair64_add':'fadd','pair64_sub':'fsub','pair64_mul':'fmul'}[ins.op]
    return driver.temp(f'{opcode} {ty} {args[0]}, {args[1]}')
