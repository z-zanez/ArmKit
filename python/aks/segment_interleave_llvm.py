"""Lower the segment-pair proof to native LLVM vector and ordered-sum operations."""
from .codegen import LLVM_TYPES
from .segment_interleave import SAMPLE_MIN_MATCHES, SAMPLE_MIN_ROWS, SAMPLE_PAIRS, indexed_bounds


class _Function:
    def __init__(self, signature):
        self.lines = [signature + ' {', 'entry:']
        self.serial = 0

    def value(self, operation):
        self.serial += 1
        name = f'%s{self.serial}'
        self.lines.append(f'  {name} = {operation}')
        return name

    def guard(self, valid):
        label = f'pass{len(self.lines)}'
        self.lines.extend([f'  br i1 {valid}, label %{label}, label %reject', label+':'])

    def load(self, ty, pointer, index):
        addr = self.value(f'getelementptr {ty}, ptr {pointer}, i64 {index}')
        return self.value(f'load {ty}, ptr {addr}')

    def finish(self, result):
        return '\n'.join([*self.lines, result, 'reject:', '  ret i1 false', '}'])+'\n'


def _parameters(plan):
    return ', '.join('ptr %b'+str(i) for i in range(len(plan.buffers)))


def _layout(plan, rows):
    f = _Function(f'define internal i1 @aks_segment_layout({_parameters(plan)}, ptr %y, ptr %strides, '
                  'i64 %begin, i64 %end) alwaysinline')
    f.guard(f.value('icmp ne ptr %strides, null'))
    output = f.value('ptrtoint ptr %y to i64')
    width = int(plan.dtype[1:])//8
    f.guard(f.value(f'icmp ne i64 {output}, 0'))
    aligned_bits = f.value(f'and i64 {output}, {width-1}')
    f.guard(f.value(f'icmp eq i64 {aligned_bits}, 0'))
    for slot, (dtype, count) in enumerate(plan.buffers):
        size = int(dtype[1:])//8
        addr = f.value(f'ptrtoint ptr %b{slot} to i64')
        f.guard(f.value(f'icmp ne i64 {addr}, 0'))
        f.guard(f.value(f'icmp eq i64 {f.value(f"and i64 {addr}, {size-1}")}, 0'))
        f.guard(f.value(f'icmp eq i64 {f.load("i64","%strides",slot)}, 1'))
        positive = f.value(f'icmp uge i64 {output}, {addr}')
        da = f.value(f'sub i64 {output}, {addr}')
        db = f.value(f'sub i64 {addr}, {output}')
        past = f.value(f'icmp uge i64 {da}, {size*count}')
        before = f.value(f'icmp uge i64 {db}, {rows*width}')
        f.guard(f.value(f'select i1 {positive}, i1 {past}, i1 {before}'))
    f.lines += ['  %span = sub i64 %end, %begin', f'  %small = icmp ult i64 %span, {SAMPLE_MIN_ROWS}',
                '  br i1 %small, label %accept, label %sample', 'sample:',
                '  %distance = sub i64 %span, 2',
                '  %i = alloca i64', '  %hits = alloca i32',
                '  store i64 0, ptr %i', '  store i32 0, ptr %hits',
                '  br label %probe', 'probe:', '  %k = load i64, ptr %i',
                '  %product = mul i64 %distance, %k', f'  %part = udiv i64 %product, {SAMPLE_PAIRS-1}',
                '  %at = add i64 %begin, %part']
    off = f'%b{plan.offsets}'
    a,b,c = [f.value(f'sext i32 {f.load("i32",off,f.value(f"add i64 %at, {r}"))} to i64') for r in range(3)]
    l = f.value(f'sub i64 {b}, {a}')
    r = f.value(f'sub i64 {c}, {b}')
    same = f.value(f'icmp eq i64 {l}, {r}')
    nonempty = f.value(f'icmp sgt i64 {l}, 0')
    hit = f.value(f'and i1 {same}, {nonempty}')
    f.lines += [f'  %one = zext i1 {hit} to i32', '  %last = load i32, ptr %hits',
                '  %total = add i32 %last, %one', '  store i32 %total, ptr %hits',
                '  %next = add i64 %k, 1', '  store i64 %next, ptr %i', f'  %more = icmp ult i64 %next, {SAMPLE_PAIRS}',
                '  br i1 %more, label %probe, label %decision', 'decision:',
                f'  %use = icmp uge i32 %total, {SAMPLE_MIN_MATCHES}', '  ret i1 %use', 'accept:']
    return f.finish('  ret i1 true')


def _pair(plan):
    import struct
    dtype = plan.dtype
    ty = LLVM_TYPES[dtype]
    bits = int(dtype[1:])
    lanes = 128//bits
    tag = f'nxv{lanes}'
    vec = f'<vscale x {lanes} x {ty}>'
    pred = f'<vscale x {lanes} x i1>'
    shuffle = f'<vscale x {lanes} x i32>'
    keys = f'<vscale x {lanes} x i{bits}>'
    ptrs = f'<vscale x {lanes} x ptr>'
    f = _Function(f'define internal i1 @aks_segment_pair({_parameters(plan)}, ptr %result, '
                  'i64 %row) alwaysinline "target-features"="+sve"')
    def splat(t, vt, scalar):
        one = f.value(f'insertelement {vt} poison, {t} {scalar}, i32 0')
        return f.value(f'shufflevector {vt} {one}, {vt} poison, {shuffle} zeroinitializer')

    def literal(v):
        if dtype == 'f32':
            v, = struct.unpack('f', struct.pack('f', v))
        return '0x'+struct.pack('>d',v).hex()

    pg = splat('i1', pred, 'true')
    ids = ['%row',f.value('add i64 %row, 1'),f.value('add i64 %row, 2')]
    off = f'%b{plan.offsets}'
    start, mid, end = [f.value(f'sext i32 {f.load("i32",off,id_)} to i64') for id_ in ids]
    length = f.value(f'sub i64 {mid}, {start}')
    remainder = f.value(f'sub i64 {end}, {mid}')
    f.guard(f.value(f'icmp sge i64 {start}, 0'))
    f.guard(f.value(f'icmp sgt i64 {length}, 0'))
    f.guard(f.value(f'icmp eq i64 {length}, {remainder}'))
    f.guard(f.value(f'icmp sle i64 {end}, {plan.extent}'))
    for r in range(2):
        init = (literal(plan.initial[1]) if plan.initial[0] == 'constant' else
                f.load(ty, f'%b{plan.initial[1]}', ids[r]))
        f.lines += [f'  %acc{r} = alloca {ty}',f'  store {ty} {init}, ptr %acc{r}']
    f.lines += ['  %j = alloca i64','  store i64 0, ptr %j']
    bounds = indexed_bounds(plan)
    def step(indices, vector):
        pending = []
        bad = None
        positions = []
        for index in indices:
            for r, base in enumerate((start,mid)):
                at = f.value(f'add i64 {base}, {index}')
                loaded = {}
                for key, bound in bounds.items():
                    addr = f.value(f'getelementptr i32, ptr %b{key}, i64 {at}')
                    kt = shuffle if vector else 'i32'
                    keyval = f.value(f'load {kt}, ptr {addr}, align 4')
                    limit = splat('i32', kt, bound) if vector else bound
                    invalid = f.value(f'icmp uge {kt} {keyval}, {limit}')
                    bt = pred if vector else 'i1'
                    bad = invalid if bad is None else f.value(f'or {bt} {bad}, {invalid}')
                    loaded[key] = keyval
                positions.append((r,at,loaded))
        if bad is not None:
            if vector:
                bad = f.value(f'call i1 @llvm.vector.reduce.or.{tag}i1({pred} {bad})')
            f.guard(f.value(f'xor i1 {bad}, true'))
        for r, at, loaded in positions:
            memo = {}
            def term(expr):
                if expr in memo:
                    return memo[expr]
                op, *args = expr
                if op == 'constant':
                    v = literal(args[0])
                    v = splat(ty, vec, v) if vector else v
                elif op == 'load':
                    addr = f.value(f'getelementptr {ty}, ptr %b{args[0]}, i64 {at}')
                    v = f.value(f'load {vec if vector else ty}, ptr {addr}, align {bits//8}')
                elif op == 'gather':
                    slot, key = args
                    keyval = loaded[key]
                    if vector:
                        if bits == 64:
                            keyval = f.value(f'sext {shuffle} {keyval} to {keys}')
                        pointers = f.value(f'getelementptr {ty}, ptr %b{slot}, {keys} {keyval}')
                        v = f.value(f'call {vec} @llvm.masked.gather.{tag}{dtype}.{tag}p0('
                                    f'{ptrs} {pointers}, i32 {bits//8}, {pred} {pg}, {vec} zeroinitializer)')
                    else:
                        v = f.load(ty, f'%b{slot}', f.value(f'zext i32 {keyval} to i64'))
                else:
                    a,b = (term(arg) for arg in args)
                    v = f.value(f'f{op} {vec if vector else ty} {a}, {b}')
                memo[expr] = v
                return v
            v = term(plan.expression)
            pending.append((r,v))
        for r,v in pending:
            acc = f.value(f'load {ty}, ptr %acc{r}')
            total = (f.value(f'call {ty} @llvm.aarch64.sve.fadda.{tag}{dtype}({pred} {pg}, {ty} {acc}, {vec} {v})')
                     if vector else f.value(f'fadd {ty} {acc}, {v}'))
            f.lines.append(f'  store {ty} {total}, ptr %acc{r}')
    loops = [('batch',plan.lanes,plan.vectors_per_batch)] if plan.vectors_per_batch > 1 else []
    for label,width,repeat in [*loops,('one',plan.lanes,1),('scalar',1,1)]:
        f.lines += [f'  br label %{label}',label+':']
        j = f.value('load i64, ptr %j')
        left = f.value(f'sub i64 {length}, {j}')
        room = f.value(f'icmp sge i64 {left}, {width*repeat}')
        f.lines += [f'  br i1 {room}, label %{label}.body, label %{label}.done',label+'.body:']
        indices = [j, *(f.value(f'add i64 {j}, {i*width}') for i in range(1,repeat))]
        step(indices, width != 1)
        inc = f.value(f'add i64 {j}, {width*repeat}')
        f.lines += [f'  store i64 {inc}, ptr %j',f'  br label %{label}',label+'.done:']
    for r in range(2):
        addr = f.value(f'getelementptr {ty}, ptr %result, i64 {r}')
        acc = f.value(f'load {ty}, ptr %acc{r}')
        f.lines.append(f'  store {ty} {acc}, ptr {addr}')
    return f.finish('  ret i1 true')


def helpers(plan, rows):
    return _layout(plan, rows) + _pair(plan)
