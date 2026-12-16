"""Instruction scheduling for dense, interleaved BF16 reduction pairs."""
def pipeline(tiles,depth):
    # Pipeline successive packed K-pairs over independent ZA accumulators.
    # One A vector feeds one B vector per independent ZA tile.
    banks=tiles+1
    assert depth*banks<=32
    def load(b):
        i=b*banks
        ops=[f'ld1h {{z{i}.h}}, p7/z, [%[a]]']
        for t in range(tiles):
            offset=f', #{t}, mul vl' if t else ''
            ops.append(f'ld1h {{z{i+t+1}.h}}, p7/z, [%[b]{offset}]')
        return ops+['addvl %[a], %[a], #1',f'addvl %[b], %[b], #{tiles}']
    def use(b):
        i=b*banks
        return [f'bfmopa za{t}.s, p7/m, p7/m, z{i}.h, z{i+t+1}.h' for t in range(tiles)]
    ops=['ptrue p7.h','cbz %w[g], 2f']
    # Prime the banks, then issue the next load before consuming the oldest.
    for i in range(depth-1):ops+=load(i)
    ops+=['1:']
    for i in range(depth):
        j=(i+depth-1)%depth
        if i==1:ops+=['subs %w[g], %w[g], #1','b.eq 3f']
        ops+=load(j)+use(i)
    # Drain without speculative reads past the physical end of a panel.
    ops+=['b 1b','3:']
    for i in range(1,depth):ops+=use(i)
    ops+=['2:','cbz %w[t], 5f','4:']+load(0)+use(0)+['subs %w[t], %w[t], #1','b.ne 4b','5:']
    return ops


def _c_assembly(tiles, depth):
    body = '\n'.join('    "' + line + '\\n"' for line in pipeline(tiles, depth))
    registers = ','.join('"z' + str(i) + '"' for i in range(depth*(tiles+1)))
    constraints = ': [a] "+&r"(a),[b] "+&r"(b),[g] "+&r"(groups),[t] "+&r"(tail)'
    return f'asm volatile({body}\n    {constraints} :: {registers},"p7","za","cc","memory");'


def c_inline(ins):
    attrs = ins.attrs
    groups, tail = divmod(attrs['pairs'], attrs['depth'])
    left, right = attrs['left'], attrs['right']
    return (f"{{ const uint16_t* a=(const uint16_t*)arg_input_{left}; "
            f"const uint16_t* b=(const uint16_t*)arg_input_{right}; "
            f"int groups={groups},tail={tail}; "
            + _c_assembly(attrs['tiles'], attrs['depth']) + "}")


def llvm_inline(e,ins):
    tiles=ins.attrs['tiles'];depth=ins.attrs['depth'];pairs=ins.attrs['pairs']
    a=e.pointer('inputs',ins.attrs['left']);b=e.pointer('inputs',ins.attrs['right'])
    ops=['mov x9, $0','mov x10, $1','mov w11, ${2:w}','mov w12, ${3:w}']
    ops+=[line.replace('%[a]','x9').replace('%[b]','x10').replace('%w[g]','w11').replace('%w[t]','w12') for line in pipeline(tiles,depth)]
    clobbers=['x9','x10','x11','x12']+['z'+str(i) for i in range(depth*(tiles+1))]+['p7','za','cc','memory']
    constraints='r,r,r,r,'+','.join('~{'+name+'}' for name in clobbers)
    text=r'\0A'.join(ops)
    e.emit_line('call void asm sideeffect "'+text+'", "'+constraints+'"('+f'ptr {a},ptr {b},i32 {pairs//depth},i32 {pairs%depth}'+')')
