"""Direct BF16 pair-panel product for two flattened, interleaved panel operands."""
from .arm import ArmVectorLowerer
from .lowering import Instruction

def match_side(value, order):
    if value.op!='reshape': return None
    transpose=value.args[0]
    if transpose.op!='transpose' or tuple(transpose.attr('axes'))!=order: return None
    panels=transpose.args[0]
    if panels.op!='reshape' or len(panels.shape)!=3 or panels.shape[2]!=2: return None
    src=panels.args[0]
    if src.op!='input' or src.dtype.value!='bf16' or src.shape!=(panels.shape[0],panels.shape[1]*2): return None
    return src

def lower(kernel,schedule,target):
    if schedule.matrix_engine!='sme' or len(kernel.inputs)!=2 or len(kernel.outputs)!=1 or schedule.bf16_mode!='sme-standard' or schedule.threads!=1: return None
    dot=kernel.outputs[0]
    if dot.op!='matmul' or dot.dtype.value!='f32': return None
    a=match_side(dot.args[0],(1,0,2)); b=match_side(dot.args[1],(0,2,1))
    if a is None or b is None or a is b or a.shape[0]!=b.shape[0] or a.shape[0]>2**31-1:return None
    lanes=(target.sme_bits or 0)//32
    m,n=dot.shape
    if not lanes or m!=lanes or not n or n%lanes or n>4*lanes or a.shape[0]<1:return None
    target.require('sme','sme-b16f32','sve','sve2')
    l=ArmVectorLowerer(kernel,schedule,lanes)
    a,b=l.kernel.inputs if l.kernel.inputs[0].attr('name')==a.attr('name') else tuple(reversed(l.kernel.inputs))
    code=[]; write=[]
    ph=l.emit(code,'arm_predicate_halfs','vpred16',l.const(code,2*lanes))
    pw=l.emit(code,'arm_predicate','vpred',l.const(code,lanes))
    sa=l.view_stride(a,1,code); sb=l.view_stride(b,1,code)
    ka=l.view_stride(a,0,code); kb=l.view_stride(b,0,code)
    one=l.const(code,1)
    compact_a=l.binary(code,'eq',sa,one,'bool')
    compact_b=l.binary(code,'eq',sb,one,'bool')
    dense=l.emit(code,'select','bool',compact_a,compact_b,compact_a)
    code.append(Instruction('arm_za_zero'))
    def scan(compact):
        steps=4 if compact else 1
        stride_a=one if compact else sa;stride_b=one if compact else sb
        def group(body, first, count):
            av=[];bv=[]
            for delta in range(count):
                g=first if delta==0 else l.binary(body,'add',first,l.const(body,delta))
                pos_a=l.binary(body,'mul',g,ka)
                pos_b=l.binary(body,'mul',g,kb)
                av.append(l.emit(body,'arm_source_halfs','vbf16',ph,pos_a,stride_a,input=l.inputs[a]))
                bvec=[]
                for tile in range(n//lanes):
                    offset=l.const(body,2*lanes*tile)
                    if not compact:offset=l.binary(body,'mul',offset,stride_b)
                    pos=pos_b if tile==0 else l.binary(body,'add',pos_b,offset)
                    bvec.append(l.emit(body,'arm_source_halfs','vbf16',ph,pos,stride_b,input=l.inputs[b]))
                bv.append(bvec)
            for left,right in zip(av,bv):
                for tile,v in enumerate(right):
                    body.append(Instruction('arm_mopa_bf16',args=(ph,ph,left,v),attrs={'tile':tile}))
        out=[];body=[];iv=l.value('i64')
        first=l.binary(body,'mul',iv,l.const(body,steps))
        group(body,first,steps)
        out.append(Instruction('for',attrs={'iv':iv,'extent':a.shape[0]//steps,'unroll':False},body=body))
        rest=a.shape[0]%steps
        if rest:group(out,l.const(out,a.shape[0]-rest),rest)
        return out
    packed=l.binary(code,'and',dense,l.binary(code,'eq',ka,l.const(code,2*lanes),'bool'),'bool')
    packed=l.binary(code,'and',packed,l.binary(code,'eq',kb,l.const(code,2*n),'bool'),'bool')
    depth=2
    code.append(Instruction('if',args=(packed,),body=[Instruction('arm_bf16_pair_pipeline',attrs={
        'tiles':n//lanes,'depth':depth,'pairs':a.shape[0],'left':l.inputs[a],'right':l.inputs[b]})]))
    regular=l.binary(code,'and',dense,l.emit(code,'logical_not','bool',packed),'bool')
    code.append(Instruction('if',args=(regular,),body=scan(True)))
    fallback=l.emit(code,'select','i64',dense,l.const(code,0),one)
    code.append(Instruction('if',args=(l.binary(code,'eq',fallback,one,'bool'),),body=scan(False)))
    r=l.value('i64')
    for tile in range(n//lanes):
        out=l.emit(write,'arm_za_read','vf32',pw,r,tile=tile)
        offset=l.binary(write,'add',l.binary(write,'mul',r,l.const(write,n)),l.const(write,tile*lanes))
        write.append(Instruction('arm_store',args=(pw,offset,out),attrs={'output':0}))
    code.append(Instruction('for',attrs={'iv':r,'extent':m,'unroll':False},body=write))
    return l.make_program(code,workspace_bytes=0)
