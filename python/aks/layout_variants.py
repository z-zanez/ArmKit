"""Bounded serial layout alternatives, selected once when buffers are bound."""
from dataclasses import replace
from llvmlite import ir
from aks.lowering import Instruction
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter

emit_c = VectorCEmitter.emit_prepared
emit_llvm = VectorLLVMEmitter.emit_prepared


def variants(program):
    assert not program.workspace_bytes and not program.internal_inputs
    slots, offset = [], 0
    buffers = (*program.kernel.inputs, *program.kernel.outputs) if program.schedule.output_layout == 'strided' else program.kernel.inputs
    for node in buffers:
        rank = len(node.shape)
        if rank:
            slots.append(offset+rank-1)
        offset += rank
    assert offset == program.stride_count and slots
    selected = frozenset(slots)

    def specialize(body):
        return [Instruction('constant',ins.result,attrs={'value':1})
                if ins.op == 'stride' and ins.attrs['slot'] in selected
                else replace(ins,body=specialize(ins.body)) for ins in body]

    return slots, replace(program,body=specialize(program.body),setup=specialize(program.setup))


def llvm_wrapper(slots):
    wrapper = ir.Module(name='layout_dispatch')
    pointer, i64, i32 = ir.PointerType(), ir.IntType(64), ir.IntType(32)
    signature = ir.FunctionType(i32,[pointer]*4)
    entry = ir.Function(wrapper,signature,name='aks_kernel')
    for arg,name in zip(entry.args,('inputs','outputs','strides','workspace')):
        arg.name=name
    entry.args[3].attributes.add('noalias')
    slow_fn=ir.Function(wrapper,signature,name='aks_layout_fallback')
    fast_fn=ir.Function(wrapper,signature,name='aks_layout_unit')
    begin,direct,generic=[entry.append_basic_block(n) for n in ('entry','direct','generic')]
    builder=ir.IRBuilder(begin)
    condition=ir.Constant(ir.IntType(1),1)
    for slot in slots:
        address=builder.gep(entry.args[2],[ir.Constant(i64,slot)],source_etype=i64)
        stride=builder.load(address,typ=i64)
        condition=builder.and_(condition,builder.icmp_signed('==',stride,ir.Constant(i64,1)))
    builder.cbranch(condition,direct,generic)
    for block,function in ((direct,fast_fn),(generic,slow_fn)):
        builder.position_at_end(block)
        builder.ret(builder.call(function,list(entry.args),tail=True))
    # Definitions are emitted below; return only the builder-owned function.
    return str(entry)


def llvm_resolver(slots, count):
    module = ir.Module(name='bound_layout_entry')
    pointer, i64 = ir.PointerType(), ir.IntType(64)
    fn = ir.Function(module,ir.FunctionType(pointer,[pointer,i64]),name='aks_resolve_kernel')
    invalid,valid = fn.append_basic_block('invalid'),fn.append_basic_block('valid')
    entry=fn.insert_basic_block(0,'entry')
    builder=ir.IRBuilder(entry)
    enough=builder.icmp_unsigned('==',fn.args[1],ir.Constant(i64,count))
    nonnull=builder.icmp_unsigned('!=',fn.args[0],ir.Constant(pointer,None))
    builder.cbranch(builder.and_(enough,nonnull),valid,invalid)
    builder.position_at_end(invalid);builder.ret(ir.Constant(pointer,None))
    builder.position_at_end(valid)
    condition=ir.Constant(ir.IntType(1),1)
    for slot in slots:
        address=builder.gep(fn.args[0],[ir.Constant(i64,slot)],source_etype=i64)
        stride=builder.load(address,typ=i64)
        condition=builder.and_(condition,builder.icmp_signed('==',stride,ir.Constant(i64,1)))
    signature=ir.FunctionType(ir.IntType(32),[pointer]*4)
    fast=ir.Function(module,signature,name='aks_layout_unit')
    slow=ir.Function(module,signature,name='aks_layout_fallback')
    builder.ret(builder.select(condition,fast,slow))
    return str(fn)


def isolated_llvm(self, program):
    slots, fast = variants(program)
    bodies, declarations = [], set()
    exports = ()
    for name,candidate in (('aks_layout_fallback',program),('aks_layout_unit',fast)):
        emitter=VectorLLVMEmitter()
        emit_llvm(emitter,candidate)
        module=emitter.module
        bodies.extend((*module.preamble,*module.definition(name,hidden=True)))
        declarations.update(module.declarations)
        exports=module.exports
    return '\n'.join([llvm_wrapper(slots),llvm_resolver(slots,program.stride_count),
                      *bodies,*exports,*sorted(declarations)])+'\n'


def isolated_c(self, program):
    slots,fast=variants(program)
    header='int aks_kernel(void **inputs, void **outputs, const int64_t *strides, void *restrict workspace) {'
    prefixes,bodies,exports=[],[],()
    for name,candidate in (('aks_layout_fallback',program),('aks_layout_unit',fast)):
        emitter=VectorCEmitter()
        emit_c(emitter,candidate)
        module=emitter.module
        prefixes.append(module.preamble)
        bodies.extend(module.definition(name,hidden=True))
        exports=module.exports
    assert prefixes[0]==prefixes[1], 'variant helper definitions differ'
    guard=' && '.join(f'strides[{slot}] == 1' for slot in slots)
    wrapper=[header,f'  if ({guard}) return aks_layout_unit(inputs,outputs,strides,workspace);',
             '  return aks_layout_fallback(inputs,outputs,strides,workspace);','}']
    resolver=['typedef int (*aks_resolved_fn)(void **, void **, const int64_t *, void *);',
              'aks_resolved_fn aks_resolve_kernel(const int64_t *strides, uint64_t count) {',
              f'  if (!strides || count != {program.stride_count}) return 0;',
              f'  return ({guard}) ? aks_layout_unit : aks_layout_fallback;', '}']
    return '\n'.join([*prefixes[0],*bodies,*wrapper,*resolver,*exports])+'\n'


def with_layout_choice(fallback, *, compiler, target, backend):
    from .runtime import Executable, KernelArtifact
    from .schedule import Schedule
    from .compilation_reuse import arm_program, arm_emitter
    from .plan_choice import ChoiceExecutable, StrideChoice
    from .sve_prefix import lower as lower_prefix
    if type(fallback) not in (Executable, KernelArtifact):
        return fallback
    schedule = Schedule(**fallback.metadata['metadata']['schedule'])
    kernel = fallback.kernel
    if schedule._hybrid_fp32 and schedule.threads == 1:
        from .bound_matrix_layout import with_bound_layout
        return with_bound_layout(fallback, schedule, compiler=compiler, target=target, backend=backend)
    if (schedule.threads != 1 or schedule.matrix_engine != 'sve'
            or fallback.workspace_bytes or not kernel.is_concrete
            or any(n.op != 'input' or n.dtype.value != 'f32' for n in kernel.inputs)
            or sum(bool(n.shape) for n in kernel.inputs) <= 2
            or any(n.dtype.value != 'f32' for n in kernel.outputs)):
        return fallback
    program = arm_program(compiler,kernel,backend,schedule,target)
    emitter = arm_emitter(backend,'sve')
    program = emitter.prepare_program(program)
    if program.internal_inputs or lower_prefix(program) is not None:
        return fallback
    slots,_ = variants(program)
    if len(slots)>64:
        return fallback
    pending=list(program.body)+list(program.setup)
    count=0; dynamic=set()
    while pending:
        ins=pending.pop();count+=1
        if count>16384 or ins.op in {'while','arm_stream','arm_tile'}:
            return fallback
        if ins.op=='stride' and ins.attrs['slot'] in slots:
            dynamic.add(ins.attrs['slot'])
        pending.extend(ins.body)
    # Existing in-loop access versioning handles up to two descriptors. Only
    # consider a separate body when more independent input strides remain.
    input_count=sum(len(n.shape) for n in kernel.inputs)
    if sum(slot<input_count for slot in dynamic)<=2:
        return fallback
    source=(isolated_c if backend=='c' else isolated_llvm)(emitter,program)
    # Bound extra compilation/storage, independent of tensor dimensions.
    if len(source.encode())>2<<20:
        return fallback
    metadata=compiler._source_metadata(program,backend,target,source,kernel=kernel)
    library,saved=compiler._build_artifact(source,backend,metadata)
    alternate=type(fallback)(kernel,library,saved)
    outputs=tuple(len(n.shape) for n in kernel.outputs) if schedule.output_layout=='strided' else ()
    selector=StrideChoice(tuple(len(n.shape) for n in kernel.inputs),
                          (tuple((slot,1) for slot in slots),),outputs)
    if type(fallback) is KernelArtifact:
        from .choice_artifact import ChoiceArtifact
        return ChoiceArtifact(selector,(alternate,fallback))
    return ChoiceExecutable(selector,(alternate,fallback))
