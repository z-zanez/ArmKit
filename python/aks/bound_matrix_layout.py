"""Resolve compact SME input layouts when descriptors are bound."""
from dataclasses import replace

from .lowering import Instruction


def gather_operand(shape, lanes):
    m, n, k = shape
    # Four independent ZA products hide the gather, with no second column
    # traversal to amortize packing. Bound the short reduction by vector width.
    return m // lanes == 1 and n == 4 * lanes and 0 < k <= 4 * lanes


def contiguous_program(program):
    values = {}
    offset = 0
    for node in program.kernel.inputs:
        stride = 1
        for axis in range(len(node.shape) - 1, -1, -1):
            values[offset + axis] = stride
            stride *= node.shape[axis]
        offset += len(node.shape)

    def specialize(body):
        return [Instruction('constant', ins.result, attrs={'value': values[ins.attrs['slot']]})
                if ins.op == 'stride' and ins.attrs['slot'] in values
                else replace(ins, body=specialize(ins.body)) for ins in body]

    return tuple(sorted(values.items())), replace(program, body=specialize(program.body),
                                                  setup=specialize(program.setup))


def with_bound_layout(fallback, schedule, *, compiler, target, backend):
    from .compilation_reuse import arm_program, arm_emitter
    from .plan_choice import ChoiceExecutable, StrideChoice
    from .choice_artifact import ChoiceArtifact
    from .runtime import KernelArtifact

    kernel = fallback.kernel
    program = arm_program(compiler, kernel, backend, schedule, target)
    dot = kernel.outputs[0]
    if ('sme-fa64' in target.features and dot.args[0].op == 'input'
            and gather_operand((*dot.shape, dot.args[0].shape[-1]), target.sme_bits // 32)):
        from .arm import SMELowerer
        lowerer = SMELowerer(kernel, schedule, target)
        lowerer.direct_read_views = (lowerer.dot.args[0],)
        program = lowerer.lower()
        def mark(body):
            return [replace(ins, attrs={**ins.attrs, 'fa64_direct': True}) if ins.op == 'arm_gather'
                    else replace(ins, body=mark(ins.body)) for ins in body]
        program = replace(program, body=mark(program.body))
    constraints, specialized = contiguous_program(program)
    emitter = arm_emitter(backend, 'sme')
    source = emitter.emit(specialized)
    metadata = compiler._source_metadata(specialized, backend, target, source, kernel=kernel)
    library, saved = compiler._build_artifact(source, backend, metadata)
    alternate = type(fallback)(kernel, library, saved)
    selector = StrideChoice(tuple(len(n.shape) for n in kernel.inputs), (constraints,))
    choice = ChoiceArtifact if type(fallback) is KernelArtifact else ChoiceExecutable
    return choice(selector, (alternate, fallback))
