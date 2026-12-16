"""Recognize a standalone FP32 product plus a leaf, without reassociation."""


def operands(kernel):
    if len(kernel.outputs) != 1:
        return None
    output = kernel.outputs[0]
    if (output.op != 'add' or not 1 <= len(output.shape) <= 2
            or any(type(n) is not int or n <= 0 for n in output.shape)
            or any(n.dtype.value != 'f32' or n.op not in {'input', 'constant', 'mul', 'add'}
                   for n in kernel.nodes)):
        return None
    for product, addend in (output.args, output.args[::-1]):
        if (product.op == 'mul' and addend.op in {'input', 'constant'}
                and all(n.op in {'input', 'constant'} for n in product.args)):
            return (*product.args, addend)
    return None
