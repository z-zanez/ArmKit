"""Static affine task views, independent of NumPy/PyTorch storage."""

from .indexing import index_map


def affine_view(node, input_names):
    if node.op in ('input', 'buffer_input'):
        rank = len(node.shape)
        return dict(root=input_names.index(node.attr('name')), shape=list(node.shape),
                    origin=[0]*rank, strides=[[int(i == j) for j in range(rank)] for i in range(rank)])
    if node.op not in ('transpose', 'index'):
        raise ValueError('task bindings require input/transpose/index views')
    source = affine_view(node.args[0], input_names)
    rank = len(source['origin'])
    origin = source['origin'][:]
    if node.op == 'transpose':
        strides = [source['strides'][i][:] for i in node.attr('axes')]
    else:
        strides = [[0]*rank for _ in node.shape]
        for coefficients, (axis, start, step) in zip(source['strides'], index_map(node.args[0].shape, node.attr('index'))):
            origin = [a + start*b for a, b in zip(origin, coefficients)]
            if axis is not None:
                strides[axis] = [step*b for b in coefficients]
    return dict(root=source['root'], shape=list(node.shape), origin=origin, strides=strides)


def binding_view(binding, input_names):
    view = affine_view(binding.view, input_names)
    if binding.axis is not None:
        axis = binding.axis
        view['origin'] = [a + binding.start*b for a, b in zip(view['origin'], view['strides'][axis])]
        view['shape'][axis] = binding.stop - binding.start
    return view
