"""Typed structured regions with explicit state, captures and lazy branches."""

from dataclasses import replace
from functools import lru_cache
import json

from .diagnostics import current_source
from .types import valid_name
from .region_validation import memoize


@lru_cache(maxsize=128)
def _small_validated_region(text):
    from .ir import Kernel
    return Kernel.from_json(text)


def _validated_region(text):
    # Repeated output nodes share serialized bodies. Cache validation only:
    # public imports and executable region traversal still create fresh graphs.
    from .ir import Kernel
    return (_small_validated_region(text) if len(text) <= 262144 else
            memoize('validated', (text,), lambda: Kernel.from_json(text)))


def _canonical_region(region, text):
    # A layout transform may retain the original text as its format reference.
    return memoize('canonical', (text, region), lambda:
        region.to_json(include_sources=False, compact=json.loads(text)['version'] == 2))


@lru_cache(maxsize=128)
def _small_sourced_region(text, source):
    return _validated_region(text).with_sources(json.loads(source))


def _validated_region_sources(text, source):
    if len(text) + len(source) <= 262144: return _small_sourced_region(text, source)
    return memoize('sourced', (text, source), lambda:
        _validated_region(text).with_sources(json.loads(source)))


def _check_reference_bindings(region, expected):
    from .source_memory import is_reference
    for parameter in region.inputs:
        if is_reference(parameter) != is_reference(expected.get(parameter.attr('name'))):
            raise TypeError('region capture must preserve buffer reference identity')


def _region_name(attrs):
    if 'region_name' not in attrs: return ()
    if not valid_name(attrs['region_name']):
        raise ValueError('region name must be an identifier')
    return (('region_name', attrs['region_name']),)


def conditional_key(node):
    return node.args, node.attr('true_body'), node.attr('false_body'), dict(node.attrs).get('region_name')


def _copy_validated_region(region):
    """Fresh graph identities from an internally validated immutable region.

    Reuse only immutable attributes/types/sources. Do not copy cached properties:
    they can contain nodes from the template graph. Public JSON imports continue
    to perform full validation.
    """
    from .ir import Kernel
    mapping = {}
    for node in region.nodes:
        mapping[node] = replace(node, args=tuple(mapping[arg] for arg in node.args))
    result = object.__new__(Kernel)
    object.__setattr__(result, 'name', region.name)
    for field in ('nodes', 'inputs', 'outputs'):
        object.__setattr__(result, field, tuple(mapping[node] for node in getattr(region, field)))
    object.__setattr__(result, 'locations', region.locations)
    return result


def regions(node):
    fields = {'loop_result': ('body',), 'conditional_result': ('true_body', 'false_body'),
              'while_result': ('condition', 'body')}.get(node.op, ())
    sources = dict(node.source.regions)
    result = []
    for name in fields:
        text = node.attr(name)
        validated = (_validated_region_sources(text, sources[name]) if name in sources
                     else _validated_region(text))
        result.append((name, _copy_validated_region(validated)))
    return tuple(result)


def rebuild_conditional(args, attrs):
    from .ir import Kernel, Tensor
    if not args or args[0].shape or args[0].dtype.value != 'bool':
        raise TypeError('conditional predicate must be a scalar boolean tensor')
    if any(not isinstance(attrs.get(name), str) for name in ('true_body', 'false_body')):
        raise TypeError('conditional bodies must be serialized Tile IR')
    branches = [_validated_region(attrs[name]) for name in ('true_body', 'false_body')]
    types = {f'capture_{i}': node.type for i, node in enumerate(args[1:])}
    for branch in branches:
        _check_reference_bindings(branch, {f'capture_{i}': n for i, n in enumerate(args[1:])})
        if any(node.attr('name') not in types or node.type != types[node.attr('name')] for node in branch.inputs):
            raise ValueError('conditional body inputs must match explicit captures')
    if tuple(n.type for n in branches[0].outputs) != tuple(n.type for n in branches[1].outputs):
        raise TypeError('conditional branches must return matching output shapes and dtypes')
    index = attrs.get('output_index')
    if type(index) is not int or not 0 <= index < len(branches[0].outputs):
        raise ValueError('invalid conditional output index')
    return Tensor('conditional_result', branches[0].outputs[index].type, args,
                  (('true_body', _canonical_region(branches[0], attrs['true_body'])),
                   ('false_body', _canonical_region(branches[1], attrs['false_body'])), ('output_index', index)) + _region_name(attrs))


def cond(predicate, true_fn, false_fn, *, captures=(), name=None):
    """Trace both branches once; execute only the selected region at runtime."""
    from .ir import Kernel, Tensor, as_tensor, input_tensor
    predicate = as_tensor(predicate, 'bool')
    if predicate.shape or predicate.dtype.value != 'bool':
        raise TypeError('conditional predicate must be a scalar boolean tensor')
    if not isinstance(captures, (tuple, list)) or any(not isinstance(n, Tensor) for n in captures):
        raise TypeError('conditional captures must be an explicit tuple/list of tensors')
    if not callable(true_fn) or not callable(false_fn):
        raise TypeError('conditional branches must be callable')
    from .source_memory import parameter_like, region_captures
    parameters = tuple(parameter_like(f'capture_{i}', n) for i, n in enumerate(captures))
    branches, single = [], []
    for branch_name, function in (('true_body', true_fn), ('false_body', false_fn)):
        result = function(*parameters)
        single.append(isinstance(result, Tensor))
        if not single[-1] and not isinstance(result, (tuple, list)):
            raise TypeError('conditional branch must return a tensor or tuple/list of tensors')
        branch = Kernel(branch_name, result)
        if any(node not in parameters for node in branch.inputs):
            raise ValueError('conditional body closes over an undeclared tensor; use captures')
        branches.append(branch)
    if single[0] != single[1]:
        raise TypeError('conditional branches must use the same output structure')
    attrs = dict(true_body=branches[0].to_json(include_sources=False, compact=True),
                 false_body=branches[1].to_json(include_sources=False, compact=True))
    if name is not None: attrs['region_name'] = name
    args = (predicate,) + region_captures(captures)
    source = current_source().with_regions(zip(('true_body', 'false_body'), branches))
    outputs = tuple(replace(rebuild_conditional(args, dict(attrs, output_index=i)), source=source)
                    for i in range(len(branches[0].outputs)))
    return outputs[0] if single[0] else outputs


def loop_key(node):
    return node.args, node.attr('body'), node.attr('state_count'), dict(node.attrs).get('region_name')


def loop_region(node):
    return dict(regions(node))['body']


def rebuild_loop(args, attrs):
    from .ir import Kernel, Tensor
    from .types import DType, TensorType
    count = attrs.get('state_count')
    index = attrs.get('output_index')
    if type(count) is not int or count < 1 or len(args) < count + 1:
        raise ValueError('loop requires nonempty state and an iteration count')
    if type(index) is not int or not 0 <= index < count:
        raise ValueError('invalid loop output index')
    if args[0].shape or args[0].dtype != DType.I32:
        raise TypeError('loop iteration count must be a scalar INT32 tensor')
    if not isinstance(attrs.get('body'), str):
        raise TypeError('loop body must be serialized Tile IR')
    region = _validated_region(attrs['body'])
    from .source_memory import is_reference
    if any(is_reference(n) for n in args[:count + 1]):
        raise TypeError('buffer references must be loop captures, not copied state')
    _check_reference_bindings(region, {f'capture_{i}': n for i, n in enumerate(args[count + 1:])})
    types = {'iteration': TensorType((), DType.I32)}
    types.update((f'state_{i}', node.type) for i, node in enumerate(args[1:count + 1]))
    types.update((f'capture_{i}', node.type) for i, node in enumerate(args[count + 1:]))
    if any(node.attr('name') not in types or node.type != types[node.attr('name')] for node in region.inputs):
        raise ValueError('loop body inputs must match the declared state and captures')
    if len(region.outputs) != count or any(node.type != initial.type
            for node, initial in zip(region.outputs, args[1:count + 1])):
        raise TypeError('loop body must preserve every state shape and dtype')
    return Tensor('loop_result', args[index + 1].type, args,
                  (('body', _canonical_region(region, attrs['body'])), ('state_count', count), ('output_index', index)) + _region_name(attrs))


def for_loop(iterations, initial, body, *, captures=(), name=None):
    """Trace body(index, *state, *captures); execute it max(iterations, 0) times.

    State updates are simultaneous. A tensor initial value returns a tensor;
    a tuple/list of state tensors returns a tuple. Captures are read-only.
    """
    from .ir import Kernel, Tensor, as_tensor, input_tensor
    single = isinstance(initial, Tensor)
    if not single and not isinstance(initial, (tuple, list)):
        raise TypeError('loop initial state must be a tensor or a tuple/list of tensors')
    if not isinstance(captures, (tuple, list)):
        raise TypeError('loop captures must be an explicit tuple/list of tensors')
    states = (initial,) if single else tuple(initial)
    captures = tuple(captures)
    if not states or any(not isinstance(node, Tensor) for node in states + captures):
        raise TypeError('loop state and captures must be tensors, with at least one state')
    if not callable(body): raise TypeError('loop body must be callable')
    iterations = as_tensor(iterations, 'i32')
    if iterations.shape or iterations.dtype.value != 'i32':
        raise TypeError('loop iteration count must be a scalar INT32 tensor')
    parameters = (input_tensor('iteration', (), 'i32'),)
    from .ir import region_input
    parameters += tuple(region_input(f'state_{i}', node.shape, node.dtype) for i, node in enumerate(states))
    from .source_memory import is_reference, parameter_like, region_captures
    if any(is_reference(n) for n in states): raise TypeError('buffer references must be loop captures')
    parameters += tuple(parameter_like(f'capture_{i}', node) for i, node in enumerate(captures))
    result = body(*parameters)
    from .loop_exp_precision import refine
    region = Kernel('loop_body', result)
    if any(node not in parameters for node in region.inputs):
        raise ValueError('loop body closes over an undeclared tensor; use captures')
    region = refine(region, iterations, parameters[1:1 + len(states)])
    attrs = dict(body=region.to_json(include_sources=False, compact=True), state_count=len(states))
    if name is not None: attrs['region_name'] = name
    args = (iterations,) + states + region_captures(captures)
    source = current_source().with_regions((('body', region),))
    outputs = tuple(replace(rebuild_loop(args, dict(attrs, output_index=i)), source=source) for i in range(len(states)))
    return outputs[0] if single else outputs


def while_key(node):
    return node.args, node.attr('condition'), node.attr('body'), node.attr('state_count'), dict(node.attrs).get('region_name')


def rebuild_while(args, attrs):
    from .ir import Kernel, Tensor
    count, index = attrs.get('state_count'), attrs.get('output_index')
    if type(count) is not int or count < 1 or len(args) < count:
        raise ValueError('while loop requires nonempty state')
    if type(index) is not int or not 0 <= index < count:
        raise ValueError('invalid while output index')
    if any(not isinstance(attrs.get(name), str) for name in ('condition', 'body')):
        raise TypeError('while regions must be serialized Tile IR')
    condition, body = (_validated_region(attrs[name]) for name in ('condition', 'body'))
    from .source_memory import is_reference
    if any(is_reference(n) for n in args[:count]):
        raise TypeError('buffer references must be loop captures, not copied state')
    types = {f'state_{i}': node.type for i, node in enumerate(args[:count])}
    types.update((f'capture_{i}', node.type) for i, node in enumerate(args[count:]))
    for region in (condition, body):
        _check_reference_bindings(region, {f'capture_{i}': n for i, n in enumerate(args[count:])})
        if any(node.attr('name') not in types or node.type != types[node.attr('name')] for node in region.inputs):
            raise ValueError('while region inputs must match declared state and captures')
    if len(condition.outputs) != 1 or condition.outputs[0].shape or condition.outputs[0].dtype.value != 'bool':
        raise TypeError('while condition must return a scalar boolean tensor')
    if len(body.outputs) != count or any(node.type != initial.type for node, initial in zip(body.outputs, args[:count])):
        raise TypeError('while body must preserve every state shape and dtype')
    return Tensor('while_result', args[index].type, args,
                  (('condition', _canonical_region(condition, attrs['condition'])),
                   ('body', _canonical_region(body, attrs['body'])),
                   ('state_count', count), ('output_index', index)) + _region_name(attrs))


def while_loop(condition, initial, body, *, captures=(), name=None):
    """Execute body(*state, *captures) while condition(*state, *captures) is true.

    Both regions are traced once. The condition is tested before every iteration;
    state updates are simultaneous and no implicit iteration limit is imposed.
    """
    from .ir import Kernel, Tensor, as_tensor, input_tensor
    single = isinstance(initial, Tensor)
    if not single and not isinstance(initial, (tuple, list)):
        raise TypeError('while initial state must be a tensor or tuple/list of tensors')
    if not isinstance(captures, (tuple, list)):
        raise TypeError('while captures must be an explicit tuple/list of tensors')
    states, captures = (initial,) if single else tuple(initial), tuple(captures)
    if not states or any(not isinstance(node, Tensor) for node in states + captures):
        raise TypeError('while state and captures must be tensors, with at least one state')
    if not callable(condition) or not callable(body):
        raise TypeError('while condition and body must be callable')
    from .ir import region_input
    parameters = tuple(region_input(f'state_{i}', n.shape, n.dtype) for i, n in enumerate(states))
    from .source_memory import is_reference, parameter_like, region_captures
    if any(is_reference(n) for n in states): raise TypeError('buffer references must be loop captures')
    parameters += tuple(parameter_like(f'capture_{i}', n) for i, n in enumerate(captures))
    predicate = as_tensor(condition(*parameters), 'bool')
    if predicate.shape or predicate.dtype.value != 'bool':
        raise TypeError('while condition must return a scalar boolean tensor')
    update = body(*parameters)
    if not isinstance(update, (Tensor, tuple, list)):
        raise TypeError('while body must return a tensor or tuple/list of tensors')
    condition_region, body_region = Kernel('while_condition', predicate), Kernel('while_body', update)
    for region in (condition_region, body_region):
        if any(node not in parameters for node in region.inputs):
            raise ValueError('while region closes over an undeclared tensor; use captures')
    attrs = dict(condition=condition_region.to_json(include_sources=False, compact=True),
                 body=body_region.to_json(include_sources=False, compact=True), state_count=len(states))
    if name is not None: attrs['region_name'] = name
    args = states + region_captures(captures)
    source = current_source().with_regions((('condition', condition_region), ('body', body_region)))
    outputs = tuple(replace(rebuild_while(args, dict(attrs, output_index=i)), source=source) for i in range(len(states)))
    return outputs[0] if single else outputs
