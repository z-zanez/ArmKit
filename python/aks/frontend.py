"""Source-aware Python syntax lowered to the shared typed region IR."""

import ast
import contextvars
import inspect
import math
import operator
import textwrap
import types

from .control_flow import cond, for_loop, while_loop
from .ir import Kernel, Tensor, arange, as_tensor, block_scaled_matmul, fma, gather, scatter, select
from .types import DType, valid_name
from .diagnostics import SourceSpan, enter_source, leave_source
from .frontend_loops import lower_loop_else
from .frontend_returns import CONTEXT, PAYLOAD, RETURNED, ReturnContext, lower_loop_returns
from . import nn, linalg, sparse, fft
from .random import rand, randint
from .constants import constant_table
from .bitpacking import pack_bits, unpack_bits
from .associative import reduce, associative_scan
from .source_memory import SOURCE_OPERATIONS, is_reference, trace_call


class FrontendError(SyntaxError):
    """A DSL construction error with its original Python source location."""


def static_range(*args):
    """Explicit compile-time loop expansion; bounds must be Python integers."""
    if any(type(arg) is not int for arg in args):
        raise TypeError('static_range requires compile-time integer bounds')
    return range(*args)


def region(name):
    """Name one structured control statement inside a source-backed @kernel."""
    raise RuntimeError('region is a source annotation: use with region(name) inside @kernel')


_ACTIVE = contextvars.ContextVar('aks_frontend_active', default=())
_MISSING = object()
_BREAK, _CONTINUE = object(), object()
_EFFECT = '\x00effects'
_COMPARISON = '\x00comparison'
_RANGE_STOP, _RANGE_STEP = '\x00range_stop', '\x00range_step'
_METHODS = frozenset(('abs', 'cast', 'bitcast', 'fma', 'exp', 'log', 'sqrt', 'tanh', 'sin', 'cos', 'floor', 'ceil', 'trunc', 'round_even', 'relu', 'sum', 'max', 'min',
                     'sort', 'topk', 'argmax', 'argmin', 'cumsum', 'transpose', 'reshape', 'expand_dims', 'squeeze', 'broadcast_to',
                     'gather', 'scatter', 'updated', 'eq', 'ne', 'window', 'fold', 'take', 'segment_sum', 'extent', 'indices'))
_CALLS = (select, fma, gather, scatter, block_scaled_matmul, arange, rand, randint, abs, len, min, max, int, float, bool)
_CALLS += (constant_table,)
_CALLS += (pack_bits, unpack_bits)
_CALLS += (reduce, associative_scan)
_CALLS += tuple(getattr(nn, name) for name in nn.__all__)
_CALLS += tuple(getattr(linalg, name) for name in linalg.__all__)
_CALLS += tuple(getattr(sparse, name) for name in sparse.__all__)
_CALLS += tuple(getattr(fft,name) for name in ('fft','ifft','rfft','irfft','fftn','ifftn','rfftn','irfftn'))
_CALLS += tuple(SOURCE_OPERATIONS)
from .grid_context import program_id, num_programs, coordinates, captured_grid
_CALLS += (program_id, num_programs)
_BUILTINS = dict(abs=abs, len=len, min=min, max=max, int=int, float=float, bool=bool,
                 range=range, static_range=static_range)
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.MatMult: operator.matmul, ast.BitAnd: operator.and_,
           ast.BitOr: operator.or_, ast.BitXor: operator.xor, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow,
           ast.LShift: operator.lshift, ast.RShift: operator.rshift}


def _scalar(value, template=None):
    if isinstance(value, Tensor): return value
    dtype = template.dtype if isinstance(template, Tensor) else {bool: 'bool', int: 'i32', float: 'f32'}.get(type(value))
    if dtype is None: raise TypeError('runtime region values must be tensors or numeric scalars')
    return as_tensor(value, dtype)


def _flatten(value, template=None):
    if value is None:
        if template is not None: raise TypeError('runtime region value structures must match')
        return (_scalar(0),), ('none', ())
    if isinstance(value, (tuple, list)):
        if template is not None and (not isinstance(template, (tuple, list)) or len(value) != len(template)):
            raise TypeError('runtime region value structures must match')
        parts = [_flatten(v, template[i] if template is not None else None) for i, v in enumerate(value)]
        return tuple(n for values, _ in parts for n in values), (type(value).__name__, tuple(s for _, s in parts))
    if isinstance(template, (tuple, list)): raise TypeError('runtime region value structures must match')
    return (_scalar(value, template),), None


def _restore(schema, values):
    if schema is None: return next(values)
    tag, children = schema
    if tag == 'none':
        next(values)
        return None
    parts = [_restore(child, values) for child in children]
    return tuple(parts) if tag == 'tuple' else parts


def _capture(env):
    tensors = []
    def encode(value):
        if isinstance(value, Tensor):
            tensors.append(value)
            return ('tensor', len(tensors) - 1)
        if isinstance(value, (tuple, list)):
            return (type(value).__name__, tuple(encode(v) for v in value))
        return ('static', value)
    schema = {name: encode(value) for name, value in env.items()}
    def bind(values):
        def decode(item):
            tag, content = item
            if tag == 'tensor': return values[content]
            if tag == 'static': return content
            result = [decode(child) for child in content]
            return tuple(result) if tag == 'tuple' else result
        return {name: decode(item) for name, item in schema.items()}
    return tuple(tensors), bind


def _assigned(statements):
    return sorted({n.id for statement in statements for n in ast.walk(statement)
                   if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)})


def _loaded(statements):
    return {n.id for statement in statements for n in ast.walk(statement)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _loop_exits(statements):
    """Find exits belonging to this loop, not a nested loop's body."""
    exits = set()
    def visit(node):
        if isinstance(node, (ast.For, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        if isinstance(node, (ast.Break, ast.Continue)): exits.add(type(node))
        for child in ast.iter_child_nodes(node): visit(child)
    for statement in statements: visit(statement)
    return exits


def _live_before(statements, live_after=()):
    live = set(live_after)
    for node in reversed(statements):
        if isinstance(node, ast.Return):
            live = _loaded([node])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            live.difference_update(_assigned(targets))
            if node.value is not None: live.update(_loaded([node.value]))
        elif isinstance(node, ast.If):
            live = _live_before(node.body, live) | _live_before(node.orelse, live) | _loaded([node.test])
        elif isinstance(node, ast.With):
            live = _live_before(node.body, live) | _loaded([item.context_expr for item in node.items])
        else:
            live.update(_loaded([node]))
    return live


def _validate_argument(value):
    if isinstance(value, (Tensor, DType)) or type(value) in (bool, int, float, str, type(None)):
        return
    if type(value) in (tuple, list):
        for item in value: _validate_argument(item)
        return
    raise TypeError('kernel arguments must be Tensor expressions or static scalar/tuple/list values; '
                    'pass arrays to the compiled kernel, not to trace')


class KernelDefinition:
    def __init__(self, function):
        if not inspect.isfunction(function): raise TypeError('@kernel requires a Python function')
        self.function = function
        self.__name__, self.__doc__ = function.__name__, function.__doc__
        self.signature = inspect.signature(function)
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in self.signature.parameters.values()):
            raise TypeError('kernel functions require explicit parameters, not *args/**kwargs')
        try:
            lines, start = inspect.getsourcelines(function)
        except (OSError, TypeError) as error:
            raise ValueError('kernel source must be available in a Python source file') from error
        self.filename = inspect.getsourcefile(function) or function.__code__.co_filename
        self.lines, self.start = lines, start
        self.indent = min(len(line) - len(line.lstrip()) for line in lines if line.strip())
        tree = ast.parse(textwrap.dedent(''.join(lines)), filename=self.filename)
        definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == self.__name__]
        if len(definitions) != 1: raise ValueError('kernel requires one ordinary function definition')
        definition = definitions[0]
        # Keep Python fallthrough explicit so runtime branches and loop returns
        # share the same structure checks as an ordinary return statement.
        definition.body.append(ast.copy_location(ast.Return(value=ast.Constant(None)), definition.body[-1]))
        ast.fix_missing_locations(definition)
        self.definition, self.loop_returns = lower_loop_returns(lower_loop_else(definition))
        self.closure = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
        self.locals = set(self.signature.parameters) | set(_assigned(self.definition.body))

    def span(self, node):
        line = self.start + node.lineno - 1
        text = self.lines[node.lineno - 1].rstrip('\r\n')
        prefix = text[self.indent:].encode('utf-8')[:node.col_offset].decode('utf-8')
        return SourceSpan(self.filename, line, self.indent + len(prefix) + 1, self.__name__, text)

    def error(self, node, message):
        span = self.span(node)
        raise FrontendError(str(message), (span.filename, span.line, span.column, span.text))

    def __call__(self, *args, **kwargs):
        result, effect = self._invoke(args, kwargs)
        return self.guard(result, effect) if effect is not None else result

    def has_effects(self, seen=(), arguments=None):
        if self in seen: return False
        if arguments and any(is_reference(n) for n in _capture(arguments)[0]): return True
        if any(isinstance(n, ast.Assert) for n in ast.walk(self.definition)): return True
        for node in ast.walk(self.definition):
            if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call) or len(node.iter.args) != 3:
                continue
            step = node.iter.args[2]
            if isinstance(step, ast.Name) and type((arguments or {}).get(step.id)) is int: continue
            try: constant = ast.literal_eval(step)
            except (ValueError, TypeError): return True
            if type(constant) is not int: return True
        for node in ast.walk(self.definition):
            if not isinstance(node, ast.Name): continue
            if node.id in self.locals: continue
            value = self.function.__globals__.get(node.id)
            if node.id in self.closure:
                try: value = self.closure[node.id].cell_contents
                except ValueError: continue
            if isinstance(value, KernelDefinition) and value.has_effects((*seen, self)): return True
        return False

    @staticmethod
    def guard(value, effect):
        from .assertions import after
        flat, schema = _flatten(value)
        return _restore(schema, iter(item if is_reference(item) else after(effect, item) for item in flat))

    def _invoke(self, args, kwargs, effect=None):
        active = _ACTIVE.get()
        if self in active: raise ValueError('recursive kernel functions are not supported')
        try:
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            for value in bound.arguments.values(): _validate_argument(value)
        except TypeError as error:
            self.error(self.definition, error)
        token = _ACTIVE.set(active + (self,))
        source_token = enter_source(self.span(self.definition))
        try:
            env = dict(bound.arguments)
            env.update(coordinates())
            if effect is not None or self.has_effects(arguments=env):
                env[_EFFECT] = effect if effect is not None else _scalar(0)
            if self.loop_returns:
                context = ReturnContext()
                probe = dict(env, **{CONTEXT: context, PAYLOAD: _scalar(0), RETURNED: False})
                inferred = self.block(self.definition.body, probe)
                if inferred is _MISSING: self.error(self.definition, 'kernel function must return a value')
                context.probing = False
                env.update({CONTEXT: context, PAYLOAD: context.initial(), RETURNED: False})
            result = self.block(self.definition.body, env)
            if result is _MISSING: self.error(self.definition, 'kernel function must return a value')
            return result, env.get(_EFFECT)
        finally:
            leave_source(source_token)
            _ACTIVE.reset(token)

    def trace(self, *args, **kwargs):
        return self.trace_result(*args, **kwargs)[0]

    def trace_result(self, *args, **kwargs):
        from .assertions import after
        result, effect = self._invoke(args, kwargs)
        values, schema = _flatten(result)
        def contains_none(structure):
            return structure is not None and (structure[0] == 'none' or
                any(contains_none(child) for child in structure[1]))
        if result is not None and contains_none(schema):
            raise TypeError('None is supported only as the complete kernel return value')
        if effect is not None:
            values = tuple(value if is_reference(value) else after(effect, value) for value in values)
        # The existing native ABI retains an internal completion scalar for
        # None. It anchors effects; source callers never receive that scalar.
        return Kernel(self.__name__, values, locations=(self.span(self.definition),)), schema

    def name(self, node, env):
        if node.id in env: return env[node.id]
        if node.id in self.locals: self.error(node, f'local variable {node.id!r} is not initialized on this path')
        if node.id in self.closure:
            try: value = self.closure[node.id].cell_contents
            except ValueError: self.error(node, f'closure variable {node.id!r} is not initialized')
        elif node.id in self.function.__globals__: value = self.function.__globals__[node.id]
        elif node.id in _BUILTINS: return _BUILTINS[node.id]
        else: self.error(node, f'unknown name {node.id!r}')
        tensors, _ = _capture({'value': value})
        if tensors: self.error(node, 'tensor inputs must be explicit function arguments')
        if not isinstance(value, (KernelDefinition, types.ModuleType)) and not any(
                value is known for known in (*_CALLS, range, static_range, region)):
            _validate_argument(value)
        return value

    def expression(self, node, env):
        token = enter_source(self.span(node))
        try:
            result = self._expression(node, env)
            if _EFFECT in env and isinstance(result, Tensor) and not is_reference(result):
                return self.guard(result, env[_EFFECT])
            return result
        except FrontendError:
            raise
        except (TypeError, ValueError, IndexError, KeyError, NotImplementedError, ArithmeticError) as error:
            self.error(node, error)
        finally:
            leave_source(token)

    def predicate(self, value):
        if isinstance(value, Tensor):
            if value.shape or value.dtype.value != 'bool':
                raise TypeError('runtime condition must be a scalar Boolean tensor')
            return value
        if type(value) is not bool: raise TypeError('condition must be a bool or scalar Boolean tensor')
        return value

    def choose(self, predicate, yes, no, env, name=None):
        captures, bind = _capture(env)
        schemas = []
        def branch(function):
            def trace(*args):
                local = bind(args)
                result = function(local)
                if _EFFECT in env: result = (result, local[_EFFECT])
                values, schema = _flatten(result)
                schemas.append(schema)
                if len(schemas) == 2 and schemas[0] != schema:
                    raise TypeError('runtime branches must return matching structures')
                return values
            return trace
        values = cond(predicate, branch(yes), branch(no), captures=captures, name=name)
        result = _restore(schemas[0], iter(values))
        if _EFFECT in env:
            result, env[_EFFECT] = result
        return result

    def boolean(self, node, env, position=0):
        value = self.predicate(self.expression(node.values[position], env))
        if position == len(node.values) - 1: return value
        is_and = isinstance(node.op, ast.And)
        if isinstance(value, Tensor):
            rest = lambda local: self.boolean(node, local, position + 1)
            return self.choose(value, rest if is_and else lambda local: True,
                               (lambda local: False) if is_and else rest, env)
        if value == is_and: return self.boolean(node, env, position + 1)
        return value

    def comparison(self, node, env, position=0, left=_MISSING):
        if left is _MISSING: left = self.expression(node.left, env)
        right = self.expression(node.comparators[position], env)
        op = type(node.ops[position])
        if (isinstance(left, Tensor) or isinstance(right, Tensor)) and op in (ast.Eq, ast.NotEq):
            if not isinstance(left, Tensor): left = as_tensor(left, right.dtype)
            value = left.eq(right) if op is ast.Eq else left.ne(right)
        else:
            operation = {ast.Lt: operator.lt, ast.Gt: operator.gt, ast.LtE: operator.le,
                         ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}.get(op)
            if operation is None: raise NotImplementedError('unsupported comparison')
            value = operation(left, right)
        if len(node.ops) == 1: return value
        value = self.predicate(value)
        if position == len(node.ops) - 1: return value
        if not isinstance(value, Tensor):
            return self.comparison(node, env, position + 1, right) if value else False
        captured = dict(env)
        captured[_COMPARISON] = right
        result = self.choose(value,
            lambda local: self.comparison(node, local, position + 1, local[_COMPARISON]),
            lambda local: False, captured)
        if _EFFECT in captured: env[_EFFECT] = captured[_EFFECT]
        return result

    def _expression(self, node, env):
        if isinstance(node, ast.Constant): return node.value
        if isinstance(node, ast.Name): return self.name(node, env)
        if isinstance(node, (ast.Tuple, ast.List)):
            values = [self.expression(n, env) for n in node.elts]
            return tuple(values) if isinstance(node, ast.Tuple) else values
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BINARY: raise NotImplementedError('unsupported binary operator')
            return _BINARY[type(node.op)](self.expression(node.left, env), self.expression(node.right, env))
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand, env)
            if isinstance(node.op, ast.Not):
                value = self.predicate(value)
                return ~value if isinstance(value, Tensor) else not value
            operation = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}.get(type(node.op))
            if operation is None: raise NotImplementedError('unsupported unary operator')
            return operation(value)
        if isinstance(node, ast.Compare):
            return self.comparison(node, env)
        if isinstance(node, ast.BoolOp): return self.boolean(node, env)
        if isinstance(node, ast.IfExp):
            predicate = self.predicate(self.expression(node.test, env))
            if not isinstance(predicate, Tensor): return self.expression(node.body if predicate else node.orelse, env)
            return self.choose(predicate, lambda local: self.expression(node.body, local),
                               lambda local: self.expression(node.orelse, local), env)
        if isinstance(node, ast.Slice):
            return slice(*(self.expression(n, env) if n is not None else None for n in (node.lower, node.upper, node.step)))
        if isinstance(node, ast.Subscript):
            return self.expression(node.value, env)[self.expression(node.slice, env)]
        if isinstance(node, ast.Attribute):
            value = self.expression(node.value, env)
            if isinstance(value, types.ModuleType) and value.__name__ == 'aks.source_memory' and node.attr in {
                    function.__name__ for function in SOURCE_OPERATIONS}:
                return getattr(value, node.attr)
            if isinstance(value, types.ModuleType) and value.__name__ == 'aks' and node.attr in {
                    function.__name__ for function in SOURCE_OPERATIONS}:
                return getattr(value, node.attr)
            if value is nn and node.attr in nn.__all__:
                return getattr(nn, node.attr)
            if value is linalg and node.attr in linalg.__all__:
                return getattr(linalg, node.attr)
            if value is sparse and node.attr in sparse.__all__:
                return getattr(sparse, node.attr)
            if value is fft and node.attr in {'fft','ifft','rfft','irfft','fftn','ifftn','rfftn','irfftn'}:
                return getattr(fft,node.attr)
            if isinstance(value, Tensor) and node.attr in _METHODS | {'T', 'shape', 'dtype'}:
                return getattr(value, node.attr)
            if isinstance(value, types.ModuleType) and value.__name__ == 'aks' and node.attr in {'nn', 'linalg', 'sparse', 'fft', 'constant_table', 'pack_bits', 'unpack_bits', 'select', 'fma', 'gather', 'scatter', 'block_scaled_matmul', 'arange', 'rand', 'randint', 'static_range', 'region', 'program_id', 'num_programs', 'reduce', 'associative_scan'}:
                return getattr(value, node.attr)
            raise NotImplementedError('unsupported attribute access')
        if isinstance(node, ast.Call):
            function = self.expression(node.func, env)
            if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
                raise NotImplementedError('starred calls are not supported')
            args = [self.expression(a, env) for a in node.args]
            kwargs = {k.arg: self.expression(k.value, env) for k in node.keywords}
            if function is program_id or function is num_programs:
                with captured_grid(env): return function(*args, **kwargs)
            if any(function is known for known in SOURCE_OPERATIONS):
                value, env[_EFFECT] = trace_call(function, args, kwargs, env.get(_EFFECT, _scalar(0)))
                return value
            if isinstance(function, KernelDefinition):
                with captured_grid(env):
                    value, effect = function._invoke(args, kwargs, env.get(_EFFECT))
                if effect is not None:
                    env[_EFFECT] = effect
                    value = self.guard(value, effect)
                return value
            method = inspect.ismethod(function) and isinstance(function.__self__, Tensor) and function.__name__ in _METHODS
            if not method and not any(function is known for known in _CALLS):
                raise NotImplementedError('helper functions must be decorated with @kernel')
            if function is len and len(args) == 1 and not kwargs and type(args[0]) in (tuple, list):
                return len(args[0])
            if function in (len, min, max, int, float, bool) and _capture({'args': args, 'kwargs': tuple(kwargs.values())})[0]:
                raise TypeError('this builtin requires compile-time values; use tensor operations explicitly')
            return function(*args, **kwargs)
        raise NotImplementedError(f'unsupported expression: {type(node).__name__}')

    def assign(self, target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)) or len(target.elts) != len(value):
                raise TypeError('tuple/list assignment requires a matching value structure')
            for child, item in zip(target.elts, value): self.assign(child, item, env)
        else:
            raise NotImplementedError('assignments must bind local names; tensor mutation is not supported')

    def runtime_if(self, node, predicate, env, live_after, name=None):
        # Branch-only temporaries and loop induction variables do not escape.
        names = sorted(set(_assigned(node.body + node.orelse)) & (set(env) | set(live_after)))
        def branch(statements):
            def execute(local):
                self.block(statements, local, live_after=names)
                values = []
                for name in names:
                    if name not in local: raise ValueError(f'variable {name!r} is not initialized in both branches')
                    flat, schema = _flatten(local[name], env.get(name))
                    values.append(_restore(schema, iter(flat)))
                return tuple(values) if names else False
            return execute
        values = self.choose(predicate, branch(node.body), branch(node.orelse), env, name=name)
        if names: env.update(zip(names, values))

    def runtime_loop(self, node, env, iterator=None, region_name=None, range_bounds=None):
        if node.orelse: raise NotImplementedError('loop else is not supported')
        exits = _loop_exits(node.body)
        breakable = ast.Break in exits
        names = [name for name in _assigned(node.body) if name in env]
        if _EFFECT in env: names.append(_EFFECT)
        from .source_indexing import induction_range, logical_view
        updated_names = {call.func.value.id for statement in node.body for call in ast.walk(statement)
                         if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                         and call.func.attr == 'updated' and isinstance(call.func.value, ast.Name)}
        state_shapes = {name: env[name].shape for name in names if name in updated_names
                        and isinstance(env[name], Tensor) and len(env[name].shape) > 1
                        and all(type(size) is int for size in env[name].shape)}
        initial, schemas = [], []
        for name in names:
            flat, schema = _flatten(env[name])
            if name in state_shapes:
                flat = (logical_view(flat[0], (math.prod(state_shapes[name]),)),)
            initial.extend(flat)
            schemas.append(schema)
        if not initial and range_bounds is None:
            raise NotImplementedError('runtime loop must update an existing tensor or scalar variable')
        state_count = len(initial)
        controlled = breakable or range_bounds is not None
        if controlled:
            initial.append(_scalar(True))
            if iterator is not None: initial.append(_scalar(0))
            elif range_bounds is not None: initial.append(range_bounds[0])
        captured_env = {name: value for name, value in env.items() if name not in names}
        if range_bounds is not None:
            captured_env[_RANGE_STOP], captured_env[_RANGE_STEP] = range_bounds[1:]
        captures, bind = _capture(captured_env)
        def local_state(values):
            local = bind(values[len(initial):len(initial) + len(captures)])
            remaining = iter(values[:state_count])
            for name, schema in zip(names, schemas):
                value = _restore(schema, remaining)
                local[name] = logical_view(value, state_shapes[name]) if name in state_shapes else value
            return local
        def finish(local, active=True):
            result = []
            for name, schema in zip(names, schemas):
                flat, actual = _flatten(local[name], env[name])
                if actual != schema: raise TypeError('loop state structure changed')
                if name in state_shapes:
                    if flat[0].type != env[name].type: raise TypeError('loop state shape or dtype changed')
                    flat = (logical_view(flat[0], (math.prod(state_shapes[name]),)),)
                result.extend(flat)
            if controlled: result.append(_scalar(active))
            return tuple(result)
        def flow(statements, local, named=None):
            # Put the continuation inside each exit-bearing branch. A skipped
            # path need not initialize temporaries used only by the other path.
            for position, statement in enumerate(statements):
                token = enter_source(self.span(statement))
                try:
                    name = named if position == 0 else None
                    tail = statements[position + 1:]
                    if isinstance(statement, ast.Break): return finish(local, False)
                    if isinstance(statement, ast.Continue): return finish(local)
                    if isinstance(statement, ast.If) and _loop_exits(statement.body + statement.orelse):
                        predicate = self.predicate(self.expression(statement.test, local))
                        if not isinstance(predicate, Tensor):
                            if name is not None: raise ValueError('named if requires a runtime tensor predicate')
                            return flow((statement.body if predicate else statement.orelse) + tail, local)
                        return self.choose(predicate,
                            lambda branch: flow(statement.body + tail, branch),
                            lambda branch: flow(statement.orelse + tail, branch), local, name=name)
                    if isinstance(statement, ast.With) and _loop_exits(statement.body):
                        name = self.region_annotation(statement, local)
                        return flow(statement.body + tail, local, named=name)
                    self.block([statement], local, live_after=_live_before(tail, names), region_name=name)
                except FrontendError:
                    raise
                except (TypeError, ValueError, IndexError, KeyError, NotImplementedError, ArithmeticError) as error:
                    self.error(statement, error)
                finally:
                    leave_source(token)
            return finish(local)
        def updates(local):
            if exits: return flow(node.body, local)
            self.block(node.body, local)
            return finish(local)
        if range_bounds is not None:
            step_value = range_bounds[2]
            unit = step_value.op == 'constant' and step_value.attr('value') == 1
            def condition(*values):
                local = local_state(values)
                index, stop, step = values[state_count + 1], local[_RANGE_STOP], local[_RANGE_STEP]
                if unit:
                    return (values[state_count] & (index < stop)) if breakable else index < stop
                return values[state_count] & (((step > 0) & (index < stop)) | ((step < 0) & (index > stop)))
            def body(*values):
                local = local_state(values)
                index, step = values[state_count + 1], local[_RANGE_STEP]
                local[node.target.id] = index
                updated = updates(local)
                # With a unit step, index < stop guarantees the next signed
                # INT32 is representable, even when stop is INT32_MAX.
                if unit:
                    return updated + (index + 1,)
                following = index + step
                # INT32 arithmetic is modular; a direction reversal detects
                # crossing its endpoint after the final valid range element.
                advances = ((step > 0) & (following > index)) | ((step < 0) & (following < index))
                return updated[:state_count] + (updated[state_count] & advances, following)
            result = while_loop(condition, tuple(initial), body, captures=captures, name=region_name)
        elif iterator is None:
            def condition(*values):
                local = local_state(values)
                if breakable:
                    return self.choose(values[state_count],
                        lambda bound: self.predicate(self.expression(node.test, bound)), lambda bound: False, local)
                result = self.predicate(self.expression(node.test, local))
                return self.guard(result, local[_EFFECT]) if _EFFECT in local else result
            def body(*values): return updates(local_state(values))
            result = while_loop(condition, tuple(initial), body, captures=captures, name=region_name)
        else:
            start, count, step = iterator
            if breakable:
                count = as_tensor(count, 'i32')
                if count.shape or count.dtype != DType.I32:
                    raise TypeError('loop iteration count must be a scalar INT32 tensor')
                def condition(*values):
                    return values[state_count] & (values[state_count + 1] < values[-1])
                def body(*values):
                    local = local_state(values)
                    index = values[state_count + 1]
                    local[node.target.id] = start + index * step
                    return updates(local) + (index + 1,)
                result = while_loop(condition, tuple(initial), body, captures=(*captures, count), name=region_name)
            else:
                def body(index, *values):
                    local = local_state(values)
                    local[node.target.id] = start + index * step
                    with induction_range(index, count):
                        return updates(local)
                result = for_loop(count, tuple(initial), body, captures=captures, name=region_name)
        remaining = iter(result)
        for name, schema in zip(names, schemas):
            value = _restore(schema, remaining)
            env[name] = logical_view(value, state_shapes[name]) if name in state_shapes else value

    def region_annotation(self, node, env):
        if len(node.items) != 1 or node.items[0].optional_vars is not None:
            raise NotImplementedError('region annotation requires one context without an as binding')
        call = node.items[0].context_expr
        if not isinstance(call, ast.Call) or self.expression(call.func, env) is not region:
            raise NotImplementedError('with supports only region(name) annotations')
        if len(call.args) != 1 or call.keywords:
            raise TypeError('region requires one positional compile-time name')
        name = self.expression(call.args[0], env)
        if not valid_name(name): raise ValueError('region name must be a compile-time identifier string')
        if len(node.body) != 1 or not isinstance(node.body[0], (ast.For, ast.While, ast.If)):
            raise NotImplementedError('region annotation must contain exactly one for, while or if statement')
        return name

    def block(self, statements, env, live_after=(), region_name=None, static_loop=False):
        for position, node in enumerate(statements):
            token = enter_source(self.span(node))
            try:
                named = region_name if position == 0 else None
                if isinstance(node, ast.Return):
                    value = None if node.value is None else self.expression(node.value, env)
                    flat, _ = _flatten(value)
                    if not flat: raise TypeError('kernel return must not be empty')
                    if CONTEXT in env and not getattr(node, 'aks_return_forward', False):
                        value = env[CONTEXT].capture(value)
                    return value
                if isinstance(node, ast.Assign):
                    value = None if node.value is None and getattr(node, 'aks_return_capture', False) else self.expression(node.value, env)
                    if getattr(node, 'aks_return_capture', False): value = env[CONTEXT].capture(value)
                    for target in node.targets: self.assign(target, value, env)
                elif isinstance(node, ast.AnnAssign):
                    if node.value is None: raise NotImplementedError('local declarations require an initial value')
                    self.assign(node.target, self.expression(node.value, env), env)
                elif isinstance(node, ast.AugAssign):
                    if not isinstance(node.target, ast.Name): raise NotImplementedError('augmented assignment requires a local name')
                    value = _BINARY[type(node.op)](self.name(node.target, env), self.expression(node.value, env))
                    self.assign(node.target, value, env)
                elif isinstance(node, ast.If):
                    needed = _live_before(statements[position + 1:], live_after)
                    predicate = self.predicate(self.expression(node.test, env))
                    if not isinstance(predicate, Tensor):
                        if named is not None: raise ValueError('named if requires a runtime tensor predicate')
                        result = self.block(node.body if predicate else node.orelse, env,
                                            live_after=needed, static_loop=static_loop)
                        if result is not _MISSING: return result
                    elif static_loop and _loop_exits(node.body + node.orelse):
                        raise NotImplementedError('runtime-conditioned exits in static_range require range instead')
                    elif any(isinstance(n, ast.Return) for statement in node.body + node.orelse for n in ast.walk(statement)):
                        tail = statements[position + 1:]
                        def branch(body):
                            def execute(local):
                                result = self.block(body + tail, local)
                                if result is _MISSING: raise ValueError('all runtime return paths must return a value')
                                return result
                            return execute
                        return self.choose(predicate, branch(node.body), branch(node.orelse), env, name=named)
                    else: self.runtime_if(node, predicate, env, needed, name=named)
                elif isinstance(node, ast.While):
                    if node.orelse: raise NotImplementedError('loop else is not supported')
                    if self.expression(node.test, dict(env)) is False:
                        if named is not None: raise ValueError('named while cannot have a compile-time false condition')
                        continue
                    self.runtime_loop(node, env, region_name=named)
                elif isinstance(node, ast.For):
                    if not isinstance(node.target, ast.Name): raise NotImplementedError('for induction variable must be a name')
                    if not isinstance(node.iter, ast.Call): raise NotImplementedError('for requires range or static_range')
                    function = self.expression(node.iter.func, env)
                    if function is not range and function is not static_range: raise NotImplementedError('for requires range or static_range')
                    if node.iter.keywords: raise TypeError('range takes positional arguments')
                    bounds = [self.expression(a, env) for a in node.iter.args]
                    if function is static_range:
                        if named is not None: raise ValueError('named for requires range, not compile-time static_range')
                        if node.orelse: raise NotImplementedError('loop else is not supported')
                        for index in static_range(*bounds):
                            env[node.target.id] = index
                            needed = _live_before(statements[position + 1:], live_after) | _loaded(node.body)
                            result = self.block(node.body, env, live_after=needed, static_loop=True)
                            if result is _BREAK: break
                            if result is _CONTINUE: continue
                            if result is not _MISSING: return result
                    else:
                        if node.target.id in env: raise ValueError('runtime for induction variable must be a fresh local name')
                        if node.target.id in _assigned(node.body): raise ValueError('cannot assign the runtime for induction variable')
                        if len(bounds) == 1 and isinstance(bounds[0], Tensor):
                            iterator = (0, bounds[0], 1)
                        elif all(type(v) is int for v in bounds):
                            sequence = range(*bounds)
                            if len(sequence):
                                _scalar(sequence[0]); _scalar(sequence[-1])
                            if len(sequence) > 2147483647:
                                self.runtime_loop(node, env, region_name=named, range_bounds=tuple(
                                    as_tensor(v, 'i32') for v in (sequence.start, sequence.stop, sequence.step)))
                                continue
                            iterator = (sequence.start, len(sequence), sequence.step)
                        else:
                            if not 1 <= len(bounds) <= 3: raise TypeError('range requires one to three positional bounds')
                            start, stop, step = ((0, bounds[0], 1) if len(bounds) == 1 else
                                                 (bounds[0], bounds[1], 1) if len(bounds) == 2 else tuple(bounds))
                            for value in (start, stop, step):
                                if type(value) is not int and not (isinstance(value, Tensor) and not value.shape and value.dtype == DType.I32):
                                    raise TypeError('runtime range bounds must be scalar INT32 tensors or integers')
                            if type(step) is int and step == 0: raise ValueError('range step must not be zero')
                            from .frontend_loops import counted_runtime_range
                            counted = counted_runtime_range(start, stop, step)
                            if counted is not None and (_EFFECT in env or any(
                                    name in env for name in _assigned(node.body))):
                                self.runtime_loop(node, env, counted, region_name=named)
                                continue
                            if isinstance(step, Tensor):
                                from .assertions import assertion
                                span = self.span(node.iter)
                                env[_EFFECT] = assertion(env.get(_EFFECT, _scalar(0)), step.ne(0),
                                    'range step must not be zero', f'{span.filename}:{span.line}:{span.column} in {span.function}')
                            self.runtime_loop(node, env, region_name=named,
                                              range_bounds=tuple(as_tensor(v, 'i32') for v in (start, stop, step)))
                            continue
                        self.runtime_loop(node, env, iterator, region_name=named)
                elif isinstance(node, ast.With):
                    name = self.region_annotation(node, env)
                    return self.block(node.body + statements[position + 1:], env,
                                      live_after=live_after, region_name=name, static_loop=static_loop)
                elif isinstance(node, (ast.Break, ast.Continue)):
                    if not static_loop: raise NotImplementedError('loop exit outside its supported loop body')
                    return _BREAK if isinstance(node, ast.Break) else _CONTINUE
                elif isinstance(node, ast.Assert):
                    from .assertions import assertion
                    predicate = self.predicate(self.expression(node.test, env))
                    message = self.expression(node.msg, env) if node.msg is not None else 'assertion failed'
                    span = self.span(node)
                    env[_EFFECT] = assertion(env[_EFFECT], predicate, message,
                        f'{span.filename}:{span.line}:{span.column} in {span.function}')
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                    self.expression(node.value, env)
                elif isinstance(node, ast.Pass): pass
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str): pass
                else: raise NotImplementedError(f'unsupported statement: {type(node).__name__}')
            except FrontendError:
                raise
            except (TypeError, ValueError, IndexError, KeyError, NotImplementedError, ArithmeticError) as error:
                self.error(node, error)
            finally:
                leave_source(token)
        return _MISSING


_DEFINITION_METHODS = {name: value for name, value in vars(KernelDefinition).items()
                       if callable(value) or isinstance(value, staticmethod)}


def kernel(function):
    """Decorate a source-backed DSL function; trace it with explicit Tensor inputs."""
    return KernelDefinition(function)
