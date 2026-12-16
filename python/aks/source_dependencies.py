"""Conservative live dependency keys for source-JIT trace reuse."""

import ast
import inspect
import operator
import types
from dataclasses import dataclass, field

from . import frontend
from .diagnostics import current_source
from .grid_context import _ACTIVE_GRID
from .source_memory import Buffer
from .types import DType


class _Uncacheable(Exception):
    pass


_DEFINITION_FIELDS = frozenset(('function', '__name__', '__doc__', 'signature',
    'filename', 'lines', 'start', 'indent', 'definition', 'loop_returns', 'closure', 'locals'))
_METHODS = frontend._DEFINITION_METHODS
_MISSING = object()
_DEFAULT_CALLS = frontend._CALLS
_CALL_IDS = frozenset(map(id, _DEFAULT_CALLS))


@dataclass(frozen=True, slots=True)
class _SyntaxKey:
    """Hash an immutable syntax snapshot once, after live guards validate it."""
    value: tuple
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, '_hash', hash(self.value))

    def __hash__(self):
        return self._hash


def dependency_key(definition, *, compiler=None):
    """Return immutable observed state, or None when retracing is required.

    Reading a key never executes user descriptors or resolves missing names.
    Unknown values in dead branches therefore retain the old lazy diagnostics.
    """
    if frontend._ACTIVE.get(): return None
    methods = vars(frontend.KernelDefinition)
    if not all(map(operator.is_, map(methods.get, _METHODS), _METHODS.values())):
        return None
    from .logical_tiles import Tile
    from .source_syntax import snapshot
    active, definitions = set(), {}

    def scalar(value):
        if type(value) is Tile: return (Tile, value.tensor, value.axis, value.kind)
        if value is _MISSING: return ('missing',)
        if type(value) in (bool, int, str, type(None)): return (type(value), value)
        if type(value) is float: return (float, value.hex())
        if type(value) is DType: return (DType, value.value)
        if type(value) in (tuple, list):
            # Export lists and source lines are commonly flat strings. Keep
            # the container type and an immutable snapshot, including edits.
            if value and all(type(item) is str for item in value):
                return (type(value), str, tuple(value))
            if id(value) in active: raise _Uncacheable
            active.add(id(value))
            try: return (type(value), tuple(scalar(item) for item in value))
            finally: active.remove(id(value))
        raise _Uncacheable

    def source_snapshot(root, observe):
        names, body_names, attributes = set(), set(), set()

        def syntax(node, collect=False, body=False):
            if issubclass(type(node), ast.AST) and type(node).__module__ == 'ast':
                fields = vars(node)
                if '_fields' in fields: raise _Uncacheable
                if collect:
                    if isinstance(node, ast.Name):
                        names.add(node.id)
                        if body: body_names.add(node.id)
                    elif body and isinstance(node, ast.Attribute): attributes.add(node.attr)
                # Snapshot extra metadata too, but dependency names follow only
                # AST child fields, matching ast.walk rather than all attributes.
                items = sorted(fields.items())
                observe(node, items, node._fields)
                return (type(node), tuple((name, syntax(value,
                    collect and name in node._fields, body or (node is root and name == 'body')))
                    for name, value in items))
            if type(node) is list:
                items = tuple(node)
                observe(node, tuple(enumerate(items)), None)
                return tuple(syntax(value, collect and isinstance(value, ast.AST), body)
                             for value in items)
            return scalar(node)

        return _SyntaxKey(syntax(root, True)), names, body_names, tuple(sorted(attributes))

    def signature(value):
        if type(value) is not inspect.Signature: raise _Uncacheable
        return tuple((name, parameter.kind, scalar(parameter.default)
                      if parameter.default is not inspect.Parameter.empty else ('no-default',))
                     for name, parameter in value.parameters.items())

    call_ids = _CALL_IDS if frontend._CALLS is _DEFAULT_CALLS else frozenset(map(id, frontend._CALLS))

    def dependency(value, attributes):
        if value is _MISSING:
            return scalar(value)
        if value is Buffer: return ('annotation', Buffer)
        if type(value) is frontend.KernelDefinition: return describe(value)
        if type(value) is types.ModuleType:
            if id(value) in active: raise _Uncacheable
            namespace = vars(value)
            if '__getattr__' in namespace: raise _Uncacheable
            active.add(id(value))
            try:
                return ('module', value, namespace.get('__name__'),
                        scalar(namespace.get('__all__')),
                        tuple((name, dependency(namespace.get(name, _MISSING), attributes))
                              for name in attributes))
            finally: active.remove(id(value))
        if (id(value) in call_ids or value is frontend.region
                or any(item is value for item in frontend._BUILTINS.values())):
            if type(value) is types.FunctionType:
                # Library operations are trusted frontend primitives; user
                # source helpers instead recurse through their interpreted AST.
                return ('operation', value, value.__code__, scalar(value.__defaults__),
                        tuple((name, scalar(item)) for name, item in sorted((value.__kwdefaults__ or {}).items())))
            return ('builtin', value)
        return scalar(value)

    def describe(value):
        if type(value) is not frontend.KernelDefinition or id(value) in active: raise _Uncacheable
        if value in definitions: return definitions[value]
        if set(vars(value)) != _DEFINITION_FIELDS: raise _Uncacheable
        if type(value.function) is not types.FunctionType: raise _Uncacheable
        if type(value.closure) is not dict or type(value.locals) is not set: raise _Uncacheable
        if any(type(name) is not str for name in value.locals): raise _Uncacheable
        active.add(id(value))
        try:
            syntax_key, names, body_names, attributes = (snapshot(value.definition, source_snapshot)
                if compiler is None else snapshot(value.definition, source_snapshot, compiler=compiler))
            dependencies = []
            for name in sorted(names - value.locals):
                if name in value.closure:
                    cell = value.closure[name]
                    if type(cell) is not types.CellType: raise _Uncacheable
                    try: item = cell.cell_contents
                    except ValueError: item = _MISSING
                    origin = 'closure'
                elif name in value.function.__globals__:
                    item, origin = value.function.__globals__[name], 'global'
                else:
                    item, origin = frontend._BUILTINS.get(name, _MISSING), 'builtin'
                # Defaults are represented by the live signature, and decorators
                # are not re-executed. has_effects still inspects helper names
                # there, so retain that specific dependency without evaluating
                # unrelated annotation/decorator values.
                if name not in body_names and not issubclass(type(item), frontend.KernelDefinition):
                    dependencies.append((name, 'not-effect-helper'))
                else:
                    dependencies.append((name, origin, dependency(item, attributes)))
            # Location metadata normally has this fixed schema. Copy the live
            # lines so an in-place edit still changes the dependency key.
            location = (value.filename, value.start, value.indent, value.__name__, value.loop_returns)
            if (type(value.lines) is list and tuple(map(type, location)) == (str, int, int, str, bool)
                    and all(type(line) is str for line in value.lines)):
                location_key = (list, tuple(value.lines), location)
            else:
                location_key = scalar((value.lines, *location))
            result = (value, syntax_key, signature(value.signature), location_key,
                      tuple(sorted(value.locals)), tuple(dependencies))
            definitions[value] = result
            return result
        finally: active.remove(id(value))

    try:
        grid = _ACTIVE_GRID.get()
        if grid is not None:
            extents, coordinates = grid
            # Captured runtime coordinates from an outer source invocation
            # must not be replaced by standalone input expressions.
            for axis, tensor in enumerate(coordinates.values()):
                if tensor.op != 'input' or tensor.attr('name') != '_aks_grid_id_' + str(axis):
                    return None
            grid = tuple(extents)
        return describe(definition), current_source(), grid
    except (_Uncacheable, RecursionError):
        return None
