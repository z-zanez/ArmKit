"""Bounded syntax snapshots with live, identity-only structural guards."""
import ast
from collections import OrderedDict
from types import FunctionType
import weakref

_CACHE = OrderedDict()
_LIMIT = 32
_COMPILE_AFTER = 64
_MISSING = object()
_LEAVES = (bool, int, str, float, type(None))


class _Guards:
    def __init__(self):
        self.records = []
        self.bindings = 0

    def observe(self, node, items, fields):
        if self.records is None:
            return
        self.bindings += len(items)
        if (len(self.records) >= 4096 or self.bindings > 16384
                or fields is not None and (type(fields) is not tuple
                    or any(type(n) is not str for n in fields)
                    or any(type(n) is not str for n, _ in items))):
            self.records = None
            return
        expected = []
        for key, value in items:
            child_type = type(value)
            if child_type in _LEAVES:
                expected.append((key, False, value))
            elif child_type is list or (
                    issubclass(child_type, ast.AST) and child_type.__module__ == 'ast'):
                expected.append((key, True, (child_type, id(value))))
            else:
                self.records = None
                return
        self.records.append((type(node), fields, tuple(expected)))


def _matches(root, records):
    if type(records) is FunctionType:
        return records(root)
    pending = [root]
    for cls, fields, expected in records:
        if not pending:
            return False
        node = pending.pop()
        if type(node) is not cls:
            return False
        if fields is None:
            values = node
        else:
            if cls.__module__ != 'ast' or node._fields is not fields:
                return False
            values = vars(node)
            if '_fields' in values:
                return False
        if len(values) != len(expected):
            return False
        children = []
        for key, container, previous in expected:
            value = values[key] if fields is None else values.get(key, _MISSING)
            if container:
                if type(value) is not previous[0] or id(value) != previous[1]:
                    return False
                children.append(value)
            elif value is not previous:
                return False
        pending.extend(reversed(children))
    return not pending


def snapshot(root, build, *, compiler=None):
    key = id(root)
    cached = _CACHE.get(key)
    if cached is not None and cached[0]() is root and _matches(root, cached[2]):
        # Full JIT compilation already supplies a toolchain. Reuse one native
        # checker for large repeatedly inspected definitions on that path.
        threshold = (8 if compiler is not None and type(cached[2]) is tuple
                     and len(cached[2]) >= 64 else _COMPILE_AFTER)
        if type(cached[2]) is not FunctionType and cached[3] < threshold:
            hits=cached[3]+1
            records=cached[2]
            if hits == threshold:
                from .source_syntax_guard import compile_guard
                guard=compile_guard(records) if compiler is None else compile_guard(records, compiler=compiler)
                if guard is not None:
                    records=guard
            if _CACHE.get(key) is cached:
                _CACHE[key]=(cached[0],cached[1],records,hits)
        try:
            _CACHE.move_to_end(key)
        except KeyError:
            pass  # Another caller can evict an entry while its guards run.
        return cached[1]
    _CACHE.pop(key, None)
    guards = _Guards()
    result = build(root, guards.observe)
    if guards.records is not None and _matches(root, guards.records):
        _CACHE[key] = (weakref.ref(root), result, tuple(guards.records), 0)
        while len(_CACHE) > _LIMIT:
            _CACHE.popitem(last=False)
    return result
