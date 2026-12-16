"""Non-semantic source provenance and phase-specific compiler diagnostics."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import inspect
import json


@dataclass(frozen=True)
class SourceSpan:
    filename: str
    line: int
    column: int
    function: str
    text: str

    def __post_init__(self):
        if any(type(v) is not str for v in (self.filename, self.function, self.text)):
            raise TypeError('source names and text must be strings')
        if not self.filename or not self.function:
            raise ValueError('source filename and function must not be empty')
        if any(type(v) is not int or v < 1 for v in (self.line, self.column)):
            raise ValueError('source line and column must be positive integers')

    def to_dict(self):
        return dict(filename=self.filename, line=self.line, column=self.column,
                    function=self.function, text=self.text)

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) != {'filename', 'line', 'column', 'function', 'text'}:
            raise ValueError('invalid source span')
        return cls(**value)


def _unique(values):
    return tuple(dict.fromkeys(values))


@dataclass(frozen=True)
class SourceInfo:
    locations: tuple = ()
    regions: tuple = ()

    def __post_init__(self):
        if type(self.locations) is not tuple or any(not isinstance(v, SourceSpan) for v in self.locations):
            raise TypeError('source locations must be an immutable tuple of spans')
        if type(self.regions) is not tuple or any(type(v) is not tuple or len(v) != 2 or
                any(type(p) is not str for p in v) for v in self.regions):
            raise TypeError('region sources must be immutable name/JSON pairs')
        if len(dict(self.regions)) != len(self.regions):
            raise ValueError('duplicate source region')

    def __bool__(self):
        return bool(self.locations or self.regions)

    def to_dict(self):
        return dict(locations=[s.to_dict() for s in self.locations],
                    regions={name: json.loads(value) for name, value in self.regions})

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) != {'locations', 'regions'}:
            raise ValueError('invalid source provenance')
        if type(value['locations']) is not list or type(value['regions']) is not dict:
            raise TypeError('invalid source provenance containers')
        return cls(tuple(SourceSpan.from_dict(v) for v in value['locations']),
                   tuple((name, json.dumps(source, sort_keys=True, allow_nan=False))
                         for name, source in value['regions'].items()))

    def with_regions(self, regions):
        return SourceInfo(self.locations, tuple((name, json.dumps(region.source_map, sort_keys=True))
                         for name, region in regions if region.has_sources))

    def merge(self, other):
        if not other: return self
        if not self: return other
        if self == other: return self
        regions = dict(self.regions)
        for name, encoded in other.regions:
            source = json.loads(encoded)
            if name in regions: source = merge_source_maps(json.loads(regions[name]), source)
            regions[name] = json.dumps(source, sort_keys=True)
        return SourceInfo(_unique(self.locations + other.locations), tuple(regions.items()))


def merge_source_maps(left, right):
    if left == right: return left
    left_locations, left_nodes = decode_source_map(left)
    right_locations, right_nodes = decode_source_map(right)
    locations = _unique(left_locations + right_locations)
    nodes = dict(left_nodes)
    for index, source in right_nodes:
        nodes[index] = nodes[index].merge(source) if index in nodes else source
    return encode_source_map(locations, sorted(nodes.items()))


def encode_source_map(locations, nodes):
    sources, indices, entries = [], {}, []
    for index, source in nodes:
        if source not in indices:
            indices[source] = len(sources)
            sources.append(source.to_dict())
        entries.append(dict(index=index, source=indices[source]))
    return dict(version=2, locations=[s.to_dict() for s in locations], nodes=entries, sources=sources)


def decode_source_map(value):
    if type(value) is not dict: raise ValueError('invalid kernel source map')
    version = value.get('version')
    if type(version) is not int or version not in (1, 2): raise ValueError('unsupported source map version')
    expected = {'version', 'locations', 'nodes'} | ({'sources'} if version == 2 else set())
    if set(value) != expected: raise ValueError('invalid kernel source map')
    if type(value['locations']) is not list or type(value['nodes']) is not list:
        raise TypeError('invalid source map containers')
    locations = tuple(SourceSpan.from_dict(v) for v in value['locations'])
    if version == 2:
        if type(value['sources']) is not list: raise TypeError('invalid source map table')
        sources = tuple(SourceInfo.from_dict(s) for s in value['sources'])
    entries, seen, used = [], set(), set()
    for entry in value['nodes']:
        if type(entry) is not dict or set(entry) != {'index', 'source'}:
            raise ValueError('invalid source node entry')
        index = entry['index']
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError('invalid or duplicate source node index')
        seen.add(index)
        if version == 2:
            reference = entry['source']
            if type(reference) is not int or not 0 <= reference < len(sources):
                raise ValueError('invalid source table reference')
            source = sources[reference]
            used.add(reference)
        else: source = SourceInfo.from_dict(entry['source'])
        entries.append((index, source))
    if version == 2 and used != set(range(len(sources))): raise ValueError('unused source table entry')
    return locations, tuple(entries)


EMPTY_SOURCE = SourceInfo()
_SOURCES = ContextVar('aks_source_locations', default=())


def current_source():
    return SourceInfo(_SOURCES.get())


def enter_source(span):
    return _SOURCES.set(_SOURCES.get() + (span,))


def leave_source(token):
    _SOURCES.reset(token)


@dataclass(frozen=True)
class Diagnostic:
    phase: str
    operation: str
    locations: tuple

    def format(self):
        lines = [f'AKS {self.phase}: {self.operation}']
        for span in self.locations:
            lines.append(f'  {span.filename}:{span.line}:{span.column} in {span.function}')
            lines.append('    ' + span.text.strip())
        return '\n'.join(lines)


def _annotate(error, value, phase):
    locations = getattr(getattr(value, 'source', None), 'locations', ()) or getattr(value, 'locations', ())
    if locations and not hasattr(error, 'aks_diagnostic'):
        error.aks_diagnostic = Diagnostic(phase, getattr(value, 'op', getattr(value, 'name', 'kernel')), locations)
        if hasattr(error, 'add_note'): error.add_note(error.aks_diagnostic.format())


@contextmanager
def diagnostic_scope(value, phase):
    try:
        yield
    except (TypeError, ValueError, NotImplementedError, RuntimeError, ArithmeticError) as error:
        _annotate(error, value, phase)
        raise


def diagnose(phase, argument=0):
    def decorate(function):
        parameter = tuple(inspect.signature(function).parameters)[argument]
        @wraps(function)
        def checked(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except (TypeError, ValueError, NotImplementedError, RuntimeError, ArithmeticError) as error:
                value = args[argument] if len(args) > argument else kwargs.get(parameter)
                _annotate(error, value, phase)
                raise
        return checked
    return decorate


def format_diagnostic(error):
    diagnostic = getattr(error, 'aks_diagnostic', None)
    return str(error) + ('\n' + diagnostic.format() if diagnostic is not None else '')
