"""Internal exact-view guard layered over the immutable stride selector."""
from dataclasses import dataclass
import hashlib
import json

from .plan_choice import StrideChoice, _integer


@dataclass(frozen=True)
class AliasChoice:
    strides: StrideChoice
    input_index: int
    output_index: int

    def __post_init__(self):
        if type(self.strides) is not StrideChoice:
            raise TypeError('alias choice requires a validated stride selector')
        _integer(self.input_index, 0, len(self.input_ranks) - 1, 'alias input')
        _integer(self.output_index, 0, 63, 'alias output')

    @property
    def input_ranks(self): return self.strides.input_ranks

    @property
    def fallback(self): return self.strides.fallback

    def validate_kernel(self, kernel):
        from .runtime import permits_inplace
        if self.output_index >= len(kernel.outputs):
            raise ValueError('alias output index differs from kernel')
        left, right = kernel.inputs[self.input_index], kernel.outputs[self.output_index]
        if left.shape != right.shape or left.dtype != right.dtype or not permits_inplace(kernel):
            raise ValueError('alias choice requires an in-place-compatible kernel')

    def select(self, strides, *, inputs, outputs):
        selected = self.strides.select(strides)
        if len(inputs) != len(self.input_ranks) or self.output_index >= len(outputs):
            raise ValueError('alias choice binding count differs')
        a, b = inputs[self.input_index], outputs[self.output_index]
        identical = (a.ctypes.data == b.ctypes.data and a.dtype == b.dtype
                     and a.shape == b.shape and a.strides == b.strides)
        return selected if identical else self.fallback

    def to_dict(self):
        return dict(format='aks-alias-choice', version=1, strides=self.strides.to_dict(),
                    input_index=self.input_index, output_index=self.output_index)

    @classmethod
    def from_dict(cls, value):
        if (type(value) is not dict or set(value) !=
                {'format', 'version', 'strides', 'input_index', 'output_index'}
                or value['format'] != 'aks-alias-choice' or type(value['version']) is not int
                or value['version'] != 1):
            raise ValueError('invalid alias choice format')
        return cls(StrideChoice.from_dict(value['strides']), value['input_index'], value['output_index'])

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()

    def emit_c(self, name):
        from .types import valid_name
        if not valid_name(name): raise ValueError('invalid choice symbol')
        source = self.strides.emit_c(name + '_strides')
        return source + '#include "alias_choice.h"\n' + (
            f'static const aks_alias_choice {name} = '
            f'{{1,&{name}_strides,{self.input_index},{self.output_index}}};\n')


def parse_selector(value):
    if type(value) is dict and value.get('format') == 'aks-alias-choice':
        return AliasChoice.from_dict(value)
    return StrideChoice.from_dict(value)


def selector_headers(selector):
    return ('plan_choice.h', 'alias_choice.h') if type(selector) is AliasChoice else ('plan_choice.h',)
