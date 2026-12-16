"""Structured fragments of a generated SVE module."""
from dataclasses import dataclass


@dataclass(frozen=True)
class VectorModule:
    backend: str
    preamble: tuple
    body: tuple
    exports: tuple
    declarations: tuple = ()

    def definition(self, name='aks_kernel', *, hidden=False):
        from .types import valid_name
        if not valid_name(name):
            raise ValueError('invalid vector entry symbol')
        if self.backend == 'c':
            attributes = '__attribute__((noinline,visibility("hidden"))) ' if hidden else ''
            header = attributes + f'int {name}(void **inputs, void **outputs, const int64_t *strides, void *restrict workspace) {{'
        else:
            visibility, attributes = ('hidden ', ' noinline') if hidden else ('', '')
            header = f'define {visibility}i32 @{name}(ptr %inputs, ptr %outputs, ptr %strides, ptr noalias %workspace){attributes} "target-features"="+sve" {{'
        return (header, *self.body)

    def render(self):
        return '\n'.join((*self.preamble, *self.definition(), *self.exports, *self.declarations)) + '\n'
