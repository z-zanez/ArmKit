"""Per-submission packing alternatives on the shared whole-program tuner."""

from dataclasses import asdict, dataclass

import numpy as np

from .composition import PreparedComposition


@dataclass(frozen=True)
class _PackingVariant:
    base: object
    preparation: object

    @property
    def packing_offset(self): return (self.base.workspace_bytes+63)//64*64

    @property
    def workspace_bytes(self): return self.packing_offset+self.preparation.workspace_bytes

    def to_dict(self):
        return dict(kind='per-submission-packing', version=1, base=self.base.to_dict(),
                    lifetime='one-submission', write_scope='loop',
                    packing_offset=self.packing_offset, preparation=asdict(self.preparation))

    def prepare(self, compiler, pool, inputs, outputs, workspace):
        if (type(workspace) is not np.ndarray or workspace.dtype != np.dtype('u1') or
                not workspace.flags.c_contiguous or not workspace.flags.writeable or
                workspace.ctypes.data % 8 or workspace.nbytes < self.workspace_bytes):
            raise ValueError('packing variant needs its full aligned writable uint8 workspace')
        storage = workspace.reshape(-1)
        original = self.base.prepare(compiler, pool, inputs, outputs, storage[:self.base.workspace_bytes])
        bound = original.graph.inspect_preparations(compiler=compiler, write_scope='loop')
        self.preparation.verify(bound)
        graph = bound.prepare(workspace=storage[self.packing_offset:self.workspace_bytes],
                              workspace_limit=self.preparation.workspace_bytes,
                              buffer_checks='native', dispatch='native')
        return PreparedComposition(graph, original.outputs)
