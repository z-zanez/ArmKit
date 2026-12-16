"""SVE math linking follows the toolchain and preserves explicit choices."""
from pathlib import Path
import tempfile
import unittest
from aks import Kernel, Schedule, Target, input_tensor
from aks.auto_schedule import _default_schedule
from test_auto_schedule import offline_compiler


class PowLinkTests(unittest.TestCase):
    def test_target_features_and_link_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            compiler = offline_compiler()
            compiler.identity['compiler'] = str(Path(directory) / 'clang-17')
            linker = Path(directory) / 'ld.lld'
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
            x, y = (input_tensor(name, (37,)) for name in ('x', 'y'))
            graph = Kernel('power', x ** y)
            schedule = _default_schedule(graph, compiler=compiler, target=target, backend='llvm', allow_host_queries=False)
            source, flags, metadata = compiler._source(graph, 'llvm', schedule, target)
            self.assertNotIn('-flto', flags)
            self.assertNotIn('sve_pow_linker', metadata)
            for name in ('aks_kernel', 'aks_kernel_prefix', 'aks_kernel_prefix_batch'):
                header = next(line for line in source.splitlines() if line.startswith('define i32 @' + name + '('))
                self.assertIn('"target-features"="+sve"', header)
            linker.write_bytes(b'linker-one')
            _, flags, first = compiler._source(graph, 'llvm', schedule, target)
            self.assertIn('-flto', flags)
            self.assertIn('-fuse-ld=' + str(linker), flags)
            linker.write_bytes(b'linker-version-two')
            _, _, second = compiler._source(graph, 'llvm', schedule, target)
            self.assertNotEqual(first['sve_pow_linker'], second['sve_pow_linker'])
            for flag in ('-fno-lto', '-flto=thin', '-fuse-ld=bfd'):
                compiler.toolchain.flags = (flag,)
                _, flags, metadata = compiler._source(graph, 'llvm', schedule, target)
                self.assertNotIn('-flto', flags)
                self.assertNotIn('sve_pow_linker', metadata)
            compiler.toolchain.flags = ()
            for backend, graph, schedule in (
                ('c', graph, schedule),
                ('llvm', Kernel('add', x+y), schedule),
                ('llvm', graph, Schedule()),
            ):
                _, flags, metadata = compiler._source(graph, backend, schedule, target)
                self.assertNotIn('-flto', flags)
                self.assertNotIn('sve_pow_linker', metadata)


if __name__ == '__main__':
    unittest.main()
