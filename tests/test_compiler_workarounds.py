"""Keep the reproduced BiSheng narrow-store repair scoped to affected IR."""
from types import SimpleNamespace
import unittest

from aks.compiler_workarounds import mixed_width_workspace_flags
from aks.lowering import Instruction


class CompilerWorkaroundTests(unittest.TestCase):
    def test_nested_narrow_store_and_setup_require_guard(self):
        identity = {'version': 'BiSheng Compiler clang version 17.0.6'}
        store = Instruction('arm_workspace_store_half_bits')
        for setup, body in (([], [store]), ([store], []),
                            ([], [Instruction('for', body=[Instruction('if', body=[store])])])):
            program = SimpleNamespace(setup=setup, body=body)
            self.assertEqual(mixed_width_workspace_flags(program, identity),
                             ['-mllvm', '-gep-common=false'])

    def test_other_compilers_and_ordinary_stores_are_unchanged(self):
        narrow = SimpleNamespace(setup=[], body=[Instruction('arm_workspace_store_half_bits')])
        for version in ('clang version 17.0.6', 'BiSheng clang version 18.0.0', ''):
            self.assertEqual(mixed_width_workspace_flags(narrow, {'version': version}), [])
        for op in ('arm_workspace_store', 'arm_workspace_store_i32', 'arm_store_half'):
            ordinary = SimpleNamespace(setup=[], body=[Instruction(op)])
            self.assertEqual(mixed_width_workspace_flags(ordinary,
                             {'version': 'BiSheng clang version 17.0.6'}), [])


if __name__ == '__main__':
    unittest.main()
