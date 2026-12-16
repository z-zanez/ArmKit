"""Dead lifetime markers must not constrain storage for accessed buffers."""
import unittest
from aks import Kernel, Schedule, input_tensor
from aks.lowering import Instruction, LoopProgram, Value
from aks.workspace import plan_workspace


class DeadWorkspaceTests(unittest.TestCase):
    def test_unused_definition_between_store_and_load(self):
        for nested in (False, True):
            address, value, output = Value('address', 'i64'), Value('value', 'f32'), Value('output', 'f32')
            dead = Instruction('workspace_begin', attrs={'buffer': 0})
            if nested:
                dead = Instruction('for', attrs={'iv': Value('iv', 'i64'), 'extent': 3}, body=[dead])
            body = [Instruction('constant', address, attrs={'value': 64, '_workspace_base': 64}),
                    Instruction('constant', value, attrs={'value': 2.0}),
                    Instruction('workspace_store', args=(address, value)), dead,
                    Instruction('workspace_load', output, (address,))]
            graph = Kernel('dead_marker', input_tensor('dummy', ()))
            program = LoopProgram(graph, Schedule(workspace_reuse=True), body, 0, workspace_bytes=128)
            rewritten = plan_workspace(program, {0: dict(size=64, pinned=False), 64: dict(size=64, pinned=False)})
            self.assertEqual(rewritten.workspace_bytes, 64)
            self.assertFalse(rewritten.workspace_plan['allocations'][0]['accessed'])
            self.assertEqual(rewritten.workspace_plan['interference'], [])
            self.assertEqual(rewritten.body[0].attrs['value'], 0)

    def test_marker_only_program_needs_no_storage(self):
        graph = Kernel('dead_only', input_tensor('dummy', ()))
        program = LoopProgram(graph, Schedule(workspace_reuse=True),
                              [Instruction('workspace_begin', attrs={'buffer': 0})], 0, workspace_bytes=64)
        rewritten = plan_workspace(program, {0: dict(size=64, pinned=True)})
        self.assertEqual(rewritten.workspace_bytes, 0)
        self.assertEqual(rewritten.body, [])


if __name__ == '__main__':
    unittest.main()
