import unittest

from aks import Schedule, input_tensor
from aks.lowering import Lowerer
from test_workspace_reuse import reuse_chain, reuse_regions


class ScalarWorkspaceTests(unittest.TestCase):
    def test_scalar_slots_do_not_alias_tensor_storage(self):
        for shape in ((3, 19), (32, 256), (33, 257)):
            graph = reuse_regions.trace(input_tensor('x', shape), input_tensor('count', (), 'i32'),
                                        input_tensor('flag', (), 'bool'))
            lowerer = Lowerer(graph, Schedule(workspace_reuse=True))
            program = lowerer.lower()
            allocations = {row['base']: row for row in program.workspace_plan['allocations']}
            scalars = {base for node, (base, _) in lowerer.materialized.items() if node.shape == ()}
            self.assertTrue(scalars)
            for base in scalars:
                row = allocations[base]
                self.assertTrue(row['pinned'])
                if not row['accessed']:
                    continue
                for other in allocations.values():
                    if other['base'] == base or not other['accessed']:
                        continue
                    self.assertTrue(row['offset'] + row['size'] <= other['offset'] or
                                    other['offset'] + other['size'] <= row['offset'])

    def test_one_element_tensors_still_reuse_storage(self):
        graph = reuse_chain.trace(input_tensor('x', (1, 1)))
        plain = Lowerer(graph, Schedule()).lower()
        compact = Lowerer(graph, Schedule(workspace_reuse=True)).lower()
        self.assertLess(compact.workspace_bytes, plain.workspace_bytes)
        self.assertFalse(any(row['pinned'] for row in compact.workspace_plan['allocations']))

    def test_disabled_reuse_does_not_pin_scalars(self):
        graph = reuse_regions.trace(input_tensor('x', (3, 19)), input_tensor('count', (), 'i32'),
                                    input_tensor('flag', (), 'bool'))
        lowerer = Lowerer(graph, Schedule())
        lowerer.lower()
        for node, (base, _) in lowerer.materialized.items():
            if node.shape == ():
                self.assertFalse(lowerer.workspace_buffers[base]['pinned'])


if __name__ == '__main__':
    unittest.main()
