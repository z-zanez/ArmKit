"""Execute rewritten branches independently of either native emitter."""
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.lowering import Instruction, LoopProgram, Value
from aks.workspace import plan_workspace


class WorkspaceBranchBoundaryTests(unittest.TestCase):
    def test_removed_markers_preserve_branch_selection(self):
        for reuse in (False, True):
            for flag in (False, True):
                with self.subTest(reuse=reuse, flag=flag):
                    predicate = Value('flag', 'bool')
                    address, output = Value('address', 'i64'), Value('output', 'i32')
                    value, other = Value('value', 'i32'), Value('other', 'i32')
                    yes = [Instruction('workspace_begin', attrs={'buffer': 0}),
                           Instruction('constant', value, attrs={'value': 17}),
                           Instruction('workspace_store', args=(address, value))]
                    no = [Instruction('workspace_touch', attrs={'buffers': (0,)}),
                          Instruction('workspace_begin', attrs={'buffer': 0}),
                          Instruction('constant', other, attrs={'value': 29}),
                          Instruction('workspace_store', args=(address, other))]
                    body = [Instruction('constant', predicate, attrs={'value': flag}),
                            Instruction('constant', address, attrs={'value': 0, '_workspace_base': 0}),
                            Instruction('if_values', args=(predicate,),
                                        attrs={'results': (), 'then_count': len(yes)}, body=yes+no),
                            Instruction('workspace_load', output, (address,))]
                    graph = Kernel('branch_marker', input_tensor('dummy', ()))
                    program = LoopProgram(graph, Schedule(workspace_reuse=reuse), body, 0,
                                          workspace_bytes=64)
                    result = plan_workspace(program, {0: dict(size=64, pinned=False)})
                    self.assertEqual(result.body[2].attrs['then_count'], 2)
                    memory, values = {}, {}

                    def execute(instructions):
                        for ins in instructions:
                            if ins.op == 'constant':
                                values[ins.result.name] = ins.attrs['value']
                            elif ins.op == 'workspace_store':
                                memory[values[ins.args[0].name]] = values[ins.args[1].name]
                            elif ins.op == 'workspace_load':
                                values[ins.result.name] = memory[values[ins.args[0].name]]
                            elif ins.op == 'if_values':
                                split = ins.attrs['then_count']
                                execute(ins.body[:split] if values[ins.args[0].name] else ins.body[split:])
                            else:
                                raise AssertionError(ins.op)

                    execute(result.body)
                    self.assertEqual(values[output.name], 17 if flag else 29)


if __name__ == '__main__':
    unittest.main()
