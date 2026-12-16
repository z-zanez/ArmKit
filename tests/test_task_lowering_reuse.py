"""Equal task code may share IR, never bindings, relocated storage or diagnostics."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme, lower_sve
from aks.partition import partition
from aks.preparation import plan_preparations
from aks.preparation_lowering import lower_preparation_stages, emit_preparation_stage
from aks.shared_launch import lower_tasks
from test_auto_schedule import TARGET, offline_compiler
from test_source_maps import source_mapped_matmul


def fixture(engine='sme'):
    if engine == 'sme':
        graph = Kernel('shared_task', input_tensor('a', (65, 19)) @ input_tensor('b', (19, 67)))
        schedule = Schedule(matrix_engine=engine, tile=(16, 32, 32), threads=4,
                            task_shape=(16, 32), shared_packing=True, output_layout='strided')
    else:
        graph = Kernel('shared_scan', input_tensor('x', (65, 19)).cumsum(1))
        schedule = Schedule(matrix_engine=engine, tile=(1, 16, 1), threads=4,
                            task_rows=16, shared_packing=True, output_layout='strided')
    return graph, schedule, partition(graph, schedule)


class TaskLoweringReuseTests(unittest.TestCase):
    def test_lower_once_per_graph_but_no_cross_invocation_cache(self):
        for engine, lowerer in (('sme', lower_sme), ('sve', lower_sve)):
            _, schedule, plan = fixture(engine)
            unique = {task.kernel.to_json() for task in plan.tasks}
            self.assertLess(len(unique), len(plan.tasks))
            with patch('aks.shared_launch.lower_' + engine, wraps=lowerer) as lower:
                first = lower_tasks(plan, schedule, TARGET)
                self.assertEqual(lower.call_count, len(unique))
                second = lower_tasks(plan, schedule, TARGET)
                self.assertEqual(lower.call_count, 2 * len(unique))
            self.assertIsNot(first[0], second[0])
            for i, task in enumerate(plan.tasks):
                for j, other in enumerate(plan.tasks):
                    self.assertEqual(first[i] is first[j], task.kernel.to_json() == other.kernel.to_json())

    def test_relocation_sources_and_bindings_match_independent_lowering(self):
        for engine, lowerer in (('sme', lower_sme), ('sve', lower_sve)):
            graph, schedule, plan = fixture(engine)
            before = tuple(lowerer(task.kernel, schedule.child_schedule(), TARGET) for task in plan.tasks)
            after = lower_tasks(plan, schedule, TARGET)
            control = lower_preparation_stages(plan, before)
            candidate = lower_preparation_stages(plan, after)
            self.assertEqual(control.plan.to_dict(), candidate.plan.to_dict())
            # Relocation must not rewrite shared source programs in place.
            again = lower_preparation_stages(plan, after)
            self.assertEqual(again.plan.to_dict(), candidate.plan.to_dict())
            for backend in ('llvm', 'c'):
                emit = lambda stages: [emit_preparation_stage(s, backend)
                                       for s in stages.producers + stages.consumers]
                self.assertEqual(emit(control), emit(candidate))
                self.assertEqual(emit(candidate), emit(again))
            self.assertEqual(offline_compiler().inspect_preparation(graph, schedule=schedule, target=TARGET).to_dict(),
                             plan_preparations(plan, before).to_dict())

    def test_source_locations_remain_distinct(self):
        graph = source_mapped_matmul.trace(input_tensor('x', (32, 19)), input_tensor('rhs', (19, 33)))
        schedule = Schedule(matrix_engine='sme', threads=2, task_rows=16, output_layout='strided')
        plan = partition(graph, schedule)
        first = plan.tasks[0]
        data = first.kernel.to_dict()
        data['source_map']['locations'][0]['line'] += 1
        changed = Kernel.from_json(json.dumps(data))
        self.assertEqual(first.kernel.digest, changed.digest)
        distinct = replace(plan, tasks=(first, replace(plan.tasks[1], kernel=changed)))
        with patch('aks.shared_launch.lower_sme', wraps=lower_sme) as lower:
            programs = lower_tasks(distinct, schedule, TARGET)
            self.assertEqual(lower.call_count, 2)
        self.assertNotEqual(programs[0].kernel.to_json(), programs[1].kernel.to_json())


if __name__ == '__main__':
    unittest.main()
