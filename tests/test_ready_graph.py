import ctypes
import gc
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks.pool import _Result, PoolError
import test_managed_sequence as fixtures


class ReadyGraphTests(unittest.TestCase):
    def test_graph_extension_preserves_existing_pool_header(self):
        import aks.pool
        header = Path(aks.pool.__file__).parent / 'native/pool.h'
        # Permit additive declarations/policies, but pin all previous ABI text.
        contents = header.read_bytes()
        marker = b'#define AKS_POOL_STATIC_PARTICIPANT_SUPPORTED 1\n'
        self.assertEqual(contents.count(marker), 1)
        contents = contents.replace(marker, b'')
        capability = (b'/* Capability query for compiler-owned uniform static participation. Older\n'
                      b' * runtimes lack this symbol; callers must retain their original policy. */\n'
                      b'int aks_pool_has_static_participant(void);\n')
        self.assertEqual(contents.count(capability), 1)
        contents = contents.replace(capability, b'')
        participant = (b'/* STATIC_PARTICIPANT requires at least two workers and a positive task\n'
                       b' * count divisible by workers. The caller runs the last ordinary partition on\n'
                       b" * that worker's CPU, with all other task/CPU ownership unchanged. If the caller\n"
                       b' * mask excludes that CPU, execution falls back to the complete static team.\n'
                       b' * Caller state restoration, drainage and cancellation follow CALLER rules. */\n')
        self.assertEqual(contents.count(participant), 1)
        contents = contents.replace(participant, b'')
        declaration = b'int aks_pool_view_create(aks_pool *, uint32_t workers, aks_pool **);\n'
        self.assertEqual(contents.count(declaration), 1)
        start = contents.index(b'/* A view uses the first workers of an existing pool')
        stop = contents.index(declaration, start) + len(declaration)
        previous = contents[:start] + contents[stop:]
        policy = (b'enum { AKS_POOL_STATIC = 0, AKS_POOL_DYNAMIC = 1, AKS_POOL_CALLER = 2,\n'
                  b'       AKS_POOL_STATIC_COMPANION = 3, AKS_POOL_STATIC_PARTICIPANT = 4 };')
        self.assertEqual(previous.count(policy), 1)
        previous = previous.replace(policy,
            b'enum { AKS_POOL_STATIC = 0, AKS_POOL_DYNAMIC = 1, AKS_POOL_CALLER = 2 };')
        start = previous.index(b'/* STATIC_COMPANION requires at least two independent tasks.')
        stop = previous.index(b' */\n', start) + len(b' */\n')
        previous = previous[:start] + previous[stop:]
        self.assertEqual(hashlib.sha256(previous).hexdigest(),
                         '44d301cd134c8c57409c683ed4fbb86d5867bdba82cb0e5fca63a6f8dbd86460')

    def fixture(self):
        fixture = fixtures.ManagedSequenceTests()
        self.addCleanup(fixture.doCleanups)
        pool, state, executable, left = fixture.fixture()
        state['graphs'], state['destroyed'] = {}, []
        def create(nodes, count, output):
            key = len(state['graphs']) + 1
            state['graphs'][key] = [([node.tasks[i] for i in range(node.count)],
                tuple(node.dependencies[i] for i in range(node.dependency_count))) for node in nodes]
            ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = key
            return 0
        def run(pointer, graph, result):
            groups = state['graphs'][graph.value]
            remaining = set(range(len(groups)))
            out = ctypes.cast(result, ctypes.POINTER(_Result)).contents
            out.completed, out.failed_task, out.task_status = 0, (1 << 64) - 1, 0
            offsets, offset = [], 0
            for tasks, _ in groups:
                offsets.append(offset)
                offset += len(tasks)
            while remaining:
                available = [i for i in sorted(remaining) if not remaining.intersection(groups[i][1])]
                self.assertTrue(available)
                for i in available:
                    for index, task in enumerate(groups[i][0]):
                        prototype = type(left.executable.children[0]._call)
                        status = prototype(task.function)(task.inputs, task.outputs, task.strides, task.workspace)
                        if status:
                            out.failed_task, out.task_status = offsets[i] + index, status
                            return 3
                        out.completed += 1
                    remaining.remove(i)
            return 0
        pool._handle.aks_graph_create = create
        pool._handle.aks_pool_run_graph = run
        pool._handle.aks_graph_destroy = lambda pointer: state['destroyed'].append(pointer.value) or 0
        return fixture, pool, state, executable, left

    def test_managed_edges_and_replays(self):
        fixture, pool, state, exe, left = self.fixture()
        right = exe.prepare_launch(a=left.inputs[0], b=left.inputs[1])
        tail = fixture.serial(state).prepare(x=left.outputs[0])
        plan = pool.prepare_graph((left, tail, right), policy='ready')
        self.assertEqual([deps for _, deps in state['graphs'][1]],
                         [(), (), (), (), (0, 1), (1, 2), (1, 3), (4, 5, 6),
                          (), (), (), (), (8, 9), (9, 10), (9, 11)])
        self.assertEqual(plan.calls, (left, tail, right))
        self.assertEqual(plan.dependency_plan.stages, ((0, 2), (1,)))
        for _ in range(3): self.assertIs(plan(), plan.outputs)
        self.assertEqual(len(state['graphs']), 1)
        with left._guard._claim(), self.assertRaises(RuntimeError): plan()
        state['failure'] = 'prepare'
        with self.assertRaises(PoolError): plan()
        state['failure'] = None
        plan()
        del plan
        gc.collect()
        self.assertEqual(state['destroyed'], [1])

    def test_backwards_edges_empty_graph_and_metadata(self):
        fixture, pool, state, exe, left = self.fixture()
        right = exe.prepare_launch(a=left.inputs[0], b=left.inputs[1])
        plan = pool.prepare_graph((left, right), policy='ready', dependencies=((1, 0),))
        self.assertEqual([deps for _, deps in state['graphs'][1]],
                         [(14,)] * 4 + [(0, 1), (1, 2), (1, 3),
                          (), (), (), (), (7, 8), (8, 9), (8, 10), (11, 12, 13)])
        plan()
        self.assertEqual(pool.prepare_graph((), policy='ready')(), ())
        left.inputs[0].shape = (9, 33)
        with self.assertRaisesRegex(ValueError, 'metadata'): plan()
        left.inputs[0].shape = (33, 9)
        pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): plan()

    def test_native_bridge_and_unsupported_old_pool(self):
        _, pool, state, _, left = self.fixture()
        with patch('aks.buffer_guard.prepare_native_graph_dispatch', return_value=(lambda: None,) * 3) as bridge:
            plan = pool.prepare_graph((left,), policy='ready', dispatch='native')
            self.assertEqual(plan.dispatch, 'native')
            plan()
            bridge.assert_called_once()
        with self.assertRaises(ValueError): pool.prepare_graph((left,), policy='ready', dispatch='invalid')
        del pool._handle.aks_graph_create
        with self.assertRaisesRegex(NotImplementedError, 'predates'): pool.prepare_graph((left,), policy='ready')


if __name__ == '__main__': unittest.main()
