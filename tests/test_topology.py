from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import CpuTopology, Kernel, Schedule, input_tensor
from aks.pool import NativePool, validate_cpus
from aks.topology import Cpu, parse_cpu_list


class TopologyTests(unittest.TestCase):
    def setUp(self):
        # Logical numbering is interleaved across nodes; CPUs 8-11 are SMT siblings.
        self.topology = CpuTopology(tuple(Cpu(cpu, cpu % 2, cpu % 2, (cpu % 8) // 2)
                                          for cpu in range(12)))

    def test_cpu_lists(self):
        self.assertEqual(parse_cpu_list(' 0-2,5,8-9\n'), (0, 1, 2, 5, 8, 9))
        self.assertEqual(parse_cpu_list(''), ())
        self.assertEqual(parse_cpu_list('1,1-2'), (1, 2))
        for text in ('1-', '-1', '3-2', '1,,2', '0, 1', 'a', '0-2:2'):
            with self.assertRaises(ValueError): parse_cpu_list(text)

    def test_compact_spread_and_single_node(self):
        self.assertEqual(self.topology.select(4), (0, 2, 4, 6))
        self.assertEqual(self.topology.select(6), (0, 2, 4, 6, 1, 3))
        self.assertEqual(self.topology.select(6, policy='spread'), (0, 1, 2, 3, 4, 5))
        self.assertEqual(self.topology.select(4, policy='single-numa'), (0, 2, 4, 6))
        with self.assertRaisesRegex(ValueError, 'no selected NUMA'): self.topology.select(5, policy='single-numa')

    def test_numa_filter_and_smt_are_explicit(self):
        self.assertEqual(self.topology.select(4, numa_nodes=[1]), (1, 3, 5, 7))
        self.assertEqual(self.topology.select(6, policy='single-numa', allow_smt=True), (0, 2, 4, 6, 8, 10))
        self.assertEqual(self.topology.select(10, allow_smt=True), (0, 2, 4, 6, 1, 3, 5, 7, 8, 10))
        self.assertEqual(self.topology.select(10, policy='spread', allow_smt=True), tuple(range(10)))
        with self.assertRaises(ValueError): self.topology.select(9)
        with self.assertRaises(ValueError): self.topology.select(13, allow_smt=True)

    def test_noncontiguous_ids_and_uneven_nodes(self):
        topology = CpuTopology((Cpu(17, 9, 1, 7), Cpu(3, 2, 0, 7), Cpu(99, 9, 1, 8)))
        self.assertEqual(topology.select(3, policy='spread'), (3, 17, 99))
        self.assertEqual(topology.select(2, policy='single-numa'), (17, 99))
        self.assertEqual(topology.select(1, numa_nodes=[9]), (17,))

    def test_validation_and_immutability(self):
        for kwargs in ({'workers': 0}, {'workers': True}, {'workers': 1, 'policy': 'random'},
                       {'workers': 1, 'allow_smt': 1}, {'workers': 1, 'numa_nodes': []},
                       {'workers': 1, 'numa_nodes': [2]}, {'workers': 1, 'numa_nodes': [0, 0]},
                       {'workers': 1, 'numa_nodes': [False]}):
            with self.assertRaises(ValueError): self.topology.select(**kwargs)
        with self.assertRaises(FrozenInstanceError): self.topology.cpus = ()
        for records in ((), (object(),), (Cpu(0, 0, 0, 0),) * 2,
                        (Cpu(0, 0, 0, 0), Cpu(1, 1, 0, 0))):
            with self.assertRaises(ValueError): CpuTopology(records)
        with self.assertRaises(ValueError): Cpu(-1, 0, 0, 0)
        with self.assertRaises(ValueError): Cpu(True, 0, 0, 0)
        self.assertEqual(self.topology.to_dict()['scope'], 'allowed-online-cpus')

    def fixture(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / 'online').write_text('0-3,8')
        for cpu in (0, 1, 2, 3, 8):
            base = root / f'cpu{cpu}'
            (base / f'node{cpu % 2}').mkdir(parents=True)
            (base / 'topology').mkdir()
            (base / 'topology/core_id').write_text(str(cpu % 8))
            (base / 'topology/physical_package_id').write_text(str(cpu % 2))
        return root

    def test_discovery_respects_affinity_not_all_online_cpus(self):
        root = self.fixture()
        topology = CpuTopology.discover([1, 8], sysfs=root)
        self.assertEqual(tuple(cpu.cpu for cpu in topology.cpus), (1, 8))
        self.assertEqual(topology.select(2), (8, 1))
        with self.assertRaises(ValueError): topology.select(3)
        with patch('aks.topology.os.sched_getaffinity', return_value={1, 8}, create=True), \
             patch.object(CpuTopology, 'discover', return_value=topology) as discover:
            self.assertIs(CpuTopology.host(), topology)
            discover.assert_called_once_with({1, 8})

    def test_discovery_rejects_unknown_offline_or_ambiguous_topology(self):
        root = self.fixture()
        for allowed in ([], [1, 1], [True], [-1], [7]):
            with self.assertRaises(ValueError): CpuTopology.discover(allowed, sysfs=root)
        (root / 'cpu0/node2').mkdir()
        with self.assertRaisesRegex(ValueError, 'one known NUMA'): CpuTopology.discover([0], sysfs=root)
        (root / 'cpu1/node1').rmdir()
        with self.assertRaises(ValueError): CpuTopology.discover([1], sysfs=root)
        (root / 'cpu2/topology/core_id').unlink()
        with self.assertRaisesRegex(RuntimeError, 'discover'): CpuTopology.discover([2], sysfs=root)

    def test_pool_policy_integration_and_legacy_behavior(self):
        allowed = set(range(12))
        with patch('aks.pool.CpuTopology.discover', return_value=self.topology) as discover:
            self.assertEqual(validate_cpus(4, None, allowed), (0, 1, 2, 3))
            self.assertEqual(validate_cpus(2, [9, 3], allowed), (9, 3))
            discover.assert_not_called()
            self.assertEqual(validate_cpus(4, None, allowed, placement='compact'), (0, 2, 4, 6))
            self.assertEqual(validate_cpus(4, None, allowed, placement='single-numa', numa_nodes=[1]), (1, 3, 5, 7))
            self.assertEqual(validate_cpus(4, None, allowed, placement='spread'), (0, 1, 2, 3))
            # Even a stale/injected topology cannot expand the current CPU budget.
            with self.assertRaises(ValueError): validate_cpus(4, None, {0, 1}, placement='compact')
        for kwargs in ({'placement': 'other'}, {'numa_nodes': [0]},
                       {'cpus': [1], 'placement': 'compact'}, {'cpus': [1], 'numa_nodes': [0]}):
            arguments = {'workers': 1, 'cpus': None, 'allowed': allowed, **kwargs}
            with self.assertRaises(ValueError): validate_cpus(**arguments)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled Linux native environment')
class NativeTopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=cls.temp.name)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_selected_workers_and_execution(self):
        allowed = set(os.sched_getaffinity(0))
        topology = CpuTopology.host()
        for policy in ('compact', 'spread', 'single-numa'):
            workers = 1 if policy == 'single-numa' else min(2, len({(c.socket, c.core) for c in topology.cpus}))
            expected = topology.select(workers, policy=policy)
            with NativePool(workers, compiler=self.compiler, placement=policy) as pool:
                self.assertEqual(pool.cpus, expected)
                self.assertEqual(tuple(row['cpu'] for row in pool.workers), expected)
                self.assertTrue(set(pool.cpus) <= allowed)
                for backend in ('llvm', 'c'):
                    x = input_tensor('x', (19,))
                    executable = self.compiler.build(Kernel('topology_add', x + 1), backend=backend)
                    calls = [executable.prepare(x=np.full(19, i, np.float32)) for i in range(5)]
                    for output, i in zip(pool.prepare(calls)(), range(5)):
                        np.testing.assert_array_equal(output[0], i + 1)
            self.assertEqual(set(os.sched_getaffinity(0)), allowed)

    def test_restricted_affinity_is_not_widened(self):
        previous = os.sched_getaffinity(0)
        selected = min(previous)
        try:
            os.sched_setaffinity(0, [selected])
            self.assertEqual(tuple(c.cpu for c in CpuTopology.host().cpus), (selected,))
            with self.assertRaises(ValueError): NativePool(2, placement='compact', compiler=self.compiler)
            with NativePool(1, placement='single-numa', compiler=self.compiler) as pool:
                self.assertEqual(pool.cpus, (selected,))
        finally:
            os.sched_setaffinity(0, previous)


if __name__ == '__main__': unittest.main()
