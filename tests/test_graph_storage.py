"""Graph scratch reuse requires all-consumer happens-before proofs."""

import random
import unittest

from aks.graph_preparation import (_GraphPreparationCall as Call, _GraphPreparationUse as Use,
                                   _plan_graph_preparations)
from test_graph_preparation import ancestors, dependency


def call(identity='shared', private=128, writers=()):
    return Call(64 + private, (Use(identity, 64, writers, buffer=0),),
                allocations=((0, 64, True), (64, private, False)))


class GraphStorageTests(unittest.TestCase):
    def test_ordered_private_scratch_reuses_without_new_dependencies(self):
        calls, plan = (call(),) * 3, dependency(3, ((0, 1), (1, 2)))
        old = _plan_graph_preparations(calls, plan, reuse_storage=False)
        new = _plan_graph_preparations(calls, plan)
        self.assertEqual((old.workspace_bytes, new.workspace_bytes), (448, 192))
        self.assertEqual(new.private_offsets, (64, 64, 64))
        self.assertEqual(new.dependencies, old.dependencies)
        self.assertEqual(new.nodes, old.nodes)
        self.assertEqual(new.to_dict()['version'], 5)
        self.assertEqual(new.to_dict()['storage_reuse'], 'dependency-lifetimes')
        for mapping in new.private_mappings:
            self.assertEqual(dict(mapping), {0: 0, 64: 64})

    def test_topological_order_does_not_serialize_parallel_branches(self):
        calls = (call(),) * 3
        old = _plan_graph_preparations(calls, dependency(3), reuse_storage=False)
        self.assertEqual(_plan_graph_preparations(calls, dependency(3)), old)
        plan = dependency(3, ((0, 2),))
        new = _plan_graph_preparations(calls, plan)
        self.assertEqual(new.workspace_bytes, 320)
        self.assertEqual(new.private_offsets[0], new.private_offsets[2])
        self.assertNotEqual(new.private_offsets[1], new.private_offsets[2])

    def test_data_versions_reuse_after_all_readers_and_writer(self):
        calls = (call(writers=(2,)), call(writers=(2,)), Call(0),
                 call(writers=(2,)), call(writers=(2,)))
        plan = dependency(5, ((0, 2), (1, 2), (2, 3), (2, 4)))
        old = _plan_graph_preparations(calls, plan, reuse_storage=False)
        new = _plan_graph_preparations(calls, plan)
        self.assertEqual([g.epoch for g in new.groups], [(), (2,)])
        self.assertEqual([g.offset for g in new.groups], [0, 0])
        self.assertEqual((old.workspace_bytes, new.workspace_bytes), (640, 320))
        self.assertEqual(new.dependencies, old.dependencies)

    def test_one_late_consumer_keeps_shared_data_live(self):
        calls = (call('a'), call('b'), call('b'), call('a'))
        plan = dependency(4, ((0, 1), (1, 2), (2, 3)))
        new = _plan_graph_preparations(calls, plan)
        self.assertNotEqual(new.groups[0].offset, new.groups[1].offset)
        for i, group in enumerate(new.groups):
            for reader, region in group.consumers:
                mapping = dict(new.private_mappings[reader])
                self.assertEqual(mapping[calls[reader].regions[region].buffer], group.offset)
                self.assertFalse(max(group.offset, mapping[64]) <
                                 min(group.offset + group.size, mapping[64] + 128))

    def test_reverse_edges_zero_scratch_and_legacy_allocations(self):
        calls = (call(private=0), call(private=128), call(private=128))
        new = _plan_graph_preparations(calls, dependency(3, ((2, 1), (1, 0))))
        self.assertEqual(new.workspace_bytes, 192)
        self.assertEqual(new.private_offsets, (0, 64, 64))
        legacy = (Call(192, (Use('shared', 64),)),) * 2
        new = _plan_graph_preparations(legacy, dependency(2, ((0, 1),)))
        self.assertEqual(new.workspace_bytes, 256)
        self.assertFalse(new.private_mappings)
        self.assertEqual(new.private_offsets, (64, 64))

    def test_private_overlaps_and_suballocation_alignment_survive_relocation(self):
        allocations = ((0, 64, True), (72, 100, False), (128, 88, False), (256, 0, False))
        item = Call(256, (Use('shared', 64, buffer=0),), allocations=allocations)
        calls, plan = (item, item), dependency(2, ((0, 1),))
        old = _plan_graph_preparations(calls, plan, reuse_storage=False)
        new = _plan_graph_preparations(calls, plan)
        self.assertLess(new.workspace_bytes, old.workspace_bytes)
        self.assertEqual(new.private_mappings[0], new.private_mappings[1])
        for mapping in map(dict, new.private_mappings):
            self.assertEqual(mapping[128] - mapping[72], 56)
            self.assertEqual(mapping[72] % 64, 8)
            self.assertEqual(mapping[128] % 64, 0)
            self.assertEqual(mapping[256], 0)
            self.assertGreaterEqual(mapping[72], 64)
            self.assertLessEqual(mapping[128] + 88, new.workspace_bytes)

    def test_random_allocation_overlap_requires_all_end_nodes_ordered(self):
        rng = random.Random(5494)
        for _ in range(160):
            count = rng.randrange(2, 16)
            calls = tuple(call(str(rng.randrange(3)), 64 * rng.randrange(1, 5)) for _ in range(count))
            pairs = tuple((i, j) for i in range(count) for j in range(i + 1, count)
                          if rng.random() < .18)
            old = _plan_graph_preparations(calls, dependency(count, pairs), reuse_storage=False)
            new = _plan_graph_preparations(calls, dependency(count, pairs))
            self.assertLessEqual(new.workspace_bytes, old.workspace_bytes)
            self.assertEqual(new.dependencies, old.dependencies)
            nodes = {node: i for i, node in enumerate(new.nodes)}
            reach = ancestors(new.dependencies)
            blocks = [(g.offset, g.size, nodes['prepare', i],
                       {nodes['call', c] for c, _ in g.consumers}) for i, g in enumerate(new.groups)]
            blocks += [(dict(new.private_mappings[i])[64], calls[i].workspace_bytes - 64,
                        nodes['call', i], {nodes['call', i]})
                       for i, offset in enumerate(new.private_offsets) if offset is not None]
            for i, (base, size, start, ends) in enumerate(blocks):
                self.assertEqual(base % 64, 0)
                self.assertLessEqual(base + size, new.workspace_bytes)
                for other, length, begin, finishes in blocks[i + 1:]:
                    if max(base, other) < min(base + size, other + length):
                        self.assertTrue(ends <= reach[begin] or finishes <= reach[start])


if __name__ == '__main__':
    unittest.main()
