from dataclasses import replace
import json
import unittest
from xml.etree import ElementTree as ET

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.layout import inspect_tensor_layout, inspect_workspace_layout, layout_svg
from aks.lowering import lower
from tests.test_packed_traversal import make_kernel, schedule_for, target


NS = {'s': 'http://www.w3.org/2000/svg'}


class TensorLayoutTests(unittest.TestCase):
    def test_views_match_independent_element_addresses(self):
        owner = np.arange(120, dtype='f4').reshape(4, 5, 6)
        views = [owner, owner.transpose(2, 0, 1), owner[::-1, ::2, ::-2],
                 owner[1:2], np.broadcast_to(owner[0, 0, :1], (4, 6)),
                 np.array(3, dtype='i2'), owner[:0]]
        original = owner.tobytes()
        for view in views:
            report = inspect_tensor_layout(view, max_entries=1024)
            origin = view.__array_interface__['data'][0]
            for entry in report['entries']:
                slices = tuple(slice(i, i + 1) for i in entry['index'])
                pointer = view[slices].__array_interface__['data'][0] if slices else origin
                self.assertEqual(entry['offset'], pointer - origin)
            if view.size:
                offsets = [e['offset'] for e in report['entries']]
                self.assertEqual(report['offset_range'], [min(offsets), max(offsets) + view.itemsize])
            else:
                self.assertEqual(report['offset_range'], [0, 0])
            self.assertEqual(report['logical_bytes'], view.size * view.itemsize)
        self.assertEqual(owner.tobytes(), original)

    def test_no_array_conversion_or_value_read(self):
        class MetadataOnly(np.ndarray):
            def __getitem__(self, key):
                raise AssertionError('must not read array values')
            def __array__(self, *args, **kwargs):
                raise AssertionError('must not copy input')
        value = np.arange(12).reshape(3, 4).view(MetadataOnly)
        self.assertEqual(len(inspect_tensor_layout(value)['entries']), 12)

    def test_proof_and_partial_byte_overlap(self):
        owner = np.zeros(128, dtype='u1')
        overlapping = np.ndarray((4,), dtype='i4', buffer=owner, strides=(2,))
        self.assertEqual(inspect_tensor_layout(overlapping)['overlap'], 'overlapping')
        self.assertEqual(inspect_tensor_layout(overlapping, max_entries=1)['overlap'], 'not-proven')
        irregular = np.ndarray((3, 2), dtype='u1', buffer=owner, strides=(2, 3))
        self.assertEqual(inspect_tensor_layout(irregular)['overlap'], 'not-proven')
        self.assertEqual(inspect_tensor_layout(owner[::-3])['overlap'], 'disjoint')
        broadcast = np.broadcast_to(owner[:1], (10,))
        self.assertEqual(inspect_tensor_layout(broadcast, max_entries=1)['overlap'], 'overlapping')
        self.assertEqual(inspect_tensor_layout(broadcast[:0])['overlap'], 'disjoint')

    def test_bounded_huge_broadcast_and_ranges(self):
        view = np.broadcast_to(np.array(1, 'u1'), (2**40,))
        report = inspect_tensor_layout(view, start=2**39, max_entries=7)
        self.assertEqual(len(report['entries']), 7)
        self.assertEqual(report['logical_elements'], 2**40)
        self.assertEqual(report['span_bytes'], 1)
        self.assertTrue(report['truncated'])
        self.assertEqual(report['entries'][0]['index'], [2**39])
        self.assertEqual(inspect_tensor_layout(view, start=view.size)['entries'], [])

    def test_rejections(self):
        for value in ([1, 2], object(), None):
            with self.assertRaises(TypeError): inspect_tensor_layout(value)
        for value in (0, -1, 1025, True, 1.5):
            with self.assertRaises(ValueError): inspect_tensor_layout(np.zeros(1), max_entries=value)
        for value in (-1, 2, True, .5):
            with self.assertRaises(ValueError): inspect_tensor_layout(np.zeros(1), start=value)
        with self.assertRaises(ValueError): inspect_tensor_layout(np.empty(1, dtype='V0'))


class WorkspaceLayoutTests(unittest.TestCase):
    def test_reused_offsets_match_lowering_without_mutation(self):
        x = input_tensor('x', (3, 17))
        graph = Kernel('chain', ((x.cumsum(1) * .5).cumsum(1) * .25).cumsum(1))
        for reuse in (False, True):
            program = lower(graph, Schedule(workspace_reuse=reuse))
            before = [emitter().emit(program) for emitter in (CEmitter, LLVMEmitter)]
            report = inspect_workspace_layout(program)
            actual = [(r['offset'], r['size'], r['pinned']) for r in report['allocations']]
            self.assertEqual(actual, list(program.allocations))
            self.assertEqual(report['allocated_bytes'], program.workspace_bytes)
            self.assertFalse(report['temporal_lifetimes'])
            self.assertEqual([emitter().emit(program) for emitter in (CEmitter, LLVMEmitter)], before)
            self.assertEqual(json.loads(json.dumps(report)), report)
            if reuse:
                self.assertLess(report['allocated_bytes'], report['original_bytes'])
                self.assertNotEqual(report['allocations'][0]['id'], report['allocations'][-1]['id'])

    def test_packed_metadata_for_types_layouts_and_scale_groups(self):
        for dtype, grouped in (('i8', False), ('f16', False), ('bf16', False), ('i8', True)):
            for layout in ('panel-major', 'tile-interleaved'):
                graph = make_kernel(17, 33, 19, dtype, grouped)
                schedule = replace(schedule_for(dtype, 2), packed_layout=layout, workspace_reuse=True)
                program = lower_sme(graph, schedule, target())
                before = [emitter().emit(program) for emitter in (ArmCEmitter, ArmLLVMEmitter)]
                report = inspect_workspace_layout(program)
                preparations = [p for r in report['allocations'] for p in r['preparations']]
                self.assertEqual(len(preparations), len(program.preparations))
                for actual, expected in zip(preparations, program.preparations):
                    self.assertEqual(actual['layout'], dict(expected.layout))
                self.assertEqual([emitter().emit(program) for emitter in (ArmCEmitter, ArmLLVMEmitter)], before)
                ET.fromstring(layout_svg(report))

    def test_empty_and_invalid_program(self):
        graph = Kernel('identity', input_tensor('x', (3,)))
        program = lower(graph)
        self.assertEqual(inspect_workspace_layout(program)['allocations'], [])
        with self.assertRaises(TypeError): inspect_workspace_layout(graph)
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            inspect_workspace_layout(replace(program, allocations=((0, 64, False),)))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            inspect_workspace_layout(replace(program, workspace_plan=dict(allocations=[], allocated_bytes=64)))

    def test_unused_allocation_consumes_no_storage(self):
        program = lower(Kernel('identity', input_tensor('x', (1,))))
        plan = dict(original_bytes=64, allocated_bytes=0, interference=[],
                    allocations=[dict(base=0, offset=0, size=64, pinned=False, accessed=False)])
        report = inspect_workspace_layout(replace(program, allocations=((0, 64, False),), workspace_plan=plan))
        self.assertEqual(report['allocated_bytes'], 0)
        self.assertIn('unused', layout_svg(report))


class LayoutSvgTests(unittest.TestCase):
    def test_metadata_roundtrip_and_no_script_or_external_resources(self):
        report = inspect_tensor_layout(np.arange(80).reshape(10, 8)[:, ::-1])
        report['dtype'] = '<script>alert(1)</script> & "example"'
        root = ET.fromstring(layout_svg(report))
        self.assertEqual(json.loads(root.find('s:metadata', NS).text), report)
        self.assertEqual(root.attrib['role'], 'img')
        for node in root.iter():
            self.assertNotIn(node.tag.split('}')[-1], ('script', 'image', 'foreignObject'))
            self.assertFalse(any(k.startswith('on') or k.endswith('href') for k in node.attrib))
        self.assertEqual(len(root.findall('.//s:rect', NS)), 81)

    def test_empty_and_truncated_previews(self):
        empty = ET.fromstring(layout_svg(inspect_tensor_layout(np.zeros((0, 5)))))
        self.assertIn('No entries', ''.join(empty.itertext()))
        report = inspect_tensor_layout(np.arange(1000), max_entries=10)
        root = ET.fromstring(layout_svg(report, max_entries=4))
        self.assertEqual(len(root.findall('.//s:rect', NS)), 5)
        self.assertIn('preview only', ''.join(root.itertext()))
        self.assertEqual(len(json.loads(root.find('s:metadata', NS).text)['entries']), 10)

    def test_validation(self):
        with self.assertRaises(ValueError): layout_svg({'version': 2, 'kind': 'tensor-layout'})
        with self.assertRaises(ValueError): layout_svg({}, max_entries=False)


if __name__ == '__main__': unittest.main()
