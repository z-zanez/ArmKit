"""Qualify grouped normal teams and workspace shared with fallback graphs."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.default_plan_choice import default_choice_plan
from aks.plan_choice import ChoiceExecutable
from test_auto_schedule import TARGET, offline_compiler


def kernel(m=1024,k=1024,dtype='f32'):
    return Kernel('normal',input_tensor('a',(m,k),dtype) @ input_tensor('x',(k,1),dtype))


class CompactNormalTeamTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()
        self.base = Schedule(matrix_engine='sve',tile=(4,64,1),math_mode='fast',
                             threads=32,task_policy='static',task_shape=(32,0))

    def select(self,graph,schedule=None,target=TARGET,backend='llvm'):
        return default_choice_plan(graph,schedule or self.base,compiler=self.compiler,
                                   target=target,backend=backend)

    def test_shape_classes_layout_guards_and_retained_math(self):
        count = 0
        with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024), \
                patch.object(self.compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=0)):
            for backend in ('llvm','c'):
                for m in (257,513,769,1024,1280,1537,2048):
                    for k in (257,641,768,1025,1536,2049):
                        plan = self.select(kernel(m,k),backend=backend)
                        workers = 1 << (max(8,(4*m*k+393215)//393216)-1).bit_length()
                        if workers >= 32:
                            feasible = []
                            for team in range(8,32):
                                width = ((m+team*4-1)//(team*4))*4
                                if (m+width-1)//width == team and width*k*4 <= 393216:
                                    feasible.append(team)
                            workers = min(feasible,default=32)
                        if workers >= 32:
                            self.assertIsNone(plan)
                        else:
                            selector,selected = plan
                            grain = self.base.tile[0]
                            width = ((m+workers*grain-1)//(workers*grain))*grain
                            self.assertEqual(selected,replace(self.base,threads=workers,
                                             task_shape=(width,0),task_rows=0))
                            self.assertEqual(selector.select((k,1,1,1)),0)
                            for slot in range(4):
                                strides = [k,1,1,1]
                                strides[slot] *= -1
                                self.assertEqual(selector.select(tuple(strides)),1)
                            self.assertEqual(selector.select((k*2,2,2,1)),1)
                        count += 1
        self.assertEqual(count,84)

    def test_normal_row_groups_and_transposed_vector_lanes(self):
        transpose = Kernel('transposed',input_tensor('a',(1664,896)).T
                           @ input_tensor('x',(1664,1)))
        with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024), \
                patch.object(self.compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=0)):
            for backend in ('llvm','c'):
                _,normal = self.select(kernel(896,1664),backend=backend)
                _,transposed = self.select(transpose,backend=backend)
                self.assertEqual(normal.threads,16)
                self.assertEqual(normal.task_shape,(56,0))
                self.assertEqual((896+normal.task_shape[0]-1)//normal.task_shape[0],16)
                self.assertEqual(transposed.threads,16)
                self.assertEqual(transposed.task_shape,(64,0))

    def test_full_team_rounding_gap_without_changing_existing_compact_teams(self):
        with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024), \
                patch.object(self.compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=0)):
            for backend in ('llvm','c'):
                for m,k,threads,width in ((1536,1536,24,64),(1408,1536,22,64),
                        (1664,1536,26,64),(1024,1024,16,64),(4096,256,16,256)):
                    _,plan=self.select(kernel(m,k),backend=backend)
                    self.assertEqual((plan.threads,plan.task_shape),(threads,(width,0)))
                    self.assertLessEqual(width*k*4,393216)
                self.assertIsNone(self.select(kernel(2048,2048),backend=backend))

    def test_strict_explicit_hardware_and_other_families_keep_original(self):
        with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024):
            for change in (dict(math_mode='strict'),dict(matrix_engine='sme'),dict(shared_packing=True),
                           dict(threads=16),dict(task_policy='dynamic'),dict(task_shape=(0,32))):
                self.assertIsNone(self.select(kernel(),replace(self.base,**change)))
            for dtype in ('f16','bf16','i8'):
                self.assertIsNone(self.select(kernel(dtype=dtype)))
            self.assertIsNone(self.select(kernel(),target=replace(TARGET,sve_bits=256)))
        for capacity in (None,0,512*1024,1024*1024):
            with patch('aks.cache_locality.private_l2_bytes',return_value=capacity):
                self.assertIsNone(self.select(kernel()))
        from aks.jit import _plan_source
        with patch('aks.auto_schedule._default_parallel_schedule',side_effect=AssertionError('explicit changed')):
            self.assertEqual(_plan_source(kernel(),self.compiler,TARGET,'llvm',self.base,workers=32),(self.base,None))

    def test_legality_limits_and_unexpected_errors(self):
        with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024):
            for error in (ValueError('unsupported'),NotImplementedError('unsupported')):
                with patch.object(self.compiler,'inspect',side_effect=error):
                    self.assertIsNone(self.select(kernel()))
            with patch.object(self.compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=1<<31)):
                self.assertIsNone(self.select(kernel()))
            with patch.object(self.compiler,'inspect',side_effect=RuntimeError('unexpected')):
                with self.assertRaisesRegex(RuntimeError,'unexpected'): self.select(kernel())


class ChoiceWorkspaceDemandTests(unittest.TestCase):
    def test_reserves_maximum_actual_requirement_including_fallback(self):
        choice = object.__new__(ChoiceExecutable)
        seen = []
        arrays,outputs = object(),object()
        def demand(size):
            def required(a,o):
                self.assertIs(a,arrays)
                self.assertIs(o,outputs)
                seen.append(size)
                return size
            return SimpleNamespace(_workspace_requirement=required)
        choice.branches = (demand(0),demand(96),demand(256))
        self.assertEqual(choice._workspace_requirement(arrays,outputs),256)
        self.assertEqual(seen,[0,96,256])
        choice.branches = (demand(0),demand(0))
        self.assertEqual(choice._workspace_requirement(arrays,outputs),0)

    def test_requirement_errors_are_not_ignored(self):
        choice = object.__new__(ChoiceExecutable)
        def invalid(a,o): raise ValueError('invalid descriptor')
        choice.branches = (SimpleNamespace(_workspace_requirement=invalid),)
        with self.assertRaisesRegex(ValueError,'invalid descriptor'):
            choice._workspace_requirement((),())


if __name__ == '__main__': unittest.main()
