"""Eliminate empty staging only from compiler-selected parallel schedules."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.auto_schedule import _without_empty_preparation
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


class EmptyPreparationDefaultTests(unittest.TestCase):
    def setUp(self):
        self.kernel = Kernel('matvec',input_tensor('a',(1024,1024)) @ input_tensor('x',(1024,1)))
        self.schedule = Schedule(matrix_engine='sve',tile=(4,64,1),math_mode='fast',
                                 threads=32,task_shape=(32,0),task_policy='static',shared_packing=True)
        self.compiler = offline_compiler()
        self.options = dict(compiler=self.compiler,target=TARGET,backend='llvm')

    def test_empty_plan_retains_geometry_and_math(self):
        selected = _without_empty_preparation(self.kernel,self.schedule,**self.options)
        self.assertEqual(selected,replace(self.schedule,shared_packing=False))

    def test_nonempty_or_already_private_plan_is_unchanged(self):
        with patch.object(self.compiler,'inspect_preparation',return_value=SimpleNamespace(to_dict=lambda:dict(preparations=[{}]))):
            self.assertEqual(_without_empty_preparation(self.kernel,self.schedule,**self.options),self.schedule)
        private = replace(self.schedule,shared_packing=False)
        with patch.object(self.compiler,'inspect_preparation',side_effect=AssertionError('private plan inspected')):
            self.assertEqual(_without_empty_preparation(self.kernel,private,**self.options),private)

    def test_unsupported_and_oversized_paths_fall_back(self):
        for error in (ValueError('unsupported'),NotImplementedError('unsupported')):
            with patch.object(self.compiler,'inspect_preparation',side_effect=error):
                self.assertEqual(_without_empty_preparation(self.kernel,self.schedule,**self.options),self.schedule)
        with patch.object(self.compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=(1<<30)+1)):
            self.assertEqual(_without_empty_preparation(self.kernel,self.schedule,**self.options),self.schedule)
        with patch.object(self.compiler,'inspect_preparation',side_effect=RuntimeError('compiler bug')):
            with self.assertRaisesRegex(RuntimeError,'compiler bug'):
                _without_empty_preparation(self.kernel,self.schedule,**self.options)

    def test_explicit_staging_and_ordered_schedules_are_respected(self):
        for schedule in (self.schedule,replace(self.schedule,math_mode='strict')):
            with patch('aks.auto_schedule._without_empty_preparation',side_effect=AssertionError('explicit changed')):
                self.assertEqual(_plan_source(self.kernel,self.compiler,TARGET,'llvm',schedule,workers=32),
                                 (schedule,None))


if __name__ == '__main__': unittest.main()
