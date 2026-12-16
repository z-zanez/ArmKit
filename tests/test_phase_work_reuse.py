from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

from aks.compilation_reuse import compilation_scope
from aks.lowering import Instruction, Value
from aks.region_validation import validation_scope, memoize
from aks import lowered_work
from aks.vector_phases import _minimum_work, phase_pressure
from test_auto_schedule import offline_compiler
from test_vector_phases import fixture


def previous_minimum_work(phase):
    work = lowered_work.count_operations(phase.body, count_key=lambda ins:
        'vector_results' if ins.result is not None and ins.result.dtype.startswith('v') else None)
    operations = work['operations']
    return 0 if operations is None else operations.get('vector_results', {}).get('lower', 0)


def phase(extent=128):
    program = fixture(extent=extent)
    return Instruction('vector_phase', body=program.setup + [program.body[0]])


class PhaseWorkReuseTests(unittest.TestCase):
    def setUp(self):
        from aks.vector_phases import work_reuse_scope
        scope = work_reuse_scope()
        scope.__enter__()
        self.addCleanup(scope.__exit__,None,None,None)

    def test_ordinary_compilation_does_not_construct_unused_keys(self):
        from aks.vector_phases import _WORK_REUSE
        token = _WORK_REUSE.set(False)
        try:
            with compilation_scope(offline_compiler()), \
                 patch('aks.vector_phases._work_key',side_effect=AssertionError('ordinary compile key')), \
                 patch('aks.lowered_work.count_operations',wraps=lowered_work.count_operations) as count:
                self.assertEqual(_minimum_work(phase()),_minimum_work(phase()))
                self.assertEqual(count.call_count,2)
        finally:
            _WORK_REUSE.reset(token)

    def test_clones_and_consistent_value_renaming_share_only_scalar_results(self):
        original = phase()
        renamed = deepcopy(original)
        def rename(value):
            if isinstance(value,Value):
                return replace(value,name='renamed_'+value.name)
            if isinstance(value,dict):
                return {k:rename(v) for k,v in value.items()}
            if isinstance(value,tuple):
                return tuple(rename(v) for v in value)
            if isinstance(value,list):
                return [rename(v) for v in value]
            return value
        def block(instructions):
            return [replace(ins,result=rename(ins.result),args=rename(ins.args),
                            attrs=rename(ins.attrs),body=block(ins.body)) for ins in instructions]
        renamed.body = block(renamed.body)
        with validation_scope() as state, \
             patch('aks.lowered_work.count_operations',wraps=lowered_work.count_operations) as count:
            expected = _minimum_work(original)
            self.assertEqual(_minimum_work(deepcopy(original)),expected)
            self.assertEqual(_minimum_work(renamed),expected)
            self.assertEqual(count.call_count,1)
            self.assertEqual(state.hits,2)
            self.assertTrue(all(type(value[0]) is int for value in state.values.values()))
        self.assertFalse(state.values)
        self.assertEqual(state.retained_bytes,0)

    def test_mutated_loop_and_instruction_content_cannot_reuse_old_work(self):
        item = phase()
        with validation_scope(), patch('aks.lowered_work.count_operations',wraps=lowered_work.count_operations) as count:
            first = _minimum_work(item)
            item.body[1].attrs['extent'] = 64
            second = _minimum_work(item)
            self.assertNotEqual(first,second)
            item.body[1].body.append(Instruction('arm_splat',Value('extra','vf32')))
            third = _minimum_work(item)
            self.assertNotEqual(second,third)
            item.body[1].body[-1].result = Value('extra','f32')
            self.assertEqual(_minimum_work(item),second)
            self.assertEqual(count.call_count,4)

    def test_constant_branch_and_value_aliases_remain_distinct(self):
        flag = Value('flag','bool')
        bound = Value('bound','i64')
        program = phase()
        program.body[1].attrs['extent'] = bound
        prefix = [Instruction('constant',flag,attrs={'value':True}),
                  Instruction('constant',bound,attrs={'value':128})]
        wrapped = Instruction('vector_phase',body=prefix + [
            Instruction('if',args=(flag,),body=program.body)])
        with validation_scope():
            original = _minimum_work(wrapped)
            self.assertGreater(original,0)
            wrapped.body[0].attrs['value'] = False
            self.assertEqual(_minimum_work(wrapped),0)
            wrapped.body[0].attrs['value'] = True
            wrapped.body[2].args = (Value('unbound','bool'),)
            self.assertEqual(_minimum_work(wrapped),0)
            wrapped.body[2].args = (flag,)
            self.assertEqual(_minimum_work(wrapped),original)

    def test_unscoped_calls_do_not_construct_keys(self):
        with patch('aks.vector_phases._work_key',side_effect=AssertionError('unscoped key')):
            self.assertEqual(_minimum_work(phase()),previous_minimum_work(phase()))

    def test_unknown_metadata_and_large_keys_retain_uncached_analysis(self):
        for metadata in (object(),'x'*(1<<20)):
            item = phase()
            item.attrs['extra'] = metadata
            with validation_scope() as state, \
                 patch('aks.lowered_work.count_operations',wraps=lowered_work.count_operations) as count:
                self.assertEqual(_minimum_work(item),_minimum_work(item))
                self.assertEqual(count.call_count,2)
                self.assertFalse(state.values)

    def test_key_budget_is_distinct_from_instruction_object_storage(self):
        from aks.compilation_reuse import _retained_size
        value = Value('scale','f32')
        item = Instruction('vector_phase',body=[Instruction('constant',value,attrs={'value':1.0})] +
            [Instruction('arm_splat',Value(f'v{i}','vf32'),(value,)) for i in range(4000)])
        size = _retained_size(item,8<<20)
        self.assertIsNotNone(size)
        self.assertGreater(size,1<<20)
        with validation_scope() as state, \
             patch('aks.lowered_work.count_operations',wraps=lowered_work.count_operations) as count:
            self.assertEqual(_minimum_work(item),4000)
            self.assertEqual(_minimum_work(deepcopy(item)),4000)
            self.assertEqual(count.call_count,1)
            self.assertLess(state.retained_bytes,1<<20)

    def test_input_budget_precedes_key_encoding(self):
        item = phase()
        item.attrs['extra'] = 'x'*(8<<20)
        with validation_scope(), patch('aks.outline_reuse.pattern',side_effect=AssertionError('oversized input')):
            self.assertEqual(_minimum_work(item),previous_minimum_work(item))

    def test_item_budget_precedes_key_encoding(self):
        from aks.vector_phases import _work_key
        item = Instruction('vector_phase',body=[Instruction('arm_stream')] * 131073)
        with patch('aks.outline_reuse.pattern',side_effect=AssertionError('oversized item count')):
            self.assertIsNone(_work_key(item))

    def test_thread_process_exception_and_closed_context_boundaries(self):
        item = phase()
        with patch('aks.lowered_work.count_operations',wraps=lowered_work.count_operations) as count:
            with self.assertRaisesRegex(RuntimeError,'scope end'):
                with compilation_scope(offline_compiler()):
                    _minimum_work(item)
                    copied = copy_context()
                    with ThreadPoolExecutor(max_workers=1) as workers:
                        workers.submit(copied.run,_minimum_work,item).result()
                    with patch('aks.region_validation.os.getpid',return_value=os.getpid()+1):
                        _minimum_work(item)
                    self.assertEqual(count.call_count,3)
                    self.assertEqual(_minimum_work(item),previous_minimum_work(item))
                    self.assertEqual(count.call_count,4)
                    closed = copy_context()
                    raise RuntimeError('scope end')
            closed.run(_minimum_work,item)
            self.assertEqual(count.call_count,5)
            with compilation_scope(offline_compiler()):
                _minimum_work(item)
            self.assertEqual(count.call_count,6)

    def test_unknown_control_and_diagnostics_match_original_analysis(self):
        for item in (phase(),phase(0),phase(Value('extent','i64')),
                     Instruction('vector_phase',body=[Instruction('future_region',body=phase().body)])):
            expected = previous_minimum_work(item)
            with validation_scope():
                self.assertEqual(_minimum_work(item),expected)
                self.assertEqual(phase_pressure(item)[2],expected)
                self.assertEqual(_minimum_work(deepcopy(item)),expected)

    def test_cache_budget_evicts_without_changing_results(self):
        with patch('aks.region_validation._LIMIT_ENTRIES',2), validation_scope() as state:
            for extent in (1,2,3,4,1):
                self.assertEqual(_minimum_work(phase(extent)),previous_minimum_work(phase(extent)))
                self.assertLessEqual(len(state.values),2)
            self.assertLessEqual(state.retained_bytes,32<<20)

    def test_lazy_keys_are_only_built_in_valid_scopes(self):
        with patch('aks.vector_phases._work_key',side_effect=AssertionError('no key')) as key:
            self.assertEqual(memoize('unused',key,lambda:17),17)
        with validation_scope() as state:
            self.assertEqual(memoize('declined',lambda:None,lambda:19),19)
            self.assertFalse(state.values)
            with self.assertRaisesRegex(ValueError,'build failed'):
                memoize('failed',lambda:('key',),lambda:(_ for _ in ()).throw(ValueError('build failed')))
            self.assertFalse(state.values)


if __name__ == '__main__':
    unittest.main()
