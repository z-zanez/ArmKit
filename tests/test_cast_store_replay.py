"""Normal source entry, effect ordering and deployed FP16 cast stores."""
from contextlib import ExitStack
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, input_tensor, jit, load, load_function, store, arange
from aks.runtime import Compiler
from aks.sve_half_memory import half_cast_frontier
from aks.testing import guarded_copy


def write_twice(buffer: Buffer, values, mask):
    index = arange(values.shape[-1])
    rounded = (values * .125 + .5).cast('f16')
    store(buffer, index, rounded.reshape(1, -1).reshape(-1), mask=mask)
    observed = load(buffer, index, mask=mask, other=0).cast('f32')
    store(buffer, index, (observed * .5).cast('f16'), mask=mask)
    return observed


class CastFrontierTests(unittest.TestCase):
    def test_guard_is_outside_row_and_chunk_loops(self):
        from aks.atomic_memory import _walk
        from test_f16_cast_store import graph
        from test_sve_reference_half import program
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from llvmlite import binding
        for bits in (128,256,512):
            lowered=program(graph(),bits=bits)
            self.assertEqual(sum(i.op=='arm_fp16_ieee_guard' for i in _walk(lowered.body)),1)
            for instruction in _walk(lowered.body):
                if instruction.op=='for':
                    self.assertFalse(any(i.op=='arm_fp16_ieee_guard' for i in _walk(instruction.body)))
            self.assertIn('67108864',VectorCEmitter().emit(lowered))
            binding.parse_assembly(VectorLLVMEmitter().emit(lowered)).verify()

    def test_coordinate_and_saved_value_barriers(self):
        lowerer = SimpleNamespace(materialized=set(),region_values={},completed_capture_effect=lambda n:False)
        source = input_tensor('x',(2,37))
        rounded = source.cast('f16')
        self.assertIsNotNone(half_cast_frontier(lowerer,rounded.reshape(1,2,37,1)))
        self.assertIsNone(half_cast_frontier(lowerer,rounded.reshape(74)))
        self.assertIsNone(half_cast_frontier(lowerer,rounded.T))
        self.assertIsNotNone(half_cast_frontier(lowerer,source.cast('bf16')))
        self.assertIsNone(half_cast_frontier(lowerer,source.cast('f64')))
        lowerer.materialized.add(rounded)
        self.assertIsNone(half_cast_frontier(lowerer,rounded.reshape(1,2,37)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class CastStoreReplayTests(unittest.TestCase):
    def test_effects_fresh_inputs_and_compiler_free_replay(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'cast-replay'
        rng = np.random.default_rng(26111061)
        for backend in ('c','llvm'):
            for width in (1,37,513):
                values=guarded_copy(rng.normal(0,.1,width).astype('f4'))
                mask=guarded_copy(np.arange(width)%3!=0)
                buffers=[guarded_copy(np.zeros(width,'f2')) for _ in range(3)]
                compiler=Compiler(cache_dir=root/'cache')
                with ExitStack() as stack:
                    baseline=stack.enter_context(jit(write_twice,compiler=compiler,backend=backend))
                    candidate=stack.enter_context(jit(write_twice,compiler=compiler,backend=backend))
                    args=(buffers[0].array,values.array,mask.array)
                    with patch('aks.sve_reference.lower_write',return_value=None):
                        baseline.compile(*args)
                    candidate.compile(buffers[1].array,values.array,mask.array)
                    prepared=[stack.enter_context(fn.prepare(buffer.array,values.array,mask.array))
                              for fn,buffer in zip((baseline,candidate),buffers)]
                    bundle=prepared[1].export(root/f'{backend}-{width}')
                    with patch.object(Compiler,'build',side_effect=AssertionError('replay compiled')):
                        loaded=stack.enter_context(load_function(bundle))
                        prepared.append(stack.enter_context(loaded.prepare(buffers[2].array,values.array,mask.array)))
                        for iteration in range(3):
                            values.array[...] = rng.normal(0,.1,width)
                            mask.array[...] = False if iteration==0 else np.arange(width)%3!=0
                            for buffer in buffers:buffer.array.fill(-2)
                            for call in prepared:call()
                            expected=np.full(width,-2,'f2')
                            intermediate=(values.array*.125+.5).astype('f2').astype('f4')
                            expected[mask.array]=(intermediate*.5).astype('f2')[mask.array]
                            for buffer in buffers:
                                np.testing.assert_array_equal(buffer.array.view('u2'),expected.view('u2'))
                            for guard in (*buffers,values,mask):guard.check()


if __name__=='__main__':unittest.main()
