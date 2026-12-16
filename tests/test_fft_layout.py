import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,Target,fft,for_loop,input_tensor,jit
from aks.runtime import Compiler
from aks.arm import lower_sve
from aks.segmented import primitive
import aks.sve_take as take_lowering


def complex_transform(real,imag,inverse,norm):
    if inverse:
        return fft.ifft(real,imag,norm=norm)
    return fft.fft(real,imag,norm=norm)


def indexed_step(iteration,state,order):
    return primitive('take',state,order,-1)


def raw_indexed_loop(initial,indices):
    return for_loop(3,initial,indexed_step,captures=(indices,))


class FFTLayoutTests(unittest.TestCase):
    def test_materialized_take_has_vector_gathers(self):
        def instructions(block):
            for instruction in block:
                yield instruction
                yield from instructions(instruction.body)
        for dtype in ('f32','i32'):
            graph = Kernel('raw_take',raw_indexed_loop(input_tensor('initial',(3,17),dtype),input_tensor('indices',(17,),'i32')))
            program = lower_sve(graph,Schedule(matrix_engine='sve',tile=(1,16,1)),Target('aarch64-linux-gnu',features=('sve',),sve_bits=512))
            self.assertTrue(any(ins.op=='arm_gather' and ins.attrs.get('dynamic_workspace') for ins in instructions(program.body)))

    def test_permuted_frequency_domain_matches_reference(self):
        for length in (2,4,8,16,32,64):
            plan = fft.plan_fft(length)
            rng = np.random.default_rng(length)
            arrays = [rng.normal(size=(2,length)) for _ in range(2)]
            real,imag = input_tensor('real',(2,length),'f64'),input_tensor('imag',(2,length),'f64')
            forward = fft._radix_stages(real,imag,plan,decimation='frequency')
            graph = Kernel('frequency_order',forward)
            result = graph.interpret(real=arrays[0],imag=arrays[1])
            expected = np.fft.fft(arrays[0]+1j*arrays[1])[:,plan.permutation]
            np.testing.assert_allclose(result[0]+1j*result[1],expected,rtol=1e-12,atol=1e-12)
            graph = Kernel('roundtrip',fft._radix_stages(*forward,plan,inverse=True))
            result = graph.interpret(real=arrays[0],imag=arrays[1])
            np.testing.assert_allclose((result[0]+1j*result[1])/length,arrays[0]+1j*arrays[1],rtol=1e-12,atol=1e-12)

    def test_bitwise_butterfly_coordinates(self):
        for bits in range(1,12):
            length = 1<<bits
            coordinates = np.arange(length,dtype='i4')
            for level in range(bits):
                half = 1<<level
                np.testing.assert_array_equal(coordinates&(~half),coordinates//(half*2)*(half*2)+coordinates%half)
                np.testing.assert_array_equal((coordinates&(half-1))<<(bits-1-level),(coordinates%half)*(length//(2*half)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeFFTLayoutTests(unittest.TestCase):
    def test_independent_lengths_layouts_precisions_and_replay(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fft-layout')
        cases = ((5,'f4','plain'),(9,'f4','reverse'),(37,'f4','transpose'),(100,'f4','plain'),(193,'f4','reverse'),(11,'f8','plain'))
        for backend in ('c','llvm'):
            for length,dtype,layout in cases:
                rng = np.random.default_rng(length)
                arrays = [rng.normal(size=(2,length)).astype(dtype) for _ in range(2)]
                if layout=='reverse': arrays = [array[:,::-1] for array in arrays]
                if layout=='transpose': arrays = [np.ascontiguousarray(array.T).T for array in arrays]
                inverse = length%3==0
                norm = 'ortho' if length%2 else 'forward'
                with jit(complex_transform,backend=backend,compiler=compiler) as function:
                    with function.prepare(*arrays,inverse,norm) as call:
                        for repeat in range(2):
                            if repeat:
                                for array in arrays: array[...] *= .375
                            preserved = [array.copy() for array in arrays]
                            result = call()
                            expected = (np.fft.ifft if inverse else np.fft.fft)(arrays[0].astype('f8')+1j*arrays[1],norm=norm)
                            tolerance = 2e-11 if dtype=='f8' else 8e-5
                            np.testing.assert_allclose(result[0]+1j*result[1],expected,rtol=tolerance,atol=tolerance)
                            for before,after in zip(preserved,arrays): np.testing.assert_array_equal(before,after)

    def test_raw_indexed_loop_preserves_bounds_and_workspace_rotation(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'take')
        current = take_lowering.materialized_take
        for backend in ('c','llvm'):
            for width in (1,7,17,33):
                arrays = [np.arange(3*width,dtype='f4').reshape(3,width)[:,::-1],np.arange(width,dtype='i4')[::-1].copy()]
                for invalid in (False,True):
                    if invalid:
                        arrays[1][::3] = -1
                        arrays[1][1::3] = width+7
                    calls = []
                    for implementation in (lambda *args:None,current):
                        with patch.object(take_lowering,'materialized_take',implementation):
                            graph = Kernel('raw_take',raw_indexed_loop(input_tensor('initial',(3,width)),input_tensor('indices',(width,),'i32')))
                            executable = compiler.build(graph,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,16,1)))
                            calls.append(executable.prepare(initial=arrays[0],indices=arrays[1]))
                    expected = arrays[0].copy()
                    for step in range(3):
                        valid = (arrays[1]>=0)&(arrays[1]<width)
                        value = np.zeros_like(expected)
                        value[:,valid] = expected[:,arrays[1][valid]]
                        expected = value
                    for call in calls:
                        call()
                        np.testing.assert_array_equal(call.outputs[0],expected)

    def test_integer_indexed_loop_guards(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'integer-take')
        for backend in ('c','llvm'):
            for width in (7,17):
                initial = np.arange(3*width,dtype='i4').reshape(3,width)[:,::-1]
                indices = np.arange(width,dtype='i4')[::-1].copy()
                indices[::3] = -1
                indices[1::3] = width+3
                graph = Kernel('integer_take',raw_indexed_loop(input_tensor('initial',(3,width),'i32'),input_tensor('indices',(width,),'i32')))
                executable = compiler.build(graph,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,16,1)))
                storage = np.full(initial.size+32,77,'i4')
                outputs = (storage[16:-16].reshape(initial.shape),)
                scratch = np.full(executable.workspace_bytes+128,165,'u1')
                expected = graph.interpret(initial=initial,indices=indices)[0]
                call = executable.prepare(initial=initial,indices=indices,outputs=outputs,workspace=scratch[64:-64])
                call()
                np.testing.assert_array_equal(outputs[0],expected)
                np.testing.assert_array_equal(storage[:16],77)
                np.testing.assert_array_equal(storage[-16:],77)
                np.testing.assert_array_equal(scratch[:64],165)
                np.testing.assert_array_equal(scratch[-64:],165)


if __name__=='__main__': unittest.main()
