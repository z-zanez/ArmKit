"""Runtime sine/cosine semantics, shared SVE lowering and native composition."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, Kernel, Schedule, Target, arange, input_tensor, jit, kernel, load, load_function, program_id, store
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from test_auto_schedule import TARGET, offline_compiler


@kernel
def wave(x):
    return x.sin() + x.cos()*.25


@kernel
def iterative_wave(x, count):
    value = x
    for i in range(count):
        value = value.sin() + x.cos()*.125
    return value


@kernel
def phase_projection(a, b):
    return a.sin() @ b


@kernel
def update_phase(x: Buffer, y: Buffer, block=32):
    index = program_id(0)*block + arange(block)
    active = index < x.shape[0]
    value = load(x, index, mask=active, other=0)
    store(x, index, value+1, mask=active)
    store(y, index, value.sin(), mask=active)


def accuracy_inputs():
    rng = np.random.default_rng(527122)
    random = rng.integers(0, 2**32, 250003, dtype='u4').view('f4')
    ordinary = np.linspace(-8192, 8192, 250003, dtype='f4')
    boundaries = np.concatenate((np.array([2**-12, 8192], 'f4'),
        (np.arange(1, 5217)*np.pi/2).astype('f4'),
        ((np.arange(0, 5216)+.5)*np.pi/2).astype('f4')))
    bits = boundaries.view('u4')
    near = np.concatenate([bits+i if i >= 0 else bits-(-i) for i in range(-3, 4)]).view('f4')
    special = np.array([0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
                        0x7f800000, 0xff800000, 0x7fc12345, 0x7f812345,
                        0xffc12345, 0xff812345], 'u4').view('f4')
    return np.concatenate((random, ordinary, near, -near, special))


def check_accuracy(actual, values, operation):
    with np.errstate(invalid='ignore'):
        expected = getattr(np, operation)(values.astype('f8')).astype(values.dtype)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    if values.dtype == np.dtype('f4'):
        def ordered(array):
            bits = array.view('i4').astype('i8')
            return np.where(bits < 0, -2147483648-bits, bits)
        errors = np.abs(ordered(actual[valid])-ordered(expected[valid]))
        maximum = int(errors.max(initial=0))
        if maximum > 4:
            raise AssertionError(f'{operation}: {maximum} ULP at {values[valid][errors.argmax()]}')
    else:
        np.testing.assert_allclose(actual[valid], expected[valid], rtol=2e-15, atol=1e-15)
        maximum = None
    zeros = values == 0
    if operation == 'sin':
        np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(values[zeros]))
    else:
        np.testing.assert_array_equal(actual[zeros], 1)
    return maximum


class TrigonometryTests(unittest.TestCase):
    def test_row_cache_is_reachable(self):
        from aks.sve_reduction import SVEReductionLowerer
        from aks.sve_row_cache import cached_row_nodes
        from aks.sve_row_fusion import row_fusion_shape
        x = input_tensor('x', (5,257))
        sine = x.sin()
        graph = Kernel('trig_cached_rows', sine-sine.sum(1,keepdims=True)/257+sine.max(1,keepdims=True))
        self.assertEqual(row_fusion_shape(graph), (5,257))
        lowerer = SVEReductionLowerer(graph, Schedule(matrix_engine='sve', tile=(1,32,1)), TARGET)
        self.assertTrue(any(node.op == 'sin' for node in cached_row_nodes(lowerer)))

    def test_source_interpretation_roundtrip_and_types(self):
        for dtype in ('f32', 'f64'):
            x = input_tensor('x', (3, 5), dtype)
            graph = wave.trace(x)
            values = np.linspace(-10, 10, 15, dtype=x.dtype.numpy_name).reshape(3, 5)
            for candidate in (graph, Kernel.from_json(graph.to_json())):
                np.testing.assert_allclose(candidate.interpret(x=values)[0],
                    np.sin(values)+np.cos(values)*.25, rtol=1e-6)
        for dtype in ('f16', 'bf16', 'i8', 'u8', 'i32', 'bool'):
            for op in ('sin', 'cos'):
                with self.assertRaisesRegex(TypeError, 'FP32 or FP64'):
                    getattr(input_tensor('x', (3,), dtype), op)()

    def test_shared_emission_and_modes(self):
        import llvmlite.binding as llvm
        compiler = offline_compiler()
        for operation in ('sin', 'cos'):
            for dtype in ('f32', 'f64'):
                value = Kernel('trig_scalar', getattr(input_tensor('x', (17,), dtype), operation)())
                for backend in ('llvm', 'c'):
                    code = compiler._source(value, backend, Schedule(), None)[0]
                    self.assertIn(operation+'f' if dtype == 'f32' else operation, code)
                    with self.assertRaisesRegex(NotImplementedError, 'strict'):
                        compiler._source(value, backend, Schedule(math_mode='fast'), None)
            for bits in (128, 512, 2048):
                target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
                schedule = Schedule(matrix_engine='sve', tile=(1, bits//32, 1))
                for shape in ((), (0,), (17,), (3, 35)):
                    value = Kernel('trig_vector', getattr(input_tensor('x', shape), operation)())
                    program = lower_sve(value, schedule, target)
                    code = VectorCEmitter().emit(program)
                    llvm.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
                    if np.prod(shape, dtype=int):
                        self.assertIn('svmla_f32_m', code)
                        self.assertIn('svlastb_f32', code)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated LX2 SVE/SME')
class NativeTrigonometryTests(unittest.TestCase):
    def test_row_retention_and_shared_reductions(self):
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'trigonometry-rows'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            for backend in ('llvm', 'c'):
                x = input_tensor('x', (5,257))
                sine = x.sin()
                graph = Kernel('trig_cached_rows', sine-sine.sum(1,keepdims=True)/257+sine.max(1,keepdims=True))
                exe = compiler.build(graph, backend=backend, schedule=Schedule(matrix_engine='sve', tile=(1,32,1)))
                values = np.linspace(-3,3,1285,dtype='f4').reshape(5,257)
                values[::2,::19] = 1e20
                call = exe.prepare(x=values)
                for _ in range(2):
                    values[:] *= -.5
                    sine_values = np.sin(values)
                    expected = sine_values-sine_values.sum(1,keepdims=True)/257+sine_values.max(1,keepdims=True)
                    np.testing.assert_allclose(call()[0], expected, rtol=5e-6, atol=5e-6)
                records.append({'backend':backend, 'workspace_bytes':exe.workspace_bytes})
            (root/'cases.json').write_text(json.dumps(records, indent=2)+'\n')

    def test_full_range_accuracy_and_exports(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'trigonometry'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            values = accuracy_inputs()
            for backend in ('llvm', 'c'):
                for operation in ('sin', 'cos'):
                    graph = Kernel('trig_accuracy', getattr(input_tensor('x', values.shape), operation)())
                    exe = compiler.build(graph, backend=backend,
                        schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1)))
                    error = check_accuracy(exe(x=values)[0], values, operation)
                    directory = export_bundle(exe, root/(backend+'-'+operation))
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        check_accuracy(OperatorBundle(directory).load()(x=-values)[0], -values, operation)
                    records.append({'backend': backend, 'operation': operation, 'samples': values.size, 'max_ulp': error})
                    (root/'accuracy.json').write_text(json.dumps(records, indent=2)+'\n')

    def test_scalar_layouts_guards_and_composition(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'trigonometry-composition'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            for backend in ('llvm', 'c'):
                for dtype in ('f32', 'f64'):
                    for operation in ('sin', 'cos'):
                        for shape in ((), (0,), (1,), (35,), (3,17)):
                            size = int(np.prod(shape))
                            x = input_tensor('x', shape, dtype)
                            data = np.resize(np.array([0.,-0.,1e20,-1e10,1.,-2.,np.inf,np.nan], x.dtype.numpy_name), size).reshape(shape)
                            if shape: data = data[..., ::-1]
                            graph = Kernel('trig_layout', getattr(x, operation)())
                            schedules = [Schedule(output_layout='strided')]
                            if dtype == 'f32':
                                schedules += [Schedule(matrix_engine='sve', tile=(1,32,1), vector_loop=mode, output_layout='strided')
                                              for mode in ('masked', 'split-full')]
                            for schedule in schedules:
                                exe = compiler.build(graph, backend=backend, schedule=schedule)
                                guard = guarded_empty(shape, x.dtype.numpy_name)
                                output = guard.array[..., ::-1] if shape else guard.array
                                actual = exe(x=data, outputs=(output,))[0]
                                check_accuracy(actual, data, operation)
                                guard.check()
                                records.append({'backend':backend, 'dtype':dtype, 'operation':operation,
                                    'shape':shape, 'engine':schedule.matrix_engine, 'loop':schedule.vector_loop})
                data = np.linspace(-3, 3, 113, dtype='f4')[::-1]
                for schedule in (None, Schedule(matrix_engine='sve', tile=(1,32,1), threads=2, task_rows=32)):
                    with jit(wave, compiler=compiler, backend=backend, schedule=schedule) as function:
                        with function.prepare(data) as call:
                            for _ in range(2):
                                data[:] *= -.5
                                np.testing.assert_allclose(call(), np.sin(data)+np.cos(data)*.25, rtol=5e-6, atol=5e-7)
                with jit(iterative_wave, compiler=compiler, backend=backend) as function:
                    expected = data.copy()
                    for _ in range(3): expected = np.sin(expected)+np.cos(data)*.125
                    np.testing.assert_allclose(function(data, np.array(3,'i4')), expected, rtol=5e-6, atol=5e-7)
                with jit(update_phase, compiler=compiler, backend=backend) as function:
                    data = data.copy()
                    data[::5] = 1e20
                    original, output = data.copy(), np.empty_like(data)
                    function[(4,)](data, output)
                    check_accuracy(output, original, 'sin')
                    np.testing.assert_array_equal(data, original+1)
                a = np.linspace(-2, 2, 17*19, dtype='f4').reshape(17,19)[:,::-1]
                a[::3, ::5] = 1e10
                b = np.linspace(-1, 1, 19*35, dtype='f4').reshape(19,35)
                with jit(phase_projection, compiler=compiler, backend=backend,
                         schedule=Schedule(matrix_engine='sme')) as function:
                    np.testing.assert_allclose(function(a,b), np.sin(a)@b, rtol=1e-4, atol=2e-6)
                x = input_tensor('x', (3,17))
                reduction = Kernel('trig_reduction', x.sin().sum(1)+x.cos().sum(1))
                values = np.linspace(-2,2,51,dtype='f4').reshape(3,17)
                exe = compiler.build(reduction, backend=backend, schedule=Schedule(matrix_engine='sve', tile=(1,32,1)))
                np.testing.assert_allclose(exe(x=values)[0], np.sin(values).sum(1)+np.cos(values).sum(1), rtol=5e-6, atol=5e-6)
                sine = x.sin()
                reused = Kernel('trig_reuse', (sine+1, sine*.25, sine-sine.sum(1,keepdims=True)))
                exe = compiler.build(reused, backend=backend, schedule=Schedule(matrix_engine='sve', tile=(1,32,1)))
                references = (np.sin(values)+1, np.sin(values)*.25,
                              np.sin(values)-np.sin(values).sum(1,keepdims=True))
                for actual, expected in zip(exe(x=values), references):
                    np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=5e-6)
            (root/'cases.json').write_text(json.dumps(records, indent=2)+'\n')
