"""Exact floating-valued rounding and general native composition."""
import ctypes
import json
import os
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, Kernel, Schedule, Target, arange, input_tensor, jit, kernel, load, program_id, store
from test_auto_schedule import TARGET, offline_compiler

OPS = ('floor', 'ceil', 'trunc', 'round_even')
REFERENCES = (np.floor, np.ceil, np.trunc, np.rint)


@kernel
def rounding(x):
    return x.floor(), x.ceil(), x.trunc(), x.round_even()


@kernel
def rounded_loop(x, count):
    state = x
    for i in range(count):
        state = (state*.5).round_even() + x.floor()
    return state


@kernel
def round_store(x: Buffer, y: Buffer, block=32):
    index = program_id(0)*block + arange(block)
    valid = index < x.shape[0]
    old = load(x, index, mask=valid, other=0)
    store(x, index, old+1, mask=valid)
    store(y, index, old.round_even(), mask=valid)


def values(dtype):
    rng = np.random.default_rng(91521)
    ty = np.dtype(dtype)
    bits = 32 if ty.itemsize == 4 else 64
    random = rng.integers(0, 2**bits, 100003, dtype='u'+str(ty.itemsize)).view(ty)
    ties = (np.arange(-4096, 4097, dtype=ty)+.5)
    near = np.concatenate((ties, np.nextafter(ties, -np.inf), np.nextafter(ties, np.inf)))
    special = np.array([0., -0., np.inf, -np.inf, np.nan, np.finfo(ty).max,
                        -np.finfo(ty).max, np.nextafter(ty.type(0), ty.type(1)),
                        -np.nextafter(ty.type(0), ty.type(1))], dtype=ty)
    return np.concatenate((random, near, special))


def references(data):
    with np.errstate(invalid='ignore'):
        return tuple(op(data) for op in REFERENCES)


def exact(actual, expected):
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[valid], expected[valid])
    np.testing.assert_array_equal(np.signbit(actual[valid]), np.signbit(expected[valid]))


class FloatRoundingTests(unittest.TestCase):
    def test_language_types_and_roundtrip(self):
        for dtype in ('f32', 'f64'):
            data = values('f4' if dtype == 'f32' else 'f8')
            graph = rounding.trace(input_tensor('x', data.shape, dtype))
            for variant in (graph, Kernel.from_json(graph.to_json())):
                for a, e in zip(variant.interpret(x=data), references(data)): exact(a, e)
        for dtype in ('f16', 'bf16', 'i8', 'u8', 'i32', 'bool'):
            for op in OPS:
                with self.assertRaisesRegex(TypeError, 'FP32 or FP64'):
                    getattr(input_tensor('x', (3,), dtype), op)()

    def test_emission_and_fusion(self):
        import llvmlite.binding as llvm
        compiler = offline_compiler()
        from aks.arm import lower_sme, lower_sve
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter, VectorCEmitter, VectorLLVMEmitter
        from aks.sme_column_output import column_epilogue_views
        for op in OPS:
            for dtype in ('f32', 'f64'):
                graph = Kernel('rounded', getattr(input_tensor('x', (17,), dtype), op)())
                for backend in ('llvm', 'c'):
                    code = compiler._source(graph, backend, Schedule(), None)[0]
                    self.assertIn('roundeven' if op == 'round_even' else op, code)
                    with self.assertRaisesRegex(NotImplementedError, 'strict'):
                        compiler._source(graph, backend, Schedule(math_mode='fast'), None)
            for bits in (128, 512, 2048):
                target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
                graph = Kernel('rounded_sve', getattr(input_tensor('x', (3,35)), op)())
                program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1,bits//32,1)), target)
                self.assertIn('svrint', VectorCEmitter().emit(program))
                llvm.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
            a, b = input_tensor('a', (17,19)), input_tensor('b', (19,35))
            dot = a.floor() @ b
            graph = Kernel('rounded_matrix', getattr(dot, op)())
            self.assertIsNotNone(column_epilogue_views(graph.outputs[0], dot))
            program = lower_sme(graph, Schedule(matrix_engine='sme', output_layout='strided'), TARGET)
            self.assertIn('frint', ArmCEmitter().emit(program))
            llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated LX2 SVE/SME')
class NativeFloatRoundingTests(unittest.TestCase):
    def test_full_range_and_compiler_free_exports(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'float-rounding'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            for backend in ('llvm', 'c'):
                for dtype in ('f32', 'f64'):
                    data = values('f4' if dtype == 'f32' else 'f8')
                    expected = references(data)
                    graph = rounding.trace(input_tensor('x', data.shape, dtype))
                    engines = ('scalar', 'sve') if dtype == 'f32' else ('scalar',)
                    for engine in engines:
                        schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(1,32,1))
                        exe = compiler.build(graph, backend=backend, schedule=schedule)
                        for a, e in zip(exe(x=data), expected): exact(a, e)
                        directory = export_bundle(exe, root/(backend+'-'+dtype+'-'+engine))
                        with patch('aks.runtime.Compiler.build', side_effect=AssertionError('reload compiled')):
                            for a, e in zip(OperatorBundle(directory).load()(x=-data), references(-data)): exact(a, e)
                        records.append({'backend':backend, 'dtype':dtype, 'engine':engine,
                                        'samples_per_operation':int(data.size), 'operations':OPS})
            (root/'cases.json').write_text(json.dumps(records, indent=2)+'\n')

    def test_layout_modes_control_and_effects(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'float-rounding-layout'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            libc = ctypes.CDLL(None)
            libc.fegetround.restype = ctypes.c_int
            libc.fesetround.argtypes = [ctypes.c_int]
            for backend in ('llvm', 'c'):
                for dtype in ('f32', 'f64'):
                    for shape in ((), (0,), (1,), (35,), (3,17)):
                        data = np.resize(np.array([0.,-0.,.5,-.5,1.5,-2.5,1e30,np.inf,np.nan],
                                                 dtype='f4' if dtype == 'f32' else 'f8'), int(np.prod(shape))).reshape(shape)
                        if shape: data = data[..., ::-1]
                        graph = rounding.trace(input_tensor('x', shape, dtype))
                        schedules = [Schedule(output_layout='strided')]
                        if dtype == 'f32':
                            schedules += [Schedule(matrix_engine='sve', tile=(1,32,1), vector_loop=mode, output_layout='strided')
                                          for mode in ('masked',)]
                        for schedule in schedules:
                            exe = compiler.build(graph, backend=backend, schedule=schedule)
                            guards = [guarded_empty(shape, data.dtype) for _ in OPS]
                            outputs = tuple(g.array[..., ::-1] if shape else g.array for g in guards)
                            call = exe.prepare(x=data, outputs=outputs)
                            expected = references(data)
                            previous = libc.fegetround()
                            # AArch64 libc FE_* constants; restore before reference comparisons.
                            try:
                                for mode in (0, 0x400000, 0x800000, 0xc00000):
                                    self.assertEqual(libc.fesetround(mode), 0)
                                    actual = call()
                                    self.assertEqual(libc.fesetround(previous), 0)
                                    for a,e in zip(actual, expected): exact(a,e)
                            finally:
                                libc.fesetround(previous)
                            for guard in guards: guard.check()
                            records.append({'backend':backend, 'dtype':dtype, 'shape':shape,
                                            'engine':schedule.matrix_engine, 'loop':schedule.vector_loop})
                data = np.linspace(-7,7,113,dtype='f4')
                with jit(rounding, compiler=compiler, backend=backend,
                         schedule=Schedule(matrix_engine='sve', tile=(1,32,1), threads=2, task_rows=32)) as function:
                    with function.prepare(data) as call:
                        for _ in range(2):
                            data[:] += .125
                            for a,e in zip(call(), references(data)): exact(a,e)
                with jit(rounded_loop, compiler=compiler, backend=backend) as function:
                    expected = data.copy()
                    for _ in range(3): expected = np.rint(expected*.5)+np.floor(data)
                    exact(function(data, np.array(3,'i4')), expected)
                with jit(round_store, compiler=compiler, backend=backend) as function:
                    original, output = data.copy(), np.empty_like(data)
                    function[(4,)](data, output)
                    exact(output, np.rint(original))
                    np.testing.assert_array_equal(data, original+1)
            (root/'cases.json').write_text(json.dumps(records, indent=2)+'\n')

    def test_matrix_packing_rows_batches_and_outputs(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'float-rounding-matrix'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            rng = np.random.default_rng(514)
            for backend in ('llvm', 'c'):
                a, b = input_tensor('a', (17,19)), input_tensor('b', (19,35))
                inputs = {'a':rng.integers(-16,17,(17,19)).astype('f4')[:,::-1]/8,
                          'b':rng.integers(-16,17,(19,35)).astype('f4')/8}
                for op in OPS:
                    rounded = getattr(a.floor() @ b, op)()
                    graph = Kernel('rounding_matrix', rounded)
                    exe = compiler.build(graph, backend=backend,
                        schedule=Schedule(matrix_engine='sme', output_layout='strided'))
                    for layout in ('plain','transpose','reverse','padded'):
                        storage, output, touched = destination((17,35), 'f4', layout)
                        exe(**inputs, outputs=(output,))
                        exact(output, graph.interpret(**inputs)[0])
                        np.testing.assert_array_equal(storage[~touched], 93)
                        records.append(backend+'-'+op+'-'+layout)
                    row_graph = Kernel('rounding_matrix_rows', rounded-rounded.sum(1,keepdims=True))
                    row_exe = compiler.build(row_graph, backend=backend, schedule=Schedule(matrix_engine='sme'))
                    exact(row_exe(**inputs)[0], row_graph.interpret(**inputs)[0])
                a, b = input_tensor('a', (2,17,19)), input_tensor('b', (1,19,35))
                graph = Kernel('rounding_batches', (a@b).round_even())
                batch_inputs = {'a':rng.integers(-8,9,a.shape).astype('f4')/4,
                                'b':rng.integers(-8,9,b.shape).astype('f4')/4}
                exe = compiler.build(graph, backend=backend, schedule=Schedule(matrix_engine='sme'))
                exact(exe(**batch_inputs)[0], graph.interpret(**batch_inputs)[0])
            (root/'cases.json').write_text(json.dumps(records, indent=2)+'\n')

    def test_single_output_split_loops_and_instructions(self):
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'float-rounding-instructions'
            root.mkdir(parents=True, exist_ok=True)
            compiler, records = Compiler(cache_dir=root/'cache'), []
            objdump = Path(compiler.identity['compiler']).with_name('llvm-objdump')
            data = values('f4')[::-1]
            for backend in ('llvm', 'c'):
                for operation, reference in zip(OPS, REFERENCES):
                    graph = Kernel('rounding_split', getattr(input_tensor('x', data.shape), operation)())
                    schedule = Schedule(matrix_engine='sve', tile=(1,32,1), vector_loop='split-full', output_layout='strided')
                    exe = compiler.build(graph, backend=backend, schedule=schedule)
                    with np.errstate(invalid='ignore'):
                        expected = reference(data)
                    exact(exe(x=data)[0], expected)
                    dumped = subprocess.run([str(objdump), '--disassemble-symbols=aks_kernel',
                        '--mattr=+sve,+sme', str(exe.library)], capture_output=True, text=True, timeout=30)
                    self.assertEqual(dumped.returncode, 0, dumped.stderr)
                    instruction = {'floor':'frintm','ceil':'frintp','trunc':'frintz','round_even':'frintn'}[operation]
                    self.assertRegex(dumped.stdout, r'\b'+instruction+r'\s+z\d+\.s')
                    name = backend+'-'+operation
                    (root/(name+'.asm')).write_text(dumped.stdout)
                    records.append(name)
            (root/'cases.json').write_text(json.dumps(records, indent=2)+'\n')
