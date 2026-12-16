"""Arm scalar extrema preserve IEEE values without widening to NEON lanes."""
from contextlib import ExitStack, nullcontext
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import FunctionBundle, Kernel, Schedule, input_tensor, jit
from aks.arm_codegen import ArmCEmitter, VectorCEmitter
from aks.codegen import CEmitter


def statistics(x):
    return x.sum(-1, order='ordered'), x.max(-1), x.min(-1)


class ScalarExtremaCodegenTests(unittest.TestCase):
    def test_backend_boundary_and_unused_helpers(self):
        for dtype in ('f32', 'f64'):
            x = input_tensor('x', (3, 17), dtype)
            program = SimpleNamespace(kernel=Kernel('statistics', statistics(x)))
            generic = CEmitter().extrema_helpers(program)
            self.assertEqual(ArmCEmitter().extrema_helpers(program), generic)
            vector = '\n'.join(VectorCEmitter().extrema_helpers(program))
            self.assertIn('__builtin_elementwise_maximum', vector)
            self.assertIn('fmax %s0', vector)
            self.assertIn('fmin %d0', vector)
        for dtype in ('f32', 'i32'):
            x = input_tensor('x', (17,), dtype)
            kernel = Kernel('no_float_extrema', x+1 if dtype == 'f32' else x.max())
            self.assertEqual(VectorCEmitter().extrema_helpers(SimpleNamespace(kernel=kernel)), [])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class NativeScalarExtremaCodegenTests(unittest.TestCase):
    def test_raw_special_value_pairs_in_both_compilers(self):
        program = SimpleNamespace(kernel=Kernel('extrema', input_tensor('x', (2,)).max()))
        source = '#include <math.h>\n#include <stdint.h>\n'
        source += '\n'.join(CEmitter().extrema_helpers(program)).replace('aks_', 'previous_')
        source += '\n' + '\n'.join(VectorCEmitter().extrema_helpers(program))
        for suffix, ty in (('f32', 'float'), ('f64', 'double')):
            for op in ('maximum', 'minimum'):
                source += (f'\nvoid check_{op}_{suffix}(const {ty} *a, const {ty} *b, '
                           f'{ty} *old, {ty} *current, int64_t n) {{\n'
                           f'  for (int64_t i=0;i<n;++i) {{ old[i]=previous_{op}_{suffix}(a[i],b[i]); '
                           f'current[i]=aks_{op}_{suffix}(a[i],b[i]); }}\n}}\n')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root/'extrema.c'; path.write_text(source)
            cc, gcc = os.environ['AKS_CC'], os.environ['AKS_GCC_ROOT']
            for index, compiler in enumerate((cc, str(Path(gcc)/'bin/gcc'))):
                library = root/f'extrema-{index}.so'
                command = [compiler, '-O3', '-shared', '-fPIC', '-march=armv8-a', str(path), '-o', str(library)]
                if index == 0: command.append('--gcc-toolchain='+gcc)
                subprocess.run(command, check=True, capture_output=True, text=True)
                loaded = ctypes.CDLL(str(library))
                for dtype, unsigned, suffix, bits in (
                    ('f4','u4','f32',[0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,
                        0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,
                        0x7fc00000,0x7fc12345,0xffc12345,0x7f812345]),
                    ('f8','u8','f64',[0,0x8000000000000000,1,0x8000000000000001,0xfffffffffffff,
                        0x800fffffffffffff,0x10000000000000,0x8010000000000000,0x3ff0000000000000,
                        0xbff0000000000000,0x7fefffffffffffff,0xffefffffffffffff,0x7ff0000000000000,
                        0xfff0000000000000,0x7ff8000000000000,0x7ff8000000012345,
                        0xfff8000000012345,0x7ff0000000012345])):
                    values = np.array(bits, dtype=unsigned).view(dtype)
                    left, right = np.repeat(values, len(values)), np.tile(values, len(values))
                    old, current = np.empty_like(left), np.empty_like(left)
                    for op in ('maximum', 'minimum'):
                        fn = getattr(loaded, f'check_{op}_{suffix}')
                        fn.argtypes = [ctypes.c_void_p]*4+[ctypes.c_int64]; fn.restype = None
                        fn(left.ctypes.data, right.ctypes.data, old.ctypes.data, current.ctypes.data, len(left))
                        np.testing.assert_array_equal(np.isnan(current), np.isnan(old))
                        valid = ~np.isnan(old)
                        np.testing.assert_array_equal(current.view(unsigned)[valid], old.view(unsigned)[valid])

    def test_normal_jit_guards_replay_and_export(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); compiler = Compiler(cache_dir=root/'cache')
            schedule = Schedule(matrix_engine='sve', tile=(1,32,1), workspace_reuse=True)
            for backend in ('c', 'llvm'):
                for shape in ((7,33), (2,3,65)):
                    source = guarded_copy(np.random.default_rng(7).uniform(-.25,.25,shape).astype('f4'))
                    array = source.array[...,::-1]
                    with ExitStack() as stack:
                        calls, guards, executables = [], [], []
                        for native in (False, True):
                            with nullcontext() if native else patch.object(VectorCEmitter, 'extrema_helpers', CEmitter.extrema_helpers):
                                function = stack.enter_context(jit(statistics, compiler=compiler, backend=backend, schedule=schedule))
                                executable = function.compile(array)
                            outputs = tuple(guarded_empty(n.shape, 'f4') for n in executable.kernel.outputs)
                            workspace = guarded_empty((executable.workspace_bytes,), 'u1')
                            guards.extend((*outputs, workspace)); executables.append(executable)
                            calls.append(stack.enter_context(executable.prepare(array,
                                outputs=tuple(v.array for v in outputs), workspace=workspace.array)))
                        for special in (False, True):
                            if special:
                                array[:] = np.resize(np.array([np.nan,np.inf,-np.inf,0.,-0.,1e-40,-1e-40], 'f4'), shape)
                            else: array[:] *= -.5
                            for call in calls: call()
                            for old, current in zip(calls[0].outputs, calls[1].outputs):
                                np.testing.assert_array_equal(current, old)
                                valid = ~np.isnan(old)
                                np.testing.assert_array_equal(current.view('u4')[valid], old.view('u4')[valid])
                            for guard in (source, *guards): guard.check()
                        saved = executables[1].export(root/(backend+'-'+str(shape)))
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('deployment compiled')):
                            with FunctionBundle(saved).load() as deployed: actual = deployed(array)
                        for current, old in zip(actual, calls[1].outputs): np.testing.assert_array_equal(current, old)
