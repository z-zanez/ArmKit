import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
from aks import jit, Target, Schedule, Kernel, input_tensor
from aks.types import TensorType, DType
from aks.runtime import Compiler, KernelArtifact, Executable
from aks.choice_artifact import ChoiceArtifact
from aks.function_bundle import FunctionBundle
from aks.resources import ExecutionResources
from aks.plan_choice import StrideChoice


def stencil(a, b, c):
    return (a[:, 1:] - a[:, :-1]) * b[:, 1:] + c[:, :-1]


def ordinary(a):
    return a + 1.


class LayoutArtifactTests(unittest.TestCase):
    def artifact(self, shape=(3,19), dtype='f32'):
        a=input_tensor('a',shape,dtype)
        b=input_tensor('b',shape,dtype)
        kernel=Kernel('pair',a+b)
        metadata={'metadata':{'schedule':Schedule(matrix_engine='sve').to_dict(),'workspace_bytes':0}}
        return KernelArtifact(kernel,Path('/unused/kernel.so'),metadata)

    def test_serial_artifact_contract(self):
        artifact=self.artifact()
        selector=StrideChoice((2,2),(((1,1),(3,1)),))
        choice=ChoiceArtifact(selector,(artifact,artifact))
        self.assertEqual(choice.kernel.digest,artifact.kernel.digest)
        self.assertEqual(choice.workspace_bytes,0)
        self.assertIsNone(choice.pool)
        with self.assertRaises(ValueError): ChoiceArtifact(selector,(artifact,))
        with self.assertRaises(ValueError): ChoiceArtifact(selector,(self.artifact((3,20)),artifact))
        with self.assertRaises(ValueError): ChoiceArtifact(StrideChoice((1,1),(((0,1),),)),(artifact,artifact))
        with self.assertRaises(ValueError): ChoiceArtifact(StrideChoice((2,2),(((1,1),),),(1,)),(artifact,artifact))

    def test_small_descriptor_set_keeps_original(self):
        from aks.layout_variants import with_layout_choice
        for dtype in ('f32','f16','f64'):
            artifact=self.artifact(dtype=dtype)
            self.assertIs(with_layout_choice(artifact,compiler=None,target=None,backend='llvm'),artifact)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires scheduled Arm execution')
class NativeLayoutArtifactTests(unittest.TestCase):
    def test_nonlinear_layouts_use_general_policy(self):
        from aks.layout_variants import with_layout_choice
        from aks.plan_choice import ChoiceExecutable
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler=Compiler(cache_dir=root/'math-cache')
        target=Target.host()
        a,b,c=[input_tensor(name,(3,19)) for name in ('a','b','c')]
        expressions=((a[:,1:]+b[:,1:]).sin()+c[:,:-1],
                     (a[:,1:]+b[:,1:]).exp()+c[:,:-1],
                     a[:,1:]**b[:,1:]+c[:,:-1])
        values={'a':np.linspace(.125,2.,57,dtype='f4').reshape(3,19),
                'b':np.full((3,19),.25,'f4'),'c':np.full((3,19),.125,'f4')}
        for backend in ('c','llvm'):
            for index,expression in enumerate(expressions):
                graph=Kernel('layout_math_'+str(index),expression)
                schedule=Schedule(**compiler.plan(graph,target=target,backend=backend)['schedule'])
                original=compiler.build(graph,target=target,backend=backend,schedule=schedule)
                choice=with_layout_choice(original,compiler=compiler,target=target,backend=backend)
                if type(choice) is not ChoiceExecutable:
                    self.assertIs(choice,original)
                print('MATH_LAYOUT_POLICY',backend,index,type(choice).__name__,
                      schedule.matrix_engine,original.workspace_bytes,flush=True)
                for reverse in (False,True):
                    inputs={name:v[:,::-1] if reverse else v for name,v in values.items()}
                    expected=original(**inputs)[0]
                    actual=choice(**inputs)[0]
                    np.testing.assert_array_equal(actual.view('u4'),expected.view('u4'))

    def test_unloaded_export_matches_loaded(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler = Compiler(cache_dir=root / 'cache')
        target = Target.host()
        spec = TensorType((7, 34), DType('f32'))
        args = [np.arange(238, dtype='f4').reshape(7, 34) * i for i in (1, 2, 3)]
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend), jit(stencil, compiler=compiler,
                    resources=ExecutionResources(target, 1), backend=backend) as fn:
                with patch.object(Executable, '__init__', side_effect=AssertionError('loaded numerical artifact')):
                    artifact = fn.compile_artifact(spec, spec, spec)
                    self.assertIs(type(artifact.executable), ChoiceArtifact)
                    destination = artifact.export(root / (backend + '-function'))
                live = fn.compile(*args)
                for a, b in zip(artifact.executable.branches, live.executable.branches):
                    self.assertEqual(a.metadata, b.metadata)
                    self.assertEqual(a.library, b.library)
                with FunctionBundle(destination).load() as loaded:
                    for mode in ('unit', 'reverse', 'outer', 'special'):
                        values = [a.copy() for a in args]
                        if mode == 'reverse': values = [a[:, ::-1] for a in values]
                        if mode == 'outer': values = [a[::-1] for a in values]
                        if mode == 'special': values[0].flat[:6] = [np.nan, np.inf, -np.inf, 0., -0., 1.e-40]
                        expected = live.executable.branches[-1](**dict(zip(live.input_names, values)))[0]
                        with loaded.prepare(*values) as call:
                            for _ in range(2):
                                np.testing.assert_array_equal(call().view('u4'), expected.view('u4'))
                    loaded._compiled.export(root / (backend + '-roundtrip'))

    def test_explicit_schedule_and_ordinary_stay_single(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler = Compiler(cache_dir=root / 'cache')
        target = Target.host()
        spec = TensorType((7, 34), DType('f32'))
        with jit(ordinary, compiler=compiler, target=target) as fn:
            self.assertIs(type(fn.compile_artifact(spec).executable), KernelArtifact)
        with jit(stencil, compiler=compiler, target=target,
                 schedule=Schedule(matrix_engine='sve', tile=(1, 16, 1))) as fn:
            self.assertIs(type(fn.compile_artifact(spec, spec, spec).executable), KernelArtifact)

    def test_cpp_automatic_entry_and_context(self):
        from aks.cpp import compile_native
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler = Compiler(cache_dir=root / 'cache')
        target = Target.host()
        for backend in ('c', 'llvm'):
            paths = []
            for name in ('stencil', 'ordinary'):
                spec = root / (backend + '-' + name + '.json')
                arguments = {n:dict(shape=[7,34],dtype='f32') for n in (('a','b','c') if name=='stencil' else ('a',))}
                spec.write_text(json.dumps(dict(arguments=arguments,backend=backend,target=target.to_dict())))
                with patch.object(Executable, '__init__', side_effect=AssertionError('loaded C++ build')):
                    path = compile_native(Path(__file__), name, spec, root / (backend+'-cpp-'+name), compiler=compiler)
                data = json.loads((path/'interface.json').read_text())
                self.assertEqual(data.get('kind'), 'choice' if name=='stencil' else None)
                paths.append(path)
            binary = root / (backend + '-cpp-consumer')
            result = subprocess.run([compiler.identity['compiler'], *compiler.toolchain.flags,
                '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', '-I'+str(paths[0]/'include'),
                str(Path(__file__).with_name('cpp_layout_choice.cpp')), '-lstdc++', '-ldl', '-o', str(binary)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            result = subprocess.run([str(binary), *map(str,paths)], capture_output=True, text=True, timeout=120,
                env=dict(os.environ,PATH='/no-python-or-compiler',PYTHONPATH='',PYTHONHOME=''))
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn('CPP_AUTOMATIC_LAYOUT_PASS',result.stdout)
            print(backend,result.stdout,flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
