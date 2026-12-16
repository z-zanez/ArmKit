"""Offline worker budgets survive export to a Python-free C++ consumer."""
import json
import os
from pathlib import Path
import subprocess
import unittest

from aks import Tile, Target
from aks.cpp import compile_native
from aks.logical_tiles import choose
from aks.runtime import Compiler


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm validation required')
class CppLogicalTileNativeTests(unittest.TestCase):
    def test_worker_budget_and_explicit_dimensions_in_cpp(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'cpp-logical-tiles'
        root.mkdir(parents=True)
        source=root/'operators.py'
        source.write_text("from aks import Tile\ndef tiled(x, width=Tile('x',0)):\n    return x[:width]*2+1\n")
        compiler=Compiler(cache_dir=root/'cache')
        target=Target.host()
        cxx=Path(compiler.identity['compiler']).with_name('clang++')
        gcc=Path(os.environ['AKS_GCC_ROOT'])
        for backend in ('c','llvm'):
            for workers,width in ((1,None),(32,None),(32,37)):
                args=dict(x=dict(shape=[4096],dtype='f32'))
                if width is not None: args['width']=width
                expected=width or choose({'width':Tile('x',0)},{'x':(4096,)},
                    lanes=target.sme_bits//32,workers=workers,cache_bytes=256<<10)['width']
                name=f'{backend}-{workers}-{width}'
                spec=root/(name+'.json')
                spec.write_text(json.dumps(dict(arguments=args,workers=workers,
                    target=target.to_dict(),backend=backend)))
                bundle=compile_native(source,'tiled',spec,root/(name+'-bundle'),compiler=compiler)
                interface=json.loads((bundle/'interface.json').read_text())
                self.assertEqual(interface['outputs'][0]['shape'],[expected])
                relocated=bundle.rename(root/(name+'-relocated'))
                executable=root/(name+'-consumer')
                command=[str(cxx),f'--gcc-toolchain={gcc}',f'-Wl,-rpath,{gcc}/lib64',
                    '-std=c++17','-O2','-I'+str(relocated/'include'),
                    str(Path(__file__).with_name('cpp_logical_tiles.cpp')),'-ldl','-o',str(executable)]
                build=subprocess.run(command,capture_output=True,text=True,timeout=120)
                self.assertEqual(build.returncode,0,build.stdout+build.stderr)
                run=subprocess.run([str(executable),str(relocated),str(expected)],
                    env=dict(os.environ,PATH='/no-python-or-compiler'),capture_output=True,text=True,timeout=60)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)
                self.assertIn('CPP_LOGICAL_TILE_PASS',run.stdout)
                print('CPP_TILE_NATIVE_PASS',backend,workers,width,expected,flush=True)
