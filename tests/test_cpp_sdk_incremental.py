import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from aks import cpp


@unittest.skipUnless(shutil.which('cmake'), 'requires CMake')
class SdkIncrementalTests(unittest.TestCase):
    def test_build_tracks_every_exported_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            installed = project / 'aks'
            installed.mkdir()
            (installed / '__init__.py').touch()
            package = Path(cpp.__file__).parent
            shutil.copy(package / 'cpp.py', installed)
            shutil.copytree(package / 'cmake', installed / 'cmake')
            (installed / 'native').mkdir()
            for name in cpp._SDK_HEADERS:
                shutil.copy(package / 'native' / name, installed / 'native')
            (project / 'CMakeLists.txt').write_text(
                'cmake_minimum_required(VERSION 3.20)\nproject(sdk NONE)\n'
                'include(aks/cmake/ArmKit.cmake)\n')
            build = project / 'build'
            env = dict(os.environ, PYTHONPATH=str(project))
            def run(*args):
                subprocess.run(['cmake', *args], cwd=project, env=env, check=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            run('-S', '.', '-B', str(build), '-DPython3_EXECUTABLE=' + sys.executable)
            for name in ('choice.h', 'prefix.h'):
                source = installed / 'native' / name
                with source.open('a') as stream:
                    stream.write('\n/* Incremental SDK fixture. */\n')
                run('--build', str(build))
                self.assertEqual(source.read_bytes(),
                    (build / 'armkit-sdk/include' / cpp._SDK_HEADERS[name]).read_bytes())
