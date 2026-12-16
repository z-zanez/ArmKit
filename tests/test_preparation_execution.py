"""Scheduled tests of internal stages, not a public shared-launch API."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Schedule, Target
from aks.arm import lower_sme
from aks.partition import partition
from aks.pool import NativePool, _Task, _Stage, _Result
from aks.preparation_lowering import lower_preparation_stages, emit_preparation_stage
from aks.runtime import Compiler, file_hash
from test_preparation import matrix


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativePreparationExecutionTests(unittest.TestCase):
    fuse_private = False
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / (
            'local-preparation-stages' if cls.fuse_private else 'preparation-stages')
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.compiler = Compiler()
        cls.target = Target.host()
        cls.pool = NativePool(4, compiler=cls.compiler)
        cls.compiled = {}
        cls.records = []

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def compile_stage(self, stage, backend):
        source = emit_preparation_stage(stage, backend)
        _, flags, _ = self.compiler._source(stage.program.kernel, backend, stage.program.schedule, self.target)
        digest = hashlib.sha256((backend + json.dumps(flags) + source).encode()).hexdigest()
        if digest not in self.compiled:
            path = self.root / digest
            path.mkdir()
            source_path = path / ('stage.ll' if backend == 'llvm' else 'stage.c')
            source_path.write_text(source)
            library = path / 'stage.so'
            command = [self.compiler.identity['compiler'], *self.compiler.toolchain.flags, *flags,
                       '-x', 'ir' if backend == 'llvm' else 'c', str(source_path), '-lm', '-o', str(library)]
            result = subprocess.run(command, text=True, capture_output=True, timeout=120)
            (path / 'build.log').write_text(result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            handle = ctypes.CDLL(str(library))
            function = handle.aks_kernel
            function.restype = ctypes.c_int
            function.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                                 ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p]
            handle.aks_workspace_size.restype = ctypes.c_uint64
            self.assertEqual(handle.aks_workspace_size(), stage.program.workspace_bytes)
            record = dict(backend=backend, command=command, role=stage.role,
                          source_sha256=file_hash(source_path), library_sha256=file_hash(library))
            (path / 'artifact.json').write_text(json.dumps(record, indent=2))
            self.compiled[digest] = handle, function
        return digest, self.compiled[digest][1]

    def check_case(self, dtype, axis, backend, *, scaled=False, shape=(33, 65, 19), panel=False):
        graph = matrix(dtype, shape=shape, block=(16, 16, 7) if scaled else None, epilogue=scaled)
        options = dict(matrix_engine='sme', threads=4, task_rows=16, task_axis=axis,
                       output_layout='strided', workspace_reuse=True)
        if dtype == 'bf16': options['bf16_mode'] = 'sme-standard'
        if panel: options.update(pack_rhs=True, packing_order='panel-split')
        schedule = Schedule(**options)
        plan = partition(graph, schedule)
        programs = tuple(lower_sme(t.kernel, schedule.child_schedule(), self.target) for t in plan.tasks)
        stages = lower_preparation_stages(plan, programs, fuse_private=self.fuse_private)
        if self.fuse_private and all(shape):
            self.assertTrue(stages.plan.to_dict().get('local_preparations'))
        rng = np.random.default_rng(8109)
        arrays = {}
        for node in graph.inputs:
            # Integer-valued floats make the half/BF16 matrix accumulation exact.
            data = rng.integers(-3, 4, size=node.shape).astype(node.dtype.numpy_name)
            if node.attr('name') in ('sa', 'sb'): data = (data * .125 + .5).astype('f4')
            arrays[node.attr('name')] = data
        output_node = graph.outputs[0]
        out_shape = output_node.shape
        storage = np.full((out_shape[0], out_shape[1]*2), 77, dtype=output_node.dtype.numpy_name)
        output = storage[:, ::-2]
        size = stages.plan.to_dict()['workspace_bytes']
        backing = np.full(size + 128, 0xA5, dtype='u1')
        workspace = backing[64:64+size]
        keepalive, ids = [], []
        task_lists = []
        for stage_list in (stages.producers, stages.consumers):
            descriptors = []
            for stage in stage_list:
                task = plan.tasks[stage.task]
                inputs = task.bind(arrays)
                ordered = [inputs[n.attr('name')] for n in stage.program.kernel.inputs]
                outputs = [plan.output_view(output, task)]
                ins = (ctypes.c_void_p * len(ordered))(*(a.ctypes.data for a in ordered))
                outs = (ctypes.c_void_p * len(outputs))(*(a.ctypes.data for a in outputs))
                stride_values = [s // a.itemsize for a in ordered + outputs for s in a.strides]
                strides = (ctypes.c_int64 * len(stride_values))(*stride_values)
                digest, function = self.compile_stage(stage, backend)
                ids.append(digest)
                keepalive.extend((ordered, outputs, ins, outs, strides))
                descriptors.append(_Task(ctypes.cast(function, ctypes.c_void_p), ins, outs, strides, workspace.ctypes.data))
            task_lists.append((_Task * len(descriptors))(*descriptors))
        descriptors = (_Stage * 2)(*(_Stage(tasks, len(tasks), 0) for tasks in task_lists))
        # Replay the same descriptors with changed inputs and poisoned scratch.
        for policy in (0, 1, 2):
            for array in arrays.values(): array[...] = -array
            expected = graph.interpret(**arrays)[0]
            workspace.fill(0xCD)
            output.fill(77)
            for stage in descriptors: stage.policy = policy
            result = _Result()
            with self.pool._borrow():
                status = self.pool._handle.aks_pool_run_stages(self.pool._pointer, descriptors, 2, ctypes.byref(result))
            self.assertEqual(status, 0)
            self.assertEqual(result.completed, sum(len(t) for t in task_lists))
            np.testing.assert_allclose(output.astype('f4'), expected.astype('f4'), rtol=2e-5, atol=2e-5)
            np.testing.assert_array_equal(storage[:, ::2], 77)
            np.testing.assert_array_equal(backing[:64], 0xA5)
            np.testing.assert_array_equal(backing[-64:], 0xA5)
        record = dict(dtype=dtype, axis=axis, backend=backend, scaled=scaled, shape=shape, panel=panel,
                      fuse_private=self.fuse_private,
                      kernel=graph.to_dict(), schedule=schedule.to_dict(), stages=ids,
                      policies=['static', 'dynamic', 'caller'], plan=stages.plan.to_dict())
        self.records.append(record)
        (self.root / 'cases.json').write_text(json.dumps(self.records, indent=2))

    def test_packed_types_both_axes_and_backends(self):
        for dtype in ('f32', 'i8', 'f16'):
            for axis in (0, 1):
                for backend in ('c', 'llvm'):
                    with self.subTest(dtype=dtype, axis=axis, backend=backend):
                        self.check_case(dtype, axis, backend)

    def test_scales_and_panel_packing(self):
        for axis in (0, 1):
            for backend in ('c', 'llvm'):
                self.check_case('i8', axis, backend, scaled=True)
                self.check_case('f32', axis, backend, panel=True)

    def test_bfloat_supplement(self):
        for axis in (0, 1):
            for backend in ('c', 'llvm'):
                self.check_case('bf16', axis, backend)

    def test_empty_and_zero_reduction(self):
        for shape in ((0, 9, 7), (7, 0, 9), (7, 9, 0)):
            for backend in ('c', 'llvm'):
                self.check_case('i8', 0, backend, shape=shape)
