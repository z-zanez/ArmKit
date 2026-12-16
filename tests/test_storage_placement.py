"""Interference-based compaction: independent legality and native replay checks."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.lowering import lower
from aks.storage_placement import compact_offsets
from test_workspace_reuse import check_plan


def old_placement():
    return patch('aks.storage_placement.compact_offsets', side_effect=lambda s,a,o,**kw:o)


def graph(seed, shape=(5, 67), dtype='f32'):
    rng = random.Random(seed)
    nodes = [input_tensor('x', shape, dtype)]
    for _ in range(12):
        node = nodes[rng.randrange(len(nodes))]
        if rng.randrange(3):
            node = node.cumsum(rng.randrange(2)) * .125
        else:
            node = node.sum(rng.randrange(2), keepdims=True)
        if rng.randrange(2):
            other = nodes[rng.randrange(len(nodes))] * .25
            if node.dtype != other.dtype:
                node,other = node.cast('f32'),other.cast('f32')
            node = node + other
        nodes.append(node)
    return Kernel('storage_placement_' + str(seed) + '_' + dtype, (nodes[-1], nodes[-2], nodes[-3]))


def schedule_for(engine):
    return (Schedule(workspace_reuse=True, output_layout='strided') if engine == 'scalar' else
            Schedule(matrix_engine='sve', tile=(1,32,1), workspace_reuse=True, output_layout='strided'))


class StoragePlacementTests(unittest.TestCase):
    def test_mixed_storage_fixture_has_explicit_promotions(self):
        target = Target('aarch64-linux-gnu',features=('sve','sve2'),sve_bits=512)
        x = np.linspace(-.02,.02,5*67,dtype='f2').reshape(5,67)
        for seed,engine in ((7,'sve'),(43,'scalar')):
            kernel = graph(seed,dtype='f16')
            kernel.interpret(x=x)
            program = (lower(kernel,schedule_for(engine)) if engine=='scalar' else
                       lower_sve(kernel,schedule_for(engine),target))
            check_plan(self,program.workspace_plan)

    def test_random_interference_preserves_constraints(self):
        rng = random.Random(4831)
        for _ in range(500):
            count = rng.randrange(1,30)
            sizes = {i:64*rng.randrange(9) for i in range(count)}
            adjacent = {i:set() for i in sizes}
            for i in sizes:
                for j in range(i):
                    if rng.randrange(4) == 0:
                        adjacent[i].add(j)
                        adjacent[j].add(i)
            original, end = {}, 0
            for i,size in sizes.items():
                original[i],end = end,end+size
            fixed = {i for i in sizes if rng.randrange(5)==0}
            actual = compact_offsets(sizes,adjacent,original,fixed=fixed)
            self.assertEqual(actual,compact_offsets(sizes,adjacent,original,fixed=fixed))
            self.assertLessEqual(max((actual[i]+s for i,s in sizes.items() if s),default=0),end)
            for i in sizes:
                self.assertEqual(actual[i]%64,0)
                if i in fixed or not sizes[i]: self.assertEqual(actual[i],original[i])
                for j in adjacent[i]:
                    if sizes[i] and sizes[j]:
                        self.assertTrue(actual[i]+sizes[i]<=actual[j] or actual[j]+sizes[j]<=actual[i])

    def test_bounds_ties_and_fixed_offsets(self):
        sizes = {i:64 for i in range(130)}
        adjacent = {i:set() for i in sizes}
        original = {i:i*64 for i in sizes}
        self.assertIs(compact_offsets(sizes,adjacent,original),original)
        sizes = {i:64 for i in range(4)}
        adjacent = {i:set(sizes)-{i} for i in sizes}
        original = {i:i*64 for i in sizes}
        self.assertIs(compact_offsets(sizes,adjacent,original),original)
        self.assertIs(compact_offsets(sizes,adjacent,original,fixed=sizes),original)
        self.assertEqual(original,{i:i*64 for i in sizes})

    def test_dsl_programs_preserve_work_and_lower_capacity(self):
        from aks.arm_codegen import VectorLLVMEmitter
        from aks.codegen import LLVMEmitter
        import llvmlite.binding as llvm
        target = Target('aarch64-linux-gnu',features=('sve','sve2'),sve_bits=512)
        improvements = []
        for seed in (3,7,27,43,103,107,127,143):
            for engine in ('scalar','sve'):
                kernel = graph(seed)
                emit = lambda: (lower(kernel,schedule_for(engine)) if engine == 'scalar' else
                                lower_sve(kernel,schedule_for(engine),target))
                with old_placement(): old = emit()
                new = emit()
                check_plan(self,new.workspace_plan)
                self.assertEqual(old.workspace_plan['interference'],new.workspace_plan['interference'])
                self.assertLessEqual(new.workspace_bytes,old.workspace_bytes)
                self.assertEqual([(r['base'],r['size'],r['pinned']) for r in old.workspace_plan['allocations']],
                                 [(r['base'],r['size'],r['pinned']) for r in new.workspace_plan['allocations']])
                if new.workspace_bytes<old.workspace_bytes: improvements.append((seed,engine))
                llvm.parse_assembly((LLVMEmitter() if engine=='scalar' else VectorLLVMEmitter()).emit(new)).verify()
        self.assertIn((7,'sve'),improvements)
        self.assertIn((43,'scalar'),improvements)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm execution required')
class NativeStoragePlacementTests(unittest.TestCase):
    def test_replay_guards_types_and_exports(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ.get('AKS_STORAGE_BACKEND','llvm')
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'storage-placement'
        root.mkdir(parents=True,exist_ok=True)
        compiler = Compiler(cache_dir=root/'cache')
        records = []
        cases = [(s,e,'f32') for s in (3,7,27,43,103,107,127,143) for e in ('scalar','sve')]
        cases += [(7,'sve','f16'),(43,'scalar','f16')]
        for seed,engine,dtype in cases:
            shape = (5,67)
            kernel = graph(seed,shape,dtype)
            executables = []
            for old in (True,False):
                with old_placement() if old else nullcontext():
                    executables.append(compiler.build(kernel,backend=backend,schedule=schedule_for(engine)))
            self.assertLessEqual(executables[1].workspace_bytes,executables[0].workspace_bytes)
            bundle = root/f'export-{seed}-{engine}-{dtype}'
            export_bundle(executables[1],bundle)
            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                loaded = OperatorBundle(bundle).load()
            executables.append(loaded)
            for layout in ('C','F','negative'):
                data = np.linspace(-.02,.02,np.prod(shape),dtype='f4' if dtype=='f32' else 'f2').reshape(shape)
                x = np.asfortranarray(data) if layout=='F' else data[:,::-1] if layout=='negative' else data
                expected = kernel.interpret(x=x)
                guards, calls = [],[]
                for executable in executables:
                    workspace = guarded_empty((executable.workspace_bytes,),np.uint8)
                    guards.append(workspace)
                    outputs = []
                    for ref in expected:
                        out = guarded_empty(ref.shape,ref.dtype)
                        outputs.append(out.array[:,::-1])
                        guards.append(out)
                    calls.append(executable.prepare(x=x,outputs=tuple(outputs),workspace=workspace.array))
                for replay in range(2):
                    if replay: x *= .5
                    reference = kernel.interpret(x=x)
                    actual = [tuple(a.copy() for a in call()) for call in calls]
                    for old,new,reloaded,ref in zip(*actual,reference):
                        np.testing.assert_array_equal(old,new)
                        np.testing.assert_array_equal(old,reloaded)
                        np.testing.assert_allclose(new,ref,rtol=.005 if dtype=='f16' else 8e-5,atol=2e-5)
                    for guard in guards: guard.check()
                records.append(dict(seed=seed,engine=engine,dtype=dtype,layout=layout,backend=backend,
                    workspace_bytes=[e.workspace_bytes for e in executables[:2]],
                    binaries=[dict(path=str(e.library),sha256=e.metadata['library_sha256']) for e in executables[:2]]))
                (root/'partial.json').write_text(json.dumps(records,indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')
