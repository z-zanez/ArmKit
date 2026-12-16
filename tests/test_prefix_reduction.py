import os
import unittest

from aks import Kernel, input_tensor, select
from aks.arm import lower_sve
from aks.compiler_pipeline import plan_source
from aks.vector_phases import walk
from test_auto_schedule import TARGET, offline_compiler


class PrefixReductionTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires LX2')
    def test_first_hit_and_tail_replay(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.target import Target
        compiler = Compiler()
        lanes = Target.host().sve_bits // 32
        for n in (lanes * 4, lanes * 4 + 3):
            x, y = (input_tensor(name, (n,), 'i32') for name in ('x', 'y'))
            for inclusive in (False, True):
                hits = x.eq(7).cast('i32').cumsum(0, exclusive=inclusive)
                kernel = Kernel('prefix', select(hits.eq(0), x * y, 0).sum(0))
                for backend in ('c', 'llvm'):
                    schedule, stages = plan_source(kernel, compiler, Target.host(), backend, None)
                    self.assertIsNone(stages)
                    exe = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                    a = np.full(n, -11, 'i4')
                    b = np.arange(n, dtype='i4')[::-1]
                    out = np.empty((), 'i4')
                    run = exe.prepare(x=a, y=b, outputs=(out,), workspace=np.empty(0, 'u1'))
                    for end in (0, 1, lanes-1, lanes, n-1, n):
                        a.fill(-11)
                        a[end::lanes] = 7
                        run()
                        self.assertEqual(out.item(), (a*b)[:end+int(inclusive)].sum())

    def test_terminal_mask_and_accumulator(self):
        for shape in ((31,), (3, 17)):
            x, y = (input_tensor(name, shape, 'i32') for name in ('x', 'y'))
            for exclusive in (True, False):
                count = (x < 7).cast('i32').cumsum(-1, exclusive=exclusive)
                value = x * y if exclusive else x + y
                term = select(count.eq(0), value, 0) if exclusive else select(count.ne(0), 0, value)
                kernel = Kernel('until', term.sum(-1, keepdims=True))
                for backend in ('c', 'llvm'):
                    compiler = offline_compiler()
                    sched, stages = plan_source(kernel, compiler, TARGET, backend, None,
                                                allow_host_queries=False)
                    self.assertIsNone(stages)
                    source, _, md = compiler._source(kernel, backend, sched, TARGET)
                    self.assertEqual(md['workspace_bytes'], 0)
                    self.assertIn('brka' if exclusive else 'brkb', source)
                    self.assertIn('mla' if exclusive else ('svadd_s32_m' if backend == 'c'
                                                          else 'sve.add.nxv4i32'), source)

    def test_declines_counts_with_distinct_semantics(self):
        x = input_tensor('x', (33,), 'i32')
        flag = (x < 2).cast('i32')
        count = flag.cumsum(0)
        for summed in (select(count.eq(0), x + count, 0),
                       select(flag.cumsum(0, reverse=True).eq(0), x, 0),
                       select(x.cumsum(0).eq(0), x, 0),
                       select(count.eq(0), x, 2),
                       select(count.eq(1), x, 0)):
            kernel = Kernel('other', summed.sum(0))
            sched, _ = plan_source(kernel, offline_compiler(), TARGET, 'c', None,
                                   allow_host_queries=False)
            program = lower_sve(kernel, sched, TARGET)
            self.assertFalse(any(ins.op == 'arm_prefix_until' for ins in walk(program.body)))
