"""Private gathers may follow their branch predicate; shared readers may not."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, gather, input_tensor, select
from aks.select_math import branch_plans
from aks.select_group import plans
from aks.transforms import common_subexpressions


def graph(width, grouped=False, shared=False):
    x = input_tensor('x', (97,))
    index = input_tensor('index', (width,), 'i32')
    mask = input_tensor('mask', (width,), 'bool')
    fallback = input_tensor('fallback', (width,))
    fetched = gather(x, index, other=.25)
    outputs = [select(mask, (fetched.abs() + .25) ** 1.25, fallback)]
    if grouped:
        outputs.append(select(mask, (fetched.abs() + .5) ** 1.5, fallback * 2))
    if shared:
        outputs.append(fetched + 1)
    return common_subexpressions(Kernel('private_frontier', tuple(outputs)))


class FrontierTests(unittest.TestCase):
    def test_private_and_observed_gather_boundaries(self):
        for shared in (False, True):
            kernel = graph(33, shared=shared)
            selected = next(iter(branch_plans(kernel).values()))[0]
            self.assertEqual(any(n.op == 'gather' for n in selected[1]), shared)

    def test_group_shared_only_within_guard(self):
        for shared in (False, True):
            kernel = graph(33, grouped=True, shared=shared)
            selected = next(iter(plans(kernel).values()))[1]
            self.assertEqual(any(n.op == 'gather' for n in selected[3]), shared)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeFrontierTests(unittest.TestCase):
    def test_gathers_masks_replay_and_external_observers(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'private-frontier')
        for width in (17, 33, 65):
            for grouped, shared in ((False, False), (True, False), (True, True)):
                kernel = graph(width, grouped, shared)
                for backend in ('c', 'llvm'):
                    schedule = Schedule(**compiler.plan(kernel, backend=backend)['schedule'])
                    with patch('aks.select_math.lower', return_value=None), \
                            patch('aks.select_group.lower', return_value=None):
                        old = compiler.build(kernel, backend=backend, schedule=schedule)
                    new = compiler.build(kernel, backend=backend, schedule=schedule)
                    data = np.linspace(-2, 2, 97, dtype='f4')
                    data[:6] = [0, -0., np.inf, -np.inf, np.nan, .125]
                    owners = dict(x=guarded_copy(data[::-1]),
                        index=guarded_copy(np.resize(np.array([-1, 0, 1, 95, 96, 97, 80], 'i4'), width)),
                        mask=guarded_copy(np.zeros(width, dtype=bool)),
                        fallback=guarded_copy(np.linspace(-1, 1, width, dtype='f4')))
                    arrays = {name: value.array for name, value in owners.items()}
                    outputs = [guarded_empty((width,), 'f4') for _ in kernel.outputs]
                    work = guarded_empty((new.workspace_bytes,), 'u1')
                    call = new.prepare(**arrays, outputs=tuple(o.array for o in outputs), workspace=work.array)
                    for mode in ('none', 'all', 'mixed', 'single', 'none'):
                        arrays['mask'].fill(mode in {'all', 'mixed'})
                        if mode == 'mixed':
                            arrays['mask'][::2] = False
                        if mode == 'single':
                            arrays['mask'][-1] = True
                        expected = old(**arrays)
                        call()
                        for output, wanted in zip(outputs, expected):
                            np.testing.assert_array_equal(np.isnan(output.array), np.isnan(wanted))
                            finite = ~np.isnan(wanted)
                            np.testing.assert_array_equal(output.array[finite].view('u4'), wanted[finite].view('u4'))
                        for owner in (*owners.values(), *outputs, work):
                            owner.check()
