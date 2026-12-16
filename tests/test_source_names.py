import unittest
import os
import subprocess
import sys
from aks.source_names import equivalent_guard_names as equivalent

class SourceNameTests(unittest.TestCase):
    def test_only_consistent_reserved_identifier_renaming(self):
        source='int loop_guard_3 = 1; int loop_guard_7 = loop_guard_3 + 2;'
        self.assertTrue(equivalent(source,'int loop_guard_8 = 1; int loop_guard_2 = loop_guard_8 + 2;'))
        for changed in (
            'int loop_guard_8 = 1; int loop_guard_2 = loop_guard_2 + 2;',
            'int loop_guard_8 = 1; int loop_guard_2 = loop_guard_8 + 3;',
            'int loop_guard_8 = 1; int other = loop_guard_8 + 2;',
            'int loop_guard_8 = 1; int loop_guard_8 = loop_guard_8 + 2;',
        ): self.assertFalse(equivalent(source,changed))

    def test_guarded_sources_are_stable_across_hash_seeds(self):
        script = '''
import hashlib
from test_fp32_stream_policy import graph, lower, TARGET, stage_sources, offline_compiler
kernel, schedule, grid = graph(97, 32, 36)
for enabled in (False, True):
    plan = lower(kernel, schedule, TARGET, grid, domain_workers=2,
                 _fp32_stream_policy=enabled)
    for backend in ('c', 'llvm'):
        sources = tuple(stage_sources(plan, offline_compiler(), backend, TARGET))
        print(hashlib.sha256(repr(sources).encode()).hexdigest())
'''
        outputs = [subprocess.check_output(
            [sys.executable, '-c', script],
            env={**os.environ, 'PYTHONHASHSEED': str(seed)}, text=True)
            for seed in (1, 2)]
        self.assertEqual(outputs[0], outputs[1])
