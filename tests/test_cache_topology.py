from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from aks.topology import Cpu, CpuCache, CpuTopology, _cache_size


class CacheTopologyTests(unittest.TestCase):
    def fixture(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        fields = dict(level='2', type='Unified', shared_cpu_list='0-3', size='1M',
                      coherency_line_size='64', number_of_sets='1024', ways_of_associativity='16', physical_line_partition='1')
        for cpu in (0, 2):
            folder = root / f'cpu{cpu}/cache/index2'
            folder.mkdir(parents=True)
            for key, value in fields.items(): (folder / key).write_text(value)
        return root, CpuTopology((Cpu(0,0,0,0), Cpu(2,0,0,2)))

    def test_shared_cache_deduplicates_without_expanding_affinity(self):
        root, topology = self.fixture()
        original = topology.to_dict()
        caches = topology.cache_hierarchy(sysfs=root)
        self.assertEqual(len(caches), 1)
        self.assertEqual(caches[0].shared_cpus, (0,1,2,3))
        self.assertEqual(caches[0].size_bytes, 1048576)
        self.assertTrue(caches[0].to_dict()['geometry_consistent'])
        self.assertEqual(topology.to_dict(), original)

    def test_unknown_geometry_is_not_fully_associative(self):
        root, topology = self.fixture()
        for cpu in (0,2):
            folder = root / f'cpu{cpu}/cache/index2'
            (folder / 'ways_of_associativity').write_text('0')
            (folder / 'number_of_sets').unlink()
        cache = topology.cache_hierarchy(sysfs=root)[0]
        self.assertIsNone(cache.ways)
        self.assertIsNone(cache.sets)
        self.assertIsNone(cache.to_dict()['geometry_consistent'])

    def test_inconsistent_or_missing_reports(self):
        root, topology = self.fixture()
        (root / 'cpu2/cache/index2/size').write_text('2M')
        with self.assertRaisesRegex(ValueError, 'inconsistent'): topology.cache_hierarchy(sysfs=root)
        with self.assertRaisesRegex(RuntimeError, 'unavailable'):
            CpuTopology((Cpu(9,0,0,9),)).cache_hierarchy(sysfs=root)
        (root / 'cpu2/cache/index2/shared_cpu_list').write_text('0-1')
        with self.assertRaisesRegex(ValueError, 'not included'): topology.cache_hierarchy(sysfs=root)

    def test_units_validation_and_mismatched_geometry(self):
        for value, expected in (('32K',32768),('1M',1048576),('1G',1073741824),('64',64),('0K',None)):
            self.assertEqual(_cache_size(value),expected)
        for value in ('1KB','-1','NaN','1.5M'):
            with self.assertRaises(ValueError):_cache_size(value)
        cache = CpuCache(1,'Data',(0,),32768,64,128,4,1)
        self.assertTrue(cache.to_dict()['geometry_consistent'])
        self.assertFalse(replace(cache,size_bytes=65536).to_dict()['geometry_consistent'])
        for args in (dict(ways=0),dict(level=True),dict(kind='Other'),dict(shared_cpus=(0,0))):
            with self.assertRaises(ValueError):replace(cache,**args)


if __name__ == '__main__':unittest.main()
