"""Numerical and descriptor guards for explicit relaxed neighborhoods."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, input_tensor
from aks.runtime import Compiler
from aks.target import Target


def expression(a,c,radius,m,n,star):
    result=None
    slot=0
    for x in range(2*radius+1):
        for y in range(2*radius+1):
            if star and x!=radius and y!=radius:
                continue
            value=c[slot]*a[y:y+m,x:x+n]
            result=value if result is None else result+value
            slot+=1
    return result


class WorkerResidencyTests(unittest.TestCase):
    def test_rank_three_source_keeps_existing_partition(self):
        from aks.auto_schedule import _balanced_panel_region
        region = _balanced_panel_region((256, 256), (8, 64, 1), 4,
                                        {(0, 0, 0), (0, 1, 0)}, 786432, 8)
        self.assertIsNone(region)

    def test_worker_strip_includes_halo(self):
        from aks.weighted_neighborhood import preferred_outer_product
        target = Target('aarch64-linux-gnu', features=('sve','sme','sme-f64f64','sme-fa64'),
                        sve_bits=512, sme_bits=512)
        m, n, radius = 192, 320, 2
        a = input_tensor('a', (m+2*radius,n+2*radius), 'f64')
        c = input_tensor('c', (9,), 'f64')
        graph = Kernel('weighted', expression(a,c,radius,m,n,True))
        footprint = 8*((8+2*radius)*(n+2*radius)+8*n)
        cache = (4*footprint + 2)//3
        with patch('aks.weighted_neighborhood.private_l2_bytes', return_value=cache):
            self.assertIsNone(preferred_outer_product(graph,target))
            self.assertEqual(preferred_outer_product(graph,target,workers=32).tile_order, 'row-major')
        with patch('aks.weighted_neighborhood.private_l2_bytes', return_value=cache-1):
            self.assertIsNone(preferred_outer_product(graph,target,workers=32))

    def test_adjacent_vectors_fit_in_a_private_panel(self):
        from aks.weighted_neighborhood import preferred_outer_product
        target = Target('aarch64-linux-gnu', features=('sve','sme','sme-f64f64','sme-fa64'),
                        sve_bits=512, sme_bits=512)
        m, n = 320, 384
        a = input_tensor('field', (m+2, n+2), 'f64')
        w = input_tensor('coeff', (9,), 'f64')
        graph = Kernel('weighted_panel', expression(a,w,1,m,n,False))
        strip_bytes = 8 * ((16+2)*(2*64+2) + 16*n)
        with patch('aks.weighted_neighborhood.private_l2_bytes', return_value=strip_bytes):
            self.assertEqual(preferred_outer_product(graph,target,workers=32).matrix_engine,'sme')
            self.assertIsNone(preferred_outer_product(graph,target))
        with patch('aks.weighted_neighborhood.private_l2_bytes', return_value=strip_bytes-1):
            self.assertIsNone(preferred_outer_product(graph,target,workers=32))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires allocated LX2')
class NativeWeightedNeighborhoodTests(unittest.TestCase):
    def test_rebased_column_halo_and_negative_strides(self):
        from aks.partition import partition
        from aks.pool import NativePool
        m, n, r = 96, 256, 2
        a = input_tensor('field', (m+2*r+2,n+2*r+2), 'f64')
        w = input_tensor('weights', (25,), 'f64')
        def operation(data, weights):
            return expression(data[1:,1:], weights, r, m, n, False)
        graph = Kernel('interior', operation(a,w))
        rng = np.random.default_rng(172)
        storage = rng.normal(size=a.shape)
        weights = rng.normal(size=w.shape)[::-1]
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'rect-halo')
        with NativePool(4,compiler=compiler) as pool:
            schedule = Schedule(matrix_engine='sme',tile=(8,64,1),math_mode='fast',
                                threads=4,task_shape=(24,128),task_policy='static')
            tasks = partition(graph,schedule).tasks
            self.assertEqual(len({task.kernel.digest for task in tasks}),1)
            for backend in ('llvm','c'):
                kernel = compiler.build(graph,backend=backend,target=pool.target,
                                        schedule=schedule,pool=pool)
                for data in (storage,storage[::-1,::-1]):
                    expected = operation(data,weights)
                    result = kernel(field=data, weights=weights)[0]
                    np.testing.assert_allclose(result,expected,rtol=2e-12,atol=2e-12)

    def test_short_rolling_support_with_exceptional_inputs(self):
        from aks.weighted_neighborhood import WeightedNeighborhoodLowerer
        m,n,r = 24,192,1
        a = input_tensor('field',(m+2*r,n+2*r),'f64')
        w = input_tensor('weights',(5,),'f64')
        graph = Kernel('translated_sum',expression(a,w,r,m,n,True))
        schedule = Schedule(matrix_engine='sme',tile=(8,64,1),math_mode='fast')
        rng = np.random.default_rng(188)
        data = rng.normal(size=a.shape)
        data[10,24] = np.nan
        data[19,150] = np.inf
        weights = rng.uniform(.25,1,size=5)
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'short-vertical')
        target = Target.host()
        self.assertTrue(WeightedNeighborhoodLowerer(graph,schedule,target).direct_ring)
        for backend in ('c','llvm'):
            executable = compiler.build(graph,backend=backend,target=target,schedule=schedule)
            for src in (data,data[::-1]):
                expected = expression(src,weights,r,m,n,True)
                actual = executable(field=src,weights=weights)[0]
                np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
                np.testing.assert_array_equal(np.isposinf(actual),np.isposinf(expected))
                np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-12)

    def test_rolling_column_panel_wider_than_cache_with_strided_rows(self):
        height, width = 32, 2048
        a = input_tensor('a', (height+2, width+2), 'f64')
        w = input_tensor('w', (9,), 'f64')
        graph = Kernel('translated', expression(a,w,1,height,width,False))
        rng = np.random.default_rng(318)
        data = rng.normal(size=a.shape)
        data[15, 160] = np.nan
        # The last input row contributes while the final output rows are drained.
        data[-1, 17] = np.nan
        data[0, -9] = np.nan
        weights = rng.normal(size=9)
        schedule = Schedule(matrix_engine='sme', tile=(8,64,1), math_mode='fast')
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'column-panel')
        for backend in ('c','llvm'):
            exe = compiler.build(graph, backend=backend, schedule=schedule, target=Target.host())
            for source in (data,data[::-1]):
                expected = expression(source,weights,1,height,width,False)
                actual = exe(a=source,w=weights)[0]
                np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
                np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)

    def test_mixed_ring_stride_and_exceptional_values(self):
        height, width = 40, 96
        offsets = [(y, 2) for y in range(7)] + [(3, x) for x in (0, 1, 3, 4)]
        a = input_tensor('a',(height+6,width+4),'f64')
        w = input_tensor('w',(len(offsets),),'f64')
        def apply(src, weights):
            terms = [weights[i] * src[dy:dy+height,dx:dx+width]
                     for i,(dy,dx) in enumerate(offsets)]
            value = terms[0]
            for term in terms[1:]:
                value = value + term
            return value
        graph = Kernel('asymmetric_filter',apply(a,w))
        random = np.random.default_rng(41)
        data = random.normal(size=a.shape)
        data[13, 37] = np.nan
        weights = random.normal(size=len(offsets))
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'mixed-ring')
        schedule = Schedule(matrix_engine='sme',tile=(8,32,1),math_mode='fast',output_layout='strided')
        for backend in ('c','llvm'):
            exe = compiler.build(graph, backend=backend, schedule=schedule, target=Target.host())
            for src in (data, data[::-1]):
                storage = np.full((height,width+2),937.)
                dst = storage[:,1:-1]
                exe.prepare(a=src,w=weights,outputs=(dst,))()
                expected = apply(src,weights)
                np.testing.assert_array_equal(np.isnan(dst),np.isnan(expected))
                np.testing.assert_allclose(dst,expected,rtol=1e-12,atol=1e-12)
                self.assertTrue(np.all(storage[:,[0,-1]] == 937.))

    def test_cached_mixed_band_with_partial_vertical_occupancy(self):
        # Four asymmetric offsets share one output row with a vertical band.
        height, width = 40, 640
        offsets = [(y, 2) for y in range(5)] + [(1, x) for x in (0, 1, 4, 6)]
        a = input_tensor('a', (height + 4, width + 6), 'f64')
        c = input_tensor('c', (len(offsets),), 'f64')

        def apply(source, weights):
            terms = [source[y:y+height, x:x+width] * weights[i]
                     for i, (y, x) in enumerate(offsets)]
            return sum(terms[1:], terms[0])

        graph = Kernel('offset_sum', apply(a, c))
        schedule = Schedule(matrix_engine='sme', tile=(8,64,1), math_mode='fast',
                            output_layout='strided')
        from aks.weighted_neighborhood import WeightedNeighborhoodLowerer
        target = Target.host()
        self.assertTrue(WeightedNeighborhoodLowerer(graph,schedule,target).direct_ring)
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'cached-mixed-band')
        rng = np.random.default_rng(725)
        data = rng.normal(size=a.shape)
        data[17, 191] = np.nan
        weights = rng.normal(size=c.shape)
        for backend in ('c','llvm'):
            exe = compiler.build(graph, backend=backend, target=target, schedule=schedule)
            for source in (data, data[::-1], data[:,::-1]):
                storage = np.full((height,width+2), 37.)
                dst = storage[:,1:-1]
                exe.prepare(a=source,c=weights,outputs=(dst,))()
                expected = apply(source, weights)
                np.testing.assert_allclose(dst, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
                self.assertTrue(np.all(storage[:,[0,-1]] == 37.))

    def test_split_sparse_subtotal_preserves_nan_footprint(self):
        height, width = 40, 96
        offsets = [(y, 3) for y in range(7)] + [(3, x) for x in (0, 1, 2, 4, 5, 7)]
        a = input_tensor('a', (height + 6, width + 7), 'f64')
        w = input_tensor('w', (len(offsets),), 'f64')
        def apply(src, weights):
            terms = [weights[i] * src[y:y+height, x:x+width]
                     for i, (y, x) in enumerate(offsets)]
            return sum(terms[1:], terms[0])
        graph = Kernel('translated_sum', apply(a, w))
        rng = np.random.default_rng(79)
        data = rng.normal(size=a.shape)
        data[18, 49] = np.nan
        weights = rng.normal(size=len(offsets))
        schedule = Schedule(matrix_engine='sme', tile=(8, 32, 1), math_mode='fast')
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'sparse-subtotal')
        for backend in ('c', 'llvm'):
            executable = compiler.build(graph, backend=backend, schedule=schedule, target=Target.host())
            actual = executable(a=data, w=weights)[0]
            expected = apply(data, weights)
            np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_jit_mixed_bands(self):
        from aks import jit
        def cross(a, w):
            return (w[0]*a[2:-2,:-4] + w[1]*a[2:-2,1:-3] + w[2]*a[2:-2,2:-2]
                    + w[3]*a[2:-2,3:-1] + w[4]*a[2:-2,4:] + w[5]*a[:-4,2:-2]
                    + w[6]*a[1:-3,2:-2] + w[7]*a[3:-1,2:-2] + w[8]*a[4:,2:-2])
        rng = np.random.default_rng(731)
        source = rng.normal(size=(100,132))
        weights = rng.normal(size=9)
        schedule = Schedule(matrix_engine='sme',tile=(8,64,1),math_mode='fast')
        with jit(cross,backend='llvm',schedule=schedule) as fn:
            for data in (source, source[::-1,::-1]):
                result = fn(data,weights)
                np.testing.assert_allclose(result,cross(data,weights),rtol=2e-13,atol=2e-13)

    def test_heat_expression_with_implicit_coefficients(self):
        a=input_tensor('a',(66,66),'f64')
        def expression(v):
            return (v[:-2,1:-1]+v[2:,1:-1]+v[1:-1,:-2]+v[1:-1,2:]
                    -v[1:-1,1:-1]*4.0)
        kernel=Kernel('heat',expression(a))
        data=np.random.default_rng(801).normal(size=a.shape)
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'weighted-heat')
        for backend in ('llvm','c'):
            schedule=Schedule(matrix_engine='sme',tile=(8,64,1),math_mode='fast')
            binary=compiler.build(kernel,backend=backend,target=Target.host(),schedule=schedule)
            np.testing.assert_allclose(binary(a=data)[0],expression(data),rtol=1e-13,atol=1e-13)

    def test_parallel_halos_and_shared_child(self):
        from aks.pool import NativePool
        from aks.partition import partition
        m,n,radius=128,64,2
        a=input_tensor('a',(m+2*radius,n+2*radius),'f64')
        c=input_tensor('c',(25,),'f64')
        kernel=Kernel('halo',expression(a,c,radius,m,n,False))
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'weighted-parallel')
        rng=np.random.default_rng(917)
        data=rng.normal(size=a.shape); weights=rng.normal(size=c.shape)
        reference=expression(data,weights,radius,m,n,False)
        for workers in (2,4):
            with NativePool(workers,compiler=compiler) as pool:
                for backend in ('llvm','c'):
                    schedule=Schedule(matrix_engine='sme',tile=(8,64,1),math_mode='fast',threads=workers)
                    plan=partition(kernel,schedule)
                    self.assertEqual(len({task.kernel.digest for task in plan.tasks}),1)
                    self.assertEqual(len(plan.tasks),workers)
                    binary=compiler.build(kernel,backend=backend,target=pool.target,schedule=schedule,pool=pool)
                    output=binary(a=data,c=weights)[0]
                    np.testing.assert_allclose(output,reference,rtol=2e-13,atol=2e-13)

    def test_explicit_arithmetic_and_tile_contracts(self):
        from aks.weighted_neighborhood import WeightedNeighborhoodLowerer
        a=input_tensor('a',(18,66),'f64')
        c=input_tensor('c',(9,),'f64')
        kernel=Kernel('contract',expression(a,c,1,16,64,False))
        target=Target.host()
        for schedule in (Schedule(matrix_engine='sme',tile=(8,64,1)),
                         Schedule(matrix_engine='sme',tile=(8,65,1),math_mode='fast')):
            with self.assertRaises(NotImplementedError):
                WeightedNeighborhoodLowerer(kernel,schedule,target)

    def test_fresh_weights_layout_fallback_and_error_bound(self):
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'weighted-neighborhood')
        target=Target.host()
        rng=np.random.default_rng(163)
        for radius in (1,2,3):
            for star in (False,True):
                m,n=16,64
                count=4*radius+1 if star else (2*radius+1)**2
                shape=(m+2*radius,n+2*radius)
                a=input_tensor('a',shape,'f64')
                c=input_tensor('c',(count,),'f64')
                kernel=Kernel('weighted',expression(a,c,radius,m,n,star))
                schedule=Schedule(matrix_engine='sme',tile=(8,64,1),math_mode='fast',output_layout='strided')
                for backend in ('llvm','c'):
                    with patch('aks.weighted_neighborhood.private_l2_bytes',lambda target:64):
                        binary=compiler.build(kernel,backend=backend,target=target,schedule=schedule)
                    self.assertIn('sme-f64f64',binary.metadata['metadata']['target']['features'])
                    for layout in ('plain','step','reverse','transpose'):
                        for repeat in range(2):
                            if layout=='plain':
                                data=rng.normal(size=shape)
                            elif layout=='step':
                                data=rng.normal(size=(shape[0],shape[1]*2))[:,::2]
                            elif layout=='reverse':
                                data=rng.normal(size=shape)[::-1,::-1]
                            else:
                                data=rng.normal(size=shape[::-1]).T
                            weights=rng.normal(size=count)
                            if repeat: weights[::2]*=-100
                            storage=np.full((m,n*2+2),12345.)
                            output=storage[:,1:n+1] if layout=='plain' else storage[:,1:2*n+1:2]
                            binary.prepare(a=data,c=weights,outputs=(output,))()
                            reference=expression(data.astype(np.longdouble),weights.astype(np.longdouble),radius,m,n,star)
                            magnitude=expression(abs(data).astype(np.longdouble),abs(weights).astype(np.longdouble),radius,m,n,star)
                            error=abs(output.astype(np.longdouble)-reference)
                            bound=32*np.finfo('f8').eps*magnitude+np.finfo('f8').tiny
                            self.assertTrue(np.all(error<=bound),(radius,star,backend,layout,float(np.max(error))))
                            self.assertTrue(np.all(storage[:,0]==12345.))
                            self.assertTrue(np.all(storage[:,-1]==12345.))
                            if layout!='plain': self.assertTrue(np.all(storage[:,::2]==12345.))


if __name__=='__main__': unittest.main()
