"""Static edge peeling preserves lexicographic coverage without padding."""
import itertools
import unittest

from aks.lowering import Value
from aks.packing_tiles import rectangular_tiles, static_tiles


class IntegerBuilder:
    def __init__(self):
        self.count = 0

    def value(self, dtype):
        self.count += 1
        return Value('probe' + str(self.count), dtype)

    def const(self, body, value):
        return value

    def binary(self, body, op, left, right):
        return (op, left, right)


class StaticTilesTests(unittest.TestCase):
    def test_rectangular_order_extents_and_origins(self):
        for grain in ((4,8),(16,4),(3,5,7)):
            for shape in (grain,tuple(2*g+1 for g in grain),tuple(g-1 for g in grain),
                          (0,)+grain[1:]):
                for order in itertools.permutations(range(len(shape))):
                    for origins in (None,tuple(7+i for i in range(len(shape)))):
                        body,tiles = [],[]
                        rectangular_tiles(IntegerBuilder(),shape,grain,order,body,
                            lambda dest,starts,sizes: dest.append((starts,sizes)),origins)

                        def value(v, env):
                            if isinstance(v,tuple):
                                left,right = value(v[1],env),value(v[2],env)
                                self.assertIn(v[0],('mul','add'))
                                return left*right if v[0]=='mul' else left+right
                            return env.get(v,v)

                        def walk(block, env):
                            for item in block:
                                if isinstance(item,tuple):
                                    starts,sizes = item
                                    tiles.append((tuple(value(starts[i],env) for i in range(len(shape))),
                                                  tuple(sizes[i] for i in range(len(shape)))))
                                else:
                                    for index in range(item.attrs['extent']):
                                        walk(item.body,{**env,item.attrs['iv']:index})

                        walk(body,{})
                        expected = []
                        for values in itertools.product(*(range(0,shape[i],grain[i]) for i in order)):
                            starts = dict(zip(order,values))
                            expected.append((tuple(starts[i]+(origins[i] if origins else 0) for i in range(len(shape))),
                                             tuple(min(grain[i],shape[i]-starts[i]) for i in range(len(shape)))))
                        self.assertEqual(tiles,expected)

    def test_exact_order_and_extents(self):
        for grain in (4, 8, 16, 64):
            for shape in ((0, 3), (1, 1), (grain - 1, grain + 1),
                          (2 * grain, 3 * grain), (2 * grain + 1, 3 * grain - 1),
                          (grain + 1,), (2, grain + 1, 3)):
                body, tiles = [], []
                static_tiles(IntegerBuilder(), shape, grain, body,
                             lambda dest, starts, extents: dest.append((starts, extents)))

                def value(v, env):
                    if isinstance(v, tuple):
                        self.assertEqual(v[0], 'mul')
                        return value(v[1], env) * value(v[2], env)
                    return env.get(v, v)

                def walk(block, env):
                    for item in block:
                        if isinstance(item, tuple):
                            starts, extents = item
                            tiles.append((tuple(value(v, env) for v in starts), extents))
                        else:
                            for i in range(item.attrs['extent']):
                                walk(item.body, {**env, item.attrs['iv']: i})

                walk(body, {})
                expected = [(starts, tuple(min(grain, n - start) for start, n in zip(starts, shape)))
                            for starts in itertools.product(*(range(0, n, grain) for n in shape))]
                self.assertEqual(tiles, expected)


if __name__ == '__main__':
    unittest.main()
