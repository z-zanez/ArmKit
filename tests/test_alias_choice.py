"""Exact-view guards preserve stride-only bundles and select only on prepare."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np
from aks import Kernel, input_tensor
from aks.alias_choice import AliasChoice, parse_selector, selector_headers
from aks.plan_choice import StrideChoice


class AliasChoiceTests(unittest.TestCase):
    def test_roundtrip_and_exact_view(self):
        choice = AliasChoice(StrideChoice((1, 0), (((0, 1),),)), 0, 0)
        self.assertEqual(choice, parse_selector(json.loads(json.dumps(choice.to_dict()))))
        self.assertEqual(selector_headers(choice), ('plan_choice.h', 'alias_choice.h'))
        x = np.arange(17, dtype='f4')
        a = np.array(.5, dtype='f4')
        for out, expected in ((x, 0), (x.view(), 0), (x.copy(), 1), (x[::-1], 1),
                              (x.view('i4'), 1), (x[:-1], 1)):
            self.assertEqual(choice.select((1,), inputs=(x, a), outputs=(out,)), expected)
        for step in (-1, 2):
            view = x[::step]
            self.assertEqual(choice.select((step,), inputs=(view, a), outputs=(view,)), 1)
        self.assertNotEqual(choice.digest, choice.strides.digest)
        self.assertEqual(len(choice.digest), 64)
        self.assertEqual(parse_selector(choice.strides.to_dict()), choice.strides)
        self.assertEqual(selector_headers(choice.strides), ('plan_choice.h',))

    def test_reject_malformed_metadata(self):
        good = AliasChoice(StrideChoice((1,), (((0, 1),),)), 0, 0)
        for update in ({'version': True}, {'version': 2}, {'input_index': True},
                       {'input_index': -1}, {'input_index': 1}, {'output_index': True},
                       {'output_index': 64}, {'output_index': -1}, {'extra': 1},
                       {'strides': {}}, {'format': 'unknown'}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                parse_selector(dict(good.to_dict(), **update))
        with self.assertRaises(TypeError): AliasChoice({}, 0, 0)
        for name in ('', 'a-b', 'a;bad'):
            with self.assertRaises(ValueError): good.emit_c(name)
        with self.assertRaises(ValueError): good.select((1,), inputs=(), outputs=())

    def test_kernel_contract(self):
        x, a = input_tensor('x', (17,)), input_tensor('a', ())
        kernel = Kernel('alias', x*a)
        choice = AliasChoice(StrideChoice((1, 0), (((0, 1),),)), 0, 0)
        choice.validate_kernel(kernel)
        with self.assertRaises(ValueError): AliasChoice(choice.strides, 1, 0).validate_kernel(kernel)
        with self.assertRaises(ValueError): AliasChoice(choice.strides, 0, 1).validate_kernel(kernel)
        with self.assertRaises(ValueError): choice.validate_kernel(Kernel('sum', x.sum(axis=0)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires allocated LX2')
class NativeAliasSelectorTests(unittest.TestCase):
    def test_c_cpp_parity(self):
        from aks.runtime import Compiler
        import aks.alias_choice
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'alias-selector'
        root.mkdir(parents=True)
        compiler = Compiler(cache_dir=root / 'cache')
        choice = AliasChoice(StrideChoice((1, 0), (((0, 1),), ((0, 2),))), 0, 0)
        source = choice.emit_c('fixture') + '''
#ifdef __cplusplus
extern "C"
#endif
int select_view(int64_t stride, int alias, uint32_t mode, uint32_t *out) {
    aks_alias_choice spec = fixture;
    aks_stride_choice inner = *spec.strides;
    aks_stride_term terms[2] = {{0,1},{0,2}};
    inner.terms = terms;
    spec.strides = &inner;
    if (mode == 1) spec.abi = 2;
    if (mode == 2) spec.input_index = 2;
    if (mode == 3) spec.output_index = 1;
    if (mode == 4) terms[1].slot = 1;
    if (mode == 5) spec.strides = 0;
    return aks_choose_alias(&spec, &stride, 1, 2, 1, alias, out);
}
'''
        header = Path(aks.alias_choice.__file__).parent / 'native'
        for language, standard, suffix in (('c', 'c11', 'c'), ('c++', 'c++17', 'cpp')):
            src, library = root / ('selector.' + suffix), root / ('selector-' + suffix + '.so')
            src.write_text(source)
            command = [compiler.identity['compiler'], *compiler.toolchain.flags, '-x', language,
                       '-std=' + standard, '-O2', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                       '-I' + str(header), str(src), '-o', str(library)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            api = ctypes.CDLL(str(library))
            api.select_view.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_uint32,
                                       ctypes.POINTER(ctypes.c_uint32)]
            api.select_view.restype = ctypes.c_int
            for stride in (-(1 << 63), -1, 0, 1, 2, 3, (1 << 63)-1):
                for alias in (0, 1):
                    selected = ctypes.c_uint32(99)
                    self.assertEqual(api.select_view(stride, alias, 0, ctypes.byref(selected)), 0)
                    self.assertEqual(selected.value, choice.strides.select((stride,)) if alias else 2)
            for alias, mode in ((2, 0), (-1, 0), *((0, m) for m in range(1, 6)),
                                *((1, m) for m in range(1, 6))):
                selected = ctypes.c_uint32(99)
                self.assertEqual(api.select_view(1, alias, mode, ctypes.byref(selected)), 1)
                self.assertEqual(selected.value, 99)


if __name__ == '__main__': unittest.main(verbosity=2)
