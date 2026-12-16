"""Consecutive half stores preserve tails, payloads and checked failures."""
from contextlib import ExitStack
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np
from aks import arange, bfloat16_dtype, input_tensor, kernel, store
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.atomic_memory import _walk
from aks.reference_memory import validate_instruction
from aks.source_memory import buffer_input
from test_atomic_memory import host_function
from test_source_memory import invoke_program
from test_sve_reference_half import program


@kernel
def write(buffer, origin, values, active, dtype='f16', mode='cast', stride=1, jumps=False):
    columns = arange(values.shape[-1])
    index = (columns // 16) * 64 + columns % 16 if jumps else columns * stride
    result = values if mode == 'copy' else (values * .01).exp().cast(dtype) if mode == 'exp' else values.cast(dtype)
    return store(buffer, origin + index, result, mask=active)


def graph(width=67, dtype='f16', mode='cast', masked=False, stride=1, jumps=False):
    return write.trace(buffer_input('buffer', (width + 19,), dtype),
        input_tensor('origin', (), 'i32'),
        input_tensor('values', (width,), dtype if mode == 'copy' else 'f32'),
        input_tensor('active', (width,) if masked else (), 'bool'), dtype, mode, stride, jumps)


def paired(p):
    return [i for i in _walk(p.body) if i.attrs.get('paired_half')]


def variants(g):
    with patch('aks.paired_half_store.pair_write_rows', return_value=None):
        preceding = program(g)
    candidate = program(g)
    return preceding, candidate


class PairedStoreTests(unittest.TestCase):
    def test_vector_lengths_tail_and_operand_contract(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f16', 'bf16'):
            for bits in (128, 256, 512):
                lanes = bits // 32
                for width in (2*lanes-1, 2*lanes, 2*lanes+3, 4*lanes+1):
                    p = program(graph(width, dtype, 'copy'), bits=bits)
                    self.assertEqual(bool(paired(p)), width >= 2*lanes)
                    if not paired(p):
                        continue
                    ins = paired(p)[0]
                    validate_instruction(ins)
                    with self.assertRaises((ValueError, TypeError)):
                        validate_instruction(replace(ins, args=ins.args[:-1]))
                    with self.assertRaises((ValueError, TypeError)):
                        validate_instruction(replace(ins, attrs={**ins.attrs, 'in_bounds': False}))
                    self.assertIn('svuzp1_u16', VectorCEmitter().emit(p))
                    module = binding.parse_assembly(VectorLLVMEmitter().emit(p))
                    module.verify()
                    self.assertTrue(machine.emit_object(module))

    def test_partial_masks_and_chunk_local_contiguity_stay_unpaired(self):
        for kwargs in (dict(masked=True), dict(stride=2), dict(jumps=True)):
            self.assertFalse(paired(program(graph(**kwargs))))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativePairedStoreTests(unittest.TestCase):
    def compare(self, g, data, *, origins=(0, 3, -1, 18, 19, 20, 2147483647)):
        ps = variants(g)
        self.assertTrue(paired(ps[1]))
        for backend in ('c', 'llvm'):
            with ExitStack() as stack:
                functions = [stack.enter_context(host_function(p, backend)) for p in ps]
                for f, p in zip(functions, ps):
                    f.workspace_owner = np.empty((p.workspace_bytes + 7)//8, 'f8')
                for origin in origins:
                    data['origin'][...] = origin
                    for active in (False, True):
                        data['active'][...] = active
                        outcomes = []
                        for f, p in zip(functions, ps):
                            data['buffer'].view('u2').fill(0xdead)
                            status, _ = invoke_program(f, p.kernel, data)
                            outcomes.append((status, data['buffer'].view('u2').copy()))
                        self.assertEqual(outcomes[0][0], outcomes[1][0])
                        np.testing.assert_array_equal(outcomes[0][1], outcomes[1][1])

    def test_all_raw_payloads_and_bounds(self):
        for dtype, host in (('f16', np.float16), ('bf16', bfloat16_dtype())):
            width = 65537
            bits = np.resize(np.arange(65536, dtype='u2'), width)
            data = dict(buffer=np.zeros(width+19, host), origin=np.array(0, 'i4'),
                        values=bits[::-1].view(host), active=np.array(True))
            self.compare(graph(width, dtype, 'copy'), data)

    def test_cast_and_exp_tails(self):
        rng = np.random.default_rng(26111081)
        for dtype, host in (('f16', np.float16), ('bf16', bfloat16_dtype())):
            for mode in ('cast', 'exp'):
                for width in (32, 47, 67):
                    values = rng.normal(0, 1, width).astype('f4')
                    values[:6].view('u4')[:] = [0, 0x80000000, 1, 0x7f800001, 0x7fc12345, 0xff800000]
                    self.compare(graph(width, dtype, mode), dict(buffer=np.zeros(width+19, host),
                        origin=np.array(0, 'i4'), values=values, active=np.array(True)))


if __name__ == '__main__':
    unittest.main()
