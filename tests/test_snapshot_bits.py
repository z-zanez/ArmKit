import unittest
from aks.lowering import Instruction, Value
from aks.half_conversion import simplify_bfloat_rounding


def graph(shared=False, storage='bf16', rounded=False):
    pg, index, fallback, stride, offset = [Value(n,t) for n,t in
        [('pg','vpred'),('index','vi32'),('fallback','vf32'),('stride','i64'),('offset','i64')]]
    raw, value, bits = Value('raw','vf32'), Value('rounded','vf32'), Value('bits','vi32')
    load = Instruction('arm_gather',raw,(pg,index,fallback,stride,offset),
        {'storage':storage,'memory_storage':storage,'dynamic_workspace':True,'index_extent':16})
    body = [load]
    if rounded: body.append(Instruction('arm_bfloat_round',value,(pg,raw)))
    body.append(Instruction('arm_half_bits',bits,(pg,value if rounded else raw),{'storage':storage}))
    if shared: body.append(Instruction('arm_add',Value('sum','vf32'),(pg,raw,fallback)))
    body.append(Instruction('arm_workspace_store_half_bits',args=(pg,offset,bits)))
    return body


class SnapshotBitTests(unittest.TestCase):
    def test_signed_zero_fallback_has_defined_integer_lanes(self):
        for zero,wanted in ((0.0,0),(-0.0,0x8000)):
            body = graph()
            fallback = body[0].args[2]
            scalar = Value('fallback_scalar','f32')
            body[:0] = [Instruction('constant',scalar,attrs={'value':zero}),
                        Instruction('arm_splat',fallback,(scalar,))]
            lowered,_ = simplify_bfloat_rounding(body)
            raw = next(i for i in lowered if i.op == 'arm_gather')
            splat = next(i for i in lowered if i.result == raw.args[2])
            constant = next(i for i in lowered if i.result == splat.args[0])
            self.assertEqual(splat.op,'arm_splat_i32')
            self.assertEqual(constant.attrs['value'],wanted)

    def test_single_consumer_preserves_load_position(self):
        body = graph()
        sentinel = Instruction('workspace_touch',attrs={'buffers':(64,)})
        body.insert(1,sentinel)
        lowered,_ = simplify_bfloat_rounding(body)
        raw = next(i for i in lowered if i.op == 'arm_gather')
        self.assertTrue(raw.attrs['raw_bits'])
        self.assertEqual(raw.result.dtype,'vi32')
        self.assertLess(lowered.index(raw),lowered.index(sentinel))
        self.assertEqual(lowered[-1].args[2],raw.result)

    def test_shared_converted_and_fp16_reads_keep_semantics(self):
        for kwargs in ({'shared':True},{'rounded':True},{'storage':'f16'}):
            body = graph(**kwargs)
            lowered,_ = simplify_bfloat_rounding(body)
            self.assertEqual(body,lowered)

    def test_conditional_boundaries_adjust(self):
        first,second = graph(),graph(storage='f16')
        # Real IR has unique values across branches.
        from dataclasses import replace
        second = [replace(i,result=Value(i.result.name+'_else',i.result.dtype) if i.result else None,
            args=tuple(Value(v.name+'_else',v.dtype) for v in i.args)) for i in second]
        branch = Instruction('if_values',attrs={'then_count':len(first)},body=first+second)
        lowered,_ = simplify_bfloat_rounding([branch])
        split = lowered[0].attrs['then_count']
        self.assertTrue(any(i.attrs.get('raw_bits') for i in lowered[0].body[:split]))
        self.assertEqual(lowered[0].body[split:],second)
