from dataclasses import replace
import unittest

from aks.lowering import Instruction as I, LoopProgram, Value as V
from aks.schedule import Schedule
from aks.za_export import fold


pg, other_pg = V('pg', 'vpred'), V('other_pg', 'vpred')
row, address = V('row', 'i64'), V('address', 'i64')
value = V('value', 'vf32')


def pair(read='arm_za_read', store='arm_workspace_store', predicate=pg):
    v = value if not read.endswith('i32') else V('value', 'vi32')
    return [I(read, v, (pg, row), {'tile': 2}),
            I('add', address, (row, row)), I(store, args=(predicate, address, v))]


def program(body):
    return LoopProgram(None, Schedule(), [I('arm_stream', body=body)], 0, sve_bits=512)


class DirectExportChecks(unittest.TestCase):
    def test_orientations_and_bits(self):
        for read, store, orientation in (
            ('arm_za_read', 'arm_workspace_store', 'horizontal'),
            ('arm_za_read_i32', 'arm_workspace_store_i32', 'horizontal'),
            ('arm_za_read_vertical_f32', 'arm_workspace_store', 'vertical'),
            ('arm_za_read_vertical_i32', 'arm_workspace_store_i32', 'vertical')):
            original = program(pair(read, store))
            stats = {}
            changed = fold(original, stats)
            self.assertEqual(stats, {orientation: 1})
            self.assertEqual(len(original.body[0].body), 3)
            self.assertEqual(changed.body[0].body[-1].op, 'arm_za_workspace_store_'+orientation)
            self.assertEqual(changed.body[0].body[-1].args, (pg,address,row))

    def test_multiple_use_and_predicates(self):
        for body in (pair(predicate=other_pg), pair()+[I('arm_workspace_store',args=(pg,address,value))],
                     pair()+[I('observe',args=(value,))]):
            original = program(body)
            self.assertEqual(fold(original), original)

    def test_intervening_effects_and_control(self):
        for barrier in (I('arm_za_zero'), I('arm_mopa'), I('unknown'),
                        I('arm_workspace_load', V('read','vf32'), (pg,address)),
                        I('if',args=(V('condition','bool'),),body=[I('arm_za_zero')])):
            body = pair()
            body.insert(1, barrier)
            original = program(body)
            self.assertEqual(fold(original), original)

    def test_branches_recount_and_no_cross_branch(self):
        cond=V('condition','bool')
        original=program([I('if_values',args=(cond,),attrs={'results':(),'then_count':3},
                            body=pair()+[I('constant',V('x','i64'),attrs={'value':7})])])
        changed=fold(original).body[0].body[0]
        self.assertEqual(changed.attrs['then_count'],2)
        self.assertEqual(len(changed.body),3)
        original=program([I('if_values',args=(cond,),attrs={'results':(),'then_count':1},body=pair())])
        self.assertEqual(fold(original),original)

    def test_store_without_stream_and_malformed(self):
        original=replace(program(pair()),body=pair())
        self.assertEqual(fold(original),original)
        for tile in (-1,4,True):
            body=pair();body[0].attrs['tile']=tile
            original=program(body)
            self.assertEqual(fold(original),original)

    def test_idempotence_whole_sme_and_while_split(self):
        original=replace(program(pair()),body=pair(),sve_bits=None,
                         schedule=Schedule(matrix_engine='sme'))
        changed=fold(original)
        self.assertEqual(changed.body[-1].op,'arm_za_workspace_store_horizontal')
        self.assertEqual(fold(changed),changed)
        original=program([I('while',attrs={'condition_count':3},body=pair()+[
            I('constant',V('next','i64'),attrs={'value':1})])])
        changed=fold(original).body[0].body[0]
        self.assertEqual(changed.attrs['condition_count'],2)

    def test_attribute_uses_and_float_address_barrier(self):
        for extra in (I('observe',attrs={'source':value}),
                      I('reduce_group',attrs={'initials':(value,)})):
            original=program(pair()+[extra])
            self.assertEqual(fold(original),original)
        body=pair();body.insert(1,I('mul',V('float','f32'),(V('f','f32'),V('g','f32'))))
        original=program(body)
        self.assertEqual(fold(original),original)


if __name__=='__main__':
    unittest.main()
