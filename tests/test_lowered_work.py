"""Work intervals include executed loops, mutually exclusive arms and unknowns."""
from types import SimpleNamespace
import unittest

from aks.lowered_work import count_operations, program_work
from aks.lowering import Instruction as I, Value as V


def constant(value, name='n', dtype='i64'):
    result=V(name,dtype)
    return result,I('constant',result,(),{'value':value})


def loop(extent, body, name='i'):
    return I('for',None,(),{'iv':V(name,'i64'),'extent':extent},body)


class LoweredWorkTests(unittest.TestCase):
    def test_classified_counts_preserve_control_and_scalar_bounds(self):
        n, cn = constant(3)
        block = [cn, loop(n, [I('arm_load', V('v', 'vf32')), I('arm_store')])]
        result = count_operations(block, count_key=lambda ins:
            'vector' if ins.result is not None and ins.result.dtype == 'vf32' else None)
        self.assertEqual(result['operations'], {'vector': dict(lower=3, upper=3)})
        self.assertEqual(count_operations(block, count_key=lambda ins: ins.op), count_operations(block))

    def test_nested_counts_and_zero_trips_do_not_expand(self):
        block=[loop(10**12,[loop(7,[I('arm_mopa')],name='j')]),
               loop(0,[I('while',body=[I('arm_fexpa')])])]
        report=count_operations(block)
        self.assertEqual(report['status'],'exact')
        self.assertEqual(report['operations']['arm_mopa'],dict(lower=7*10**12,upper=7*10**12))
        self.assertNotIn('while',report['operations'])
        self.assertLess(report['visited_nodes'],10)

    def test_unknown_loop_preserves_unknown_cost_not_zero(self):
        n=V('external','i64')
        report=count_operations([I('arm_mopa'),loop(n,[I('arm_mopa')])])
        self.assertEqual(report['operations']['arm_mopa'],dict(lower=1,upper=None))
        self.assertEqual(count_operations([I('while')])['status'],'unknown')
        self.assertEqual(count_operations([I('new_region',body=[I('arm_mopa')])])['status'],'unknown')
        self.assertEqual(count_operations([I('constant')]*5,max_nodes=2)['status'],'unknown')

    def test_alternative_paths_use_maximum_instead_of_sum(self):
        flag=V('flag','bool')
        branch=I('if_values',None,(flag,),{'results':(),'then_count':2},
                 [I('arm_mopa'),I('arm_mopa'),I('arm_mopa'),I('arm_fexpa')])
        report=count_operations([branch])['operations']
        self.assertEqual(report['arm_mopa'],dict(lower=1,upper=2))
        self.assertEqual(report['arm_fexpa'],dict(lower=0,upper=1))
        flag,yes=constant(True,'flag','bool')
        known=count_operations([yes,branch])['operations']
        self.assertEqual(known['arm_mopa'],dict(lower=2,upper=2))
        self.assertNotIn('arm_fexpa',known)

    def test_branch_result_can_bound_later_loop_without_leaking_scope(self):
        flag=V('flag','bool');a,ca=constant(2,'a');b,cb=constant(5,'b');n=V('n','i64')
        branch=I('if_values',None,(flag,a,b),{'results':(n,),'then_count':1},[ca,cb])
        work=count_operations([branch,loop(n,[I('arm_mopa')])])['operations']['arm_mopa']
        self.assertEqual(work,dict(lower=2,upper=5))
        escaped=count_operations([branch,loop(a,[I('arm_mopa')])])['operations']['arm_mopa']
        self.assertIsNone(escaped['upper'])

    def test_clamped_tail_and_triangular_work_enclose_explicit_counts(self):
        for count in range(1,10):
            i=V('i','i64');n,cn=constant(count,'n');one,c1=constant(1,'one')
            remaining=V('remaining','i64');less=V('less','bool');tail=V('tail','i64')
            body=[I('sub',remaining,(n,i)),I('lt',less,(one,remaining)),
                  I('select',tail,(less,one,remaining)),loop(tail,[I('arm_mopa')],name='j')]
            result=count_operations([cn,c1,loop(count,body)])['operations']['arm_mopa']
            self.assertEqual(result,dict(lower=count,upper=count))
            triangular=count_operations([loop(count,[loop(i,[I('arm_mopa')],name='j')])])['operations'].get('arm_mopa',dict(lower=0,upper=0))
            expected=sum(range(count))
            self.assertLessEqual(triangular['lower'],expected)
            self.assertGreaterEqual(triangular['upper'],expected)

    def test_scalar_cast_division_select_and_overflow(self):
        a,ca=constant(7,'a','i32');b,cb=constant(3,'b','i32')
        n=V('n','i32');extent=V('extent','i64')
        block=[ca,cb,I('trunc_div',n,(a,b)),I('cast',extent,(n,)),loop(extent,[I('arm_mopa')])]
        self.assertEqual(count_operations(block)['operations']['arm_mopa'],dict(lower=2,upper=2))
        a,ca=constant(2**31-1,'a','i32');b,cb=constant(1,'b','i32')
        block=[ca,cb,I('add',n,(a,b)),I('cast',extent,(n,)),loop(extent,[I('arm_mopa')])]
        self.assertIsNone(count_operations(block)['operations']['arm_mopa']['upper'])

    def test_coordinate_metadata_is_distinct_from_tensor_contents(self):
        offset,zero=constant(0,'offset');n=V('n','i32');wide=V('wide','i64')
        block=[zero,I('load',n,(offset,),{'input':0}),I('cast',wide,(n,)),loop(wide,[I('arm_mopa')])]
        unknown=count_operations(block)['operations']['arm_mopa']
        self.assertIsNone(unknown['upper'])
        known=count_operations(block,scalar_inputs={0:(2,4)})['operations']['arm_mopa']
        self.assertEqual(known,dict(lower=2,upper=4))
        node=SimpleNamespace(attr=lambda name:'_aks_grid_id_0')
        program=SimpleNamespace(kernel=SimpleNamespace(inputs=(node,)),setup=(),body=block)
        record=program_work(program,grid=(5,),invocations=5)
        self.assertEqual(record['operations']['arm_mopa'],dict(lower=10,upper=10))
        self.assertEqual(program_work(program,grid=(0,),invocations=0)['operations'],{})

    def test_generated_gemm_mopa_and_tail_export_bounds(self):
        from aks import Kernel,Schedule,input_tensor
        from aks.compilation_reuse import arm_program
        from test_auto_schedule import TARGET,offline_compiler
        for m,n,k in ((16,16,16),(19,29,37),(32,64,48)):
            graph=Kernel('mat',input_tensor('a',(m,k))@input_tensor('b',(k,n)))
            program=arm_program(offline_compiler(),graph,'c',Schedule(matrix_engine='sme',tile=(16,16,1)),TARGET)
            record=program_work(program)['operations']
            mopa=((m+15)//16)*((n+15)//16)*k
            self.assertEqual(record['arm_mopa'],dict(lower=mopa,upper=mopa))
            exports=m*((n+15)//16)
            self.assertLessEqual(record['arm_za_read']['lower'],exports)
            self.assertGreaterEqual(record['arm_za_read']['upper'],exports)

    def test_integer_intervals_enclose_exhaustive_small_domains(self):
        from aks.lowered_work import _scalar
        import operator
        a,b,out=V('a','i32'),V('b','i32'),V('out','i32')
        operations=dict(add=operator.add,sub=operator.sub,mul=operator.mul,
                        minimum=min,maximum=max,idiv=operator.floordiv,rem=operator.mod,
                        lt=operator.lt,le=operator.le,gt=operator.gt,ge=operator.ge,eq=operator.eq,ne=operator.ne)
        intervals=[(a,b) for a in range(-3,4) for b in range(a,4)]
        for op,calculate in operations.items():
            for left in intervals:
                for right in intervals:
                    ins=I(op,out,(a,b))
                    pair=_scalar(ins,{a:left,b:right},{},{},{})
                    if pair is None: continue
                    for x in range(left[0],left[1]+1):
                        for y in range(right[0],right[1]+1):
                            if not y and op in ('idiv','rem'): continue
                            expected=int(calculate(x,y))
                            self.assertLessEqual(pair[0],expected,(op,left,right,pair))
                            self.assertGreaterEqual(pair[1],expected,(op,left,right,pair))

    def test_bounds_enclose_independent_precision_and_scale_loop_interpreter(self):
        from dataclasses import replace
        from aks import Kernel,Schedule,input_tensor
        from aks.arm import lower_sme
        from test_execution_profile import LX2
        from test_work_profile import WorkProfileTests,count_lowered
        for bits in (128,256,512):
            target=replace(LX2,sve_bits=bits,sme_bits=bits)
            lanes=bits//32
            for dtype in ('f32','i8','f16','bf16'):
                graph=Kernel('work',input_tensor('a',(19,7),dtype)@input_tensor('b',(7,35),dtype))
                schedule=Schedule(matrix_engine='sme',tile=(lanes,2*lanes,32),
                                  bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
                programs=[lower_sme(graph,schedule,target)]
                if dtype=='i8':
                    scaled=WorkProfileTests().kernel('i8',(19,35,7),block=(8,8,3))
                    programs.extend(lower_sme(scaled,replace(schedule,pair_scale_groups=pair),target)
                                    for pair in (False,True))
                for program in programs:
                    exact=count_lowered(program.body)
                    report=count_operations(program.body)
                    self.assertNotEqual(report['status'],'unknown')
                    for name in ('arm_mopa','arm_mopa_i8','arm_mopa_f16','arm_mopa_bf16',
                                 'arm_za_zero','arm_za_read','arm_za_read_i32','arm_store','arm_store_i32'):
                        bound=report['operations'].get(name,dict(lower=0,upper=0))
                        self.assertLessEqual(bound['lower'],exact[name],(bits,dtype,name))
                        if bound['upper'] is not None:
                            self.assertGreaterEqual(bound['upper'],exact[name],(bits,dtype,name))
