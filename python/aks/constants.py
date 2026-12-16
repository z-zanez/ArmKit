"""Immutable typed lookup tables embedded in generated native artifacts."""
import hashlib
import json


def constant_table(values, dtype='f32'):
    """Create a rank-one read-only table of finite compile-time scalar values."""
    from .ir import Tensor, as_tensor
    from .types import DType, TensorType
    if not isinstance(values,(tuple,list)):
        raise TypeError('constant_table requires a compile-time tuple or list')
    if any(type(value) not in (int,float,bool) for value in values):
        raise TypeError('constant_table values must be Python scalar numbers')
    dtype = DType(dtype)
    checked = tuple(as_tensor(value,dtype).attr('value') for value in values)
    return Tensor('constant_table',TensorType((len(checked),),dtype),attrs=(('values',checked),))


def table_name(dtype, values):
    encoded = json.dumps([dtype,list(values)],separators=(',',':'),allow_nan=False).encode()
    return 'aks_table_'+hashlib.sha256(encoded).hexdigest()


def tables(program):
    result = {}
    for node in program.kernel.semantic_nodes:
        if node.op == 'constant_table':
            dtype,values = node.dtype.value,node.attr('values')
            result[table_name(dtype,values)] = (dtype,values)
    return tuple((name,*data) for name,data in sorted(result.items()))
