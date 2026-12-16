"""Ordered FP64 FMA along the live output axis of singleton products."""
from dataclasses import replace

from .lowering import Instruction
from .packing_tiles import rectangular_tiles
from .schedule import Schedule
from .sve_fp64 import FP64Lowerer


def eligible(lowerer):
    return (min(lowerer.dot.shape) == 1 and lowerer.schedule == Schedule(
        matrix_engine='sve', tile=(1, 4 * lowerer.lanes, 1), math_mode='fast',
        output_layout=lowerer.schedule.output_layout))


class SingletonLowerer(FP64Lowerer):
    def vector_body(self, contiguous):
        a, b = self.dot.args
        axis = 1 if self.dot.shape[0] == 1 else 0
        extent, width = self.dot.shape[axis], self.schedule.tile[1]
        vector_operand = b if axis == 1 else a
        scalar_operand = a if axis == 1 else b
        body = []

        def block(parent, starts, sizes):
            reduction = []
            kk, zero = self.value('i64'), self.const(parent, 0)
            stride = self.view_stride(vector_operand, axis, parent)
            leaf, _ = self.view(vector_operand)
            scalar_indices = (zero, kk) if axis == 1 else (kk, zero)
            scalar = self.expression(scalar_operand, scalar_indices, reduction, {})
            splat = self.emit(reduction, 'arm_f64_splat', 'vf64', scalar)
            accs, updates, results, stores = [], [], [], []
            for offset in range(0, sizes[0], self.lanes):
                coordinate = self.binary(parent, 'add', starts[0], self.const(parent, offset))
                active = min(self.lanes, sizes[0] - offset)
                predicate = (self.emit(parent, 'arm_f64_all_true', 'vpred64')
                             if active == self.lanes else self.emit(
                                 parent, 'arm_f64_predicate', 'vpred64', self.const(parent, active)))
                indices = (kk, coordinate) if axis == 1 else (coordinate, kk)
                address = self.view_offset(vector_operand, indices, reduction)
                vector = self.emit(reduction, 'arm_f64_load', 'vf64', predicate, address, stride,
                                   input=self.inputs[leaf], contiguous=contiguous)
                lhs, rhs = (splat, vector) if axis == 1 else (vector, splat)
                acc, result = self.value('vf64'), self.value('vf64')
                updates.append(self.multiply_add(reduction, predicate, acc, lhs, rhs))
                accs.append(acc)
                results.append(result)
                stores.append((coordinate, predicate, result))
            parent.append(Instruction('reduce_group', args=tuple(updates), attrs=dict(
                iv=kk, extent=a.shape[1], accs=tuple(accs), results=tuple(results)), body=reduction))
            if self.schedule.output_layout == 'strided':
                output_stride = self.emit(parent, 'stride', 'i64', slot=self.stride_count + axis)
            else:
                output_stride = self.const(parent, 1)
            for coordinate, predicate, result in stores:
                position = self.binary(parent, 'mul', coordinate, output_stride)
                parent.append(Instruction('arm_f64_store', args=(predicate, position, output_stride, result),
                    attrs=dict(output=0, contiguous=self.schedule.output_layout == 'contiguous')))

        rectangular_tiles(self, (extent,), (width,), (0,), body, block)
        return body

    def lower(self):
        axis = 1 if self.dot.shape[0] == 1 else 0
        guard = []
        stride = self.view_stride(self.dot.args[axis], axis, guard)
        unit = self.binary(guard, 'eq', stride, self.const(guard, 1), 'bool')
        other = self.emit(guard, 'logical_not', 'bool', unit)
        body = guard + [Instruction('if', args=(unit,), body=self.vector_body(True)),
                        Instruction('if', args=(other,), body=self.vector_body(False))]
        return replace(self.make_program(body, workspace_bytes=0), sve_bits=self.target.sve_bits)
