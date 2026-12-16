"""Shared ordered-scatter schedule, including conflict-free vector updates."""

import math

from .lowering import Instruction
from .types import broadcast_shape


class SVEScatterMixin:
    def scatter_storage_vector(self, node, value, predicate, body):
        if node.dtype.value == "bool":
            return self.emit(body, "arm_predicate_to_integer", "vi32", predicate, value)
        return value

    def scatter_unique(self, index, predicate, body):
        inner, active_body = [], []
        lane, accumulator, conflict = self.value("i64"), self.value("bool"), self.value("bool")
        chosen = self.emit(inner, "arm_lane_predicate", "vpred", predicate, lane)
        active = self.emit(inner, "arm_any", "bool", chosen)
        current = self.emit(active_body, "arm_extract", "i32", chosen, index)
        earlier = self.emit(active_body, "arm_lane_before", "vpred", predicate, lane)
        repeated = self.emit(active_body, "arm_integer_eq", "vpred", earlier, index,
                             self.emit(active_body, "arm_splat_i32", "vi32", current))
        duplicate = self.emit(active_body, "arm_any", "bool", repeated)
        present = self.value("bool")
        absent = self.const(inner, False, "bool")
        inner.append(Instruction("if_value", present, (active, duplicate, absent), body=active_body))
        update = self.emit(inner, "logical_or", "bool", accumulator, present)
        body.append(Instruction("reduce", conflict, (update,),
                    {"iv": lane, "acc": accumulator, "extent": self.lanes, "initial": False}, inner))
        return self.emit(body, "logical_not", "bool", conflict)

    def scatter_vector_update(self, node, index, value, predicate, body, *, proven_unique=False,
                              contiguous_origin=None):
        base, storage = self.materialized[node]
        raw = self.scatter_storage_vector(node, value, predicate, body)
        unique = None if proven_unique else self.scatter_unique(index, predicate, body)
        vector_body = []
        result = raw
        reduction = node.attr("reduction")
        dtype = "vf32" if storage == "f32" else "vi32"
        address = (self.binary(vector_body, 'add', self.workspace_base(vector_body, base, unit=4),
                               contiguous_origin) if contiguous_origin is not None else None)
        if reduction != "replace":
            fallback = self.emit(vector_body, "arm_splat" if storage == "f32" else "arm_splat_i32",
                                 dtype, self.const(vector_body, 0., "f32") if storage == "f32" else self.const(vector_body, 0, "i32"))
            if address is None:
                old = self.emit(vector_body, "arm_gather", dtype, predicate, index, fallback,
                                self.const(vector_body, 1), workspace=base, storage=storage, _workspace_base=base)
            else:
                old = self.emit(vector_body, 'arm_workspace_load' if storage == 'f32' else 'arm_workspace_load_i32',
                                dtype, predicate, address, splat=False)
            if storage == "f32":
                op = {"add": "add", "max": "maximum", "min": "minimum"}[reduction]
                result = self.emit(vector_body, "arm_" + op, dtype, predicate, old, raw)
                if node.dtype.value == "f16":
                    result = self.emit(vector_body, "arm_half_round", dtype, predicate, result)
                elif node.dtype.value == "bf16":
                    result = self.emit(vector_body, "arm_bfloat_round", dtype, predicate, result)
            elif reduction == "add":
                result = self.emit(vector_body, "arm_integer_add", dtype, predicate, old, raw)
                if node.dtype.value in {"i8", "u8"}:
                    result = self.emit(vector_body, "arm_cast", dtype, predicate, result,
                                       source="i32", target=node.dtype.value)
            else:
                comparison = "gt" if reduction == "max" else "lt"
                choose = self.emit(vector_body, "arm_integer_" + comparison, "vpred", predicate, old, raw)
                result = self.emit(vector_body, "arm_integer_select", dtype, predicate, choose, old, raw)
        if address is None:
            vector_body.append(Instruction("arm_scatter_store", args=(predicate, index, result),
                                           attrs={"workspace": base, "storage": storage, "_workspace_base": base}))
        else:
            vector_body.append(Instruction('arm_workspace_store' if storage == 'f32' else 'arm_workspace_store_i32',
                                           args=(predicate, address, result)))
        if proven_unique:
            body.extend(vector_body)
            return
        body.append(Instruction("if", args=(unique,), body=vector_body))

        # Equal indices must observe earlier lanes' writes, including FP rounding.
        ordered, update_body, lane = [], [], self.value("i64")
        chosen = self.emit(ordered, "arm_lane_predicate", "vpred", predicate, lane)
        active = self.emit(ordered, "arm_any", "bool", chosen)
        scalar_index = self.cast(update_body, self.emit(update_body, "arm_extract", "i32", chosen, index), "i64")
        scalar_value = self.emit(update_body, "arm_extract", storage, chosen, raw)
        scalar_value = self.cast(update_body, scalar_value, node.dtype.value)
        self.scatter_combine(node, scalar_index, scalar_value, update_body)
        ordered.append(Instruction("if", args=(active,), body=update_body))
        conflict_body = [Instruction("for", attrs={"iv": lane, "extent": self.lanes}, body=ordered)]
        conflict = self.emit(body, "logical_not", "bool", unique)
        body.append(Instruction("if", args=(conflict,), body=conflict_body))

    def vector_scatter(self, node):
        base, indexed, values, mask = node.args
        length = node.shape[0]
        if not length: return []
        from .scatter_updates import donate
        donated = donate(self, node)
        begin = (self.workspace_begin(node) if donated is None else
                 Instruction('workspace_touch', attrs={'buffers': (donated,)}))
        block, body, iv = self.schedule.tile[1], [begin], self.value("i64")
        initialized = []
        start = self.binary(initialized, "mul", iv, self.const(initialized, block))
        for part in range(block // self.lanes):
            col = self.binary(initialized, "add", start, self.const(initialized, part * self.lanes))
            inside = self.binary(initialized, "lt", col, self.const(initialized, length), "bool")
            nested = []
            predicate = self.emit(nested, "arm_predicate", "vpred", self.binary(nested, "sub", self.const(nested, length), col))
            value = self.vector_expression(base, (col,), 0, predicate, nested, {})
            value = self.scatter_storage_vector(node, value, predicate, nested)
            offset = self.binary(nested, "add", col, self.workspace_base(nested, self.materialized[node][0], unit=4))
            operation = "arm_workspace_store" if node.dtype.floating else "arm_workspace_store_i32"
            nested.append(Instruction(operation, args=(predicate, offset, value)))
            initialized.append(Instruction("if", args=(inside,), body=nested))
        if donated is None:
            body.append(Instruction("for", attrs={"iv": iv, "extent": (length + block - 1) // block}, body=initialized))
        shape = broadcast_shape(indexed.shape, broadcast_shape(values.shape, mask.shape))
        if not math.prod(shape): return body
        m, n = (math.prod(shape[:-1]), shape[-1]) if shape else (1, 1)
        from .sve_reference import _increments
        unique = _increments(self).unique_lanes(indexed, len(indexed.shape) - 1,
                                               min(self.lanes, n), group_size=self.lanes)
        rows, columns = [], []
        row, chunk = self.value("i64"), self.value("i64")
        start = self.binary(columns, "mul", chunk, self.const(columns, block))
        for part in range(block // self.lanes):
            col = self.binary(columns, "add", start, self.const(columns, part * self.lanes))
            inside = self.binary(columns, "lt", col, self.const(columns, n), "bool")
            nested = []
            active = self.emit(nested, "arm_predicate", "vpred", self.binary(nested, "sub", self.const(nested, n), col))
            coordinates = self.unravel(shape[:-1], row, nested) + (col,) if shape else ()
            args, cache = [], {}
            for arg in (indexed, values, mask):
                shift = len(shape) - len(arg.shape)
                args.append(self.vector_expression(arg, coordinates[shift:], len(arg.shape) - 1,
                                                   active, nested, cache))
            index, value, predicate = args
            lower = self.emit(nested, "arm_integer_gt", "vpred", active, index,
                              self.emit(nested, "arm_splat_i32", "vi32", self.const(nested, -1, "i32")))
            valid = self.emit(nested, "arm_logical_and", "vpred", active, predicate, lower)
            if length < 2**31:
                upper = self.emit(nested, "arm_integer_lt", "vpred", active, index,
                                  self.emit(nested, "arm_splat_i32", "vi32", self.const(nested, length, "i32")))
                valid = self.emit(nested, "arm_logical_and", "vpred", active, valid, upper)
            from .private_contiguous import origin
            shift = len(shape) - len(indexed.shape)
            plan = origin(self, indexed, coordinates[shift:], len(indexed.shape) - 1, length, nested,
                          masked_tail=length < self.lanes)
            if plan is None:
                self.scatter_vector_update(node, index, value, valid, nested, proven_unique=unique)
            else:
                first, guard = plan
                yes, no = [], []
                self.scatter_vector_update(node, index, value, valid, yes, proven_unique=True,
                                           contiguous_origin=first)
                self.scatter_vector_update(node, index, value, valid, no, proven_unique=True)
                nested.append(Instruction('if_values', args=(guard,),
                                         attrs={'results': (), 'then_count': len(yes)}, body=yes + no))
            columns.append(Instruction("if", args=(inside,), body=nested))
        rows.append(Instruction("for", attrs={"iv": chunk, "extent": (n + block - 1) // block}, body=columns))
        ordinary = Instruction("for", attrs={"iv": row, "extent": m}, body=rows)
        from .sve_reference import _safe_expression
        if (shape == indexed.shape == values.shape == (n,) and self.lanes < n <= min(length, 2**31)
                and indexed.dtype.value == 'i32' and mask.op == 'constant' and mask.attr('value')
                and node.attr('reduction') == 'replace' and _safe_expression(self,indexed)
                and _safe_expression(self,values)
                and _increments(self).increment(indexed, 0) == 1):
            # Unit increments hold modulo 2**32. This one range test proves
            # that the entire run is in storage and no signed index wraps.
            first = self.cast(body,self.expression(indexed,(self.const(body,0),),body,{}),'i64')
            zero = self.const(body,0)
            neg = self.binary(body,'sub',zero,first)
            skip = self.emit(body,'select','i64',self.binary(body,'gt',neg,zero,'bool'),neg,zero)
            limit = self.binary(body,'sub',self.const(body,min(length,2**31)),first)
            count = self.const(body,n)
            stop = self.emit(body,'select','i64',self.binary(body,'lt',limit,count,'bool'),limit,count)
            span = self.binary(body,'sub',stop,skip)
            valid = self.emit(body,'select','i64',self.binary(body,'gt',span,zero,'bool'),span,zero)
            trips = self.emit(body,'idiv','i64',self.binary(body,'add',valid,self.const(body,self.lanes-1)),
                              self.const(body,self.lanes))
            fast, iv = [], self.value('i64')
            col = self.binary(fast,'mul',iv,self.const(fast,self.lanes))
            active = self.emit(fast,'arm_predicate','vpred',self.binary(fast,'sub',valid,col))
            index = self.binary(fast,'add',skip,col)
            value = self.vector_expression(values,(index,),0,active,fast,{})
            address = self.binary(fast,'add',first,index)
            self.scatter_vector_update(node,None,value,active,fast,proven_unique=True,contiguous_origin=address)
            body.append(Instruction('for',attrs={'iv':iv,'extent':trips},body=fast))
        else:
            body.append(ordinary)
        return body
