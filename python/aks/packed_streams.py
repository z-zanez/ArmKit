"""Extract packed read-address proofs from final structured loop programs.

This read-only analysis does not move loads or prove producer completion.
Unsupported scopes and unresolved captures remain explicitly unproved.
"""
from dataclasses import asdict

from .address_stream import address_stream
from .lowered_work import _scalar


def inspect_packed_streams(program, *, max_nodes=20000):
    if type(max_nodes) is not int or max_nodes <= 0:
        raise ValueError('positive analysis budget required')
    units = dict(arm_load_i8=1,arm_load_f16=1,arm_load_bf16=1,arm_f64_panel_load=8)
    remaining, records, unsupported = [max_nodes], [], []
    phase = ['setup']

    def charge():
        remaining[0] -= 1
        if remaining[0] < 0: raise ValueError('packed stream analysis budget exceeded')

    def prove(address, definitions, context, unit):
        iv, extent, captures = context
        ordered, seen, visiting = [], set(), set()
        def collect(value, depth=0):
            if value == iv or value in captures or value in seen: return True
            if depth > 64 or value in visiting: return False
            charge()
            ins = definitions.get(value)
            if ins is None or ins.body: return False
            visiting.add(value)
            if not all(collect(arg,depth+1) for arg in ins.args): return False
            visiting.remove(value); seen.add(value); ordered.append(ins)
            return True
        if not collect(address): return None
        return address_stream(ordered,address,iv,extent,unit=unit,
                              invariants=captures,max_nodes=max_nodes)

    def walk(block, known, definitions, context=None, conditional=False, depth=0):
        if depth > 64: raise ValueError('packed stream nesting budget exceeded')
        known, definitions = dict(known), dict(definitions)
        for ins in block:
            charge()
            if ins.op in units:
                proof = None
                if context is not None and len(ins.args) >= 2:
                    # FP64 vnum adds a vector-sized offset. Until the vector
                    # domain is supplied, do not silently treat it as zero.
                    if not ins.attrs.get('vnum',0):
                        proof = prove(ins.args[1],definitions,context,units[ins.op])
                records.append(dict(operation=ins.op,
                    phase=phase[0],
                    result=ins.result.name if ins.result is not None else None,
                    loop=context[0].name if context else None,
                    conditional=conditional, address=asdict(proof) if proof else None))
            if ins.op in ('for','reduce','reduce_group'):
                extent = ins.attrs.get('extent')
                bound = (extent,extent) if type(extent) is int else known.get(extent)
                if bound is not None and bound[1] <= 0: continue
                iv = ins.attrs.get('iv')
                local, local_definitions = dict(known), dict(definitions)
                # Loop-carried values are never invariant captures.
                for v in (*ins.attrs.get('accs',()),ins.attrs.get('acc')):
                    if v is not None:
                        local.pop(v,None); local_definitions.pop(v,None)
                canonical = ins.attrs.get('start',0)==0 and ins.attrs.get('step',1)==1
                inner = None
                if canonical and bound is not None and iv is not None:
                    captures = {v:b for v,b in local.items() if b is not None and v != iv}
                    if bound[0]==bound[1] and bound[0]>0:
                        inner = iv,bound[0],captures
                    local[iv] = (0,max(0,bound[1]-1))
                elif iv is not None:
                    local[iv] = None
                walk(ins.body,local,local_definitions,inner,conditional,depth+1)
            elif ins.op in ('if','if_value','if_values'):
                split = ins.attrs.get('then_count',len(ins.body))
                if type(split) is not int or not 0 <= split <= len(ins.body):
                    raise ValueError('invalid branch boundary')
                condition = known.get(ins.args[0]) if ins.args else None
                if condition != (0,0):
                    walk(ins.body[:split],known,definitions,context,True,depth+1)
                if condition != (1,1):
                    walk(ins.body[split:],known,definitions,context,True,depth+1)
            elif ins.op in ('arm_stream','arm_tile'):
                walk(ins.body,known,definitions,context,conditional,depth+1)
            elif ins.body or ins.op == 'while':
                unsupported.append(ins.op)
            if ins.body or ins.op in ('for','reduce','reduce_group','while'):
                for value in (*ins.attrs.get('results',()),ins.result):
                    if value is not None:
                        known.pop(value,None); definitions.pop(value,None)
            elif ins.result is not None:
                known[ins.result] = _scalar(ins,known,definitions,{}, {})
                definitions[ins.result] = ins
        return known,definitions

    try:
        known,definitions = walk(program.setup,{}, {})
        phase[0] = 'body'
        walk(program.body,known,definitions)
    except ValueError as error:
        return dict(status='unknown',reason=str(error),reads=[],producer_readiness=False)
    return dict(status='partial' if unsupported or any(r['address'] is None for r in records) else 'proved',
                reads=records,unsupported_scopes=sorted(set(unsupported)),
                scope='supported-packed-read-start-addresses',producer_readiness=False,
                measured=False,visited_nodes=max_nodes-remaining[0])
