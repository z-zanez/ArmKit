"""Bounded Python guard generation for immutable syntax-check recipes."""


def compile_guard(records, *, compiler=None):
    bindings = sum(len(row[2]) for row in records)
    if compiler is not None and len(records)<=4096 and bindings<=16384:
        from .source_syntax_native import make_guard
        native = make_guard(records, compiler)
        if native is not None:
            return native
    # The native interpreter consumes the bounded snapshot directly; it does
    # not generate the large Python function constrained by the smaller limit.
    if len(records)>512 or bindings>2048:
        return None
    namespace={'__builtins__':{},'_type':type,'_id':id,'_len':len,'_vars':vars}
    captured={}
    def name(value):
        identity=id(value)
        if identity not in captured:
            key='_c'+str(len(captured))
            captured[identity]=key
            namespace[key]=value
        return captured[identity]
    lines=['def matches(root):']
    def emit(statement):
        lines.append('    '+statement)
    def reject(condition):
        emit('if '+condition+': return False')

    missing=object()
    pending=['root']
    for index,(cls,fields,expected) in enumerate(records):
        if not pending:
            return None
        node='_n'+str(index);values='_v'+str(index)
        emit(f'{node} = {pending.pop()}')
        reject(f'_type({node}) is not {name(cls)}')
        if fields is None:
            emit(f'{values} = {node}')
        else:
            reject(f'{name(cls)}.__module__ != "ast" or {node}._fields is not {name(fields)}')
            emit(f'{values} = _vars({node})')
            reject(f'"_fields" in {values}')
        reject(f'_len({values}) != {len(expected)}')
        children=[]
        for offset,(key,container,previous) in enumerate(expected):
            # Only exact str/int field keys enter source, via Python literals.
            if type(key) not in (str,int):
                return None
            value=(f'{values}[{key!r}]' if fields is None
                   else f'{values}.get({key!r}, {name(missing)})')
            if container:
                child='_e'+str(index)+'_'+str(offset)
                emit(f'{child} = {value}')
                reject(f'_type({child}) is not {name(previous[0])} or _id({child}) != {previous[1]}')
                children.append(child)
            else:
                reject(f'{value} is not {name(previous)}')
        pending.extend(reversed(children))
    if pending:
        return None
    emit('return True')
    # User values stay in the namespace, never interpolated as executable code.
    exec(compile('\n'.join(lines),'<armkit-syntax-guard>','exec'),namespace)
    return namespace.pop('matches')
