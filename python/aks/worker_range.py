"""Generate a host-team entry around the numerical kernel in the same translation unit."""
from dataclasses import dataclass
from math import prod
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile


def export_worker(compiled, destination):
    """Publish a relocatable native worker and its address-independent ABI."""
    from .access import input_accesses
    from .cpp import _input_paths
    from .runtime import file_hash

    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if compiled.core.schedule is None or compiled._shared is not None:
        return _export_bound_worker(compiled, destination)
    library, record, plan = compile_worker(compiled)
    paths = _input_paths(compiled.core.argument_schema)
    modes = {a.name: a for a in input_accesses(compiled.kernel)}
    inputs = []
    for node in compiled.kernel.inputs:
        name = node.attr('name')
        if name in paths:
            mode = modes[name]
            inputs.append(dict(argument=paths[name], dtype=node.dtype.value, shape=node.shape,
                               reference=mode.reference, writable=mode.write))
    outputs = [dict(dtype=node.dtype.value, shape=compiled.grid+node.shape,
                    program_shape=node.shape, program_stride_bytes=step)
               for node, step in zip(compiled.kernel.outputs, plan.output_steps)]
    metadata = record['metadata']
    contract = dict(version=1, backend=compiled.core.backend, grid=plan.grid,
                    inputs=inputs, outputs=outputs, returns=compiled.core.output_schema,
                    workspace_bytes_per_worker=plan.scratch_stride, workspace_alignment=64,
                    output_strides=metadata['abi']==3, target=metadata.get('target'),
                    library='worker.so', library_sha256=record['library_sha256'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp)/'worker'
        root.mkdir()
        shutil.copyfile(library, root/'worker.so')
        if file_hash(root/'worker.so') != record['library_sha256']:
            raise ValueError('worker changed during export')
        for interface in ('worker.h', 'armkit_worker.f90'):
            shutil.copyfile(Path(__file__).parent/'native'/interface, root/interface)
        (root/'worker.json').write_text(json.dumps(contract, indent=2)+'\n')
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        os.rename(root, destination)
    return destination


def _export_bound_worker(compiled, destination):
    """Keep the compiler's staged binaries and scratch ownership in the host package."""
    from dataclasses import replace
    from .cpp import sdk
    from .function_bundle import FunctionBundle, export_function
    from .native_grid_export import export_native_grid

    if compiled._workers is None:
        compiled = replace(compiled, _workers=len(compiled._get_pool().cpus))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        temp = Path(temporary)
        function = export_function(compiled, temp/'function', _host_grid=True)
        package = export_native_grid(FunctionBundle(function, _host_grid=True), temp/'worker',
                                     compiler=compiled.function.compiler, host_only=True)
        sdk(package)
        manifest = json.loads((package/'native-grid.json').read_text())
        library = manifest['library']
        contract = dict(version=2, interface='prepared-ranges', backend=compiled.core.backend,
                        grid=compiled.grid, workers=compiled._workers, library=library,
                        library_sha256=manifest['files'][library], plan='runtime/grid_plan.json')
        (package/'worker.json').write_text(json.dumps(contract, indent=2)+'\n')
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        os.rename(package, destination)
    return destination


def compile_worker(compiled, *, managed=False):
    """Build an address-independent range entry using the selected leaf's exact math policy."""
    if compiled.core.schedule is None or compiled._shared is not None:
        raise NotImplementedError('a multi-stage grid requires a collective range plan')
    plan = WorkerRange.from_grid(compiled)
    leaf = compiled.core.executable
    backend = compiled.core.backend
    metadata = dict(leaf.metadata['metadata'])
    path = Path(leaf.library).with_suffix('.ll' if backend == 'llvm' else '.c')
    source = path.read_text()
    if hashlib.sha256(source.encode()).hexdigest() != metadata['source_sha256']:
        raise ValueError('numerical source differs from compiled artifact')
    from .segment_interleave import plan_segments
    pair = None if plan.scratch_stride else plan_segments(compiled.kernel, plan.grid, metadata)
    if backend == 'llvm':
        source = source.replace('define i32 @aks_kernel(', 'define internal i32 @aks_kernel(', 1)
        if pair is not None:
            from .segment_interleave_llvm import helpers
            source += '\n' + helpers(pair, prod(plan.grid))
        source += '\n' + plan.llvm(managed=managed, pair=pair)
        if managed:
            source += plan.llvm(managed=True, explicit_range=True, pair=pair)
    else:
        source = source.replace('int aks_kernel(', 'static inline int aks_kernel(', 1)
        source += '\n' + plan.c(managed=managed, pair=pair)
        if managed:
            source += plan.c(managed=True, explicit_range=True, pair=pair)
    metadata.update(worker_range=1, source_sha256=hashlib.sha256(source.encode()).hexdigest())
    library, record = compiled.function.compiler._build_artifact(source, backend, metadata)
    return library, record, plan


@dataclass(frozen=True)
class WorkerRange:
    grid: tuple
    # Nonnegative entries index ordinary inputs; negative entries encode grid axes.
    bindings: tuple
    output_steps: tuple
    scratch_stride: int
    stack_bytes: int = 0

    @classmethod
    def from_grid(cls, compiled):
        from .grid_memory import prove_grid_shape

        prove_grid_shape(compiled.kernel, compiled.grid)
        bindings = []
        inputs = 0
        for node in compiled.kernel.inputs:
            name = node.attr('name')
            if name.startswith('_aks_grid_id_'):
                axis = int(name[len('_aks_grid_id_'):])
                if not 0 <= axis < len(compiled.grid):
                    raise ValueError('program coordinate outside grid')
                bindings.append(-1 - axis)
            else:
                bindings.append(inputs)
                inputs += 1
        stride = (compiled.core.workspace_bytes + 63) // 64 * 64
        local = compiled.core.executable.metadata['metadata'].get('worker_stack_workspace', False)
        return cls(tuple(compiled.grid), tuple(bindings),
                   tuple(prod(n.shape) * n.dtype.itemsize for n in compiled.kernel.outputs),
                   0 if local else stride, stride if local else 0)

    def coordinates(self):
        # The caller validates p against the complete grid. Until a previous
        # axis has more than one coordinate, the quotient is already in range.
        return [(max(prod(self.grid[i+1:]), 1), max(extent, 1) if prod(self.grid[:i]) > 1 else None)
                for i, extent in enumerate(self.grid)]

    def coordinate_mask(self, axis):
        # Range entry already guarantees 0 <= coordinate < extent. Keeping its
        # known high bits zero exposes consecutive addresses after i32 arithmetic.
        extent = self.grid[axis]
        return (1 << (extent - 1).bit_length()) - 1 if 0 < extent < 2**31 else None

    def c(self, *, managed=False, explicit_range=False, pair=None):
        count = prod(self.grid)
        needs_inputs = any(b >= 0 for b in self.bindings)
        missing = [f'!{name}' for name, needed in [('inputs', needs_inputs), ('outputs', self.output_steps),
                                                   ('workspace', self.scratch_stride)] if needed]
        decl = 'int armkit_run_grid_partition' if managed else 'static int aks_worker_range_impl'
        extra = ', int (*stopped)(void *), void *ctx, uint64_t *completed' if managed else ''
        partition = 'uint32_t lane, uint32_t workers' if managed else 'uint64_t begin, uint64_t end'
        if explicit_range:
            decl = 'int armkit_run_bound_range'
            partition = 'uint32_t lane, uint64_t begin, uint64_t end'
            extra = ', uint64_t *completed'
        lines = [
            f'{decl}(void **inputs, void **outputs, const int64_t *strides,',
            f'                      void *workspace, {partition}{extra}) {{',
        ]
        if explicit_range:
            lines += ['  *completed = 0;', f'  if (begin > end || end > {count}ULL) return -1;']
        elif managed:
            lines += ['  *completed = 0;',
            '  if (workers == 0 || lane >= workers) return -1;',
            f'  const uint64_t whole = {count}ULL / workers, extra = {count}ULL % workers;',
            '  const uint64_t begin = whole * lane + (lane < extra ? lane : extra);',
            '  const uint64_t end = begin + whole + (lane < extra);']
        else:
            lines.append(f'  if (begin > end || end > {count}ULL) return -1;')
        lines += [
            '  if (begin == end) return 0;',
            *(['  if ('+' || '.join(missing)+') return -1;'] if missing else []),
            f'  void *in[{max(1,len(self.bindings))}], *out[{max(1,len(self.output_steps))}];',
            f'  int32_t coord[{len(self.grid)}];',
        ]
        if self.stack_bytes:
            lines.append(f'  _Alignas(64) unsigned char scratch[{self.stack_bytes}];')
        elif managed:
            lines.append(f'  void *scratch=(void *)((uintptr_t)workspace + {self.scratch_stride}ULL*lane);')
        else:
            lines.append('  void *scratch=workspace;')
        for i, b in enumerate(self.bindings):
            value = f'inputs[{b}]' if b >= 0 else f'&coord[{-1-b}]'
            lines.append(f'  in[{i}] = {value};')
        if pair is not None:
            from .segment_interleave import c_pair, c_setup, c_host_range
        if pair is not None and managed:
            lines.extend(c_setup(pair, count))
        lines.append('  for (uint64_t p=begin; p<end; ++p) {')
        if managed and not explicit_range:
            lines.append('    if (stopped(ctx)) { *completed = p-begin; return 0; }')
        if pair is not None and managed:
            lines.extend(c_pair(pair, managed and not explicit_range))
        for axis, (divisor, extent) in enumerate(self.coordinates()):
            if -1-axis in self.bindings:
                value = f'(p/{divisor}ULL)'
                if extent is not None:
                    value += f'%{extent}ULL'
                mask = self.coordinate_mask(axis)
                if mask is not None:
                    value = f'(({value}) & {mask}ULL)'
                lines.append(f'    coord[{axis}]=(int32_t)({value});')
        for i, step in enumerate(self.output_steps):
            lines.append(f'    out[{i}]=(void *)((uintptr_t)outputs[{i}]+p*{step}ULL);')
        lines.append('    int status=aks_kernel(in,out,strides,scratch);')
        lines.append('    if (status) { *completed = p-begin; return status; }' if managed
                     else '    if (status) return status;')
        lines.extend(['  }', *(['  *completed = end-begin;'] if managed else []), '  return 0;', '}'])
        if not managed:
            entry = 'aks_worker_range_impl'
            if pair is not None:
                lines.extend(c_host_range(pair, count))
                entry = 'aks_interleaved_range'
            lines += [
                'int armkit_run_range(void **inputs, void **outputs, const int64_t *strides,',
                '                     void *workspace, uint64_t begin, uint64_t end) {',
                f'  return {entry}(inputs,outputs,strides,workspace,begin,end);', '}',
                'int armkit_run_worker(void **inputs, void **outputs, const int64_t *strides,',
                '                      void *workspace, uint32_t lane, uint32_t workers) {',
                '  if (lane >= workers) return -1;',
                f'  const uint64_t width = {count}ULL / workers, extra = {count}ULL % workers;',
                '  const uint64_t begin = lane * width + (lane < extra ? lane : extra);',
                '  const uint64_t end = begin + width + (lane < extra);',
                f'  if (workspace) workspace = (void *)((uintptr_t)workspace + lane * {self.scratch_stride}ULL);',
                f'  return {entry}(inputs,outputs,strides,workspace,begin,end);', '}']
        return '\n'.join(lines)+'\n'

    def llvm(self, *, managed=False, explicit_range=False, pair=None):
        count = prod(self.grid)
        decl = 'i32 @armkit_run_grid_partition' if managed else 'internal i32 @aks_worker_range_impl'
        extra = ', ptr %stopped, ptr %ctx, ptr %completed' if managed else ''
        partition = 'i32 %lane, i32 %workers' if managed else 'i64 %begin, i64 %end'
        if explicit_range:
            decl = 'i32 @armkit_run_bound_range'
            partition = 'i32 %lane, i64 %begin, i64 %end'
            extra = ', ptr %completed'
        lines = [
            f'define {decl}(ptr %inputs, ptr %outputs, ptr %strides, ptr %workspace, {partition}{extra}) {{',
            'entry:',
            *(['  store i64 0, ptr %completed'] if managed else []),
            *([f'  %scratch = alloca i8, i64 {self.stack_bytes}, align 64'] if self.stack_bytes else []),
        ]
        if managed and not explicit_range:
            lines.append('  %valid = icmp ult i32 %lane, %workers')
        else:
            lines += ['  %ordered = icmp ule i64 %begin, %end', f'  %fits = icmp ule i64 %end, {count}',
                      '  %valid = and i1 %ordered, %fits']
        lines += [
            '  br i1 %valid, label %setup, label %invalid',
            'invalid:', '  ret i32 -1', 'setup:']
        if explicit_range:
            lines += ['  %l = zext i32 %lane to i64', '  %len = sub i64 %end, %begin']
        elif managed:
            lines += [
            '  %l = zext i32 %lane to i64', '  %w = zext i32 %workers to i64',
            f'  %whole = udiv i64 {count}, %w', f'  %extra = urem i64 {count}, %w',
            '  %early = icmp ult i64 %l, %extra', '  %prefix = select i1 %early, i64 %l, i64 %extra',
            '  %base = mul i64 %l, %whole', '  %begin = add i64 %base, %prefix',
            '  %more = zext i1 %early to i64', '  %len = add i64 %whole, %more',
            '  %end = add i64 %begin, %len']
        lines += [
            f'  %in = alloca ptr, i64 {max(1,len(self.bindings))}',
            f'  %out = alloca ptr, i64 {max(1,len(self.output_steps))}',
        ]
        lines += ['  %empty = icmp eq i64 %begin, %end',
                  '  br i1 %empty, label %done, label %check', 'check:']
        required = [name for name, needed in [('inputs', any(b>=0 for b in self.bindings)),
                    ('outputs', self.output_steps), ('workspace', self.scratch_stride)] if needed]
        for i, name in enumerate(required):
            lines += [f'  %missing{i} = icmp eq ptr %{name}, null',
                      f'  br i1 %missing{i}, label %invalid, label %present{i}', f'present{i}:']
        lines += ['  br label %bind', 'bind:']
        if managed and not self.stack_bytes:
            lines += [f'  %wb = mul i64 %l, {self.scratch_stride}',
                      '  %scratch = getelementptr i8, ptr %workspace, i64 %wb']
        for axis in range(len(self.grid)):
            if -1-axis in self.bindings:
                lines.append(f'  %c{axis} = alloca i32')
        for i, b in enumerate(self.bindings):
            if b >= 0:
                lines += [f'  %ip{i} = getelementptr ptr, ptr %inputs, i64 {b}',
                          f'  %iv{i} = load ptr, ptr %ip{i}']
            value = f'%iv{i}' if b >= 0 else f'%c{-1-b}'
            lines += [f'  %is{i} = getelementptr ptr, ptr %in, i64 {i}',
                      f'  store ptr {value}, ptr %is{i}']
        for i in range(len(self.output_steps)):
            lines += [f'  %op{i} = getelementptr ptr, ptr %outputs, i64 {i}',
                      f'  %ov{i} = load ptr, ptr %op{i}',
                      f'  %os{i} = getelementptr ptr, ptr %out, i64 {i}']
        if pair is not None:
            from .codegen import LLVM_TYPES
            ty = LLVM_TYPES[pair.dtype]
            buffers = ', '.join(f'ptr %iv{i}' for i,b in enumerate(self.bindings) if b >= 0)
            lines += [f'  %results = alloca {ty}, i64 2',
                      f'  %paired = call i1 @aks_segment_layout({buffers}, ptr %ov0, ptr %strides, i64 %begin, i64 %end)']
        backedge = ', [%afterpair, %commitsecond]' if pair is not None else ''
        lines += ['  br label %test', 'test:', '  %p = phi i64 [%begin, %bind], [%next, %advance]'+backedge,
                  '  %active = icmp ult i64 %p, %end', '  br i1 %active, label %body, label %done',
                  'body:']
        if managed and not explicit_range:
            lines += ['  %stop = call i32 %stopped(ptr %ctx)', '  %halt = icmp ne i32 %stop, 0',
                      '  br i1 %halt, label %cancel, label %compute', 'cancel:',
                      '  %partial = sub i64 %p, %begin', '  store i64 %partial, ptr %completed',
                      '  ret i32 0', 'compute:']
        if pair is not None:
            lines += ['  %second = add i64 %p, 1', '  %twoleft = icmp ult i64 %second, %end',
                      '  %attempt = and i1 %paired, %twoleft',
                      '  br i1 %attempt, label %attemptpair, label %individual', 'attemptpair:',
                      f'  %got = call i1 @aks_segment_pair({buffers}, ptr %results, i64 %p)',
                      '  br i1 %got, label %commitfirst, label %individual', 'commitfirst:',
                      f'  %firstval = load {ty}, ptr %results',
                      f'  %firstout = getelementptr {ty}, ptr %ov0, i64 %p',
                      f'  store {ty} %firstval, ptr %firstout']
            if managed and not explicit_range:
                lines += ['  %stop2 = call i32 %stopped(ptr %ctx)', '  %halt2 = icmp ne i32 %stop2, 0',
                          '  br i1 %halt2, label %afterfirst, label %commitsecond', 'afterfirst:',
                          '  %nfirst = sub i64 %second, %begin', '  store i64 %nfirst, ptr %completed', '  ret i32 0']
            else:
                lines.append('  br label %commitsecond')
            lines += ['commitsecond:', f'  %r2 = getelementptr {ty}, ptr %results, i64 1',
                      f'  %secondval = load {ty}, ptr %r2', f'  %secondout = getelementptr {ty}, ptr %ov0, i64 %second',
                      f'  store {ty} %secondval, ptr %secondout', '  %afterpair = add i64 %p, 2',
                      '  br label %test', 'individual:']
        for axis, (divisor, extent) in enumerate(self.coordinates()):
            if -1-axis in self.bindings:
                value = f'%q{axis}'
                lines.append(f'  {value} = udiv i64 %p, {divisor}')
                if extent is not None:
                    lines.append(f'  %r{axis} = urem i64 {value}, {extent}')
                    value = f'%r{axis}'
                mask = self.coordinate_mask(axis)
                if mask is not None:
                    lines.append(f'  %bounded{axis} = and i64 {value}, {mask}')
                    value = f'%bounded{axis}'
                lines += [f'  %v{axis} = trunc i64 {value} to i32',
                          f'  store i32 %v{axis}, ptr %c{axis}']
        for i, step in enumerate(self.output_steps):
            lines += [f'  %ob{i} = mul i64 %p, {step}',
                      f'  %at{i} = getelementptr i8, ptr %ov{i}, i64 %ob{i}',
                      f'  store ptr %at{i}, ptr %os{i}']
        scratch = '%scratch' if managed or self.stack_bytes else '%workspace'
        lines += [f'  %rc = call i32 @aks_kernel(ptr %in, ptr %out, ptr %strides, ptr {scratch})',
                  '  %ok = icmp eq i32 %rc, 0', '  br i1 %ok, label %advance, label %failed',
                  'advance:', '  %next = add i64 %p, 1', '  br label %test',
                  'failed:', *(['  %prior = sub i64 %p, %begin', '  store i64 %prior, ptr %completed'] if managed else []),
                  '  ret i32 %rc', 'done:', *(['  store i64 %len, ptr %completed'] if managed else []),
                  '  ret i32 0', '}']
        if not managed:
            lines += [
                '@armkit_run_range = alias i32 (ptr, ptr, ptr, ptr, i64, i64), ptr @aks_worker_range_impl',
                'define i32 @armkit_run_worker(ptr %inputs, ptr %outputs, ptr %strides, ptr %workspace, i32 %lane, i32 %workers) {',
                '  %valid = icmp ult i32 %lane, %workers', '  br i1 %valid, label %run, label %invalid',
                'invalid:', '  ret i32 -1', 'run:',
                '  %l = zext i32 %lane to i64', '  %w = zext i32 %workers to i64',
                f'  %width = udiv i64 {count}, %w', f'  %extra = urem i64 {count}, %w',
                '  %early = icmp ult i64 %l, %extra', '  %prefix = select i1 %early, i64 %l, i64 %extra',
                '  %base = mul i64 %l, %width', '  %begin = add i64 %base, %prefix',
                '  %more = zext i1 %early to i64', '  %length = add i64 %width, %more',
                '  %end = add i64 %begin, %length',
                f'  %offset = mul i64 %l, {self.scratch_stride}',
                '  %address = getelementptr i8, ptr %workspace, i64 %offset',
                '  %missing = icmp eq ptr %workspace, null',
                '  %scratch = select i1 %missing, ptr null, ptr %address',
                '  %rc = tail call i32 @aks_worker_range_impl(ptr %inputs, ptr %outputs, ptr %strides, ptr %scratch, i64 %begin, i64 %end)',
                '  ret i32 %rc', '}']
        return '\n'.join(lines)+'\n'
