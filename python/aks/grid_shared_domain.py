"""Static owner-local scheduling of independent immutable-read domains."""
import ctypes
import hashlib
import math
from pathlib import Path


def common_axes(grid, reads, workers, *, minimum=2):
    """Keep two owner waves; selection separately checks amortized packing work."""
    if not reads or type(workers) is not int or workers < 1:
        return ()
    common = set(range(len(grid)))
    for read in reads:
        common.intersection_update(read.axes)
    axes = tuple(sorted(common))
    count = math.prod(grid[a] for a in axes)
    return axes if axes and minimum * workers <= count <= 2147483647 else ()


def ordered_reads(plan):
    return tuple(r for shape in dict.fromkeys(r.grid for r in plan.reads)
                 for r in plan.reads if r.grid == shape)


def source(plan):
    """Only scheduling is emitted here; numerical stages remain ordinary IR."""
    common = plan.domain_axes
    lines = ['''#include <stdint.h>
#include <stddef.h>
typedef int (*kernel_fn)(const void **, void **, const int64_t *, void *);
typedef struct { kernel_fn function; const void **inputs; void **outputs;
                 const int64_t *strides; void *workspace; } task;
typedef struct { uint64_t step; int32_t axis; } pointer;
typedef struct { task value; const pointer *inputs; uint64_t input_count;
                 const pointer *outputs; uint64_t output_count; uint64_t workspace_step;
                 const uint64_t *dependencies; uint64_t dependency_count; } stage;
int aks_kernel(const void **inputs, void **outputs, const int64_t *strides, void *workspace) {
  const stage *stages = inputs[0];
  uint64_t domain = *(const int32_t *)inputs[1];''']
    if plan.domain_partition:
        _, parts = plan.domain_partition
        lines += [f'  uint64_t part = domain % {parts};', f'  domain /= {parts};']
    lines.append('  int32_t original[3] = {0};')
    for axis in reversed(common):
        lines += [f'  original[{axis}] = domain % {plan.grid[axis]};',
                  f'  domain /= {plan.grid[axis]};']
    reads = ordered_reads(plan)
    programs = {id(r): p for r, p in zip(plan.reads, plan.preparations)}
    for index, read in enumerate((*reads, None)):
        compute = read is None
        shape = plan.grid if compute else read.grid
        axes = tuple(range(len(shape))) if compute else (*read.axes, *((-1,) if read.iteration else ()))
        program = plan.computation if compute else programs[id(read)]
        ni = len(program.kernel.inputs) + int(compute)
        no = len(program.kernel.outputs)
        loops = [a for a in range(len(shape)) if axes[a] not in common]
        guard = plan.preparation_guards[index] if plan.preparation_guards and not compute else None
        if guard is not None:
            from .grid_preparation_guards import expression
            lines.append('  if (' + expression(guard, len(plan.reads)) + ') {')
        lines += ['  {', '    int32_t coordinates[3] = {0};']
        for local, axis in enumerate(axes):
            if axis in common:
                lines.append(f'    coordinates[{local}] = original[{axis}];')
        for axis in loops:
            start, end = '0', str(shape[axis])
            if compute and plan.domain_partition and axis == plan.domain_partition[0]:
                parts = plan.domain_partition[1]
                start = f'(part * {shape[axis]}ULL) / {parts}'
                end = f'((part + 1) * {shape[axis]}ULL) / {parts}'
            lines.append(f'    for (coordinates[{axis}] = {start}; coordinates[{axis}] < {end}; ++coordinates[{axis}]) {{')
        linear, compact = '0ULL', '0ULL'
        for axis, extent in enumerate(shape):
            linear = f'(({linear}) * {extent}ULL + coordinates[{axis}])'
            if axes[axis] not in common:
                compact = f'(({compact}) * {extent}ULL + coordinates[{axis}])'
        offset = str(plan.domain_bytes) if compute else f'{read.base}ULL + ({compact}) * {read.bytes}ULL'
        lines += [f'    const stage *s = &stages[{index}];',
                  f'    uint64_t linear = {linear};',
                  f'    const void *in[{max(1, ni)}]; void *out[{max(1, no)}];',
                  f'    for (uint64_t i=0; i<{ni}; ++i) {{',
                  '      pointer p=s->inputs[i];',
                  '      in[i]=p.axis >= 0 ? (const void *)&coordinates[p.axis] :',
                  '        (const void *)((uintptr_t)s->value.inputs[i] + p.step*linear);', '    }']
        if compute:
            lines.append(f'    in[{ni-1}] = workspace;')
        lines += [f'    for (uint64_t i=0; i<{no}; ++i)',
                  '      out[i]=(void *)((uintptr_t)s->value.outputs[i]+s->outputs[i].step*linear);',
                  f'    void *scratch = (char *)workspace + {offset};',
                  '    int status=s->value.function(in,out,s->value.strides,scratch);',
                  '    if (status) return status;']
        lines += ['    }'] * len(loops)
        lines.append('  }')
        if guard is not None:
            lines.append('  }')
    lines += ['  return 0;', '}', f'uint64_t aks_workspace_size(void) {{ return {plan.private_stride}ULL; }}']
    return '\n'.join(lines) + '\n'


def metadata(plan, compiler):
    return dict(abi=2, backend='c', flags=['-std=c11', '-O3', '-shared', '-fPIC'],
                toolchain=compiler.identity, domain_adapter=1, workspace_bytes=plan.private_stride,
                source_sha256=hashlib.sha256(source(plan).encode()).hexdigest())


class DomainBinary:
    def __init__(self, library, artifact):
        self.library, self.metadata = Path(library), artifact
        self._handle = ctypes.CDLL(str(library))
        self._call = self._handle.aks_kernel
        self._call.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                               ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p]
        self._call.restype = ctypes.c_int
        query = self._handle.aks_workspace_size
        query.argtypes, query.restype = [], ctypes.c_uint64
        if query() != artifact['metadata']['workspace_bytes']:
            raise ValueError('domain adapter workspace mismatch')


def compile_domain(plan, compiler):
    library, saved = compiler._build_artifact(source(plan), 'c', metadata(plan, compiler))
    return DomainBinary(library, saved)


def launch(pool, shared, groups, compute, private, retained):
    from .grid_launch import _GridPointer, _GridStage, _NativeGraphSequence, _NativeGrid
    from .pool import _Task
    descriptors = [s for stages in groups.values() for s in stages] + [compute]
    stages = (_GridStage * len(descriptors))(*descriptors)
    inputs = (ctypes.c_void_p * 2)(ctypes.addressof(stages), 0)
    rules = (_GridPointer * 2)(_GridPointer(0, -1), _GridPointer(0, 0))
    task = _Task(ctypes.cast(shared.domain._call, ctypes.c_void_p), inputs, None, None, private.ctypes.data)
    wrapper = (_GridStage * 1)(_GridStage(task, rules, 2, None, 0, shared.lowering.private_stride, None, 0))
    count = shared.lowering.domain_count
    graph = _NativeGrid(pool, wrapper, (count,), slots=min(count, len(pool.cpus)))
    retained.extend((stages, inputs, rules, shared.domain))
    return _NativeGraphSequence(pool, (graph,)), count
