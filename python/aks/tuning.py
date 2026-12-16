"""Explicit, correctness-checked schedule search; never changes global defaults."""

from dataclasses import dataclass, fields, replace
from itertools import product
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np

from .schedule import Schedule
from .composition import ExpressionPartition, plan_composition
from .target import Target
from .types import DType
from .output_layout import validate_output_view
from .runtime import file_hash
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary
from .tuning_resources import PreflightPolicy, validate_preflight
from .tuning_batch import validate_batch_policy, validate_calibration
from .tuning_workspace import (workspace_policy, validate_workspace_report, workspace_request,
                               workspace_available, plan_workspace)
from .tuning_order import prepare_search_order, validate_order_report, validate_search_order
from .tuning_rounds import paired_rounds, balanced_order, report_order
from .tuning_equivalence import execution_identity, supports_entry, validate_equivalence
from .artifact_reuse import artifact_scope
from .compilation_reuse import compilation_scope, emission_replay_scope
from .tuning_progress import notify as _notify


_TIMINGS = {'checked': 'checked-prepared-host-wall-ns', 'native': 'native-prepared-monotonic-raw-ns'}


def _timing(objective):
    if not isinstance(objective, str) or objective not in _TIMINGS:
        raise ValueError('objective must be checked or native')
    return _TIMINGS[objective]


def _parallel_entry(value):
    if not isinstance(value, str) or value not in ('native', 'python'):
        raise ValueError('parallel_entry must be native or python')
    return {'buffer_checks': value, 'dispatch': 'native' if value == 'native' else 'ctypes'}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class TuningConfig:
    schedule: Schedule
    backend: str = 'llvm'
    partition: ExpressionPartition | None = None

    def __post_init__(self):
        if not isinstance(self.schedule, Schedule) or self.backend not in ('llvm', 'c'):
            raise ValueError('a tuning configuration requires Schedule and llvm/c backend')
        if self.partition is not None:
            if not isinstance(self.partition, ExpressionPartition) or self.schedule.matrix_engine != 'sme':
                raise ValueError('partitioned tuning requires SME and ExpressionPartition')
            vector = self.partition.vector_schedule
            if self.partition._serial_stages and (self.schedule.threads < 2 or vector.threads != 1):
                raise ValueError('serial-stage partitions require a graph worker budget and serial vector schedule')
            if self.schedule.math_mode != vector.math_mode:
                raise ValueError('partition stages must share numerical contracts')
            if vector.threads not in (1, self.schedule.threads):
                raise ValueError('partition vector threads must be one or match matrix threads')
            if vector.output_layout != self.schedule.output_layout:
                raise ValueError('partition stages must share output layout')

    def to_dict(self):
        return {'schedule': self.schedule.to_dict(), 'backend': self.backend,
                **({'partition': self.partition.to_dict()} if self.partition is not None else {})}

    @classmethod
    def from_dict(cls, data):
        if (not isinstance(data, dict) or not {'schedule', 'backend'} <= set(data)
                or set(data) - {'schedule', 'backend', 'partition'}):
            raise ValueError('invalid tuning configuration record')
        return cls(Schedule(**data['schedule']), data['backend'],
                   ExpressionPartition.from_dict(data['partition']) if 'partition' in data else None)


def _composition_plan(config, compiler, kernel, target, pool):
    if pool is None:
        raise ValueError('partitioned tuning requires an explicit pool')
    plan = plan_composition(kernel, compiler=compiler, target=target, backend=config.backend,
        matrix_schedule=(replace(config.schedule, threads=1) if config.partition._serial_stages else config.schedule),
        vector_schedule=config.partition.vector_schedule,
        materialize=config.partition.materialize, workers=(config.schedule.threads
            if config.schedule.threads > 1 else len(pool.cpus)),
        column_major=config.partition.column_major, _pack_fanout=config.partition._pack_fanout,
        _shared_demand=config.partition._shared_demand,
        _shared_producers=config.partition._shared_producers)
    if config.partition._reuse_scratch:
        plan = replace(plan, _reuse_scratch=True)
    if len(set(plan.output_ids)) != len(plan.output_ids):
        raise NotImplementedError('partitioned tuning cannot bind duplicate roots to distinct outputs')
    return plan


def _inspect_candidate(config, compiler, kernel, target, pool, inputs=None, outputs=None):
    if config.partition is not None:
        plan = _composition_plan(config, compiler, kernel, target, pool)
        if config.partition.reuse_preparations:
            from .composition_preparation import _inspect_composition_preparations, _preparation_estimate
            preparation = _inspect_composition_preparations(plan, inputs, outputs=outputs, hoist_single=True,
                compiler=compiler, bounded_lookahead=config.partition._bounded_preparation)
            if not preparation.layout.groups:
                raise NotImplementedError('composition has no reusable or early operand preparations')
            return _preparation_estimate(preparation, plan, compiler)
        return plan.compilation_estimate
    return compiler.inspect(kernel, backend=config.backend, schedule=config.schedule, target=target)


def _build_candidate(config, compiler, kernel, target, pool, inputs=None, outputs=None):
    if pool is not None and 1 < config.schedule.threads < len(pool.cpus):
        pool = pool._worker_view(config.schedule.threads)
    if config.partition is not None:
        plan = _composition_plan(config, compiler, kernel, target, pool)
        if config.partition.reuse_preparations:
            from .composition_preparation import _build_prepared_composition
            return _build_prepared_composition(plan, compiler, pool, inputs, outputs,
                                               bounded_lookahead=config.partition._bounded_preparation)
        return plan.build(compiler, pool=pool)
    return compiler.build(kernel, backend=config.backend, schedule=config.schedule,
                          target=target, **({'pool': pool} if config.schedule.threads > 1 else {}))


def _prepare_candidate(config, executable, inputs, outputs, launch_options, scratch):
    if config.partition is not None:
        parent = scratch.get('workspace')
        scratch = dict(scratch)
        if 'workspace' in scratch:
            scratch['workspace'] = scratch['workspace'].reshape(-1).view(np.uint8)
        call = executable.prepare(**inputs, outputs=outputs, **launch_options, **scratch)
        if parent is not None:
            call.graph._retain_buffer_metadata((parent,))
        return call
    if config.schedule.threads > 1:
        return executable.prepare_launch(**inputs, outputs=outputs, **launch_options, **scratch)
    return executable.prepare(**inputs, outputs=outputs, **scratch)


def _candidate_binaries(config, executable, call=None):
    if config.partition is not None:
        children = []
        stages = (tuple(c.executable for c in call.graph.original_calls) if call is not None
                  else executable.executable.children)
        for stage in stages:
            children.extend(getattr(stage, 'artifact_children', getattr(stage, 'children', (stage,))))
        preparation = getattr(executable, '_preparation', None)
        if preparation is not None:
            children.extend(binary for _, _, binary in preparation.stages)
        return tuple(dict.fromkeys(children))
    if config.schedule.threads > 1:
        return tuple(dict.fromkeys(getattr(executable, 'artifact_children', executable.children)))
    return (executable,)


def _gemm_task_axes(task_axes):
    if (not isinstance(task_axes, (tuple, list)) or not task_axes
            or any(type(axis) is not int or axis not in (0, 1) for axis in task_axes)
            or len(set(task_axes)) != len(task_axes)):
        raise ValueError('task_axes requires unique GEMM output axes (0 or 1)')
    return tuple(task_axes)


def _shared_packings(values):
    if (not isinstance(values, (tuple, list)) or not values
            or any(type(value) is not bool for value in values)
            or len(set(values)) != len(values)):
        raise ValueError('shared_packings requires unique boolean choices')
    return tuple(values)


def _gemm_task_shapes(values, threads):
    if (not isinstance(values, (tuple, list))
            or any(not isinstance(shape, (tuple, list)) or len(shape) != 2
                   or any(type(v) is not int or v < 0 for v in shape)
                   or not any(shape) for shape in values)):
        raise ValueError('task_shapes requires unique two-dimensional nonnegative GEMM extents')
    shapes = tuple(tuple(shape) for shape in values)
    if len(set(shapes)) != len(shapes):
        raise ValueError('task_shapes requires unique shapes')
    if shapes and threads < 2:
        raise ValueError('task_shapes requires multiple threads')
    return shapes


def _preparation_split_choices(values, threads):
    if (not isinstance(values, (tuple, list)) or not values
            or any(type(value) is not int or value < 1 or value > threads for value in values)
            or len(set(values)) != len(values)):
        raise ValueError('preparation_splits requires unique positive integers no greater than threads')
    return tuple(values)


def _za_export_choices(values):
    if (not isinstance(values, (tuple, list)) or not values
            or any(type(value) is not int or value not in (1, 2, 4) for value in values)
            or len(set(values)) != len(values)):
        raise ValueError('za_export_rows requires unique ordered choices from 1, 2, 4')
    return tuple(values)


def _gemm_launch_candidates(schedule, backend, threads, task_axes, shared_packings, task_shapes,
                            preparation_splits=(1,)):
    yield TuningConfig(schedule, backend)
    if threads > 1:
        for shared in shared_packings:
            splits = preparation_splits if shared and schedule.matrix_engine == 'sme' else (1,)
            for split in splits:
                for axis in task_axes:
                    for policy in ('caller', 'static', 'dynamic'):
                        yield TuningConfig(replace(schedule, threads=threads, task_policy=policy,
                            task_axis=axis, shared_packing=shared, preparation_splits=split), backend)
                for shape in task_shapes:
                    for policy in ('caller', 'static', 'dynamic'):
                        yield TuningConfig(replace(schedule, threads=threads, task_policy=policy,
                            task_shape=shape, shared_packing=shared, preparation_splits=split), backend)


def fp32_gemm_candidates(target, *, backend='llvm', threads=1, packing_orders=('source',),
                         rhs_packings=(False,), tile_orders=('row-major',),
                         sve_tiles=((1,4),(4,4)), sve_loops=('masked',),
                         task_axes=(0,), output_layout='contiguous', shared_packings=(False,),
                         task_shapes=(), sme_tiles=((1,1),(1,2),(1,4)), za_packings=(False,),
                         streaming_packings=(False,), preparation_splits=(1,)):
    """Enumerate engine/tile/launch choices, preserving serial direct candidates.

    shared_packings expands parallel launches only; packing remains timed on
    every invocation and no mutable packed values are cached between calls.
    task_shapes adds explicit output grids and requires multiple threads.
    sme_tiles specifies (row vectors, column vectors) within four ZA tiles.
    za_packings adds explicit FP32 transpose-packing choices on SME only.
    streaming_packings expands ZA-packed choices only; other paths remain once.
    preparation_splits expands shared SME launches only; serial/private/SVE
    paths remain once. Nondefault choices require shared_packings to include True.
    """
    if type(threads) is not int or threads < 1:
        raise ValueError('threads must be a positive integer')
    task_axes = _gemm_task_axes(task_axes)
    shared_packings = _shared_packings(shared_packings)
    task_shapes = _gemm_task_shapes(task_shapes, threads)
    preparation_splits = _preparation_split_choices(preparation_splits, threads)
    if preparation_splits != (1,) and True not in shared_packings:
        raise ValueError('preparation_splits requires shared_packings to include True')
    Schedule(output_layout=output_layout)
    if (not isinstance(sme_tiles, (tuple, list)) or not sme_tiles
            or any(not isinstance(tile, (tuple, list)) or len(tile) != 2
                   or any(type(v) is not int or v < 1 for v in tile)
                   or tile[0] * tile[1] > 4 for tile in sme_tiles)
            or len({tuple(tile) for tile in sme_tiles}) != len(sme_tiles)):
        raise ValueError('sme_tiles requires unique positive (rows, vectors) pairs within four ZA tiles')
    if (not isinstance(za_packings, (tuple, list)) or not za_packings
            or any(type(value) is not bool for value in za_packings)
            or len(set(za_packings)) != len(za_packings)):
        raise ValueError('za_packings requires unique boolean choices')
    if (not isinstance(streaming_packings, (tuple, list)) or not streaming_packings
            or any(type(value) is not bool for value in streaming_packings)
            or len(set(streaming_packings)) != len(streaming_packings)):
        raise ValueError('streaming_packings requires unique boolean choices')
    if True in streaming_packings and True not in za_packings:
        raise ValueError('streaming_packings=True requires True in za_packings')
    if (not isinstance(sve_tiles,(tuple,list)) or not sve_tiles
            or any(not isinstance(tile,(tuple,list)) or len(tile)!=2
                   or any(type(v) is not int for v in tile)
                   or tile[0] not in (1,2,4,8) or tile[1] not in (1,2,3,4)
                   or tile[0]*tile[1]>16 for tile in sve_tiles)
            or len({tuple(tile) for tile in sve_tiles})!=len(sve_tiles)):
        raise ValueError('sve_tiles requires unique (rows, vectors) pairs within the SVE accumulator limit')
    if (not isinstance(sve_loops,(tuple,list)) or not sve_loops
            or any(not isinstance(v,str) or v not in ('masked','split','split-full') for v in sve_loops)
            or len(set(sve_loops))!=len(sve_loops)):
        raise ValueError('sve_loops requires unique supported loop modes')
    if (not isinstance(packing_orders, (tuple, list)) or not packing_orders
            or any(not isinstance(order, str) or order not in ('source', 'panel', 'panel-split')
                   for order in packing_orders)
            or len(set(packing_orders)) != len(packing_orders)):
        raise ValueError('packing_orders must be a nonempty ordered list or tuple of unique SME packing orders')
    if (not isinstance(rhs_packings, (tuple, list)) or not rhs_packings
            or any(type(value) is not bool for value in rhs_packings)
            or len(set(rhs_packings)) != len(rhs_packings)):
        raise ValueError('rhs_packings must be a nonempty ordered list or tuple of unique booleans')
    if (not isinstance(tile_orders, (tuple, list)) or not tile_orders
            or any(not isinstance(order, str) or order not in ('row-major', 'column-major') for order in tile_orders)
            or len(set(tile_orders)) != len(tile_orders)):
        raise ValueError('tile_orders must be a nonempty ordered list or tuple of unique tile orders')
    schedules = []
    if {'sme', 'sve', 'sve2', 'sme-f32f32'} <= set(target.features) and target.sme_bits:
        lanes = target.sme_bits // 32
        schedules += [Schedule(matrix_engine='sme', tile=(lanes * m, lanes * n, 32),
                               packing_order=order, pack_rhs=pack_rhs, tile_order=tile_order,
                               za_pack=za_pack, streaming_packing=streaming)
                      for order in packing_orders for pack_rhs in rhs_packings
                      for tile_order in tile_orders for m, n in sme_tiles for za_pack in za_packings
                      for streaming in (streaming_packings if za_pack else (False,))]
    if 'sve' in target.features and target.sve_bits:
        lanes = target.sve_bits // 32
        schedules += [Schedule(matrix_engine='sve',tile=(m,lanes*vectors,1),vector_loop=mode)
                      for mode in sve_loops for m,vectors in sve_tiles]
    result = []
    for schedule in schedules:
        schedule = replace(schedule, output_layout=output_layout)
        result.extend(_gemm_launch_candidates(schedule, backend, threads, task_axes,
                                              shared_packings, task_shapes, preparation_splits))
    return tuple(result)


def packed_gemm_candidates(target, dtype, *, backend='llvm', threads=1,
                           za_tiles=(1, 2, 4), k_blocks=(32,), tile_orders=('row-major',),
                           block_scaled=False, scale_pairings=(False,), bf16_mode='strict',
                           task_axes=(0,), output_layout='contiguous', shared_packings=(False,),
                           task_shapes=(), za_export_rows=(1,)):
    """Enumerate packed SME schedules without changing datatype or scale boundaries.

    BF16 requires explicit bf16_mode='sme-standard'. Unsupported hardware yields
    no candidates, not a scalar fallback with different numerical semantics.
    shared_packings expands parallel launches only; serial choices remain.
    task_shapes adds explicit output grids and requires multiple threads.
    za_export_rows expands raw-product output dataflows only. The default keeps
    original candidates and ordering; block-scaled INT8 requires (1,).
    """
    if not isinstance(target, Target): raise TypeError('expected Target')
    try:
        dtype = DType(dtype)
    except (TypeError, ValueError):
        raise ValueError('packed GEMM dtype must be i8, f16 or bf16') from None
    if dtype not in (DType.I8, DType.F16, DType.BF16):
        raise ValueError('packed GEMM dtype must be i8, f16 or bf16')
    if backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
    if type(threads) is not int or threads < 1: raise ValueError('threads must be a positive integer')
    task_axes = _gemm_task_axes(task_axes)
    shared_packings = _shared_packings(shared_packings)
    task_shapes = _gemm_task_shapes(task_shapes, threads)
    za_export_rows = _za_export_choices(za_export_rows)
    Schedule(output_layout=output_layout)
    if type(block_scaled) is not bool or (block_scaled and dtype != DType.I8):
        raise ValueError('block_scaled requires signed INT8')
    if block_scaled and za_export_rows != (1,):
        raise ValueError('za_export_rows requires raw, not block-scaled, matrix products')
    if bf16_mode != ('sme-standard' if dtype == DType.BF16 else 'strict'):
        raise ValueError('BF16 candidates require explicit sme-standard; other dtypes require strict bf16_mode')
    group_width = 4 if dtype == DType.I8 else 2
    for name, values, valid in (
        ('za_tiles', za_tiles, lambda v: type(v) is int and 1 <= v <= 4),
        ('k_blocks', k_blocks, lambda v: type(v) is int and v > 0 and v % group_width == 0),
        ('tile_orders', tile_orders, lambda v: isinstance(v, str) and v in ('row-major', 'column-major')),
        ('scale_pairings', scale_pairings, lambda v: type(v) is bool)):
        if (not isinstance(values, (tuple, list)) or not values or not all(valid(v) for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(name + ' must be a nonempty ordered sequence of unique legal values')
    if True in scale_pairings and not block_scaled:
        raise ValueError('scale_pairings=True requires block_scaled INT8')
    if scale_pairings == (True,) or scale_pairings == [True]:
        if not any(n <= 2 for n in za_tiles): raise ValueError('paired scales require at most two ZA tiles')
    feature = {DType.I8: 'sme-i8i32', DType.F16: 'sme-f16f32', DType.BF16: 'sme-b16f32'}[dtype]
    if not {'sme', 'sve', 'sve2', feature} <= set(target.features) or not target.sme_bits:
        return ()
    lanes = target.sme_bits // 32
    result = []
    for paired in scale_pairings:
        for order in tile_orders:
            for tiles in za_tiles:
                if paired and tiles > 2: continue
                for block in k_blocks:
                    for export_rows in za_export_rows:
                        schedule = Schedule(matrix_engine='sme', tile=(lanes, lanes * tiles, block),
                            tile_order=order, pair_scale_groups=paired, bf16_mode=bf16_mode,
                            output_layout=output_layout, za_export_rows=export_rows)
                        result.extend(_gemm_launch_candidates(schedule, backend, threads, task_axes,
                                                              shared_packings, task_shapes))
    return tuple(result)


def _validate_numerics(schedules):
    schedules = tuple(schedules)
    if len({s.math_mode for s in schedules}) != 1:
        raise ValueError('do not mix math-mode accuracy contracts in one search')
    if len({s.bf16_mode for s in schedules}) != 1:
        raise ValueError('do not mix BF16 numerical contracts in one search')


def schedule_candidates(configurations, *, axes, max_candidates=256):
    """Expand explicit Schedule axes in stable base/axis order, without compiling.

    Invalid combinations fail rather than disappearing. Kernel/target legality
    remains the compiler's responsibility. The raw Cartesian size is bounded
    before expansion; duplicate final configurations retain their first position.
    """
    configs = tuple(configurations)
    if not configs or any(not isinstance(c, TuningConfig) for c in configs):
        raise ValueError('nonempty TuningConfig sequence required')
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError('max_candidates must be a positive integer')
    if not isinstance(axes, dict):
        raise TypeError('axes must be an ordered dictionary of Schedule choices')
    names = {f.name for f in fields(Schedule)}
    count = len(configs)
    for name, values in axes.items():
        if name not in names:
            raise ValueError(f'unknown Schedule axis: {name}')
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError(f'{name} requires a nonempty ordered list or tuple')
        count *= len(values)
    if count > max_candidates:
        raise ValueError(f'raw candidate space {count} exceeds max_candidates={max_candidates}')
    result, seen = [], set()
    for config in configs:
        for values in product(*axes.values()):
            choices = dict(zip(axes, values))
            try:
                candidate = replace(config, schedule=replace(config.schedule, **choices))
            except (ValueError, TypeError) as error:
                raise ValueError(f'invalid Schedule combination {choices}: {error}') from error
            key = _json(candidate.to_dict())
            if key not in seen:
                seen.add(key)
                result.append(candidate)
    _validate_numerics(c.schedule for c in result)
    return tuple(result)


def _input_keys(inputs, key_inputs):
    if (not isinstance(key_inputs, (tuple, list))
            or any(not isinstance(n, str) for n in key_inputs)
            or len(set(key_inputs)) != len(key_inputs)):
        raise ValueError('key_inputs must be an ordered sequence of unique input names')
    keys = {}
    for name in sorted(key_inputs):
        if name not in inputs:
            raise ValueError(f'unknown key input: {name}')
        value = inputs[name]
        if value.shape != () or value.dtype.kind not in 'biuf' or not np.isfinite(value).item():
            raise ValueError(f'key input {name} must be a finite numeric scalar tensor')
        keys[name] = {'dtype': value.dtype.str, 'bytes': value.tobytes().hex()}
    return keys


def _check_input_keys(context, inputs, key_inputs):
    if _input_keys(inputs, key_inputs) != context.get('key_inputs', {}):
        raise RuntimeError('key input changed during tuning or restoration')


def _package_identity():
    package = Path(__file__).parent
    return {p.relative_to(package).as_posix(): file_hash(p) for p in sorted(package.rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.cpp', '.h') and '__pycache__' not in p.parts}


def _context(compiler, target, pool, kernel, inputs, outputs, environment, key_inputs=()):
    from .group_tuning_state import binding_layout
    def signature(array):
        return {'shape': list(array.shape), 'strides': list(array.strides), 'dtype': array.dtype.str}
    return json.loads(_json({'kernel': kernel.to_dict(include_sources=False), 'toolchain': compiler.identity,
        'target': target.to_dict(), 'package': _package_identity(), 'host': platform.node(),
        'system': platform.platform(),
        'cpus': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        'pool_cpus': list(pool.cpus) if pool is not None else [],
        'inputs': {n: signature(a) for n, a in inputs.items()},
        'outputs': [signature(a) for a in outputs], 'environment': environment,
        'bindings': binding_layout(tuple(np.asarray(inputs[name]) for name in sorted(inputs)) +
                                   tuple(np.asarray(a) for a in outputs)),
        **({'key_inputs': _input_keys(inputs, key_inputs)} if key_inputs else {})}))


class TuningResult:
    """Selected prepared call plus an auditable, non-executable measurement record."""

    def __init__(self, call, configuration, report, *, reused=False, executable=None):
        self.call, self.configuration = call, configuration
        self.executable = executable
        self._report = _json(report)
        self.reused = reused

    @property
    def report(self):
        return json.loads(self._report)

    def save(self, path):
        # Exclusive creation preserves prior experiments rather than last-writer wins.
        envelope = {'sha256': hashlib.sha256(self._report.encode()).hexdigest(), 'report': self.report}
        with Path(path).open('x', encoding='utf-8') as stream:
            json.dump(envelope, stream, indent=2, allow_nan=False)
            stream.write('\n')


def load_tuning_report(path, *, context=None):
    """Inspect a report without loading binaries or implicitly reusing a winner."""
    envelope = json.loads(Path(path).read_text(encoding='utf-8'))
    report = envelope['report']
    if hashlib.sha256(_json(report).encode()).hexdigest() != envelope['sha256']:
        raise ValueError('tuning report checksum mismatch')
    return _validate_report(report, context=context)


def _validate_report(report, *, context=None):
    if report.get('format') == 'aks-logical-grid-tuning':
        from .logical_grid_report import validate_report
        return validate_report(report, context=context)
    if report.get('format') == 'aks-group-tuning':
        from .group_policy import validate_group_report
        return validate_group_report(report, context=context)
    if report.get('format') == 'aks-grid-tuning':
        from .grid_tuning_report import validate_report
        return validate_report(report, context=context)
    _parallel_entry(report.get('parallel_entry', 'native'))
    from .tuning_state import validate_state_report
    validate_state_report(report)
    from .tuning_proposals import validate_proposal_report
    validate_proposal_report(report)
    if (type(report['schema']) is not int or report['schema'] not in (1, 2, 3, 4)
            or report['timing'] != _TIMINGS['native' if report['schema'] == 4 else 'checked']):
        raise ValueError('unsupported tuning report contract')
    if report['schema'] == 4:
        helper = report.get('native_timer', {})
        digest = helper.get('sha256', '')
        if (helper.get('abi') != 1 or helper.get('clock') != 'CLOCK_MONOTONIC_RAW'
                or not isinstance(helper.get('path'), str) or not helper['path']
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('invalid native timer evidence')
    elif 'native_timer' in report:
        raise ValueError('native timer requires report schema 4')
    rows = report['candidates']
    _validate_numerics(TuningConfig.from_dict(row['configuration']).schedule for row in rows)
    validate_workspace_report(report)
    validate_calibration(report)
    if context is not None and _json(context) != _json(report['context']):
        raise ValueError('tuning context mismatch; measure again for this environment')
    if [row['index'] for row in rows] != list(range(len(rows))):
        raise ValueError('invalid tuning candidate indices')
    validate_equivalence(report)
    validate_order_report(report)
    if report['schema'] == 3 or (report['schema'] == 4 and 'preflight_policy' in report):
        validate_preflight(report)
    elif 'preflight_policy' in report or any('preflight' in r or 'build_attempted' in r for r in rows):
        raise ValueError('preflight requires report schema 3')
    measured = [row for row in rows if row['status'] == 'measured']
    if not measured or report['rounds_completed'] < 2:
        raise ValueError('no complete paired measurement rounds')
    if report['order'] != [[measured[i]['index'] for i in report_order(report, len(measured), r)]
                           for r in range(report['rounds_completed'])]:
        raise ValueError('incomplete or reordered paired rounds')
    for row in measured:
        values = row['samples_ns']
        if (len(values) != report['rounds_completed'] or
                any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in values)):
            raise ValueError('invalid tuning samples')
        p95 = sorted(values)[math.ceil(len(values) * .95) - 1]
        if row['median_ns'] != statistics.median(values) or row['p95_ns'] != p95:
            raise ValueError('tuning summary does not match samples')
    winner = min(measured, key=lambda row: (row['median_ns'], row['index']))
    selected = winner['index']
    if report['schema'] == 2 or (report['schema'] in (3, 4) and 'selection_policy' in report):
        policy = ConfirmationPolicy(**report['selection_policy'])
        policy.validate_space(len(rows), len(rows) if 'search_order' in report else report['max_candidates'])
        ref = policy.reference_index
        if rows[ref]['status'] != 'measured':
            raise ValueError('confirmation reference was not measured')
        confirm = report['confirmation']
        if confirm['candidate_index'] != selected or confirm['reference_index'] != ref:
            raise ValueError('confirmation candidate/reference mismatch')
        samples = confirm['samples_ns']
        if set(samples) != {'reference', 'candidate'}:
            raise ValueError('missing confirmation samples')
        summary = confirmation_summary(samples['reference'], samples['candidate'], policy)
        expected_order = [confirmation_order(i) for i in range(len(samples['reference']))]
        status = 'complete' if summary['complete'] else 'budget-exhausted'
        if selected == ref:
            status = 'same-as-reference'
            if samples['reference']: raise ValueError('unexpected reference-only confirmation samples')
        if (confirm['order'] != expected_order or confirm['status'] != status
                or _json(confirm['summary']) != _json(summary)):
            raise ValueError('confirmation evidence mismatch')
        if not summary['accepted']: selected = ref
    elif 'selection_policy' in report or 'confirmation' in report:
        raise ValueError('confirmation requires a selection policy and report schema 2 or 3')
    if type(report['selected']) is not int or report['selected'] != selected:
        raise ValueError('tuning winner does not match measured medians')
    return report


def _buffers(kernel, inputs, outputs, reference):
    inputs = dict(inputs)
    if any(type(a) is not np.ndarray for a in inputs.values()):
        raise TypeError('tuning requires plain NumPy inputs')
    kernel = kernel.bind(inputs)
    from .access import input_accesses
    if any(r.write for r in input_accesses(kernel)):
        raise ValueError('mutable kernels require state-aware tuning with input_reference')
    if outputs is None:
        outputs = tuple(np.empty(n.shape, n.dtype.numpy_name) for n in kernel.outputs)
    else:
        outputs = tuple(outputs)
    refs = tuple(reference)
    if len(outputs) != len(kernel.outputs) or len(refs) != len(outputs):
        raise ValueError('one reference and output per kernel result required')
    for i, (out, ref, node) in enumerate(zip(outputs, refs, kernel.outputs)):
        if type(out) is not np.ndarray or out.shape != node.shape or out.dtype != np.dtype(node.dtype.numpy_name):
            raise ValueError('invalid tuning output buffer')
        validate_output_view(out)
        if not isinstance(ref, np.ndarray) or ref.shape != out.shape or not np.isfinite(ref).all():
            raise ValueError('independent finite reference with matching shape required')
        if any(np.shares_memory(out, a) for a in (*inputs.values(), *outputs[:i], *refs)):
            raise ValueError('tuning outputs must not overlap inputs, references or other outputs')
    return kernel, inputs, outputs, refs


def _validate(outputs, refs, rtol, atol):
    for out, ref in zip(outputs, refs):
        if out.dtype.kind in 'biu':
            np.testing.assert_array_equal(out, ref)
        else:
            # Older NumPy cannot promote two BF16 arrays inside isclose.
            if out.dtype.name == 'bfloat16': out = out.astype('f4')
            if ref.dtype.name == 'bfloat16': ref = ref.astype('f4')
            np.testing.assert_allclose(out, ref, rtol=rtol, atol=atol, equal_nan=False)


def _poison(outputs, refs):
    for out, ref in zip(outputs, refs):
        if out.dtype.kind not in 'biu':
            out.fill(np.nan)
        else:
            np.bitwise_not(ref.astype(out.dtype), out=out)


def _check_context(context):
    current = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    if current != context['cpus'] or Target.host().to_dict() != context['target']:
        raise RuntimeError('target or CPU affinity changed during tuning')


def restore_tuning(path, kernel, inputs, configurations, *, compiler, reference,
                   rtol, atol, environment, outputs=None, pool=None, target=None,
                   workspace_limit=1 << 30, objective='checked', batch_policy=None, workspace=None, key_inputs=(),
                   parallel_entry='native', input_reference=None, snapshot_limit=1 << 30):
    """Reuse a trusted report's winner without searching or executing saved paths.

    Current context and accuracy contract must match the original search exactly.
    Only a caller-approved configuration can be restored. The normal compiler
    cache supplies code; current outputs are checked against independent references.
    The returned report contains historical measurements, not new timings.
    """
    return _restore_report(load_tuning_report(path), kernel, inputs, configurations,
        compiler=compiler, reference=reference, rtol=rtol, atol=atol,
        environment=environment, outputs=outputs, pool=pool, target=target,
        workspace_limit=workspace_limit, objective=objective, batch_policy=batch_policy, workspace=workspace,
        key_inputs=key_inputs, parallel_entry=parallel_entry,
        input_reference=input_reference, snapshot_limit=snapshot_limit)


def _restore_report(report, kernel, inputs, configurations, *, compiler, reference,
                    rtol, atol, environment, outputs=None, pool=None, target=None,
                    workspace_limit=1 << 30, objective='checked', batch_policy=None, workspace=None, key_inputs=(),
                    parallel_entry='native', input_reference=None, snapshot_limit=1 << 30, _entry=None):
    from .tuning_state import mutable_state
    state = mutable_state(kernel, inputs, outputs, reference, repetitions=report['repetitions'],
                          input_reference=input_reference, snapshot_limit=snapshot_limit,
                          batch_policy=batch_policy, key_inputs=key_inputs)
    try:
        return _restore_bound_report(report, kernel, inputs, configurations, compiler=compiler,
            reference=reference, rtol=rtol, atol=atol, environment=environment, outputs=outputs,
            pool=pool, target=target, workspace_limit=workspace_limit, objective=objective,
            batch_policy=batch_policy, workspace=workspace, key_inputs=key_inputs,
            parallel_entry=parallel_entry, state=state, _entry=_entry)
    finally:
        if _entry is not None: _entry.restore(state)
        elif state is not None: state.restore()


def _restore_bound_report(report, kernel, inputs, configurations, *, compiler, reference,
                    rtol, atol, environment, outputs=None, pool=None, target=None,
                    workspace_limit=1 << 30, objective='checked', batch_policy=None, workspace=None, key_inputs=(),
                    parallel_entry='native', state=None, _entry=None):
    launch_options = _parallel_entry(parallel_entry)
    if report.get('parallel_entry', 'native') != parallel_entry:
        raise ValueError('tuning parallel entry mismatch')
    if report['timing'] != _timing(objective):
        raise ValueError('tuning objective mismatch')
    validate_batch_policy(batch_policy, objective, report['repetitions'])
    if report.get('batch_policy') != (batch_policy.to_dict() if batch_policy is not None else None):
        raise ValueError('native batch policy mismatch')
    if type(workspace_limit) is not int or workspace_limit < 0:
        raise ValueError('workspace_limit must be a nonnegative integer')
    configs = tuple(configurations)
    if not configs or any(not isinstance(c, TuningConfig) for c in configs):
        raise ValueError('nonempty TuningConfig sequence required')
    for name, value in (('rtol', rtol), ('atol', atol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if not isinstance(environment, dict) or not environment:
        raise ValueError('record a nonempty environment description including memory placement')
    # A report is data only: never load its recorded library paths or IR.
    _validate_report(report)
    row = report['candidates'][report['selected']]
    config = next((c for c in configs if c.to_dict() == row['configuration']), None)
    if config is None:
        raise ValueError('saved winner is not a caller-approved configuration')
    if (rtol, atol) != (report['rtol'], report['atol']):
        raise ValueError('tuning accuracy contract mismatch')
    if config.schedule.threads > 1 and (pool is None or len(pool.cpus) < config.schedule.threads):
        raise ValueError('parallel candidates require a sufficient explicit pool')
    from .tuning_state import buffers, references, extend_context
    kernel, inputs, outputs, refs = (_buffers(kernel, inputs, outputs, reference) if state is None else buffers(state))
    all_refs = refs if state is None else references(state)
    storage = workspace_policy(workspace, inputs, (*outputs, *all_refs), workspace_limit,
                               compiler=compiler, entry=_entry)
    if state is not None and _json(state.report) != _json(report.get('state_policy')):
        raise ValueError('tuning state/reset contract mismatch')
    if workspace_request(storage) != workspace_request(report.get('workspace_policy')):
        raise ValueError('tuning workspace policy mismatch')
    target = target or Target.host()
    _input_keys(inputs, key_inputs)
    context = _context(compiler, target, pool, kernel, inputs, outputs, environment, key_inputs)
    extend_context(context, state)
    if _json(context) != _json(report['context']):
        raise ValueError('tuning context mismatch; measure again for this environment')
    _check_context(context)
    if row['workspace_bytes'] > workspace_limit:
        raise ValueError('saved winner exceeds workspace limit')
    executable = _build_candidate(config, compiler, kernel, target, pool, inputs, outputs)
    if executable.workspace_bytes > workspace_limit:
        raise ValueError('prepared winner exceeds workspace limit')
    if storage is not None and storage['mode'] == 'tuner-shared':
        capacity = report['workspace_policy']['capacity_bytes']
        if capacity > workspace_limit or executable.workspace_bytes > capacity:
            raise ValueError('prepared winner exceeds shared workspace capacity')
        workspace = np.empty(capacity, dtype=np.uint8)
    scratch = {'workspace': workspace} if storage is not None else {}
    call = _prepare_candidate(config, executable, inputs, outputs, launch_options, scratch)
    if _entry is not None: call = _entry.wrap(config, executable, call)
    _check_context(context)
    counts = {1}
    if state is not None:
        calibrated = report.get('calibration', {}).get('rounds', ())
        counts.update(round_['repetitions'] for round_ in calibrated)
        counts.add(report['repetitions'])
    for count in sorted(counts):
        if _entry is not None: _entry.reset(state, outputs, refs)
        elif state is None: _poison(outputs, refs)
        else: state.reset()
        for _ in range(count): call()
        if state is None: _validate(outputs, refs, rtol, atol)
        else: state.validate(count, rtol, atol)
    _check_input_keys(context, inputs, key_inputs)
    _check_context(context)
    if _entry is not None: _entry.check()
    return TuningResult(call, config, report, reused=True, executable=executable)


def _validate_search(configurations, *, rtol, atol, environment, rounds, repetitions,
                     warmups, max_candidates, workspace_limit, max_seconds):
    for name, value, lower in (('rounds', rounds, 2), ('repetitions', repetitions, 1),
                               ('warmups', warmups, 0), ('max_candidates', max_candidates, 1),
                               ('workspace_limit', workspace_limit, 0)):
        if type(value) is not int or value < lower:
            raise ValueError(f'{name} must be an integer >= {lower}')
    for name, value in (('rtol', rtol), ('atol', atol), ('max_seconds', max_seconds)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if max_seconds == 0:
        raise ValueError('max_seconds must be positive')
    configs = tuple(configurations)
    if not configs or any(not isinstance(c, TuningConfig) for c in configs):
        raise ValueError('nonempty TuningConfig sequence required')
    if len({_json(c.to_dict()) for c in configs}) != len(configs):
        raise ValueError('duplicate tuning configurations')
    _validate_numerics(c.schedule for c in configs)
    if not isinstance(environment, dict) or not environment:
        raise ValueError('record a nonempty environment description including memory placement')
    _json(environment)
    return configs


def tune(kernel, inputs, configurations, *, compiler, reference, rtol, atol,
         environment, outputs=None, pool=None, target=None, rounds=8, repetitions=4,
         warmups=2, max_candidates=32, workspace_limit=1 << 30, max_seconds=300, policy=None, preflight=None,
         objective='checked', batch_policy=None, workspace=None, key_inputs=(), search_order=None,
         parallel_entry='native', input_reference=None, snapshot_limit=1 << 30, _entry=None):
    """Tune with checked references and repeatable mutable state.

    Mutable kernels require independent output and modified-input references
    keyed by execution count. Counts are one and repetitions, plus every count
    reachable by optional native batch calibration. Reset and validation stay
    outside timing; measured repetitions execute consecutive state transitions.
    Mutable input/output contents are restored even after an execution failure.
    The selected call is an ordinary prepared call, not a resetting wrapper.
    Immutable kernels retain their existing output-buffer behavior.
    """
    from .tuning_state import mutable_state
    state = mutable_state(kernel, inputs, outputs, reference, repetitions=repetitions,
                          input_reference=input_reference, snapshot_limit=snapshot_limit,
                          batch_policy=batch_policy, key_inputs=key_inputs)
    try:
        with artifact_scope(compiler), emission_replay_scope(compiler,
                enabled=workspace is None and supports_entry(_entry)) as replay:
            return _tune_bound(kernel, inputs, configurations, compiler=compiler, reference=reference,
                rtol=rtol, atol=atol, environment=environment, outputs=outputs, pool=pool, target=target,
                rounds=rounds, repetitions=repetitions, warmups=warmups, max_candidates=max_candidates,
                workspace_limit=workspace_limit, max_seconds=max_seconds, policy=policy, preflight=preflight,
                objective=objective, batch_policy=batch_policy, workspace=workspace, key_inputs=key_inputs,
                search_order=search_order, parallel_entry=parallel_entry, state=state, _entry=_entry,
                _source_replay=replay)
    finally:
        if _entry is not None: _entry.restore(state)
        elif state is not None: state.restore()


def _tune_bound(kernel, inputs, configurations, *, compiler, reference, rtol, atol,
         environment, outputs=None, pool=None, target=None, rounds=8, repetitions=4,
         warmups=2, max_candidates=32, workspace_limit=1 << 30, max_seconds=300, policy=None, preflight=None,
         objective='checked', batch_policy=None, workspace=None, key_inputs=(), search_order=None,
         parallel_entry='native', state=None, _entry=None, _source_replay=None):
    """Tune on supplied buffers and independent references under a soft time budget.

    All candidates use the same inputs/outputs. Compilation, allocation, output
    poisoning and numerical checks are outside samples; required packing and
    dispatch are inside. Callers must provide exclusive buffer/pool access.
    The default checked objective measures the prepared Python entry. Native
    timing excludes Python guards but retains them around each measured batch.
    Search never installs an automatic global policy.
    """
    timing = _timing(objective)
    launch_options = _parallel_entry(parallel_entry)
    configs = _validate_search(configurations, rtol=rtol, atol=atol,
        environment=environment, rounds=rounds, repetitions=repetitions, warmups=warmups,
        max_candidates=max_candidates, workspace_limit=workspace_limit, max_seconds=max_seconds)
    if search_order is not None:
        search_order = tuple(validate_search_order(search_order, len(configs)))
    validate_batch_policy(batch_policy, objective, repetitions)
    if policy is not None:
        if not isinstance(policy, ConfirmationPolicy): raise TypeError('expected ConfirmationPolicy')
        policy.validate_space(len(configs), len(configs) if search_order is not None else max_candidates)
    preparation_order, allowed = prepare_search_order(search_order, len(configs), max_candidates,
        policy.reference_index if policy is not None else None)
    if preflight is not None and not isinstance(preflight, PreflightPolicy):
        raise TypeError('expected PreflightPolicy')
    from .tuning_state import buffers, references, extend_context
    kernel, inputs, outputs, refs = (_buffers(kernel, inputs, outputs, reference) if state is None else buffers(state))
    all_refs = refs if state is None else references(state)
    storage = workspace_policy(workspace, inputs, (*outputs, *all_refs), workspace_limit,
                               compiler=compiler, entry=_entry)
    target = target or Target.host()
    _input_keys(inputs, key_inputs)
    context = _context(compiler, target, pool, kernel, inputs, outputs, environment, key_inputs)
    extend_context(context, state)
    for c in configs:
        if c.partition is not None and pool is None:
            raise ValueError('partitioned tuning requires an explicit pool')
        if c.schedule.threads > 1 and (pool is None or len(pool.cpus) < c.schedule.threads):
            raise ValueError('parallel candidates require a sufficient explicit pool')

    def validate(count=1):
        if state is None: _validate(outputs, refs, rtol, atol)
        else: state.validate(count, rtol, atol)

    def poison():
        if _entry is not None: _entry.reset(state, outputs, refs)
        elif state is None: _poison(outputs, refs)
        else: state.reset()

    def check_context():
        _check_context(context)
        _check_input_keys(context, inputs, key_inputs)
        if state is not None: state.check()
        if _entry is not None: _entry.check()

    measured_repetitions = repetitions
    call_indices = {}

    def measure(call):
        _notify(call_indices[id(call)], 'measurement')
        poison()
        if native_timer is None:
            begin = time.perf_counter_ns()
            for _ in range(measured_repetitions): call()
            elapsed = time.perf_counter_ns() - begin
            if elapsed <= 0: raise RuntimeError('timer returned a nonpositive measurement')
            value = elapsed / measured_repetitions
        else:
            value = (native_timer.measure(call, measured_repetitions) if _entry is None
                     else _entry.measure(native_timer, call, measured_repetitions))
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError('timer returned a nonpositive or nonfinite measurement')
        validate(measured_repetitions)
        return value

    check_context()
    start = time.perf_counter()
    planned = None
    if storage is not None and storage['mode'] == 'tuner-shared':
        def inspect(index):
            _notify(index, 'preflight')
            with compilation_scope(compiler, max_entries=32, replay=_source_replay):
                return _inspect_candidate(configs[index], compiler, kernel, target, pool, inputs, outputs)
        capacity, planned = plan_workspace(preparation_order, allowed,
            inspect=inspect,
            eligible=lambda i: configs[i].schedule.output_layout != 'contiguous'
                or all(out.flags.c_contiguous for out in outputs),
            expired=lambda: time.perf_counter() - start >= max_seconds,
            limit=workspace_limit, policy=preflight)
        storage['capacity_bytes'] = capacity
        workspace = np.empty(capacity, dtype=np.uint8)
    if _source_replay is not None:
        _source_replay.collecting = False
    scratch = {'workspace': workspace} if storage is not None else {}
    native_timer = None
    if objective == 'native':
        from .native_timing import NativeTimer
        native_timer = NativeTimer(compiler)
    records = [{'index': i, 'configuration': c.to_dict(), 'samples_ns': []} for i, c in enumerate(configs)]
    if preflight is not None:
        for row in records: row['build_attempted'] = False
    active, workspace_used = [], storage['capacity_bytes'] if storage is not None else 0
    executables, equivalent = {}, {}
    for index in preparation_order:
        config, row = configs[index], records[index]
        if index not in allowed or time.perf_counter() - start >= max_seconds:
            row['status'] = 'budget-skipped'
            continue
        begin = time.perf_counter()
        _notify(index, 'preparation')
        if config.schedule.output_layout == 'contiguous' and any(not out.flags.c_contiguous for out in outputs):
            row.update(status='unsupported', reason='noncontiguous outputs require output_layout=strided',
                       preparation_seconds=time.perf_counter() - begin)
            continue
        if config.partition is not None and workspace is not None and workspace.ctypes.data % 8:
            row.update(status='unsupported', reason='partitioned workspace requires 8-byte alignment',
                       preparation_seconds=time.perf_counter() - begin)
            continue
        try:
            with compilation_scope(compiler, enabled=preflight is not None or _source_replay is not None,
                                   max_entries=32 if _source_replay is not None else None, replay=_source_replay):
                if planned is not None:
                    if index not in planned:
                        row.update(status='budget-skipped', preparation_seconds=time.perf_counter() - begin)
                        continue
                    estimate = planned[index]
                    if isinstance(estimate, NotImplementedError):
                        raise estimate
                if preflight is not None:
                    if planned is None:
                        estimate = _inspect_candidate(config, compiler, kernel, target, pool, inputs, outputs)
                    row['preflight'] = estimate.to_dict()
                    row['preflight_seconds'] = time.perf_counter() - begin
                    available = workspace_available(storage, workspace_limit, workspace_used)
                    reason = preflight.rejection(estimate, available)
                    if reason:
                        row.update(status='workspace-skipped' if reason == 'workspace' else 'resource-skipped',
                                   preflight_reason=reason, preparation_seconds=time.perf_counter() - begin)
                        continue
                    if time.perf_counter() - start >= max_seconds:
                        row.update(status='budget-skipped', preparation_seconds=time.perf_counter() - begin)
                        continue
                    row['build_attempted'] = True
                executable = _build_candidate(config, compiler, kernel, target, pool, inputs, outputs)
        except NotImplementedError as error:
            row.update(status='unsupported', reason=str(error), preparation_seconds=time.perf_counter() - begin)
            continue
        row['workspace_bytes'] = executable.workspace_bytes
        if (preflight is not None or planned is not None) and executable.workspace_bytes != estimate.workspace_bytes:
            raise RuntimeError('compiled workspace disagrees with preflight; refusing an inconsistent budget')
        available = workspace_available(storage, workspace_limit, workspace_used)
        if executable.workspace_bytes > available:
            row.update(status='workspace-skipped', preparation_seconds=time.perf_counter() - begin)
            continue
        if supports_entry(_entry):
            children = _candidate_binaries(config, executable)
            row['binaries'] = [{'path': str(child.library), 'sha256': file_hash(child.library)} for child in children]
            identity = execution_identity(config, executable, row['binaries'], entry=_entry)
            if identity is not None:
                row['execution_identity'] = identity
                key = _json(identity)
                if key in equivalent:
                    row.update(status='binary-equivalent', equivalent_to=equivalent[key],
                               preparation_seconds=time.perf_counter() - begin)
                    continue
        call = _prepare_candidate(config, executable, inputs, outputs, launch_options, scratch)
        children = _candidate_binaries(config, executable, call if config.partition is not None else None)
        if _entry is not None: call = _entry.wrap(config, executable, call)
        if 'binaries' not in row:
            row['binaries'] = [{'path': str(child.library), 'sha256': file_hash(child.library)} for child in children]
        row['preparation_seconds'] = time.perf_counter() - begin
        poison()
        _notify(index, 'initial-check')
        call()
        validate()  # A wrong candidate aborts the search; it is not silently discarded.
        for _ in range(warmups):
            _notify(index, 'warmup')
            if state is not None: poison()
            call()
            if state is not None: validate()
        validate()
        row['status'] = 'prepared'
        active.append((row, call, config))
        call_indices[id(call)] = index
        if 'execution_identity' in row:
            equivalent[_json(row['execution_identity'])] = index
        executables[index] = executable
        if storage is None: workspace_used += executable.workspace_bytes
    if _source_replay is not None:
        _source_replay.close()
    if not active:
        reasons = '; '.join(f"{r['index']}: {r['status']} {r.get('reason', '')}" for r in records)
        raise RuntimeError('no tuning candidate fits the supported configuration and budget: ' + reasons)
    active.sort(key=lambda item: item[0]['index'])
    if policy is not None and not any(row['index'] == policy.reference_index for row, _, _ in active):
        raise RuntimeError('confirmation reference could not be prepared within the budget')
    calibration = None
    if batch_policy is not None:
        calibration = {'candidate_indices': [row['index'] for row, _, _ in active], 'rounds': []}
        while True:
            check_context()
            if time.perf_counter() - start >= max_seconds:
                raise TimeoutError('budget exhausted during native batch calibration; no winner selected')
            values = [measure(call) for _, call, _ in active]
            check_context()
            calibration['rounds'].append({'repetitions': measured_repetitions, 'samples_ns': values})
            reached = min(values) * measured_repetitions >= batch_policy.min_duration_ns
            if reached or measured_repetitions == batch_policy.max_repetitions:
                calibration.update(repetitions=measured_repetitions,
                                   reason='target-duration' if reached else 'max-repetitions')
                break
            measured_repetitions = min(measured_repetitions * 2, batch_policy.max_repetitions)
    calls_by_index = {row['index']: call for row, call, _ in active}
    paired_samples, order_log = paired_rounds(calls_by_index, rounds,
        measure=lambda index: measure(calls_by_index[index]),
        expired=lambda: time.perf_counter() - start >= max_seconds,
        check_context=check_context, order=balanced_order)
    for row, _, _ in active:
        row['samples_ns'] = paired_samples[row['index']]
        values = row['samples_ns']
        row.update(status='measured', median_ns=statistics.median(values),
                   p95_ns=sorted(values)[math.ceil(len(values) * .95) - 1])
    winner, call, config = min(active, key=lambda item: (item[0]['median_ns'], item[0]['index']))
    confirmation = None
    if policy is not None:
        incumbent = next(item for item in active if item[0]['index'] == policy.reference_index)
        confirmation = {'candidate_index': winner['index'], 'reference_index': policy.reference_index,
                        'samples_ns': {'reference': [], 'candidate': []}, 'order': []}
        samples = confirmation['samples_ns']
        if winner['index'] != policy.reference_index:
            calls = {'reference': incumbent[1], 'candidate': call}
            for iteration in range(policy.rounds):
                if time.perf_counter() - start >= max_seconds: break
                check_context()
                order = confirmation_order(iteration)
                for name in order: samples[name].append(measure(calls[name]))
                confirmation['order'].append(order)
                check_context()
        summary = confirmation_summary(samples['reference'], samples['candidate'], policy)
        confirmation['summary'] = summary
        confirmation['status'] = ('same-as-reference' if winner['index'] == policy.reference_index else
                                  'complete' if summary['complete'] else 'budget-exhausted')
        if not summary['accepted']: winner, call, config = incumbent
    poison()
    _notify(winner['index'], 'final-check')
    call()
    validate()
    check_context()
    report = {'schema': 4 if native_timer is not None else 3 if preflight is not None else 2 if policy is not None else 1, 'timing': timing, 'context': context,
              'candidates': records, 'selected': winner['index'], 'order': order_log,
              'order_scheme': 'adjacent-reverse-v1',
              'rounds_completed': len(order_log), 'rounds_requested': rounds,
              'repetitions': repetitions, 'warmups': warmups, 'rtol': rtol, 'atol': atol,
              'max_candidates': max_candidates, 'workspace_limit': workspace_limit,
              'retained_workspace_bytes': workspace_used,
              'max_seconds': max_seconds, 'elapsed_seconds': time.perf_counter() - start,
              'time_budget': 'soft-between-compilations-and-complete-rounds',
              'release_accepted': False, 'automatic_policy_changed': False}
    if policy is not None:
        report.update(selection_policy=policy.to_dict(), confirmation=confirmation)
    if state is not None:
        report['state_policy'] = state.report
    if preflight is not None:
        report['preflight_policy'] = preflight.to_dict()
    if native_timer is not None:
        report['native_timer'] = native_timer.evidence
    if batch_policy is not None:
        report.update(batch_policy=batch_policy.to_dict(), calibration=calibration)
    if storage is not None:
        report['workspace_policy'] = storage
    if search_order is not None:
        report['search_order'] = list(search_order)
    if parallel_entry != 'native':
        report['parallel_entry'] = parallel_entry
    return TuningResult(call, config, report, executable=executables[winner['index']])
