from dataclasses import dataclass, field
from .types import valid_name


@dataclass(frozen=True)
class RegionSchedule:
    """Execution choices inherited by a named control region and its children."""

    name: str
    vectorize: bool | None = None
    state_rotation: bool | None = None

    def __post_init__(self):
        if not valid_name(self.name):
            raise ValueError('region name must be an identifier')
        for field in ('vectorize', 'state_rotation'):
            value = getattr(self, field)
            if value is not None and type(value) is not bool:
                raise ValueError(field + ' must be a boolean or None')
        if self.vectorize is None and self.state_rotation is None:
            raise ValueError('a region schedule must specify at least one choice')

    def to_dict(self):
        return {'name': self.name, **{key: getattr(self, key) for key in ('vectorize', 'state_rotation')
                                    if getattr(self, key) is not None}}


@dataclass(frozen=True)
class Schedule:
    """User intent; each lowering must reject unsupported non-default choices."""

    tile: tuple = (16, 32, 32)
    threads: int = 1
    math_mode: str = "strict"
    matrix_engine: str = "scalar"
    memory: str = "caller"
    pair_scale_groups: bool = False
    vector_loop: str = "masked"
    task_rows: int = 0
    task_policy: str = "dynamic"
    packing_order: str = "source"
    pack_rhs: bool = False
    tile_order: str = "row-major"
    bf16_mode: str = "strict"
    workspace_reuse: bool = False
    state_rotation: bool = False
    regions: tuple = ()
    output_layout: str = 'contiguous'
    task_axis: int = 0
    shared_packing: bool = False
    task_shape: tuple = ()
    reduction_unroll: int = 1
    load_ahead: int = 0
    tile_group: tuple = ()
    packed_layout: str = 'panel-major'
    cache_block: tuple = ()
    outline_tiles: bool = False
    panel_columns: int = 0
    direct_rhs: bool = False
    za_pack: bool = False
    panel_rows: int = 0
    k_pipeline: bool = False
    streaming_packing: bool = False
    preparation_splits: int = 1
    za_export_rows: int = 1
    selection_block: int = 0
    # Serialized compiler decision, not a user tuning requirement.
    _compact_bf16_rhs: bool = field(default=False, repr=False)
    _hybrid_fp32: bool = field(default=False, repr=False)
    _block_policy: object = field(default=None, repr=False)
    _block_automatic: bool = field(default=False, repr=False)
    _column_exports: bool = field(default=False, repr=False)
    _stream_prefix: bool = field(default=False, repr=False)
    _int8_pack_regions: bool = field(default=False, repr=False)
    _int8_vector_pack: bool = field(default=False, repr=False)
    _fp32_panel_depth: int = field(default=0, repr=False)

    def __post_init__(self):
        from .block_policy import BlockPolicy
        if isinstance(self._block_policy, dict):
            object.__setattr__(self, '_block_policy', BlockPolicy(**self._block_policy))
        if self._block_policy is not None and not isinstance(self._block_policy, BlockPolicy):
            raise TypeError('_block_policy must be BlockPolicy or None')
        if type(self._block_automatic) is not bool or (self._block_automatic and self._block_policy is None):
            raise ValueError('automatic block planning requires a block policy')
        if type(self._column_exports) is not bool or (self._column_exports and self.matrix_engine != 'sme'):
            raise ValueError('column export planning requires an SME schedule')
        if type(self._int8_pack_regions) is not bool or (self._int8_pack_regions and self.matrix_engine != 'sme'):
            raise ValueError('INT8 preparation regions require an SME schedule')
        if type(self._int8_vector_pack) is not bool or (self._int8_vector_pack and self.matrix_engine != 'sme'):
            raise ValueError('INT8 vector preparation requires an SME schedule')
        if type(self._stream_prefix) is not bool or (self._stream_prefix and (
                self.matrix_engine != 'sve' or self.math_mode != 'strict')):
            raise ValueError('stream prefix planning requires a strict SVE schedule')
        if type(self._fp32_panel_depth) is not int or self._fp32_panel_depth < 0:
            raise ValueError('invalid FP32 reduction panel')
        if self._fp32_panel_depth and (self.matrix_engine != 'sme' or self.threads != 1
                or not self.pack_rhs or not self.za_pack or not self.streaming_packing
                or self.k_pipeline or self.reduction_unroll != 1 or self.tile_group
                or self.tile_order != 'row-major' or self._hybrid_fp32):
            raise ValueError('FP32 reduction panels require an ordered serial packed grid')
        if type(self._hybrid_fp32) is not bool:
            raise ValueError('internal FP32 hybrid decision must be a boolean')
        if self._hybrid_fp32 and (self.matrix_engine != 'sme' or self.threads != 1
                or self.math_mode != 'strict' or self._compact_bf16_rhs
                or self.tile_group or self.cache_block or self.k_pipeline
                or self.reduction_unroll != 1 or self.outline_tiles
                or self.panel_rows or self.panel_columns or self.direct_rhs):
            raise ValueError('hybrid FP32 requires an ordered serial SME schedule without another tile strategy')
        if type(self._compact_bf16_rhs) is not bool:
            raise ValueError('internal BF16 storage decision must be a boolean')
        if self._compact_bf16_rhs and (self.matrix_engine != 'sme' or
                self.math_mode != 'strict' or self.bf16_mode != 'strict'):
            raise ValueError('compact BF16 storage requires ordered FP32 SME arithmetic')
        if type(self.selection_block) is not int or self.selection_block < 0 or self.selection_block > 1073741824 or (
                self.selection_block and self.selection_block & (self.selection_block - 1)):
            raise ValueError('selection_block must be zero or a power of two through 2**30')
        if self.selection_block and self.matrix_engine not in ('scalar', 'sve'):
            raise ValueError('selection_block requires scalar or SVE expression lowering')
        if type(self.za_export_rows) is not int or self.za_export_rows not in (1, 2, 4):
            raise ValueError('za_export_rows must be 1, 2 or 4')
        if self.za_export_rows != 1 and (self.matrix_engine != 'sme' or self.cache_block):
            raise ValueError('za_export_rows requires SME without partial-C cache_block')
        if type(self.preparation_splits) is not int or self.preparation_splits < 1:
            raise ValueError('preparation_splits must be a positive integer')
        if self.preparation_splits != 1 and (not self.shared_packing or self.matrix_engine != 'sme'
                                             or self.preparation_splits > self.threads):
            raise ValueError('preparation_splits requires shared SME packing and at most one split per worker')
        if type(self.streaming_packing) is not bool:
            raise ValueError('streaming_packing must be a boolean')
        if self.streaming_packing and (self.matrix_engine != 'sme' or not self.za_pack or
                                       self.panel_columns or self.panel_rows or self.cache_block):
            raise ValueError('streaming_packing requires SME ZA packing without panel_columns, panel_rows or cache_block')
        if type(self.k_pipeline) is not bool:
            raise ValueError('k_pipeline must be a boolean')
        if self.k_pipeline and self.matrix_engine != 'sme':
            raise ValueError('k_pipeline requires SME')
        if type(self.panel_rows) is not int or self.panel_rows < 0:
            raise ValueError('panel_rows must be a nonnegative integer')
        if self.panel_rows and (self.matrix_engine != 'sme' or self.panel_columns or
                                self.cache_block or self.tile_group or self.outline_tiles):
            raise ValueError('panel_rows requires SME without panel_columns, cache_block, tile_group or outline_tiles')
        if type(self.za_pack) is not bool:
            raise ValueError('za_pack must be a boolean')
        if self.za_pack and self.matrix_engine != 'sme':
            raise ValueError('za_pack requires SME')
        if type(self.direct_rhs) is not bool:
            raise ValueError('direct_rhs must be a boolean')
        if self.direct_rhs and (self.matrix_engine != 'sme' or self.cache_block or self.pack_rhs):
            raise ValueError('direct_rhs requires SME without cache_block or pack_rhs')
        if type(self.panel_columns) is not int or self.panel_columns < 0:
            raise ValueError('panel_columns must be a nonnegative integer')
        if self.panel_columns and (self.matrix_engine != 'sme' or self.cache_block or self.tile_group or self.outline_tiles):
            raise ValueError('panel_columns requires SME without cache_block, tile_group or outline_tiles')
        if type(self.outline_tiles) is not bool:
            raise ValueError('outline_tiles must be a boolean')
        if self.outline_tiles and (self.matrix_engine != 'sme' or self.cache_block):
            raise ValueError('outline_tiles requires SME without cache_block')
        if not isinstance(self.cache_block, (tuple, list)) or (self.cache_block and (
                len(self.cache_block) != 3 or any(type(v) is not int or v < 1 for v in self.cache_block))):
            raise ValueError('cache_block must be empty or three positive M/N/K extents')
        object.__setattr__(self, 'cache_block', tuple(self.cache_block))
        if self.cache_block and self.matrix_engine != 'sme':
            raise ValueError('cache_block requires SME')
        if self.packed_layout not in ('panel-major', 'tile-interleaved'):
            raise ValueError('packed_layout must be panel-major or tile-interleaved')
        if self.packed_layout != 'panel-major' and self.matrix_engine != 'sme':
            raise ValueError('tile-interleaved packed_layout requires SME')
        if not isinstance(self.tile_group, (tuple, list)) or (self.tile_group and (
                len(self.tile_group) != 2 or any(type(v) is not int or v < 1 for v in self.tile_group))):
            raise ValueError('tile_group must be empty or two positive output-tile counts')
        object.__setattr__(self, 'tile_group', tuple(self.tile_group))
        if self.tile_group and self.matrix_engine != 'sme':
            raise ValueError('tile_group requires SME')
        if type(self.reduction_unroll) is not int or self.reduction_unroll not in (1, 2, 4, 8):
            raise ValueError('reduction_unroll must be one of 1, 2, 4, 8')
        if self.reduction_unroll != 1 and self.matrix_engine != 'sme':
            raise ValueError('reduction_unroll requires SME')
        if type(self.load_ahead) is not int or not 0 <= self.load_ahead <= 3:
            raise ValueError('load_ahead must be 0, 1, 2 or 3')
        if self.load_ahead >= self.reduction_unroll:
            raise ValueError('load_ahead must be smaller than reduction_unroll')
        if not isinstance(self.task_shape, (tuple, list)) or any(
                type(v) is not int or v < 0 for v in self.task_shape):
            raise ValueError('task_shape must contain nonnegative integer extents')
        object.__setattr__(self, 'task_shape', tuple(self.task_shape))
        if self.task_shape and (not any(self.task_shape) or type(self.threads) is not int or self.threads < 2
                                or self.task_rows or self.task_axis):
            raise ValueError('task_shape requires multiple threads and replaces task_rows/task_axis')
        if type(self.shared_packing) is not bool:
            raise ValueError('shared_packing must be a boolean')
        if self.shared_packing and (self.threads <= 1 or self.matrix_engine not in ('sme', 'sve')):
            raise ValueError('shared_packing requires a multi-thread Arm schedule')
        if self.output_layout not in ('contiguous', 'strided'):
            raise ValueError('output_layout must be contiguous or strided')
        if type(self.task_axis) is not int or self.task_axis < 0:
            raise ValueError('task_axis must be a nonnegative integer')
        if self.task_axis and self.threads == 1:
            raise ValueError('task_axis requires multiple threads')
        if not isinstance(self.regions, (tuple, list)):
            raise ValueError('regions must be an ordered sequence of RegionSchedule entries')
        regions = tuple(RegionSchedule(**r) if isinstance(r, dict) else r for r in self.regions)
        if any(not isinstance(r, RegionSchedule) for r in regions):
            raise ValueError('regions must contain RegionSchedule entries')
        if len({r.name for r in regions}) != len(regions):
            raise ValueError('duplicate region schedule name')
        if regions and self.matrix_engine not in ('scalar', 'sve'):
            raise ValueError('region schedules require the scalar or SVE expression engine')
        if self.matrix_engine == 'scalar' and any(r.vectorize is True for r in regions):
            raise ValueError('vectorized regions require an SVE root schedule')
        object.__setattr__(self, 'regions', regions)
        if type(self.state_rotation) is not bool:
            raise ValueError('state_rotation must be a boolean')
        if type(self.workspace_reuse) is not bool:
            raise ValueError('workspace_reuse must be a boolean')
        object.__setattr__(self, "tile", tuple(self.tile))
        if len(self.tile) != 3 or any(type(x) is not int or x < 1 for x in self.tile):
            raise ValueError("tile must contain three positive integers")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("threads must be a positive integer")
        if type(self.task_rows) is not int or self.task_rows < 0:
            raise ValueError("task_rows must be a nonnegative integer")
        if self.task_policy not in {"static", "dynamic", "caller"}:
            raise ValueError("task_policy must be static, dynamic or caller")
        if self.threads == 1 and (self.task_rows or self.task_policy != "dynamic"):
            raise ValueError("task controls require multiple threads")
        if self.math_mode not in {"strict", "fast"}:
            raise ValueError("math_mode must be strict or fast")
        if self.matrix_engine not in {"scalar", "sve", "sme"}:
            raise ValueError("unknown matrix engine")
        if self.bf16_mode not in {"strict", "sme-standard"}:
            raise ValueError("bf16_mode must be strict or sme-standard")
        if self.bf16_mode != "strict" and self.matrix_engine != "sme":
            raise ValueError("sme-standard BF16 numerics require SME")
        if self.bf16_mode != "strict" and self.math_mode != "strict":
            raise ValueError("sme-standard BF16 numerics must not enable fast-math")
        if self.memory not in {"caller", "ddr", "hbm"}:
            raise ValueError("unknown memory placement")
        if type(self.pair_scale_groups) is not bool:
            raise ValueError("pair_scale_groups must be a boolean")
        if self.pair_scale_groups and self.matrix_engine != "sme":
            raise ValueError("scale-group pairing requires SME")
        if self.vector_loop not in {"masked", "split", "split-full"}:
            raise ValueError("vector_loop must be masked, split or split-full")
        if self.vector_loop != "masked" and self.matrix_engine != "sve":
            raise ValueError("vector loop strategies require SVE")
        if self.packing_order not in {"source", "panel", "panel-split"}:
            raise ValueError("packing order must be source, panel or panel-split")
        if self.packing_order != "source" and self.matrix_engine != "sme":
            raise ValueError("panel packing order requires FP32 SME")
        if type(self.pack_rhs) is not bool:
            raise ValueError("pack_rhs must be a boolean")
        if self.pack_rhs and self.matrix_engine != "sme":
            raise ValueError("RHS panel packing requires FP32 SME")
        if not isinstance(self.tile_order, str) or self.tile_order not in {"row-major", "column-major"}:
            raise ValueError("tile_order must be row-major or column-major")
        if self.tile_order != "row-major" and self.matrix_engine != "sme":
            raise ValueError("column-major tile traversal requires SME")

    def validate_scalar(self):
        if self.threads != 1 or self.matrix_engine != "scalar" or self.memory != "caller":
            raise NotImplementedError("scalar lowering supports one thread and caller-owned memory only")
        if self.tile != (16, 32, 32):
            raise NotImplementedError("custom matrix tiling is not implemented by the scalar lowering")

    def to_dict(self):
        return {"tile": list(self.tile), "threads": self.threads, "math_mode": self.math_mode,
                "matrix_engine": self.matrix_engine, "memory": self.memory,
                "pair_scale_groups": self.pair_scale_groups, "vector_loop": self.vector_loop,
                "task_rows": self.task_rows, "task_policy": self.task_policy,
                "packing_order": self.packing_order,
                **({"pack_rhs": True} if self.pack_rhs else {}),
                **({"bf16_mode": self.bf16_mode} if self.bf16_mode != "strict" else {}),
                **({"workspace_reuse": True} if self.workspace_reuse else {}),
                **({"state_rotation": True} if self.state_rotation else {}),
                **({"regions": [r.to_dict() for r in self.regions]} if self.regions else {}),
                **({'output_layout': self.output_layout} if self.output_layout != 'contiguous' else {}),
                **({'task_axis': self.task_axis} if self.task_axis else {}),
                **({'shared_packing': True} if self.shared_packing else {}),
                **({'task_shape': list(self.task_shape)} if self.task_shape else {}),
                **({'reduction_unroll': self.reduction_unroll} if self.reduction_unroll != 1 else {}),
                **({'load_ahead': self.load_ahead} if self.load_ahead else {}),
                **({'tile_group': list(self.tile_group)} if self.tile_group else {}),
                **({'packed_layout': self.packed_layout} if self.packed_layout != 'panel-major' else {}),
                **({'cache_block': list(self.cache_block)} if self.cache_block else {}),
                **({'outline_tiles': True} if self.outline_tiles else {}),
                **({'panel_columns': self.panel_columns} if self.panel_columns else {}),
                **({'panel_rows': self.panel_rows} if self.panel_rows else {}),
                **({'direct_rhs': True} if self.direct_rhs else {}),
                **({'za_pack': True} if self.za_pack else {}),
                **({'k_pipeline': True} if self.k_pipeline else {}),
                **({'streaming_packing': True} if self.streaming_packing else {}),
                **({'preparation_splits': self.preparation_splits} if self.preparation_splits != 1 else {}),
                **({'za_export_rows': self.za_export_rows} if self.za_export_rows != 1 else {}),
                **({'selection_block': self.selection_block} if self.selection_block else {}),
                **({'_compact_bf16_rhs': True} if self._compact_bf16_rhs else {}),
                **({'_fp32_panel_depth': self._fp32_panel_depth} if self._fp32_panel_depth else {}),
                **({'_hybrid_fp32': True} if self._hybrid_fp32 else {}),
                **({'_block_policy': self._block_policy.to_dict()} if self._block_policy is not None else {}),
                **({'_block_automatic': True} if self._block_automatic else {}),
                **({'_column_exports': True} if self._column_exports else {}),
                **({'_stream_prefix': True} if self._stream_prefix else {}),
                **({'_int8_pack_regions': True} if self._int8_pack_regions else {}),
                **({'_int8_vector_pack': True} if self._int8_vector_pack else {}),
                **({"tile_order": self.tile_order} if self.tile_order != "row-major" else {})}

    def child_schedule(self):
        from dataclasses import replace
        return replace(self, threads=1, task_rows=0, task_axis=0, task_shape=(),
                       task_policy='dynamic', shared_packing=False, preparation_splits=1,
                       output_layout='strided' if self.task_axis or self.task_shape else self.output_layout)
