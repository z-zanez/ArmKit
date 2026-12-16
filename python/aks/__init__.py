"""Arm kernel language. Capabilities are explicitly validated per backend."""

from .ir import Kernel, Tensor, arange, block_scaled_matmul, fma, gather, scatter, input_tensor, select
from .constants import constant_table
from .bitpacking import pack_bits, unpack_bits
from .schedule import RegionSchedule, Schedule
from .block_policy import BlockPolicy
from .control_flow import cond, for_loop, while_loop
from .grid_context import program_id, num_programs
from .target import Target
from .topology import CpuTopology
from .memory import MemoryTopology, NumaAllocator, NumaBufferPool
from .types import DType, TensorType
from .bundle import OperatorBundle, export_bundle, load_bundle

from .frontend import FrontendError, KernelDefinition, kernel, static_range, region
from .associative import reduce, associative_scan
from .assertions import KernelAssertionError
from .diagnostics import SourceSpan, SourceInfo, format_diagnostic

# Imported after the compiler/runtime dependencies to avoid initialization cycles.
from .async_runtime import AsyncRuntime, CompletionEvent, AsyncExecutionError, TransferRun
from .transfer import PreparedTransfer, TransferPlacement
from .transfer_graph import PreparedTransferGraph

from .tuning import TuningConfig, TuningResult, tune, restore_tuning, fp32_gemm_candidates, packed_gemm_candidates, load_tuning_report
from .isolated_tuning import tune_isolated, IsolatedTuningResult, IsolatedTuningError, IsolatedTuningTimeout

from .tuning_database import TuningDatabase, TuningRecord, TuningConflictError, tune_cached

from .tuning_proposals import TuningRequest, TuningProposal, tune_proposed

from .calibrated_gemm import CalibratedGemmModel

from .tuning_selection import ConfirmationPolicy

from .placement_tuning import transfer_candidates, tune_transfer, TransferTuningResult, TransferTuningError

from .placement_tuning import TransferCandidate, JointTransferTuningResult, tune_transfer_candidates

from .placement_policy import load_transfer_report, restore_transfer
from .placement_policy import load_joint_transfer_report, restore_joint_transfer

from .placement_database import PlacementDatabase, tune_transfer_cached

from .tuning_resources import PreflightPolicy

from .tuning_batch import NativeBatchPolicy

from .tuning import schedule_candidates

from .auto_schedule import SchedulePlan, plan_schedules, tune_auto
from .task_geometry import gemm_task_shapes

from .dlpack import DLPackRuntime, DLPackTensor

from .bfloat16 import bfloat16_dtype

from .native_deployment import export_native_bundle

from .graph import DependencyEdge, DependencyPlan, plan_dependencies

from .program_bundle import ProgramBundle, PreparedProgram, export_program

from .native_program import export_native_program

from .native_support import NativeSupport, export_native_support

from . import nn
from . import linalg
from . import sparse

from .group import KernelGroup, GroupedExecutable, GroupCompilationEstimate

from .group_schedule import GroupScheduleConfig, GroupSchedulePlan, plan_group_schedules

from .group_tuning import GroupTuningResult, tune_group

from .group_policy import load_group_tuning_report, restore_group_tuning
from .group_database import GroupTuningDatabase, tune_group_cached

from .composition import CompositionPlan, CompiledComposition, PreparedComposition, plan_composition



from .program_tuning import ProgramTuningDatabase, load_program_tuning_report

from .loop import Loop, LoopBinding, LoopCall

from .jit import jit, JITFunction, CompiledFunction, PreparedFunction

from .function_bundle import FunctionBundle, LoadedFunction, load_function

from .random import rand, randint

from .source_memory import Buffer, buffer_input, atomic_load, atomic_store, atomic_add, atomic_exchange, atomic_cas
from .source_memory import atomic_and, atomic_or, atomic_xor, atomic_min, atomic_max
from .source_memory import load, store, load_block, store_block

from .logical_tiles import Tile
from .resources import ExecutionResources

__all__ = [
    'Tile',
    'ExecutionResources',
    "DType", "TensorType", "Tensor", "Kernel", "Schedule", "Target", "input_tensor", "select", "block_scaled_matmul", "gather", "scatter", "CpuTopology", "MemoryTopology", "NumaAllocator", "OperatorBundle", "export_bundle", "load_bundle",
    "cond", "for_loop", "while_loop",
    'constant_table',
    'fma',
    'pack_bits', 'unpack_bits',
    'fft',
    'program_id', 'num_programs',
    "RegionSchedule",
    "BlockPolicy",
    'reduce', 'associative_scan',
    'KernelAssertionError',
    "FrontendError", "KernelDefinition", "kernel", "static_range", "region",
    "SourceSpan", "SourceInfo", "format_diagnostic",
    "PreparedTransferGraph",
    "NumaBufferPool", "AsyncRuntime", "CompletionEvent", "AsyncExecutionError", "PreparedTransfer", "TransferRun", "TransferPlacement",
    "TuningConfig", "TuningResult", "tune", "restore_tuning", "fp32_gemm_candidates", "packed_gemm_candidates", "load_tuning_report",
    'tune_isolated', 'IsolatedTuningResult', 'IsolatedTuningError', 'IsolatedTuningTimeout',
    "TuningDatabase", "TuningRecord", "TuningConflictError", "tune_cached",
    "TuningRequest", "TuningProposal", "tune_proposed",
    "CalibratedGemmModel",
    "ConfirmationPolicy",
    "transfer_candidates", "tune_transfer", "TransferTuningResult", "TransferTuningError",
    "TransferCandidate", "JointTransferTuningResult", "tune_transfer_candidates",
    "load_joint_transfer_report", "restore_joint_transfer",
    "load_transfer_report", "restore_transfer",
    "PlacementDatabase", "tune_transfer_cached",
    "PreflightPolicy",
    "NativeBatchPolicy",
    "schedule_candidates",
    "SchedulePlan", "plan_schedules", "tune_auto",
    "DLPackRuntime", "DLPackTensor",
    "bfloat16_dtype",
    "export_native_bundle",
    "DependencyEdge", "DependencyPlan", "plan_dependencies",
    "ProgramBundle", "PreparedProgram", "export_program",
    "export_native_program",
    "NativeSupport", "export_native_support",
    'nn',
    'linalg',
    'sparse',
    'KernelGroup', 'GroupedExecutable', 'GroupCompilationEstimate',
    'GroupScheduleConfig', 'GroupSchedulePlan', 'plan_group_schedules',
    'GroupTuningResult', 'tune_group',
    'load_group_tuning_report', 'restore_group_tuning', 'GroupTuningDatabase', 'tune_group_cached',
    'CompositionPlan', 'CompiledComposition', 'PreparedComposition', 'plan_composition',
    'ProgramTuningDatabase', 'load_program_tuning_report',
    'Loop', 'LoopBinding', 'LoopCall',
    'jit', 'JITFunction', 'CompiledFunction', 'PreparedFunction',
    'arange',
    'FunctionBundle', 'LoadedFunction', 'load_function',
    'rand', 'randint',
    'Buffer', 'buffer_input', 'atomic_load', 'atomic_store', 'atomic_add', 'atomic_exchange', 'atomic_cas',
    'atomic_and', 'atomic_or', 'atomic_xor', 'atomic_min', 'atomic_max',
    'load', 'store', 'load_block', 'store_block',
]
