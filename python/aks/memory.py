"""Explicit Linux NUMA allocation with verified residency and live-byte budgets.

Memory node numbers never imply HBM or DDR. No process policy or affinity is
changed, and placement failures never silently fall back to another node.
"""

import ctypes
import ctypes.util
from dataclasses import dataclass
import math
import mmap
import os
from pathlib import Path
import re
import sys
import threading
import weakref

import numpy as np

from .topology import parse_cpu_list
from .bfloat16 import is_numeric_storage


@dataclass(frozen=True)
class MemoryNode:
    node: int
    total_bytes: int
    free_bytes: int
    cpus: tuple
    distances: tuple


@dataclass(frozen=True)
class MemoryTopology:
    """Allowed online memory nodes; free bytes are advisory, not a reservation."""

    nodes: tuple

    @classmethod
    def discover(cls, *, sysfs='/sys/devices/system/node', status='/proc/self/status'):
        root = Path(sysfs)
        try:
            text = Path(status).read_text()
            match = re.search(r'^Mems_allowed_list:\s*([^\n]*)$', text, re.M)
            if match is None:
                raise ValueError('process status lacks Mems_allowed_list')
            allowed = set(parse_cpu_list(match[1]))
            online = set(parse_cpu_list((root / 'online').read_text()))
            records = []
            for node in sorted(allowed & online):
                base = root / f'node{node}'
                info = (base / 'meminfo').read_text()
                def size(name):
                    item = re.search(rf'^Node {node}\s+{name}:\s+(\d+) kB\s*$', info, re.M)
                    if item is None:
                        raise ValueError(f'missing {name} for NUMA node {node}')
                    return int(item[1]) * 1024
                total, free = size('MemTotal'), size('MemFree')
                if total == 0:
                    continue
                cpus = parse_cpu_list((base / 'cpulist').read_text())
                distances = tuple(int(value) for value in (base / 'distance').read_text().split())
                if not distances or any(distance <= 0 for distance in distances):
                    raise ValueError(f'invalid NUMA distances for node {node}')
                records.append(MemoryNode(node, total, free, cpus, distances))
            if not records:
                raise ValueError('no allowed online memory nodes')
            return cls(tuple(records))
        except OSError as error:
            raise RuntimeError(f'cannot discover memory topology: {error}') from error

    @classmethod
    def host(cls):
        if not sys.platform.startswith('linux'):
            raise NotImplementedError('explicit NUMA memory allocation requires Linux')
        return cls.discover()

    def get(self, node):
        if type(node) is not int or node < 0:
            raise ValueError('node must be a nonnegative integer')
        for record in self.nodes:
            if record.node == node:
                return record
        raise ValueError(f'NUMA node {node} is not an allowed online memory node')

    def to_dict(self):
        return {'scope': 'allowed-online-memory-nodes', 'memory_kind': 'unclassified',
                'nodes': [dict(node=n.node, total_bytes=n.total_bytes, free_bytes=n.free_bytes,
                               cpus=list(n.cpus), distances=list(n.distances)) for n in self.nodes]}


class _Reservation:
    def __init__(self, owner, size):
        self.owner, self.size, self.released = owner, size, False

    def release(self):
        if os.getpid() != self.owner._pid:
            return
        with self.owner._lock:
            if not self.released:
                self.owner._used -= self.size
                self.released = True


class _LinuxPlacement:
    """libnuma syscall wrappers; unlike numa_alloc_onnode, errors are checked."""

    def __init__(self):
        library = ctypes.util.find_library('numa')
        if library is None:
            raise RuntimeError('explicit NUMA placement requires libnuma')
        self.library = ctypes.CDLL(library, use_errno=True)
        self.library.mbind.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong,
                                      ctypes.c_uint]
        self.library.mbind.restype = ctypes.c_long
        self.library.move_pages.argtypes = [ctypes.c_int, ctypes.c_ulong,
                                           ctypes.POINTER(ctypes.c_void_p),
                                           ctypes.POINTER(ctypes.c_int),
                                           ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.library.move_pages.restype = ctypes.c_long

    @staticmethod
    def check(result, operation):
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, f'{operation}: {os.strerror(error)}')

    def bind(self, address, size, node):
        bits = ctypes.sizeof(ctypes.c_ulong) * 8
        # Keep a zero sentinel bit: Linux get_nodes excludes maxnode - 1.
        # Passing node + 1 would omit the only selected bit on these kernels.
        mask = (ctypes.c_ulong * ((node + 1) // bits + 1))()
        mask[node // bits] = 1 << (node % bits)
        self.check(self.library.mbind(address, size, 2, mask, len(mask) * bits, 0), 'mbind')

    def residency(self, address, size, page_size):
        result = {}
        # Query every resident base page in bounded batches, not just one sample.
        for start in range(0, size, page_size * 4096):
            offsets = range(start, min(size, start + page_size * 4096), page_size)
            pages = (ctypes.c_void_p * len(offsets))(*(address + i for i in offsets))
            status = (ctypes.c_int * len(offsets))()
            code = self.library.move_pages(0, len(offsets), pages, None, status, 0)
            self.check(code, 'move_pages(query)')
            for node in status:
                if node < 0:
                    raise OSError(-node, f'page residency query: {os.strerror(-node)}')
                result[node] = result.get(node, 0) + 1
        return result


class NumaAllocator:
    """Zeroed plain NumPy arrays on one explicit NUMA node, without fallback.

    The byte budget counts page-rounded mappings until the last array/view is
    destroyed. It is local to this allocator, not a system-wide reservation.
    Allocation faults and verifies every page before returning. There is no
    automatic migration, pooling, transfer, or default-output interception.
    """

    def __init__(self, node, *, budget_bytes):
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError('budget_bytes must be a positive integer')
        topology = MemoryTopology.host()
        record = topology.get(node)
        if budget_bytes > record.total_bytes:
            raise ValueError('budget exceeds total physical memory of selected node')
        self._node, self._budget = node, budget_bytes
        self._page_size = os.sysconf('SC_PAGE_SIZE')
        self._lock = threading.Lock()
        self._used = 0
        self._pid = os.getpid()
        self._placement = _LinuxPlacement()

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError('create a new NUMA allocator after fork')

    @property
    def node(self): return self._node

    @property
    def budget_bytes(self): return self._budget

    @property
    def used_bytes(self):
        self._check_process()
        with self._lock:
            return self._used

    def _reserve(self, size):
        with self._lock:
            if size > self._budget - self._used:
                raise MemoryError(f'NUMA node {self.node} budget exhausted: '
                                  f'{size} requested, {self._budget - self._used} available')
            self._used += size
        return _Reservation(self, size)

    def zeros(self, shape, dtype=np.float32):
        self._check_process()
        shape = (shape,) if type(shape) is int else tuple(shape)
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ValueError('shape dimensions must be nonnegative integers')
        dtype = np.dtype(dtype)
        if not is_numeric_storage(dtype):
            raise TypeError('NUMA arrays require a fixed-width numeric or bool dtype')
        count = math.prod(shape)
        size = count * dtype.itemsize
        if size > sys.maxsize:
            raise OverflowError('array exceeds addressable byte range')
        # Recheck cpuset/node availability for each allocation, not just construction.
        MemoryTopology.host().get(self.node)
        if not count:
            return np.zeros(shape, dtype=dtype)
        rounded = ((size + self._page_size - 1) // self._page_size) * self._page_size
        reservation = self._reserve(rounded)
        mapping = None
        try:
            mapping = mmap.mmap(-1, rounded, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                                prot=mmap.PROT_READ | mmap.PROT_WRITE)
            address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            self._placement.bind(address, rounded, self.node)
            for offset in range(0, rounded, self._page_size):
                mapping[offset] = 0
            pages = self._placement.residency(address, rounded, self._page_size)
            if pages != {self.node: rounded // self._page_size}:
                raise RuntimeError(f'NUMA residency mismatch: requested {self.node}, got {pages}')
            # frombuffer retains an exported memoryview. All derived arrays keep the
            # mapping alive, and mmap.close refuses to invalidate a live export.
            result = np.frombuffer(mapping, dtype=dtype, count=count).reshape(shape)
            weakref.finalize(mapping, reservation.release)
            return result
        except BaseException:
            if mapping is not None:
                mapping.close()
            reservation.release()
            raise


class NumaBufferPool:
    """Page-bin reuse after the final array/view/export releases its lease.

    Cached pages count against the underlying allocator budget. Returned arrays
    are plain ndarrays, not manually releasable handles. Allocation-time placement
    is inherited; this pool does not pin pages against OS migration.
    """

    def __init__(self, allocator, *, max_cached_bytes=None):
        if not isinstance(allocator, NumaAllocator):
            raise TypeError('buffer pool requires a NumaAllocator')
        limit = allocator.budget_bytes if max_cached_bytes is None else max_cached_bytes
        if type(limit) is not int or not 0 <= limit <= allocator.budget_bytes:
            raise ValueError('cache limit must be within the allocator budget')
        self.allocator = allocator
        self._limit = limit
        self._cache = {}
        self._cached = self._live = self._hits = self._misses = 0
        self._lock = threading.Lock()
        self._closed = False
        self._pid = os.getpid()

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError('create a new buffer pool after fork')

    @property
    def stats(self):
        self._check_process()
        with self._lock:
            return dict(live_bytes=self._live, cached_bytes=self._cached,
                        hits=self._hits, misses=self._misses, closed=self._closed)

    def _recycle(self, storage):
        if os.getpid() != self._pid:
            return
        with self._lock:
            self._live -= storage.nbytes
            if not self._closed and storage.nbytes <= self._limit - self._cached:
                self._cache.setdefault(storage.nbytes, []).append(storage)
                self._cached += storage.nbytes

    def trim(self):
        self._check_process()
        with self._lock:
            released = self._cached
            self._cache.clear()
            self._cached = 0
            return released

    def close(self):
        self._check_process()
        with self._lock:
            self._closed = True
            self._cache.clear()
            self._cached = 0

    def zeros(self, shape, dtype=np.float32):
        self._check_process()
        shape = (shape,) if type(shape) is int else tuple(shape)
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ValueError('shape dimensions must be nonnegative integers')
        dtype = np.dtype(dtype)
        if not is_numeric_storage(dtype):
            raise TypeError('pooled arrays require a fixed-width numeric or bool dtype')
        count = math.prod(shape)
        size = count * dtype.itemsize
        if size > sys.maxsize:
            raise OverflowError('array exceeds addressable byte range')
        MemoryTopology.host().get(self.allocator.node)
        page = self.allocator._page_size
        rounded = ((size + page - 1) // page) * page
        with self._lock:
            if self._closed:
                raise RuntimeError('buffer pool is closed')
            if not count:
                return np.zeros(shape, dtype=dtype)
            available = self._cache.get(rounded)
            if available:
                storage = available.pop()
                self._cached -= rounded
                self._hits += 1
            else:
                try:
                    storage = self.allocator.zeros(rounded, np.uint8)
                except MemoryError:
                    # Idle bins must not prevent a differently-sized allocation.
                    self._cache.clear()
                    self._cached = 0
                    storage = self.allocator.zeros(rounded, np.uint8)
                self._misses += 1
            self._live += rounded
        try:
            # The exporting ctypes object is unique to this checkout. Every
            # derived NumPy view retains it, while storage itself does not.
            owner = (ctypes.c_ubyte * rounded).from_buffer(storage)
            result = np.frombuffer(owner, dtype=dtype, count=count).reshape(shape)
            result.fill(0)
            weakref.finalize(owner, self._recycle, storage)
            return result
        except BaseException:
            self._recycle(storage)
            raise

    def __enter__(self):
        self._check_process()
        with self._lock:
            if self._closed: raise RuntimeError('buffer pool is closed')
        return self

    def __exit__(self, *args): self.close()
