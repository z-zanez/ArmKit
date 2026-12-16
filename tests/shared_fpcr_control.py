"""Test-only FPCR scopes around actual shared-grid worker invocations."""
from contextlib import contextmanager
import ctypes
from pathlib import Path
import subprocess


@contextmanager
def worker_fpcr_scope(plans, compiler, directory, workers):
    """Wrap stage entries, leaving numerical libraries and task layouts intact.

    Each native wrapper installs the requested mode on the executing worker,
    checks that the numerical stage preserves it, then restores FPCR/FPSR.
    This deliberately does not rely on the submitting Python thread's FPCR.
    No wrapper may be used for timing or exported as a numerical artifact.
    """
    binaries = [b for p in plans for b in p._shared.binaries]
    count = len(binaries)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = r'''
#include <stdint.h>
#include <stdatomic.h>
#include <unistd.h>
#include <sched.h>
typedef int (*entry)(void **, void **, const int64_t *, void *);
static entry functions[SLOTS];
static _Atomic uint64_t calls[SLOTS], seen;
static int cpus[WORKERS];
static uint64_t requested;
static uint64_t read_fpcr(void) {
    uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v) :: "memory"); return v;
}
static void write_fpcr(uint64_t v) {
    __asm__ volatile("msr fpcr, %0\n\tisb" :: "r"(v) : "memory");
}
void bind_slot(int slot, entry fn) { functions[slot] = fn; }
void bind_worker(int slot, int cpu) { cpus[slot] = cpu; }
void set_mode(uint64_t mode) { requested = mode; }
uint64_t count_slot(int slot) { return atomic_load(&calls[slot]); }
uint64_t seen_workers(void) { return atomic_load(&seen); }
static int invoke(int slot, void **in, void **out, const int64_t *strides, void *scratch) {
    uint64_t saved = read_fpcr(), saved_status;
    __asm__ volatile("mrs %0, fpsr" : "=r"(saved_status) :: "memory");
    write_fpcr((saved & ~(3ULL << 22)) | requested);
    uint64_t installed = read_fpcr();
    int status = functions[slot](in, out, strides, scratch);
    uint64_t after = read_fpcr();
    write_fpcr(saved);
    __asm__ volatile("msr fpsr, %0" :: "r"(saved_status) : "memory");
    atomic_fetch_add(&calls[slot], 1);
    int cpu = sched_getcpu();
    uint64_t bit = 0;
    for (int i = 0; i < WORKERS; ++i) if (cpu == cpus[i]) bit = 1ULL << i;
    atomic_fetch_or(&seen, bit);
    if (!bit || installed != after || read_fpcr() != saved) return 91;
    if ((installed & (3ULL << 22)) != (requested & (3ULL << 22))) return 92;
    return status;
}
'''.replace('SLOTS', str(count)).replace('WORKERS', str(len(workers)))
    source += '\n'.join(
        f'int scope_{i}(void **a, void **b, const int64_t *s, void *w) {{ return invoke({i},a,b,s,w); }}'
        for i in range(count))
    path = directory/'worker-fpcr.c'
    path.write_text(source)
    library = directory/'worker-fpcr.so'
    subprocess.run([compiler.identity['compiler'], '-shared', '-fPIC', '-O2',
                    '-std=c11', '-D_GNU_SOURCE', str(path), '-o', str(library)], check=True)
    handle = ctypes.CDLL(str(library))
    handle.bind_slot.argtypes = [ctypes.c_int, ctypes.c_void_p]
    handle.bind_worker.argtypes = [ctypes.c_int, ctypes.c_int]
    handle.set_mode.argtypes = [ctypes.c_uint64]
    handle.count_slot.argtypes = [ctypes.c_int]
    handle.count_slot.restype = handle.seen_workers.restype = ctypes.c_uint64
    for i, worker in enumerate(workers):
        handle.bind_worker(i, worker['cpu'])
    original = [b._call for b in binaries]
    try:
        for i, (binary, call) in enumerate(zip(binaries, original)):
            handle.bind_slot(i, ctypes.cast(call, ctypes.c_void_p))
            wrapped = getattr(handle, f'scope_{i}')
            wrapped.argtypes, wrapped.restype = call.argtypes, call.restype
            binary._call = wrapped
        yield handle
    finally:
        for binary, call in zip(binaries, original):
            binary._call = call
