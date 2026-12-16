#ifndef AKS_PROGRAM_H
#define AKS_PROGRAM_H
#include "deployment.h"
#ifdef __cplusplus
extern "C" {
#endif
#define AKS_PROGRAM_ABI 1
typedef struct aks_native_program aks_native_program;
typedef struct aks_program_prepared aks_program_prepared;
typedef struct {
    uint32_t abi, bindings, workers, ready, storages;
    uint64_t private_bytes;
} aks_program_contract;
typedef struct {
    const char *name;
    aks_tensor_contract tensor;
    const int64_t *strides; /* Exact element strides; borrowed immutable table. */
    uint32_t writable, storage;
    uint64_t storage_bytes, byte_offset; /* Views with the same storage alias. */
} aks_program_binding_contract;

/* Only trusted immutable exports may be loaded. Open hashes every program file
 * before loading numerical libraries. Keep the program adapter loaded until
 * all handles are closed. CPUs are explicit and count equals contract.workers.
 * No Python/compiler is invoked. Each program owns one shared native pool.
 */
int aks_program_get_contract(aks_program_contract *);
int aks_program_get_binding(uint32_t, aks_program_binding_contract *);
int aks_program_open(const char *, const int32_t *, uint32_t, aks_native_program **, char *, size_t);
/* Bindings are in contract order. Exact shape/dtype/strides/writeability and
 * original alias relationships are required. Descriptors are copied at prepare;
 * callers retain actual storage until release, but may free descriptor arrays.
 * Values may change between synchronous replays. Intermediate and workspace
 * allocations belong to the prepared program, bounded by max_private_bytes.
 * Each replay includes packing and preserves exported staging/ready policy.
 * All prepared objects on one program share a BUSY-on-contention execution
 * gate. Cancel drains started tasks before replay returns; writes are not
 * rolled back. Result task indices follow flattened native group order.
 * Close returns BUSY while prepared handles exist. Release/close require
 * external quiescence, including cancel calls. No handle is usable after fork.
 */
int aks_program_prepare(aks_native_program *, const aks_buffer *, uint32_t,
                        uint64_t max_private_bytes, aks_program_prepared **, char *, size_t);
int aks_program_replay(aks_program_prepared *, aks_pool_result *, char *, size_t);
int aks_program_release(aks_program_prepared *);
int aks_program_cancel(aks_native_program *);
int aks_program_close(aks_native_program *);
#ifdef __cplusplus
}
#endif
#endif
