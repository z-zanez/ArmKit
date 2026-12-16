#define _GNU_SOURCE
#include "program.h"
#include <dlfcn.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "dependency program line %d: %s\n", __LINE__, error); return 1; } } while (0)

int main(int argc, char **argv) {
    char error[1024] = {0};
    CHECK(argc == 3);
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    CHECK(library);
    int (*contract)(aks_program_contract *) = dlsym(library, "aks_program_get_contract");
    int (*binding)(uint32_t, aks_program_binding_contract *) = dlsym(library, "aks_program_get_binding");
    int (*open_p)(const char *, const int32_t *, uint32_t, aks_native_program **, char *, size_t) = dlsym(library, "aks_program_open");
    int (*prepare)(aks_native_program *, const aks_buffer *, uint32_t, uint64_t, aks_program_prepared **, char *, size_t) = dlsym(library, "aks_program_prepare");
    int (*replay)(aks_program_prepared *, aks_pool_result *, char *, size_t) = dlsym(library, "aks_program_replay");
    int (*release)(aks_program_prepared *) = dlsym(library, "aks_program_release");
    int (*close_p)(aks_native_program *) = dlsym(library, "aks_program_close");
    CHECK(contract && binding && open_p && prepare && replay && release && close_p);
    aks_program_contract spec;
    CHECK(!contract(&spec) && spec.abi == 1 && spec.bindings == 2 && spec.workers == 2 && spec.ready);
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    CHECK(!sched_getaffinity(0, sizeof(allowed), &allowed));
    int32_t cpus[2];
    unsigned count = 0;
    for (unsigned i = 0; i < CPU_SETSIZE && count < 2; ++i)
        if (CPU_ISSET(i, &allowed)) cpus[count++] = i;
    CHECK(count == 2);
    aks_native_program *program = NULL;
    CHECK(!open_p(argv[2], cpus, 2, &program, error, sizeof(error)));
    aks_program_binding_contract contracts[2];
    aks_buffer buffers[2];
    void *owners[2];
    float *x = NULL, *out = NULL;
    for (unsigned i = 0; i < 2; ++i) {
        CHECK(!binding(i, &contracts[i]));
        const aks_program_binding_contract *c = &contracts[i];
        CHECK(c->tensor.dtype == AKS_F32 && c->tensor.rank == 1 && c->tensor.shape[0] == 37 && c->strides[0] == 1);
        owners[i] = malloc(c->storage_bytes);
        CHECK(owners[i]);
        buffers[i] = (aks_buffer){owners[i], c->storage_bytes, c->byte_offset, AKS_F32, 1,
                                 c->tensor.shape, c->strides, c->writable};
        float *values = (float *)((char *)owners[i] + c->byte_offset);
        if (!strcmp(c->name, "x")) x = values;
        if (!strcmp(c->name, "out")) out = values;
    }
    CHECK(x && out && contracts[0].storage != contracts[1].storage);
    aks_program_prepared *call = NULL;
    CHECK(!prepare(program, buffers, 2, spec.private_bytes, &call, error, sizeof(error)));
    for (int step = 0; step < 4; ++step) {
        for (int i = 0; i < 37; ++i) x[i] = (float)(i + step);
        aks_pool_result result;
        CHECK(!replay(call, &result, error, sizeof(error)) && result.completed == 8);
        for (int i = 0; i < 37; ++i) CHECK(out[i] == x[i] * .5f + .25f);
    }
    CHECK(!release(call) && !close_p(program));
    for (unsigned i = 0; i < 2; ++i) free(owners[i]);
    dlclose(library);
    puts("DEPENDENCY_PROGRAM_C_PASS replays=4 tasks=8 compiler-free");
    return 0;
}
