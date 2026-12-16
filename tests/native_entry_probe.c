#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdatomic.h>
#include <unistd.h>

static atomic_int entered = 0, released = 1;
int aks_probe_arm(void) { atomic_store(&entered, 0); atomic_store(&released, 0); return 0; }
int aks_probe_release(void) { atomic_store(&released, 1); return 0; }
int aks_probe_entered(void) {
    for (int i = 0; i < 2000; ++i) {
        if (atomic_load(&entered)) return 1;
        usleep(1000);
    }
    return 0;
}
uint64_t aks_workspace_size(void) { return 0; }
int aks_kernel(void **inputs, void **outputs, const int64_t *strides, void *workspace) {
    (void)strides;
    (void)workspace;
    atomic_store(&entered, 1);
    for (int i = 0; !atomic_load(&released); ++i) {
        if (i == 5000) return 91;
        usleep(1000);
    }
    float value = *(float *)inputs[0];
    if (value < 0) return 9;
    *(float *)outputs[0] = value + 1;
    return 0;
}
