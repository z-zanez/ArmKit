#include <aks/kernel.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* This example's fixed contract is x[7] -> 2*x+1, exported by test_bundle.
 * General C callers must consume the bundle's shape/stride/target contracts. */
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    int (*run)(void **, void **, const int64_t *, void *) =
        (int (*)(void **, void **, const int64_t *, void *))dlsym(library, "aks_kernel");
    uint64_t (*size)(void) = (uint64_t (*)(void))dlsym(library, "aks_workspace_size");
    if (!run || !size) return 3;
    float x[7], y[7];
    void *inputs[] = {x}, *outputs[] = {y};
    int64_t strides[] = {1};
    void *workspace = malloc(size() ? size() : 4);
    if (!workspace) return 4;
    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < 7; ++i) x[i] = (float)(i + step);
        if (run(inputs, outputs, strides, workspace)) return 5;
        for (int i = 0; i < 7; ++i) if (y[i] != 2*x[i]+1) return 6;
    }
    free(workspace);
    dlclose(library);
    puts("AOT_NATIVE_PASS");
    return 0;
}
