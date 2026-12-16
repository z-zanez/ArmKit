#include <aks/kernel.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Fixed ABI3 contract: x[3,19] -> x*2, with transposed output storage. */
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    int (*run)(void **, void **, const int64_t *, void *) =
        (int (*)(void **, void **, const int64_t *, void *))dlsym(library, "aks_kernel");
    uint64_t (*size)(void) = (uint64_t (*)(void))dlsym(library, "aks_workspace_size");
    if (!run || !size) return 3;
    float input[57], output[59];
    void *inputs[] = {input}, *outputs[] = {output + 1};
    int64_t strides[] = {19, 1, 1, 3};
    void *scratch = malloc(size() ? size() : 4);
    if (!scratch) return 4;
    output[0] = output[58] = 93;
    for (int replay = 0; replay < 3; ++replay) {
        for (int i = 0; i < 57; ++i) input[i] = (float)(i + replay);
        if (run(inputs, outputs, strides, scratch)) return 5;
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 19; ++c)
            if (output[1 + c*3 + r] != input[r*19+c]*2) return 6;
        if (output[0] != 93 || output[58] != 93) return 7;
    }
    free(scratch);
    dlclose(library);
    puts("ABI3_STANDALONE_PASS");
    return 0;
}
