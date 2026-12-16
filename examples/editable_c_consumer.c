#define _POSIX_C_SOURCE 200809L
#include <aks/kernel.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/prctl.h>

enum { M = 17, N = 35, K = 19, B_ROW = 38, GUARD = 16 };
typedef int (*kernel_fn)(void **, void **, const int64_t *, void *);
typedef uint64_t (*workspace_fn)(void);

static int compatible_target(void) {
    unsigned long cap = getauxval(16), cap2 = getauxval(26);
    if ((NEED_SVE && !(cap & (1UL << 22))) ||
        (NEED_SVE2 && !(cap2 & (1UL << 1))) ||
        (NEED_SME && (!(cap2 & (1UL << 23)) || !(cap2 & (1UL << 29))))) return 0;
    if (EXPECTED_SVE_BITS) {
        int value = prctl(51, 0UL, 0UL, 0UL, 0UL);
        if (value < 0 || (value & 65535) * 8 != EXPECTED_SVE_BITS) return 0;
    }
    if (EXPECTED_SME_BITS) {
        int value = prctl(64, 0UL, 0UL, 0UL, 0UL);
        if (value < 0 || (value & 65535) * 8 != EXPECTED_SME_BITS) return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: verify /path/to/trusted/kernel.so\n"); return 2; }
    if (!compatible_target()) { fprintf(stderr, "target mismatch\n"); return 2; }
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    kernel_fn run = (kernel_fn)dlsym(library, "aks_kernel");
    workspace_fn size = (workspace_fn)dlsym(library, "aks_workspace_size");
    if (!run || !size || size() != EXPECTED_WORKSPACE) {
        fprintf(stderr, "workspace or ABI contract mismatch\n"); dlclose(library); return 3;
    }
    unsigned char *storage = NULL;
    if (posix_memalign((void **)&storage, 64, (size_t)EXPECTED_WORKSPACE + 128)) {
        dlclose(library); return 2;
    }
    float a[M*K + 2*GUARD], b[K*B_ROW + 2*GUARD], bias[N + 2*GUARD];
    float a_copy[M*K + 2*GUARD], b_copy[K*B_ROW + 2*GUARD], bias_copy[N + 2*GUARD];
    float output[M*N + 2*GUARD];
    void *inputs[] = {a + GUARD + K - 1, b + GUARD, bias + GUARD};
    void *outputs[] = {output + GUARD};
    const int64_t strides[] = {K, -1, B_ROW, 1, 1};
    int result = 0;
    for (int replay = 0; replay < 3 && !result; ++replay) {
        for (size_t i = 0; i < sizeof(a)/sizeof(*a); ++i) a[i] = 12345.0f;
        for (size_t i = 0; i < sizeof(b)/sizeof(*b); ++i) b[i] = 12345.0f;
        for (size_t i = 0; i < sizeof(bias)/sizeof(*bias); ++i) bias[i] = 12345.0f;
        for (int i = 0; i < M*K; ++i) a[GUARD+i] = ((i + replay*3) % 17 - 8) / 16.0f;
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < N; ++j) b[GUARD+k*B_ROW+j] = ((k*3+j+replay) % 13 - 6) / 16.0f;
        for (int j = 0; j < N; ++j) bias[GUARD+j] = (j % 5 - 2 + replay) / 8.0f;
        memcpy(a_copy, a, sizeof(a)); memcpy(b_copy, b, sizeof(b)); memcpy(bias_copy, bias, sizeof(bias));
        for (int i = 0; i < M*N+2*GUARD; ++i) output[i] = 12345.0f;
        memset(storage, 0xa5, (size_t)EXPECTED_WORKSPACE + 128);
        if (run(inputs, outputs, strides, storage + 64)) { result = 4; break; }
        for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
            double sum = 0;
            for (int k = 0; k < K; ++k)
                sum += (double)a[GUARD+i*K+K-1-k] * b[GUARD+k*B_ROW+j];
            double expected = fmax(sum + bias[GUARD+j], 0);
            float actual = output[GUARD+i*N+j];
            if (!isfinite(actual) || fabs(actual-expected) > 2e-5*(1+fabs(expected))) result = 5;
        }
        for (int i = 0; i < GUARD; ++i)
            if (output[i] != 12345.0f || output[GUARD+M*N+i] != 12345.0f) result = 6;
        for (int i = 0; i < 64; ++i)
            if (storage[i] != 0xa5 || storage[64+EXPECTED_WORKSPACE+i] != 0xa5) result = 6;
        if (memcmp(a_copy, a, sizeof(a)) || memcmp(b_copy, b, sizeof(b)) ||
            memcmp(bias_copy, bias, sizeof(bias))) result = 6;
    }
    free(storage); dlclose(library);
    if (result) fprintf(stderr, "verification failed: %d\n", result);
    else puts("EDITABLE_C_PASS replays=3 negative_stride=1 padded_rows=1 guards=1");
    return result;
}
