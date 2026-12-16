#include <aks/deployment.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "mutable probe line %d: %s\n", __LINE__, error); return 1; } } while (0)

int main(int argc, char **argv) {
    char error[1024] = {0};
    CHECK(argc == 4);
    int read_only = !strcmp(argv[3], "load");
    CHECK(read_only || !strcmp(argv[3], "update"));
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    int (*contract)(aks_operator_contract *) = dlsym(library, "aks_native_contract");
    int (*tensor_contract)(uint32_t, uint32_t, aks_tensor_contract *) = dlsym(library, "aks_native_tensor_contract");
    int (*open_op)(const char *, const int32_t *, uint32_t, aks_native_operator **, char *, size_t) = dlsym(library, "aks_native_open");
    int (*run)(aks_native_operator *, const aks_buffer *, uint32_t, const aks_buffer *, uint32_t, void *, uint64_t, aks_pool_result *, char *, size_t) = dlsym(library, "aks_native_run");
    int (*prepare)(aks_native_operator *, const aks_buffer *, uint32_t, const aks_buffer *, uint32_t, void *, uint64_t, aks_native_prepared **, char *, size_t) = dlsym(library, "aks_native_prepare");
    int (*replay)(aks_native_prepared *, aks_pool_result *, char *, size_t) = dlsym(library, "aks_native_replay");
    int (*release)(aks_native_prepared *) = dlsym(library, "aks_native_release");
    int (*close_op)(aks_native_operator *) = dlsym(library, "aks_native_close");
    CHECK(contract && tensor_contract && open_op && run && prepare && replay && release && close_op);
    aks_operator_contract spec;
    CHECK(!contract(&spec) && spec.abi == AKS_DEPLOYMENT_ABI && !spec.workers);
    CHECK(spec.inputs == (read_only ? 1u : 2u) && spec.outputs == 1);
    float values[6] = {5, 6, 7, 81, 82, 83}, output = -10;
    unsigned char allowed = 1;
    int64_t shape = 3, stride = 1;
    aks_buffer inputs[2] = {{0}}, outputs[1] = {{0}};
    unsigned reference = 9;
    for (unsigned i = 0; i < spec.inputs; ++i) {
        aks_tensor_contract t;
        CHECK(!tensor_contract(0, i, &t));
        if (t.dtype == AKS_F32 && t.rank == 1 && t.shape[0] == 3) {
            reference = i;
            inputs[i] = (aks_buffer){values, sizeof(values), 0, AKS_F32, 1, &shape, &stride, !read_only};
        } else {
            CHECK(t.dtype == AKS_BOOL && !t.rank && !read_only);
            inputs[i] = (aks_buffer){&allowed, sizeof(allowed), 0, AKS_BOOL, 0, NULL, NULL, 0};
        }
    }
    CHECK(reference < spec.inputs);
    aks_tensor_contract t;
    CHECK(!tensor_contract(1, 0, &t) && t.dtype == AKS_F32 && !t.rank);
    outputs[0] = (aks_buffer){&output, sizeof(output), 0, AKS_F32, 0, NULL, NULL, 1};
    void *workspace = malloc(spec.workspace_bytes ? spec.workspace_bytes : 1);
    CHECK(workspace);
    aks_native_operator *op = NULL;
    aks_native_prepared *bound = NULL;
    aks_pool_result result;
    CHECK(!open_op(argv[2], NULL, 0, &op, error, sizeof(error)) && op);

    if (!read_only) {
        inputs[reference].writable = 0;
        CHECK(run(op, inputs, spec.inputs, outputs, 1, workspace, spec.workspace_bytes, &result, error, sizeof(error)) == AKS_NATIVE_INVALID);
        CHECK(prepare(op, inputs, spec.inputs, outputs, 1, workspace, spec.workspace_bytes, &bound, error, sizeof(error)) == AKS_NATIVE_INVALID && !bound);
        CHECK(values[0] == 5 && output == -10);
        inputs[reference].writable = 1;
    }
    stride = 2;
    CHECK(run(op, inputs, spec.inputs, outputs, 1, workspace, spec.workspace_bytes, &result, error, sizeof(error)) == AKS_NATIVE_INVALID);
    CHECK(values[0] == 5 && output == -10);
    stride = 1;
    outputs[0].storage = values;
    CHECK(run(op, inputs, spec.inputs, outputs, 1, workspace, spec.workspace_bytes, &result, error, sizeof(error)) == AKS_NATIVE_INVALID);
    outputs[0].storage = &output;
    if (!read_only) {
        unsigned other = 1 - reference;
        void *saved = inputs[other].storage;
        inputs[other].storage = values;
        CHECK(run(op, inputs, spec.inputs, outputs, 1, workspace, spec.workspace_bytes, &result, error, sizeof(error)) == AKS_NATIVE_INVALID);
        inputs[other].storage = saved;
    }
    CHECK(values[0] == 5 && output == -10);
    CHECK(!run(op, inputs, spec.inputs, outputs, 1, workspace, spec.workspace_bytes, &result, error, sizeof(error)));
    CHECK(output == (read_only ? 5 : 6) && values[0] == (read_only ? 5 : 8));
    CHECK(!prepare(op, inputs, spec.inputs, outputs, 1, workspace, spec.workspace_bytes, &bound, error, sizeof(error)) && bound);
    CHECK(close_op(op) == AKS_NATIVE_BUSY);
    /* Preparation owns descriptor copies, not the caller's descriptor arrays. */
    inputs[reference].writable = 0;
    shape = 1;
    stride = 2;
    CHECK(!replay(bound, &result, error, sizeof(error)));
    CHECK(output == (read_only ? 5 : 9) && values[0] == (read_only ? 5 : 11));
    if (!read_only) {
        allowed = 0;
        CHECK(replay(bound, &result, error, sizeof(error)) == AKS_NATIVE_EXECUTION);
        CHECK(values[0] == 12);
        allowed = 1;
        CHECK(!replay(bound, &result, error, sizeof(error)));
        CHECK(values[0] == 15 && output == 13);
    }
    CHECK(values[1] == 6 && values[2] == 7 && values[3] == 81 && values[4] == 82 && values[5] == 83);
    CHECK(!release(bound) && !close_op(op));
    free(workspace);
    CHECK(!dlclose(library));
    puts("NATIVE_MUTABLE_DEPLOYMENT_C_PASS");
    return 0;
}
