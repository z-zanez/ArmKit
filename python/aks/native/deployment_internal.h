#ifndef AKS_DEPLOYMENT_INTERNAL_H
#define AKS_DEPLOYMENT_INTERNAL_H
#include "deployment.h"
struct aks_file_spec { const char *path, *sha256; };
struct aks_library_spec { uint32_t file; uint64_t workspace; };
struct aks_view_spec {
    uint32_t root, rank;
    const int64_t *shape, *origin, *strides;
};
struct aks_task_spec {
    uint32_t library, inputs, outputs, abi;
    const aks_view_spec *input_views, *output_views;
    uint64_t workspace;
};
struct aks_stage_spec { uint64_t count; uint32_t policy; };
struct aks_temporary_spec {
    aks_tensor_contract tensor;
    uint64_t offset;
    const int64_t *strides; // Element strides within caller-provided workspace.
};
struct aks_deployment_spec {
    aks_operator_contract contract;
    const aks_tensor_contract *inputs, *outputs;
    uint32_t machine, strided_outputs, inplace;
    uint64_t hwcap, hwcap2;
    uint32_t sve_bytes, sme_bytes;
    uint32_t files, libraries, tasks, stages;
    const aks_file_spec *file_specs;
    const aks_library_spec *library_specs;
    const aks_task_spec *task_specs;
    const aks_stage_spec *stage_specs;
    int32_t pool_file;
    const uint8_t *input_access;
    // Additive private descriptor fields; preceding exports initialize zero.
    uint32_t temporaries;
    const aks_temporary_spec *temporary_specs;
    uint32_t unified_roots;
    const uint32_t *output_aliases;
};
extern const aks_deployment_spec aks_exported_plan;
#endif
