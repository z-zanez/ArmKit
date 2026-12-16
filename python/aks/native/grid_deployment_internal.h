#ifndef AKS_GRID_DEPLOYMENT_INTERNAL_H
#define AKS_GRID_DEPLOYMENT_INTERNAL_H
#include "grid_deployment.h"
#include "deployment_internal.h"
#include "grid_slots.h"
#include "graph_sequence.h"
struct aks_grid_bind_spec {
    uint32_t kind; // 0 affine tensor, 1 unused (rank in axis), 2 coordinate, 3 packed base
    aks_view_spec view;
    aks_grid_pointer step;
};
struct aks_grid_task_spec {
    uint32_t library, inputs, outputs, abi;
    const aks_grid_bind_spec *input_specs, *output_specs;
    uint64_t workspace, workspace_step, parents;
    const uint64_t *dependencies;
};
struct aks_grid_domain_spec {
    uint32_t rank, tasks;
    const uint64_t *shape;
    uint64_t slots;
    const aks_grid_task_spec *task_specs;
};
struct aks_grid_temp_spec { aks_tensor_contract tensor; uint64_t offset; };
struct aks_grid_copy_spec { uint32_t source, destination; };
struct aks_grid_binding_guard { uint32_t storage; int64_t offset; const int64_t *byte_strides; };
struct aks_source_grid_spec {
    const aks_deployment_spec *provider;
    uint64_t programs, program_stride;
    uint32_t rank, temporaries, groups, copies;
    const aks_grid_temp_spec *temporary_specs;
    const aks_grid_domain_spec *group_specs;
    const aks_grid_copy_spec *copy_specs;
    const aks_grid_binding_guard *binding_guards;
    int32_t domain_library;
    uint64_t domain_count, domain_stride, domain_slots;
    uint32_t aligned_workspace;
    uint32_t workspace_alignment;
    uint32_t has_partition;
};
extern const aks_source_grid_spec aks_exported_grid;
#endif
