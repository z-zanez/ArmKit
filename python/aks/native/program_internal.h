#ifndef AKS_PROGRAM_INTERNAL_H
#define AKS_PROGRAM_INTERNAL_H
#include "program.h"
#include "deployment_internal.h"
#include "graph.h"
struct aks_program_operator_spec { const char *path; const aks_deployment_spec *spec; };
struct aks_program_view_spec {
    uint32_t storage;
    uint64_t offset;
    aks_tensor_contract tensor;
    const int64_t *strides;
    uint32_t writable;
};
struct aks_program_storage_spec { uint64_t bytes; int32_t anchor; };
struct aks_program_binding_spec { const char *name; uint32_t view; };
struct aks_program_call_spec {
    uint32_t op, inputs, outputs;
    const uint32_t *input_views, *output_views;
    uint32_t workspace;
};
struct aks_program_piece { uint32_t call; uint64_t first, count; };
struct aks_program_group_spec {
    uint32_t pieces;
    const aks_program_piece *piece_specs;
    uint32_t policy;
    uint64_t dependencies;
    const uint64_t *parents;
};
struct aks_program_spec {
    aks_program_contract contract;
    const aks_deployment_spec *pool;
    uint32_t operators;
    const aks_program_operator_spec *operator_specs;
    uint32_t views;
    const aks_program_view_spec *view_specs;
    uint32_t storages;
    const aks_program_storage_spec *storage_specs;
    const aks_program_binding_spec *binding_specs;
    uint32_t calls;
    const aks_program_call_spec *call_specs;
    uint32_t groups;
    const aks_program_group_spec *group_specs;
};
extern const aks_program_spec aks_exported_program;
#endif
