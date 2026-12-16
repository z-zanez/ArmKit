#ifndef AKS_CHOICE_INTERNAL_H
#define AKS_CHOICE_INTERNAL_H
#include "choice.h"
#include "deployment_internal.h"
#include "plan_choice.h"
#include "alias_choice.h"
struct aks_choice_spec {
    aks_choice_contract contract;
    uint32_t owner, files;
    const aks_deployment_spec *const *plans;
    const char *const *paths;
    const aks_file_spec *file_specs;
    const aks_stride_choice *selector;
    const aks_alias_choice *alias_selector;
};
extern const aks_choice_spec aks_exported_choice_plan;
#endif
