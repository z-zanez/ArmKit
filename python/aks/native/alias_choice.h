#ifndef AKS_ALIAS_CHOICE_H
#define AKS_ALIAS_CHOICE_H
#include "plan_choice.h"

/* Exact view identity is computed from validated descriptors by the binder.
 * Pointer values are not serialized; this guard never inspects tensor data.
 */
typedef struct {
    uint32_t abi;
    const aks_stride_choice *strides;
    uint32_t input_index, output_index;
} aks_alias_choice;

static inline int aks_choose_alias(const aks_alias_choice *spec,
    const int64_t *strides, uint32_t count, uint32_t inputs, uint32_t outputs,
    int identical_view, uint32_t *selected) {
    if (!spec || !selected || spec->abi != 1 ||
        spec->input_index >= inputs || spec->output_index >= outputs ||
        (identical_view != 0 && identical_view != 1)) return 1;
    uint32_t index;
    if (aks_choose_strides(spec->strides, strides, count, &index)) return 1;
    *selected = identical_view ? index : spec->strides->branch_count;
    return 0;
}
#endif
