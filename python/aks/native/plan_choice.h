#ifndef AKS_PLAN_CHOICE_H
#define AKS_PLAN_CHOICE_H
#include <stdint.h>

/* Internal, address-free selector over already validated input descriptors.
 * The embedding prepare path remains responsible for shapes, dtypes, storage,
 * aliasing and ownership. No tensor data is inspected or executed here.
 */
typedef struct { uint32_t slot; int64_t stride; } aks_stride_term;
typedef struct { uint32_t first, count; } aks_stride_branch;
typedef struct {
    uint32_t abi, stride_count, branch_count, term_count;
    const aks_stride_branch *branches;
    const aks_stride_term *terms;
} aks_stride_choice;

/* Returns 0 on success, 1 on malformed metadata. The last index is fallback.
 * A failure leaves *selected untouched. All guards are validated before any
 * branch can match, including later unreachable guards.
 */
static inline int aks_choose_strides(const aks_stride_choice *spec,
    const int64_t *strides, uint32_t count, uint32_t *selected) {
    if (!spec || !selected || spec->abi != 1 || spec->stride_count > 4096 ||
        count != spec->stride_count || (count && !strides) ||
        !spec->branch_count || spec->branch_count > 15 ||
        !spec->term_count || spec->term_count > 64 || !spec->branches || !spec->terms)
        return 1;
    uint32_t next = 0;
    for (uint32_t b = 0; b < spec->branch_count; ++b) {
        aks_stride_branch branch = spec->branches[b];
        if (branch.first != next || !branch.count || branch.count > spec->term_count - next)
            return 1;
        for (uint32_t t = next; t < next + branch.count; ++t) {
            if (spec->terms[t].slot >= count) return 1;
            for (uint32_t prior = next; prior < t; ++prior)
                if (spec->terms[prior].slot == spec->terms[t].slot) return 1;
        }
        next += branch.count;
    }
    if (next != spec->term_count) return 1;
    for (uint32_t b = 0; b < spec->branch_count; ++b) {
        aks_stride_branch branch = spec->branches[b];
        int matches = 1;
        for (uint32_t t = branch.first; t < branch.first + branch.count; ++t)
            if (strides[spec->terms[t].slot] != spec->terms[t].stride) matches = 0;
        if (matches) { *selected = b; return 0; }
    }
    *selected = spec->branch_count;
    return 0;
}
#endif
