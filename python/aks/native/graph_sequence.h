#ifndef AKS_GRAPH_SEQUENCE_H
#define AKS_GRAPH_SEQUENCE_H
#include "graph.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct aks_graph_sequence aks_graph_sequence;
typedef struct {
    const aks_task *tasks;
    uint64_t count;
} aks_grid_binding;

/* Internal preparation/computation sequence. Each graph drains before the next
 * starts. Grid shapes and active-slot limits may differ. One pool submission
 * owns the whole sequence, including barriers and cancellation. Result indices
 * flatten graphs in declaration order. No graph may appear twice.
 * Creation retains graph handles, not their ownership. Graphs, functions and
 * fixed buffers must outlive the sequence; destruction requires quiescence.
 * Replay allocates no sequence bookkeeping. Grid frame allocation follows the
 * existing grid contract. All APIs reject inherited handles after fork. */
int aks_graph_sequence_create(aks_graph *const *, uint64_t, aks_graph_sequence **);
int aks_graph_sequence_destroy(aks_graph_sequence *);
int aks_pool_run_graph_sequence(aks_pool *, aks_graph_sequence *, aks_pool_result *);
/* One binding per graph. {NULL,0} retains fixed bindings; otherwise the graph
 * must be a grid. Validate ALL replacements before changing any binding or
 * running tasks. Accepted invocation-local pointers are cleared on every exit,
 * including failure/cancellation. Rejected bindings leave every graph intact.
 * Libraries and caller buffers must remain live through return. */
int aks_pool_run_graph_sequence_bound(aks_pool *, aks_graph_sequence *,
                                     const aks_grid_binding *, uint64_t, aks_pool_result *);

#ifdef __cplusplus
}
#endif
#endif
