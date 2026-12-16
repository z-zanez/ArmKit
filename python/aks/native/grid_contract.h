#pragma once
#include "grid_slots.h"
#include <algorithm>
#include <climits>
#include <limits>

namespace aks_detail {
inline int grid_extent(const aks_grid_stage *stages, uint64_t stage_count,
        const uint64_t *shape, uint32_t rank, uint64_t slots, uint64_t &count) {
    if (!shape || rank < 1 || rank > 3 || !stages || !stage_count)
        return AKS_POOL_INVALID;
    const auto limit = std::numeric_limits<size_t>::max();
    uint64_t inputs = 0, outputs = 0;
    count = 1;
    for (uint32_t axis = 0; axis < rank; ++axis) {
        if (shape[axis] > INT32_MAX || (shape[axis] && count > limit / shape[axis]))
            return AKS_POOL_INVALID;
        count *= shape[axis];
    }
    if (stage_count > limit / sizeof(aks_grid_stage) ||
        (count && stage_count > UINT64_MAX / count)) return AKS_POOL_INVALID;
    auto valid_step = [count, slots](void *base, uint64_t step, bool private_slot) {
        uint64_t extent = private_slot && slots ? std::min(count, slots) : count;
        return extent <= 1 || step <= (std::numeric_limits<uintptr_t>::max() -
            reinterpret_cast<uintptr_t>(base)) / (extent - 1);
    };
    for (uint64_t i = 0; i < stage_count; ++i) {
        const auto &stage = stages[i];
        if (!stage.task.function ||
            (stage.input_count && (!stage.inputs || !stage.task.inputs)) ||
            (stage.output_count && (!stage.outputs || !stage.task.outputs)) ||
            (stage.dependency_count && !stage.dependencies) ||
            stage.dependency_count > stage_count ||
            stage.input_count > limit / sizeof(void *) - inputs ||
            stage.output_count > limit / sizeof(void *) - outputs ||
            !valid_step(stage.task.workspace, stage.workspace_step, slots != 0)) return AKS_POOL_INVALID;
        inputs += stage.input_count;
        outputs += stage.output_count;
        for (uint64_t j = 0; j < stage.input_count; ++j) {
            const auto &p = stage.inputs[j];
            if (p.coordinate_axis < (slots ? -2 : -1) || p.coordinate_axis >= static_cast<int32_t>(rank) ||
                (p.coordinate_axis >= 0 ? p.byte_step != 0 : !valid_step(stage.task.inputs[j], p.byte_step,
                                                                       p.coordinate_axis == -2)))
                return AKS_POOL_INVALID;
        }
        for (uint64_t j = 0; j < stage.output_count; ++j)
            if ((stage.outputs[j].coordinate_axis != -1 && !(slots && stage.outputs[j].coordinate_axis == -2)) ||
                !valid_step(stage.task.outputs[j], stage.outputs[j].byte_step,
                            stage.outputs[j].coordinate_axis == -2)) return AKS_POOL_INVALID;
        // Compiler-owned local stages are topologically ordered.
        for (uint64_t j = 0; j < stage.dependency_count; ++j) {
            if (stage.dependencies[j] >= i) return AKS_POOL_INVALID;
            for (uint64_t k = 0; k < j; ++k)
                if (stage.dependencies[k] == stage.dependencies[j]) return AKS_POOL_INVALID;
        }
    }
    return AKS_POOL_OK;
}
}
