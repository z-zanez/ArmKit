#pragma once
#include "grid_contract.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace aks_detail {
using bound_range_fn = int (*)(void **,void **,const int64_t *,void *,uint32_t,uint64_t,uint64_t,uint64_t *);
// Each host slot owns its bindings and private storage. Within a program
// the compiler supplies stages in dependency order.
class grid_program {
    struct stage {
        aks_task task;
        std::vector<void *> input_bases, output_bases;
        std::vector<aks_grid_pointer> inputs, outputs;
        uint64_t workspace_step;
    };
    struct frame {
        uint64_t program = 0;
        std::array<int32_t, 3> coordinates{};
        std::vector<aks_task> tasks;
        std::vector<void *> inputs, outputs;
    };
    std::vector<stage> stages;
    aks_grid_partition_fn partition = nullptr;
    bound_range_fn direct_range = nullptr;
    std::vector<void *> partition_inputs;
    void bind_partition_inputs() {
        partition_inputs.clear();
        const auto &s = stages.front();
        for (size_t j = 0; j < s.inputs.size(); ++j)
            if (s.inputs[j].coordinate_axis < 0) partition_inputs.push_back(s.input_bases[j]);
    }
    std::vector<frame> frames;
    std::array<uint64_t, 3> shape{};
    uint64_t programs, max_slots, input_count = 0, output_count = 0;
    uint64_t row_group = 0;
    size_t rank;
    bool bound = true;
    static void *advance(void *base, uint64_t step, uint64_t program) {
        return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(base) + step * program);
    }
    void bind(size_t slot, uint64_t program) {
        auto &f = frames[slot];
        if (row_group) {
            const auto block = row_group * shape[1];
            const auto first = (program / block) * row_group;
            const auto rows = std::min(row_group, shape[0] - first);
            const auto local = program % block;
            program = (first + local % rows) * shape[1] + local / rows;
        }
        f.program = program;
        uint64_t remaining = program;
        for (size_t axis = rank; axis-- > 0;) {
            f.coordinates[axis] = static_cast<int32_t>(remaining % shape[axis]);
            remaining /= shape[axis];
        }
        size_t in = 0, out = 0;
        for (size_t i = 0; i < stages.size(); ++i) {
            const auto &s = stages[i];
            auto &task = f.tasks[i];
            task = s.task;
            task.inputs = s.inputs.empty() ? nullptr : f.inputs.data() + in;
            task.outputs = s.outputs.empty() ? nullptr : f.outputs.data() + out;
            task.workspace = advance(s.task.workspace, s.workspace_step, max_slots ? slot : program);
            for (size_t j = 0; j < s.inputs.size(); ++j) {
                const auto &p = s.inputs[j];
                f.inputs[in++] = p.coordinate_axis >= 0 ? &f.coordinates[p.coordinate_axis]
                    : advance(s.input_bases[j], p.byte_step, p.coordinate_axis == -2 ? slot : program);
            }
            for (size_t j = 0; j < s.outputs.size(); ++j)
                f.outputs[out++] = advance(s.output_bases[j], s.outputs[j].byte_step,
                                          s.outputs[j].coordinate_axis == -2 ? slot : program);
        }
    }

public:

    bool set_partition(aks_grid_partition_fn fn,bound_range_fn range=nullptr) {
        if (stages.size() != 1) return false;
        if (fn) bind_partition_inputs();
        partition = fn;
        direct_range = range;
        return true;
    }
    bool has_partition() const { return partition != nullptr; }
    int run_partition(uint32_t lane, uint32_t workers, int (*stopped)(void *),
                      void *ctx, uint64_t &completed) {
        auto &s = stages.front();
        return partition(partition_inputs.data(), s.output_bases.data(), s.task.strides,
                         s.task.workspace, lane, workers, stopped, ctx, &completed);
    }
    uint64_t program_count() const { return programs; }
    void group_rows(uint64_t rows) { row_group = rows; }
    uint64_t bound_program(size_t lane) const { return frames[lane].program; }
    uint32_t range_workers(uint32_t budget) const {
        return std::min<uint64_t>(budget, std::min(programs, max_slots ? max_slots : programs));
    }
    void copy_templates(aks_task *out) {
        for (auto &s : stages) {
            *out = s.task;
            out->inputs = s.input_bases.empty() ? nullptr : s.input_bases.data();
            out->outputs = s.output_bases.empty() ? nullptr : s.output_bases.data();
            ++out;
        }
    }
    size_t stage_count() const { return stages.size(); }
    void bind_owned(size_t slot, uint64_t program) { bind(slot, program); }
    const aks_task &owned_task(size_t slot, size_t local) const { return frames[slot].tasks[local]; }
    int host_worker(uint32_t lane,uint32_t workers,aks_pool_result &result) {
        if (!workers || lane>=workers || !bound) return AKS_POOL_INVALID;
        const uint64_t active=std::min<uint64_t>(workers,frames.size());
        if (lane>=active) return AKS_POOL_OK;
        const uint64_t width=programs/active, extra=programs%active;
        const uint64_t begin=lane*width+std::min<uint64_t>(lane,extra);
        const uint64_t end=begin+width+(lane<extra);
        if (partition && !direct_range) {
            const int status=run_partition(lane,static_cast<uint32_t>(active),
                [](void*){return 0;},nullptr,result.completed);
            if (!status) return AKS_POOL_OK;
            result.failed_task=begin+result.completed;
            result.task_status=status;
            return AKS_POOL_TASK_FAILED;
        }
        return host_range(lane,begin,end,result);
    }
    uint32_t host_slots() const { return static_cast<uint32_t>(frames.size()); }
    int host_range(uint32_t lane,uint64_t begin,uint64_t end,aks_pool_result &result) {
        if (!bound || begin>end || end>programs) return AKS_POOL_INVALID;
        if (begin==end) return AKS_POOL_OK;
        if (lane>=frames.size()) return AKS_POOL_INVALID;
        if (direct_range) {
            auto &s=stages.front();
            const int status=direct_range(partition_inputs.data(),s.output_bases.data(),s.task.strides,
                s.task.workspace,lane,begin,end,&result.completed);
            if (!status) return AKS_POOL_OK;
            result.failed_task=begin+result.completed;
            result.task_status=status;
            return AKS_POOL_TASK_FAILED;
        }
        for (uint64_t p=begin;p<end;++p) {
            bind_owned(lane,p);
            for (size_t i=0;i<stages.size();++i) {
                const auto &task=owned_task(lane,i);
                const int status=task.function(task.inputs,task.outputs,task.strides,task.workspace);
                if (status) {
                    result.failed_task=p*stages.size()+i;
                    result.task_status=status;
                    return AKS_POOL_TASK_FAILED;
                }
                ++result.completed;
            }
        }
        return AKS_POOL_OK;
    }
    bool is_bound() const { return bound; }
    bool valid_binding(const aks_task *tasks, uint64_t count) const {
        if (!tasks || count != stages.size()) return false;
        auto valid_step = [this](void *base, uint64_t step, bool private_slot) {
            uint64_t count = private_slot && max_slots ? std::min(programs, max_slots) : programs;
            return count <= 1 || step <= (UINTPTR_MAX -
                reinterpret_cast<uintptr_t>(base)) / (count - 1);
        };
        // Validate the complete replacement before changing any retained base.
        for (size_t i = 0; i < count; ++i) {
            const auto &s = stages[i];
            const auto &t = tasks[i];
            if (t.function != s.task.function ||
                (!s.inputs.empty() && !t.inputs) || (!s.outputs.empty() && !t.outputs) ||
                !valid_step(t.workspace, s.workspace_step, max_slots != 0)) return false;
            for (size_t j = 0; j < s.inputs.size(); ++j)
                if (s.inputs[j].coordinate_axis < 0 && !valid_step(t.inputs[j], s.inputs[j].byte_step,
                                                                 s.inputs[j].coordinate_axis == -2))
                    return false;
            for (size_t j = 0; j < s.outputs.size(); ++j)
                if (!valid_step(t.outputs[j], s.outputs[j].byte_step,
                                s.outputs[j].coordinate_axis == -2)) return false;
        }
        return true;
    }
    bool rebind(const aks_task *tasks, uint64_t count) {
        if (!valid_binding(tasks, count)) return false;
        for (size_t i = 0; i < count; ++i) {
            auto &s = stages[i];
            const auto &t = tasks[i];
            for (size_t j = 0; j < s.inputs.size(); ++j) s.input_bases[j] = t.inputs[j];
            for (size_t j = 0; j < s.outputs.size(); ++j) s.output_bases[j] = t.outputs[j];
            s.task.strides = t.strides;
            s.task.workspace = t.workspace;
        }
        if (partition) bind_partition_inputs();
        bound = true;
        return true;
    }
    void clear_binding() noexcept {
        bound = false;
        partition_inputs.clear();
        for (auto &s: stages) {
            std::fill(s.input_bases.begin(), s.input_bases.end(), nullptr);
            std::fill(s.output_bases.begin(), s.output_bases.end(), nullptr);
            s.task.strides = nullptr;
            s.task.workspace = nullptr;
        }
        for (auto &f: frames) {
            std::fill(f.tasks.begin(), f.tasks.end(), aks_task{});
            std::fill(f.inputs.begin(), f.inputs.end(), nullptr);
            std::fill(f.outputs.begin(), f.outputs.end(), nullptr);
        }
    }
    grid_program(const aks_grid_stage *source, size_t count, const uint64_t *extents,
                 size_t dimensions, uint64_t program_count, uint64_t slots):
        stages(count), programs(program_count), max_slots(slots), rank(dimensions) {
        std::copy(extents, extents + rank, shape.begin());
        for (size_t i = 0; i < count; ++i) {
            const auto &s = source[i];
            auto &d = stages[i];
            d.task = s.task;
            // Descriptors are copied; stride arrays, functions and user buffers
            // follow the same external lifetime contract as ordinary graphs.
            d.task.inputs = d.task.outputs = nullptr;
            d.workspace_step = s.workspace_step;
            for (uint64_t j = 0; j < s.input_count; ++j) {
                d.input_bases.push_back(s.task.inputs[j]);
                d.inputs.push_back(s.inputs[j]);
            }
            for (uint64_t j = 0; j < s.output_count; ++j) {
                d.output_bases.push_back(s.task.outputs[j]);
                d.outputs.push_back(s.outputs[j]);
            }
            input_count += s.input_count;
            output_count += s.output_count;
        }
    }

    uint64_t total() const { return programs * stages.size(); }
    void prepare_host(size_t workers) {
        const size_t count = static_cast<size_t>(std::min<uint64_t>(programs,
            max_slots ? std::min<uint64_t>(max_slots, workers) : workers));
        if (count != frames.size()) {
            if ((stages.size() && count > SIZE_MAX / sizeof(aks_task) / stages.size()) ||
                (input_count && count > SIZE_MAX / sizeof(void *) / input_count) ||
                (output_count && count > SIZE_MAX / sizeof(void *) / output_count))
                throw std::length_error("compact grid frame size overflow");
            // Prepare replacements before publishing so failed allocation leaves
            // a previously usable graph intact for a later, smaller pool.
            std::vector<frame> replacement(count);
            for (auto &f: replacement) {
                f.tasks.resize(stages.size());
                f.inputs.resize(input_count);
                f.outputs.resize(output_count);
            }
            frames.swap(replacement);
        }
    }
};
}
