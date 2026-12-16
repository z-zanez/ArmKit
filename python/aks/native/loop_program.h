#ifndef AKS_LOOP_PROGRAM_H
#define AKS_LOOP_PROGRAM_H
#include "loop.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace aks_detail {

// Platform-independent preparation/interpreter; pool ownership lives in pool.cpp.
class loop_program {
    struct task_storage {
        aks_task task;
        uint64_t inputs;
        std::vector<void *> bases, pointers;
        std::vector<int64_t> strides, deltas;
    };
    struct instruction {
        uint32_t kind, axis, policy;
        uint64_t count, jump = 0, expanded = 0;
        int64_t start, step;
        std::vector<task_storage> storage;
        std::vector<aks_task> tasks;
    };
    std::vector<instruction> code;
    std::vector<int64_t> indices;
    std::vector<uint64_t> remaining;
    size_t pc = 0;
    uint64_t total_ = 0;
    bool caller_ = false;
    bool serial_ = true;

    static void require(bool valid) {
        if (!valid) throw std::invalid_argument("invalid compact loop program");
    }
    static uint64_t add(uint64_t a, uint64_t b) {
        require(b <= UINT64_MAX-a);
        return a+b;
    }
    static uint64_t multiply(uint64_t a, uint64_t b) {
        require(!a || b <= UINT64_MAX/a);
        return a*b;
    }
    static bool signed64(__int128 value) { return value >= INT64_MIN && value <= INT64_MAX; }

public:
    loop_program(const aks_loop_node *nodes, uint64_t count, uint32_t axes) {
        require(axes <= 64 && (nodes || !count) && count <= SIZE_MAX/sizeof(instruction));
        indices.resize(axes);
        remaining.resize(axes);
        code.reserve(count);
        std::vector<size_t> stack;
        std::vector<int64_t> low(axes), high(axes);
        std::vector<bool> active(axes);
        std::vector<uint64_t> totals(1, 0);
        for (uint64_t i = 0; i < count; ++i) {
            const auto &node = nodes[i];
            instruction out{};
            out.kind=node.kind; out.axis=node.axis; out.policy=node.policy;
            out.count=node.count; out.start=node.start; out.step=node.step;
            if (node.kind == AKS_LOOP_BEGIN) {
                require(node.axis < axes && !active[node.axis]);
                const __int128 end = (__int128)node.start + (__int128)node.step*(node.count ? node.count-1 : 0);
                require(signed64(end));
                low[node.axis]=std::min(node.start, (int64_t)end);
                high[node.axis]=std::max(node.start, (int64_t)end);
                active[node.axis]=true;
                stack.push_back(i);
                totals.push_back(0);
            } else if (node.kind == AKS_LOOP_END) {
                require(!stack.empty());
                auto &begin=code[stack.back()];
                out.jump=stack.back();
                begin.jump=i;
                begin.expanded=multiply(totals.back(), begin.count);
                totals.pop_back();
                totals.back()=add(totals.back(), begin.expanded);
                active[begin.axis]=false;
                stack.pop_back();
            } else if (node.kind == AKS_LOOP_STAGE) {
                require(node.policy <= AKS_POOL_CALLER && (node.tasks || !node.task_count) &&
                    node.task_count <= SIZE_MAX/sizeof(task_storage) && node.task_count <= SIZE_MAX/sizeof(aks_task));
                out.storage.reserve(node.task_count);
                out.tasks.resize(node.task_count);
                for (uint64_t j=0; j<node.task_count; ++j) {
                    const auto &source=node.tasks[j];
                    const uint64_t pointers=add(source.input_count, source.output_count);
                    const uint64_t coefficients=multiply(pointers, axes);
                    require(source.task.function && pointers <= SIZE_MAX/sizeof(void *) &&
                        coefficients <= SIZE_MAX/sizeof(int64_t) && source.stride_count <= SIZE_MAX/sizeof(int64_t) &&
                        (source.task.inputs || !source.input_count) && (source.task.outputs || !source.output_count) &&
                        (source.task.strides || !source.stride_count) && (source.deltas || !coefficients));
                    task_storage task{};
                    task.task=source.task;
                    task.inputs=source.input_count;
                    for (uint64_t p=0; p<pointers; ++p) {
                        void *base=p < source.input_count ? source.task.inputs[p] : source.task.outputs[p-source.input_count];
                        __int128 minimum=0, maximum=0;
                        for (uint32_t axis=0; axis<axes; ++axis) {
                            const int64_t delta=source.deltas[p*axes+axis];
                            require(!delta || active[axis]);
                            const __int128 left=(__int128)delta*low[axis], right=(__int128)delta*high[axis];
                            minimum+=std::min(left, right);
                            maximum+=std::max(left, right);
                            // Bound each partial sum as well, preventing wide-integer overflow.
                            require(signed64(minimum) && signed64(maximum));
                        }
                        require((__int128)(uintptr_t)base+minimum >= 0 &&
                            (__int128)(uintptr_t)base+maximum <= UINTPTR_MAX);
                        task.bases.push_back(base);
                    }
                    task.pointers.resize(pointers);
                    if (source.stride_count) task.strides.assign(source.task.strides, source.task.strides+source.stride_count);
                    if (coefficients) task.deltas.assign(source.deltas, source.deltas+coefficients);
                    out.storage.push_back(std::move(task));
                }
                totals.back()=add(totals.back(), node.task_count);
                caller_ |= node.task_count && node.policy == AKS_POOL_CALLER;
                serial_ &= !node.task_count || node.policy == AKS_POOL_CALLER;
            } else require(false);
            code.push_back(std::move(out));
        }
        require(stack.empty());
        total_=totals[0];
    }

    uint64_t total() const { return total_; }
    bool needs_caller() const { return caller_; }
    bool serial() const { return serial_; }
    void reset() {
        pc=0;
        std::fill(indices.begin(), indices.end(), 0);
        std::fill(remaining.begin(), remaining.end(), 0);
    }
    bool next(aks_stage &stage) {
        while (pc < code.size()) {
            auto &op=code[pc];
            if (op.kind == AKS_LOOP_BEGIN) {
                if (!op.expanded) { pc=op.jump+1; continue; }
                indices[op.axis]=op.start;
                remaining[op.axis]=op.count;
                ++pc;
            } else if (op.kind == AKS_LOOP_END) {
                const auto &begin=code[op.jump];
                if (--remaining[begin.axis]) {
                    indices[begin.axis]+=begin.step;
                    pc=op.jump+1;
                } else {
                    indices[begin.axis]=0;
                    ++pc;
                }
            } else {
                ++pc;
                if (op.tasks.empty()) continue;
                for (size_t j=0; j<op.storage.size(); ++j) {
                    auto &task=op.storage[j];
                    for (size_t p=0; p<task.bases.size(); ++p) {
                        __int128 address=(uintptr_t)task.bases[p];
                        for (size_t axis=0; axis<indices.size(); ++axis)
                            address+=(__int128)task.deltas[p*indices.size()+axis]*indices[axis];
                        task.pointers[p]=(void *)(uintptr_t)address;
                    }
                    op.tasks[j]=task.task;
                    op.tasks[j].inputs=task.pointers.empty() ? nullptr : task.pointers.data();
                    op.tasks[j].outputs=task.pointers.empty() ? nullptr : task.pointers.data()+task.inputs;
                    op.tasks[j].strides=task.strides.empty() ? nullptr : task.strides.data();
                }
                stage={op.tasks.data(), op.tasks.size(), op.policy};
                return true;
            }
        }
        return false;
    }
};
}
#endif
