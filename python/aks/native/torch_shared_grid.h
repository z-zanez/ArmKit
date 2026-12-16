#ifndef AKS_TORCH_SHARED_GRID_H
#define AKS_TORCH_SHARED_GRID_H
#include "graph_sequence.h"

// Fixed descriptors retain no tensors. A leased frame supplies fresh pointers
// for every preparation domain and the final bounded compute grid.
struct TensorGridInput {
    enum Kind { Input, Coordinate, Shared, Unused } kind;
    I index;
};

struct TensorGridStage {
    aks_task_fn function;
    std::vector<TensorGridInput> inputs;
    V outputs;
    I offset, step;
    bool output_strides;
    std::map<int, std::string> assertions;
};

struct TensorGridDomain {
    V shape;
    uint64_t programs = 1, slots = 0;
    std::vector<TensorGridStage> stages;
};

// The compiler supplies the final domain adapter's DNF predicates. Check
// every overlapping pair rather than accepting a storage-reuse flag.
using TensorPreparationGuard = std::vector<std::map<I, bool>>;

static TensorPreparationGuard preparation_guard(py::dict record,
        const std::vector<Contract> &inputs, bool owner_local) {
    if (!record.contains("preparation_guard")) return {{}};
    require(owner_local, "preparation guards require owner-local execution");
    require(py::isinstance<py::list>(record["preparation_guard"]), "invalid preparation guard");
    TensorPreparationGuard result;
    for (auto value: record["preparation_guard"].cast<py::list>()) {
        require(py::isinstance<py::list>(value), "invalid preparation guard clause");
        auto clause = py::cast<py::list>(value);
        require(clause.size() > 0, "empty preparation guard clause");
        std::map<I, bool> terms;
        for (auto item: clause) {
            require(py::isinstance<py::list>(item), "invalid preparation guard literal");
            auto literal = py::cast<py::list>(item);
            require(literal.size() == 2 && py::isinstance<py::int_>(literal[0]) &&
                    !py::isinstance<py::bool_>(literal[0]) && py::isinstance<py::bool_>(literal[1]),
                    "invalid preparation guard literal types");
            I index = literal[0].cast<I>();
            require(index >= 0 && static_cast<size_t>(index) < inputs.size(),
                    "invalid preparation guard input");
            const auto &input = inputs[index];
            require(input.type == at::kBool && input.shape.empty() && !input.write && input.read,
                    "preparation guard requires immutable scalar Boolean input");
            require(terms.emplace(index, literal[1].cast<bool>()).second,
                    "duplicate preparation guard input");
        }
        result.push_back(std::move(terms));
    }
    return result;
}

static bool preparation_exclusive(const TensorPreparationGuard &left,
                                  const TensorPreparationGuard &right) {
    for (const auto &a: left) for (const auto &b: right) {
        bool conflict = false;
        for (const auto &term: a) {
            auto found = b.find(term.first);
            if (found != b.end() && term.second != found->second) {
                conflict = true;
                break;
            }
        }
        if (!conflict) return false;
    }
    return true;
}

struct TensorGridSequence {
    std::vector<TensorGridDomain> domains;
    decltype(&aks_grid_create) create;
    decltype(&aks_grid_create_slots) create_slots;
    decltype(&aks_graph_destroy) destroy;
    decltype(&aks_graph_sequence_create) create_sequence;
    decltype(&aks_graph_sequence_destroy) destroy_sequence;
    decltype(&aks_pool_run_graph_sequence_bound) run;
    uint64_t completed = 0;
    aks_task_fn domain_adapter = nullptr;
    uint64_t local_domains = 0, local_slots = 0, local_stride = 0;

    TensorGridSequence(py::dict spec, const std::vector<Contract> &inputs,
                       const std::vector<Contract> &outputs, const V &compute_shape, I workspace) {
        create = reinterpret_cast<decltype(create)>(spec["aks_grid_create"].cast<uintptr_t>());
        create_slots = reinterpret_cast<decltype(create_slots)>(spec["aks_grid_create_slots"].cast<uintptr_t>());
        destroy = reinterpret_cast<decltype(destroy)>(spec["aks_graph_destroy"].cast<uintptr_t>());
        create_sequence = reinterpret_cast<decltype(create_sequence)>(spec["aks_graph_sequence_create"].cast<uintptr_t>());
        destroy_sequence = reinterpret_cast<decltype(destroy_sequence)>(spec["aks_graph_sequence_destroy"].cast<uintptr_t>());
        run = reinterpret_cast<decltype(run)>(spec["aks_pool_run_graph_sequence_bound"].cast<uintptr_t>());
        require(create && create_slots && destroy && create_sequence && destroy_sequence && run,
                "incomplete native Tensor sequence callbacks");
        I shared_extent = spec["shared_extent"].cast<I>();
        require(shared_extent > 0 && shared_extent % 64 == 0 && workspace >= shared_extent,
                "invalid native Tensor shared workspace");
        auto groups = spec["shared_domains"].cast<py::list>();
        require(groups.size() >= 2, "shared sequence requires preparation and computation");
        if (spec.contains("domain_adapter")) {
            domain_adapter = reinterpret_cast<aks_task_fn>(spec["domain_adapter"].cast<uintptr_t>());
            V axes = spec["domain_axes"].cast<V>();
            require(domain_adapter && !axes.empty(), "invalid domain adapter");
            local_domains = 1;
            I previous = -1;
            for (I axis: axes) {
                require(axis > previous && axis < static_cast<I>(compute_shape.size()), "invalid owner domain axis");
                local_domains = narrow(Wide(local_domains) * compute_shape[axis]);
                previous = axis;
            }
            if (spec.contains("domain_partition")) {
                V partition = spec["domain_partition"].cast<V>();
                require(partition.size() == 2 && partition[0] >= 0 &&
                        partition[0] < static_cast<I>(compute_shape.size()) && partition[1] >= 2,
                        "invalid owner partition");
                require(std::find(axes.begin(), axes.end(), partition[0]) == axes.end() &&
                        partition[1] <= compute_shape[partition[0]] / 2,
                        "invalid owner partition extent");
                local_domains = narrow(Wide(local_domains) * partition[1]);
            }
            require(local_domains <= INT32_MAX, "too many owner domains");
            local_stride = spec["domain_stride"].cast<uint64_t>();
            require(local_stride >= static_cast<uint64_t>(shared_extent) && local_stride % 64 == 0,
                    "invalid owner workspace stride");
        }
        std::vector<std::pair<I, I>> packed_spans;
        std::vector<TensorPreparationGuard> packed_guards;
        const bool transient_prefix = spec.contains("transient_prefix") && spec["transient_prefix"].cast<bool>();
        require(!transient_prefix || domain_adapter, "transient scratch requires owner-local execution");
        bool transient_seen = false;
        for (size_t index = 0; index < groups.size(); ++index) {
            auto d = groups[index].cast<py::dict>();
            TensorGridDomain domain;
            domain.shape = d["shape"].cast<V>();
            require(!domain.shape.empty() && domain.shape.size() <= 3, "invalid sequence grid rank");
            for (I size: domain.shape) {
                require(size > 0 && size <= INT32_MAX, "invalid sequence grid extent");
                domain.programs = static_cast<uint64_t>(narrow(Wide(domain.programs) * size));
            }
            domain.slots = d["slots"].cast<uint64_t>();
            bool compute = index + 1 == groups.size();
            require(compute ? domain.slots > 0 && domain.slots <= domain.programs && domain.shape == compute_shape
                            : domain.slots == 0, "invalid sequence slot ownership");
            auto stages = d["stages"].cast<py::list>();
            require(stages.size() > 0 && (!compute || stages.size() == 1), "invalid sequence stage count");
            for (auto item: stages) {
                auto record = py::cast<py::dict>(item);
                TensorGridStage stage;
                stage.function = reinterpret_cast<aks_task_fn>(record["function"].cast<uintptr_t>());
                require(stage.function != nullptr, "null sequence stage function");
                stage.offset = record["workspace_offset"].cast<I>();
                stage.step = record["workspace_step"].cast<I>();
                I bytes = record["workspace_bytes"].cast<I>();
                require(stage.offset >= 0 && stage.offset % 64 == 0 && stage.step >= 0 &&
                        stage.step % 64 == 0 && bytes >= 0 && bytes <= stage.step,
                        "invalid sequence workspace layout");
                uint64_t programs = !compute && domain_adapter ? d["local_programs"].cast<uint64_t>() : domain.programs;
                require(programs > 0 && programs <= domain.programs, "invalid local preparation extent");
                I end = narrow(Wide(stage.offset) + Wide(compute ? domain.slots : programs) * stage.step);
                const bool transient = !compute && end > shared_extent;
                if (transient) {
                    require(transient_prefix && !transient_seen && programs == 1 &&
                            stage.offset + 64 == shared_extent && static_cast<uint64_t>(end) <= local_stride,
                            "invalid transient preparation lifetime");
                    transient_seen = true;
                }
                require(compute ? stage.offset == shared_extent && Wide(end) + 63 - (domain_adapter ? shared_extent : 0) == workspace
                                : stage.step > 0 && (end <= shared_extent || transient),
                        "sequence stage exceeds workspace");
                if (!compute) {
                    auto guard = preparation_guard(record, inputs, domain_adapter != nullptr);
                    for (size_t i = 0; i < packed_spans.size(); ++i) {
                        const auto &range = packed_spans[i];
                        require(end <= range.first || range.second <= stage.offset ||
                                preparation_exclusive(guard, packed_guards[i]), "overlapping shared producers");
                    }
                    packed_spans.emplace_back(stage.offset, end);
                    packed_guards.push_back(std::move(guard));
                }
                size_t shared_count = 0;
                for (auto value: record["bindings"]) {
                    auto binding = py::cast<py::list>(value);
                    require(binding.size() == 2, "invalid sequence input binding");
                    auto kind = binding[0].cast<std::string>();
                    I slot = binding[1].cast<I>();
                    TensorGridInput input;
                    input.index = slot;
                    require(slot >= 0, "negative sequence input index");
                    if (kind == "input") {
                        require(static_cast<size_t>(slot) < inputs.size() && (compute || !inputs[slot].write),
                                "invalid sequence external input");
                        input.kind = TensorGridInput::Input;
                    } else if (kind == "coordinate") {
                        require(static_cast<size_t>(slot) < domain.shape.size(), "invalid sequence coordinate axis");
                        input.kind = TensorGridInput::Coordinate;
                    } else if (kind == "shared") {
                        require(compute && slot == 0, "invalid sequence shared input");
                        ++shared_count;
                        input.kind = TensorGridInput::Shared;
                    } else if (kind == "unused") {
                        require(!compute && slot <= 32, "invalid unused sequence input");
                        input.kind = TensorGridInput::Unused;
                    } else throw py::value_error("unknown sequence input binding");
                    stage.inputs.push_back(input);
                }
                require(shared_count == (compute ? 1 : 0) && !stage.inputs.empty(), "invalid sequence shared input count");
                stage.outputs = record["outputs"].cast<V>();
                require(!compute || stage.outputs.size() == outputs.size(), "sequence output count mismatch");
                for (size_t i = 0; i < stage.outputs.size(); ++i)
                    require(stage.outputs[i] == (compute ? static_cast<I>(i) : -1), "invalid sequence output binding");
                require(py::isinstance<py::bool_>(record["output_strides"]), "invalid output stride flag");
                stage.output_strides = record["output_strides"].cast<bool>();
                for (auto message: record["assertions"].cast<py::dict>()) {
                    I code = py::cast<I>(message.first);
                    require(code >= 0x40000000 && code <= 0x7fffffff, "invalid sequence assertion code");
                    stage.assertions.emplace(static_cast<int>(code), py::cast<std::string>(message.second));
                }
                domain.stages.push_back(std::move(stage));
            }
            completed = static_cast<uint64_t>(narrow(Wide(completed) + Wide(domain.programs) * domain.stages.size()));
            domains.push_back(std::move(domain));
        }
        require(transient_prefix == transient_seen, "transient preparation descriptor mismatch");
        if (domain_adapter) {
            local_slots = std::min(local_domains, domains.back().slots);
            require(local_slots == domains.back().slots &&
                    Wide(local_slots) * local_stride + 63 == workspace, "invalid owner workspace extent");
            completed = local_domains;
        }
    }

    std::string assertion(uint64_t index, int code) const {
        if (domain_adapter) {
            for (const auto &domain: domains) for (const auto &stage: domain.stages) {
                auto found = stage.assertions.find(code);
                if (found != stage.assertions.end()) return "; kernel assertion failed: " + found->second;
            }
            return "";
        }
        for (const auto &domain: domains) {
            uint64_t count = domain.programs * domain.stages.size();
            if (index < count) {
                const auto &messages = domain.stages[index % domain.stages.size()].assertions;
                auto found = messages.find(code);
                return found == messages.end() ? "" : "; kernel assertion failed: " + found->second;
            }
            index -= count;
        }
        return "";
    }
};

struct TensorGridDomainFrame {
    struct Storage {
        std::vector<void*> inputs, outputs;
        V strides;
        std::vector<aks_grid_pointer> input_steps, output_steps;
    };
    std::vector<Storage> storage;
    std::vector<aks_task> tasks;
    aks_graph *graph = nullptr;
    decltype(&aks_graph_destroy) destroy;
    pid_t pid = getpid();
    TensorGridDomainFrame(const TensorGridSequence &sequence, const TensorGridDomain &domain,
                         const std::vector<Contract> &inputs, const std::vector<Contract> &outputs):
        storage(domain.stages.size()), tasks(domain.stages.size()), destroy(sequence.destroy) {
        std::vector<aks_grid_stage> stages;
        for (size_t i = 0; i < tasks.size(); ++i) {
            const auto &p = domain.stages[i];
            auto &s = storage[i];
            size_t strides = 0;
            for (const auto &input: p.inputs) {
                s.inputs.push_back(nullptr);
                s.input_steps.push_back({0, input.kind == TensorGridInput::Coordinate ? static_cast<int32_t>(input.index) : -1});
                if (input.kind == TensorGridInput::Input) strides += inputs[input.index].shape.size();
                if (input.kind == TensorGridInput::Unused) strides += input.index;
            }
            for (I output: p.outputs) {
                s.outputs.push_back(nullptr);
                I step = 0;
                if (output >= 0) {
                    const auto &c = outputs[output];
                    step = c10::elementSize(c.type);
                    for (size_t axis = domain.shape.size(); axis < c.shape.size(); ++axis)
                        step = narrow(Wide(step) * c.shape[axis]);
                    if (p.output_strides) strides += c.shape.size() - domain.shape.size();
                }
                s.output_steps.push_back({static_cast<uint64_t>(step), -1});
            }
            s.strides.reserve(strides);
            tasks[i] = {p.function, s.inputs.data(), s.outputs.data(), nullptr, nullptr};
            stages.push_back({tasks[i], s.input_steps.data(), s.input_steps.size(),
                s.output_steps.data(), s.output_steps.size(), static_cast<uint64_t>(p.step), nullptr, 0});
        }
        std::vector<uint64_t> shape(domain.shape.begin(), domain.shape.end());
        int status = sequence.domain_adapter ? 0 : domain.slots
            ? sequence.create_slots(stages.data(), stages.size(), shape.data(), shape.size(), domain.slots, &graph)
            : sequence.create(stages.data(), stages.size(), shape.data(), shape.size(), &graph);
        if (status) throw std::runtime_error("native Tensor sequence grid creation failed: " + std::to_string(status));
        reset();
    }
    ~TensorGridDomainFrame() { if (graph && getpid() == pid) destroy(graph); }
    void reset() {
        for (auto &s: storage) {
            std::fill(s.inputs.begin(), s.inputs.end(), nullptr);
            std::fill(s.outputs.begin(), s.outputs.end(), nullptr);
            s.strides.clear();
        }
        for (auto &task: tasks) task = {};
    }
};

struct TensorGridSequenceFrame {
    const TensorGridSequence &plan;
    std::vector<std::unique_ptr<TensorGridDomainFrame>> domains;
    std::vector<aks_grid_binding> bindings;
    aks_graph_sequence *sequence = nullptr;
    pid_t pid = getpid();
    std::vector<aks_grid_stage> local_stages;
    void *local_inputs[2] = {nullptr, nullptr};
    aks_task local_task = {};
    aks_graph *local_graph = nullptr;
    TensorGridSequenceFrame(const TensorGridSequence &p, const std::vector<Contract> &inputs,
                            const std::vector<Contract> &outputs): plan(p) {
        std::vector<aks_graph*> graphs;
        for (const auto &domain: plan.domains) {
            domains.push_back(std::make_unique<TensorGridDomainFrame>(plan, domain, inputs, outputs));
            graphs.push_back(domains.back()->graph);
            bindings.push_back({domains.back()->tasks.data(), domains.back()->tasks.size()});
        }
        if (plan.domain_adapter) {
            size_t count = 0;
            for (const auto &domain: plan.domains) count += domain.stages.size();
            local_stages.resize(count);
            local_inputs[0] = local_stages.data();
            local_task = {plan.domain_adapter, local_inputs, nullptr, nullptr, nullptr};
            aks_grid_pointer rules[2] = {{0, -1}, {0, 0}};
            aks_grid_stage wrapper = {local_task, rules, 2, nullptr, 0, plan.local_stride, nullptr, 0};
            int status = plan.create_slots(&wrapper, 1, &plan.local_domains, 1, plan.local_slots, &local_graph);
            if (status) throw std::runtime_error("owner domain grid creation failed: " + std::to_string(status));
            graphs = {local_graph};
            bindings = {{&local_task, 1}};
        }
        int status = plan.create_sequence(graphs.data(), graphs.size(), &sequence);
        if (status) {
            if (local_graph) plan.destroy(local_graph);
            throw std::runtime_error("native Tensor sequence creation failed: " + std::to_string(status));
        }
    }
    ~TensorGridSequenceFrame() {
        if (getpid() == pid) {
            if (sequence) plan.destroy_sequence(sequence);
            if (local_graph) plan.destroy(local_graph);
        }
    }
    void reset() {
        for (auto &domain: domains) domain->reset();
        if (plan.domain_adapter) {
            std::fill(local_stages.begin(), local_stages.end(), aks_grid_stage{});
            local_task.workspace = nullptr;
        }
    }
    void bind(const std::vector<at::Tensor> &inputs, const std::vector<at::Tensor> &outputs, uintptr_t scratch) {
        uintptr_t aligned = scratch + ((-scratch) & 63);
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto &domain = plan.domains[d];
            auto &frame = *domains[d];
            for (size_t i = 0; i < domain.stages.size(); ++i) {
                const auto &stage = domain.stages[i];
                auto &s = frame.storage[i];
                for (size_t j = 0; j < stage.inputs.size(); ++j) {
                    const auto &input = stage.inputs[j];
                    if (input.kind == TensorGridInput::Input) {
                        const auto &tensor = inputs[input.index];
                        s.inputs[j] = tensor.data_ptr();
                        s.strides.insert(s.strides.end(), tensor.strides().begin(), tensor.strides().end());
                    } else if (input.kind == TensorGridInput::Shared) s.inputs[j] = reinterpret_cast<void*>(aligned);
                    else if (input.kind == TensorGridInput::Unused) s.strides.insert(s.strides.end(), input.index, 0);
                }
                for (size_t j = 0; j < stage.outputs.size(); ++j) if (stage.outputs[j] >= 0) {
                    const auto &tensor = outputs[stage.outputs[j]];
                    s.outputs[j] = tensor.data_ptr();
                    if (stage.output_strides)
                        s.strides.insert(s.strides.end(), tensor.strides().begin() + domain.shape.size(), tensor.strides().end());
                }
                frame.tasks[i] = {stage.function, s.inputs.data(), s.outputs.data(), s.strides.data(),
                                  reinterpret_cast<void*>(aligned + stage.offset)};
            }
        }
        if (plan.domain_adapter) {
            size_t index = 0;
            for (const auto &frame: domains) for (size_t i = 0; i < frame->tasks.size(); ++i) {
                const auto &s = frame->storage[i];
                local_stages[index++] = {frame->tasks[i], s.input_steps.data(), s.input_steps.size(),
                    s.output_steps.data(), s.output_steps.size(), 0, nullptr, 0};
            }
            local_task.workspace = reinterpret_cast<void*>(aligned);
        }
    }
};
#endif
