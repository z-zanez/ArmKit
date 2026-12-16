#include <torch/csrc/autograd/python_variable.h>
#include <ATen/ATen.h>
#include <pybind11/stl.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <unistd.h>
#include <limits>
#include <memory>
#include <atomic>
#include <map>
#include <mutex>
#include <torch/library.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/GradMode.h>
#include <c10/core/InferenceMode.h>
#include "pool.h"
#include "grid_slots.h"
#include "plan_choice.h"

using I = int64_t;
using V = std::vector<I>;
using Wide = __int128;
static constexpr const char *capsule_name = "aks.checked_tensor_entry.v1";

static void require(bool ok, const char *message) {
    if (!ok) throw py::value_error(message);
}

static I narrow(Wide n) {
    require(n >= std::numeric_limits<I>::min() && n <= std::numeric_limits<I>::max(),
            "Tensor address/stride arithmetic overflow");
    return static_cast<I>(n);
}

static at::ScalarType dtype(const std::string &name) {
    if (name == "f32") return at::kFloat;
    if (name == "f64") return at::kDouble;
    if (name == "f16") return at::kHalf;
    if (name == "bf16") return at::kBFloat16;
    if (name == "i8") return at::kChar;
    if (name == "u8") return at::kByte;
    if (name == "i32") return at::kInt;
    if (name == "bool") return at::kBool;
    throw py::value_error("unsupported native Tensor dtype");
}

struct Contract {
    at::ScalarType type;
    V shape;
    bool reference = false, read = true, write = false;
    explicit Contract(py::dict d): type(dtype(d["dtype"].cast<std::string>())), shape(d["shape"].cast<V>()) {
        for (I size: shape) require(size >= 0, "negative Tensor dimension");
        auto flag = [&](const char *name, bool &value) {
            if (!d.contains(name)) return;
            require(py::isinstance<py::bool_>(d[name]), "Tensor access flags must be Boolean");
            value = d[name].cast<bool>();
        };
        flag("reference", reference); flag("read", read); flag("write", write);
        require(reference || (!write && read), "modified Tensor input must be a reference");
    }
};

struct View {
    size_t root;
    V shape, origin;
    std::vector<V> strides;
    explicit View(py::dict d): root(d["root"].cast<size_t>()), shape(d["shape"].cast<V>()),
        origin(d["origin"].cast<V>()), strides(d["strides"].cast<std::vector<V>>()) {}
};

struct PreparationBinding {
    V strides;
    I storage, offset;
    explicit PreparationBinding(py::dict d): strides(d["strides"].cast<V>()),
        storage(d["storage"].cast<I>()), offset(d["offset"].cast<I>()) {
        require(storage >= 0 && offset >= 0, "invalid preparation binding storage");
    }
};

struct Task {
    aks_task_fn function;
    std::vector<View> inputs;
    std::vector<View> destinations;
    V outputs;
    I workspace;
    bool output_strides;
    std::map<int, std::string> assertions;
    explicit Task(py::dict d): function(reinterpret_cast<aks_task_fn>(d["function"].cast<uintptr_t>())),
        outputs(d.contains("outputs") ? d["outputs"].cast<V>() : V{}), workspace(d["workspace"].cast<I>()),
        output_strides(d.contains("output_strides") && d["output_strides"].cast<bool>()) {
        require(function != nullptr, "null kernel function");
        if (d.contains("assertions")) {
            require(py::isinstance<py::dict>(d["assertions"]), "assertion metadata must be a dictionary");
            for (auto item: d["assertions"].cast<py::dict>()) {
                require(py::isinstance<py::int_>(item.first) && !py::isinstance<py::bool_>(item.first)
                        && py::isinstance<py::str>(item.second), "invalid assertion metadata types");
                I code = item.first.cast<I>();
                require(code >= 0x40000000 && code <= 0x7fffffff, "invalid assertion status");
                assertions.emplace(static_cast<int>(code), item.second.cast<std::string>());
            }
        }
        for (auto item: d["inputs"]) inputs.emplace_back(py::cast<py::dict>(item));
        if (d.contains("destinations"))
            for (auto item: d["destinations"]) destinations.emplace_back(py::cast<py::dict>(item));
    }
};

#include "torch_shared_grid.h"

struct LaunchFrame {
    struct Storage { std::vector<void*> inputs, outputs; V strides, view_strides; };
    std::vector<Storage> storage;
    std::vector<aks_task> tasks;
    aks_graph *graph = nullptr;
    decltype(&aks_graph_destroy) destroy = nullptr;
    pid_t pid = getpid();

    static int invoke(void **, void **, const int64_t *, void *context) {
        const auto &task = *static_cast<aks_task*>(context);
        return task.function(task.inputs, task.outputs, task.strides, task.workspace);
    }

    LaunchFrame(const std::vector<Task> &plans, const std::vector<Contract> &outputs,
                const std::vector<std::vector<uint64_t>> &parents,
                size_t programs,
                decltype(&aks_graph_create) create, decltype(&aks_graph_destroy) release,
                decltype(&aks_grid_create) grid_create, const V &shape,
                const std::vector<std::vector<aks_grid_pointer>> &input_steps,
                const std::vector<std::vector<aks_grid_pointer>> &output_steps, I program_stride,
                decltype(&aks_grid_create_slots) grid_create_slots, uint64_t workspace_slots):
        storage((grid_create ? 1 : programs) * plans.size()),
        tasks((grid_create ? 1 : programs) * plans.size()), destroy(release) {
        for (size_t i = 0; i < tasks.size(); ++i) {
            auto &s = storage[i];
            const auto &p = plans[i % plans.size()];
            s.inputs.reserve(p.inputs.size());
            s.outputs.reserve(p.destinations.size() + p.outputs.size());
            size_t strides = 0, rank = 0;
            for (const auto &v: p.inputs) { strides += v.shape.size(); rank = std::max(rank, v.shape.size()); }
            for (const auto &v: p.destinations) {
                if (p.output_strides) strides += v.shape.size();
                rank = std::max(rank, v.shape.size());
            }
            if (p.output_strides) for (const auto &c: outputs) strides += c.shape.size();
            s.strides.reserve(strides); s.view_strides.reserve(rank);
        }
        if (grid_create) {
            std::vector<aks_grid_stage> stages;
            std::vector<uint64_t> extents(shape.begin(), shape.end());
            for (size_t i = 0; i < tasks.size(); ++i) {
                auto &s = storage[i];
                s.inputs.resize(input_steps[i].size());
                s.outputs.resize(output_steps[i].size());
                tasks[i] = {plans[i].function, s.inputs.data(), s.outputs.data(), nullptr, nullptr};
                stages.push_back({tasks[i], input_steps[i].data(), input_steps[i].size(),
                    output_steps[i].data(), output_steps[i].size(), static_cast<uint64_t>(program_stride),
                    parents[i].data(), parents[i].size()});
            }
            int status = grid_create_slots
                ? grid_create_slots(stages.data(), stages.size(), extents.data(), extents.size(), workspace_slots, &graph)
                : grid_create(stages.data(), stages.size(), extents.data(), extents.size(), &graph);
            if (status) throw std::runtime_error("native Tensor grid preparation failed: status=" + std::to_string(status));
            reset();
        } else if (create) {
            // The graph copies stable indirections; each exclusive frame lease
            // rebinds the actual task pointers before any worker can execute.
            std::vector<aks_task> indirect(tasks.size());
            std::vector<std::vector<uint64_t>> dependencies(tasks.size());
            std::vector<aks_graph_node> nodes;
            nodes.reserve(tasks.size());
            for (size_t i = 0; i < tasks.size(); ++i) {
                auto stage = i % plans.size(), first = i - stage;
                for (auto parent: parents[stage]) dependencies[i].push_back(first + parent);
                indirect[i] = {invoke, nullptr, nullptr, nullptr, &tasks[i]};
                nodes.push_back({&indirect[i], 1, dependencies[i].data(), dependencies[i].size()});
            }
            int status = create(nodes.data(), nodes.size(), &graph);
            if (status) throw std::runtime_error("native Tensor graph preparation failed: status=" + std::to_string(status));
        }
    }
    ~LaunchFrame() { if (graph && getpid() == pid) destroy(graph); }
    void reset() {
        for (auto &s: storage) { s.inputs.clear(); s.outputs.clear(); s.strides.clear(); s.view_strides.clear(); }
        for (auto &task: tasks) task = {};
    }
};

struct OwnedBudgetView {
    aks_pool *pool = nullptr;
    decltype(&aks_pool_destroy) destroy;
    pid_t pid = getpid();
    explicit OwnedBudgetView(decltype(&aks_pool_destroy) release): destroy(release) {}
    ~OwnedBudgetView() { if (pool && getpid() == pid) destroy(pool); }
};

struct Entry {
    std::vector<Entry*> choice_plans;
    std::vector<aks_stride_term> choice_terms;
    std::vector<aks_stride_branch> choice_guards;
    uint32_t choice_stride_count = 0;
    bool choice_requires_alias = false;
    std::vector<Contract> inputs, outputs;
    std::vector<PreparationBinding> preparation_bindings;
    std::vector<Contract> temporaries, roots;
    V temporary_offsets;
    std::vector<at::Tensor> constants;
    std::vector<V> copies;
    std::vector<std::vector<uint64_t>> parents;
    decltype(&aks_graph_create) graph_create = nullptr;
    decltype(&aks_pool_run_graph) graph_run = nullptr;
    decltype(&aks_graph_destroy) graph_destroy = nullptr;
    decltype(&aks_grid_create) grid_create = nullptr;
    decltype(&aks_grid_create_slots) grid_create_slots = nullptr;
    decltype(&aks_pool_run_grid_bound) grid_run = nullptr;
    std::vector<std::vector<aks_grid_pointer>> input_steps, output_steps;
    py::object source_owner = py::none();
    bool grid = false;
    V grid_shape;
    size_t programs = 1;
    uint64_t workspace_slots = 1;
    I program_stride = 0;
    std::vector<Task> tasks;
    I workspace = 0;
    pid_t pid = getpid();
    py::object owners;
    // Binding owns these immutable native views. Root closure is guarded by
    // the outer call, without a second Python lifetime check on each launch.
    std::vector<std::unique_ptr<OwnedBudgetView>> owned_choice_views;
    std::vector<aks_pool*> choice_pools;
    aks_pool *pool = nullptr;
    decltype(&aks_pool_run) run = nullptr;
    decltype(&aks_pool_run_stages) run_stages = nullptr;
    V stage_counts;
    uint32_t policy = 0;
    unsigned long cap = 0, cap2 = 0;
    int sve = 0, sme = 0;
    bool mutates = false;
    std::unique_ptr<TensorGridSequence> shared_plan;
    std::mutex frame_mutex;
    std::unique_ptr<LaunchFrame> idle_frame;
    std::unique_ptr<TensorGridSequenceFrame> idle_shared_frame;
    Entry(py::tuple capsules, py::dict selector, uintptr_t root_pool, py::object retained,
          uintptr_t create_view, uintptr_t destroy_view);

    uint32_t select_choice(const V &strides) const {
        aks_stride_choice spec{1, choice_stride_count,
            static_cast<uint32_t>(choice_guards.size()), static_cast<uint32_t>(choice_terms.size()),
            choice_guards.data(), choice_terms.data()};
        uint32_t selected = 0;
        require(aks_choose_strides(&spec, strides.data(), static_cast<uint32_t>(strides.size()), &selected) == 0,
                "invalid native Tensor choice selector");
        // This entry allocates fresh outputs; an exact input/output alias is impossible.
        return choice_requires_alias ? static_cast<uint32_t>(choice_guards.size()) : selected;
    }

    Entry(py::dict spec, py::object retained): owners(std::move(retained)) {
        if (spec.contains("shared_domains")) {
            initialize_shared(spec);
            return;
        }
        grid = spec.contains("grid") && spec["grid"].cast<bool>();
        if (grid) {
            grid_shape = spec["grid_shape"].cast<V>();
            require(!grid_shape.empty() && grid_shape.size() <= 3, "invalid native grid rank");
            Wide count = 1;
            for (I extent: grid_shape) {
                require(extent >= 0 && extent <= std::numeric_limits<int32_t>::max(), "invalid native grid extent");
                count *= extent;
                require(count <= std::numeric_limits<I>::max(), "native grid size overflow");
            }
            programs = static_cast<size_t>(count);
            workspace_slots = spec.contains("workspace_slots") ? spec["workspace_slots"].cast<uint64_t>() : programs;
            require(workspace_slots <= programs && (!programs || workspace_slots), "invalid grid workspace slots");
            program_stride = spec["program_stride"].cast<I>();
            require(program_stride >= 0 && program_stride % 64 == 0, "invalid native grid workspace stride");
            source_owner = spec["owner"].cast<py::object>();
            parents = spec["parents"].cast<std::vector<std::vector<uint64_t>>>();
            copies = spec["copies"].cast<std::vector<V>>();
            if (spec.contains("graph_create")) {
                graph_create = reinterpret_cast<decltype(graph_create)>(spec["graph_create"].cast<uintptr_t>());
                graph_run = reinterpret_cast<decltype(graph_run)>(spec["graph_run"].cast<uintptr_t>());
                graph_destroy = reinterpret_cast<decltype(graph_destroy)>(spec["graph_destroy"].cast<uintptr_t>());
            }
            require(bool(graph_create) == bool(graph_run) && bool(graph_run) == bool(graph_destroy),
                    "incomplete native Tensor graph callbacks");
            if (spec.contains("grid_create"))
                grid_create = reinterpret_cast<decltype(grid_create)>(spec["grid_create"].cast<uintptr_t>());
            if (spec.contains("grid_run"))
                grid_run = reinterpret_cast<decltype(grid_run)>(spec["grid_run"].cast<uintptr_t>());
            if (spec.contains("grid_create_slots"))
                grid_create_slots = reinterpret_cast<decltype(grid_create_slots)>(spec["grid_create_slots"].cast<uintptr_t>());
            require(bool(grid_create) == bool(grid_run) && (!grid_run || graph_run),
                    "incomplete bounded Tensor grid callbacks");
            require((!grid_create_slots || grid_run) && (workspace_slots == programs || grid_create_slots),
                    "slot workspace requires matching grid runtime support");
        }
        workspace = spec["workspace"].cast<I>();
        if (grid) require(Wide(workspace_slots) * program_stride == workspace, "native grid workspace extent mismatch");
        pool = reinterpret_cast<aks_pool*>(spec["pool"].cast<uintptr_t>());
        run = reinterpret_cast<decltype(run)>(spec["run"].cast<uintptr_t>());
        if (spec.contains("run_stages"))
            run_stages = reinterpret_cast<decltype(run_stages)>(spec["run_stages"].cast<uintptr_t>());
        if (spec.contains("stages")) stage_counts = spec["stages"].cast<V>();
        policy = spec["policy"].cast<uint32_t>();
        require(workspace >= 0 && policy <= 2 && bool(pool) == bool(run || run_stages || graph_run)
                && int(bool(run)) + int(bool(run_stages)) + int(bool(graph_run)) <= 1, "invalid runtime plan");
        require(bool(run_stages) == !stage_counts.empty(), "invalid staged runtime plan");
        for (auto d: spec["inputs"]) inputs.emplace_back(py::cast<py::dict>(d));
        for (auto d: spec["outputs"]) outputs.emplace_back(py::cast<py::dict>(d));
        if (spec.contains("preparation_bindings")) {
            require(grid, "preparation bindings require a grid");
            for (auto d: spec["preparation_bindings"])
                preparation_bindings.emplace_back(py::cast<py::dict>(d));
            require(preparation_bindings.size() == inputs.size(), "preparation binding count mismatch");
            for (size_t i = 0; i < inputs.size(); ++i) {
                const auto &binding = preparation_bindings[i];
                I item = c10::elementSize(inputs[i].type);
                require(binding.strides.size() == inputs[i].shape.size() && binding.offset % item == 0,
                        "invalid preparation binding layout");
                for (I stride: binding.strides)
                    require(stride % item == 0, "invalid preparation binding stride");
            }
        }
        for (const auto &c: inputs) {
            require(!c.reference || !pool || grid, "reference Tensor kernels require serial execution");
            mutates |= c.write;
        }
        for (const auto &c: outputs) require(!c.reference && !c.write, "outputs cannot be reference contracts");
        if (grid) for (const auto &c: outputs)
            require(c.shape.size() >= grid_shape.size() &&
                    std::equal(grid_shape.begin(), grid_shape.end(), c.shape.begin()), "native grid output prefix mismatch");
        roots = inputs;
        if (grid) {
            roots.insert(roots.end(), outputs.begin(), outputs.end());
            for (auto item: spec["temporaries"]) {
                auto d = py::cast<py::dict>(item);
                Contract c(d);
                require(!c.reference && !c.write, "invalid temporary access contract");
                I offset = d["offset"].cast<I>();
                Wide bytes = c10::elementSize(c.type);
                for (I size: c.shape) {
                    bytes *= size;
                    require(bytes <= std::numeric_limits<I>::max(), "temporary size overflow");
                }
                require(offset >= 0 && offset % c10::elementSize(c.type) == 0 &&
                        Wide(offset) + bytes <= program_stride, "temporary exceeds program workspace");
                temporaries.push_back(c); roots.push_back(c); temporary_offsets.push_back(offset);
            }
            for (auto item: spec["constants"]) {
                auto d = py::cast<py::dict>(item);
                Contract c(d);
                require(c.type == at::kInt && !c.reference && !c.write, "grid coordinates must be INT32 constants");
                require(c.shape == V{static_cast<I>(programs), static_cast<I>(grid_shape.size())},
                        "coordinate shape mismatch");
                // The pool supplies active coordinates for bounded execution.
                // Only a zero-program view is needed for checked pointer binding.
                size_t rows = grid_run ? 1 : programs;
                auto t = at::empty(V{static_cast<I>(rows), static_cast<I>(grid_shape.size())},
                    at::TensorOptions().dtype(at::kInt).device(at::kCPU));
                auto *values = t.data_ptr<int32_t>();
                for (size_t program = 0; program < rows; ++program) {
                    size_t remaining = program;
                    for (size_t axis = grid_shape.size(); axis-- > 0;) {
                        values[program * grid_shape.size() + axis] = remaining % grid_shape[axis];
                        remaining /= grid_shape[axis];
                    }
                }
                constants.push_back(t); roots.push_back(c);
            }
            require(constants.size() == 1, "native grid requires one coordinate root");
            for (const auto &pair: copies)
                require(pair.size() == 2 && pair[0] >= 0 && pair[1] > pair[0] &&
                        static_cast<uint64_t>(pair[1]) < outputs.size() &&
                        outputs[pair[0]].type == outputs[pair[1]].type &&
                        outputs[pair[0]].shape == outputs[pair[1]].shape, "invalid repeated output copy");
        }
        for (auto item: spec["tasks"]) {
            py::dict d = py::cast<py::dict>(item);
            tasks.emplace_back(d);
            const auto &task = tasks.back();
            require(task.workspace >= 0 && task.workspace <= workspace &&
                    (grid ? d.contains("destinations") : task.outputs.size() == outputs.size()),
                    "invalid task workspace or outputs");
            if (grid) {
                require(task.outputs.empty(), "native grid tasks require destination views");
                I bytes = d["workspace_bytes"].cast<I>();
                require(bytes >= 0 && Wide(task.workspace) + bytes <= program_stride, "task exceeds program workspace");
            }
            auto validate_view = [&](const View &v) {
                require(v.root < roots.size(), "invalid task root index");
                auto rank = roots[v.root].shape.size();
                require(v.origin.size() == rank && v.strides.size() == v.shape.size(), "invalid affine view rank");
                for (const auto &s: v.strides) require(s.size() == rank, "invalid affine stride rank");
                for (I size: v.shape) require(size >= 0, "negative view dimension");
                if (grid && v.root >= inputs.size() && v.root < inputs.size() + outputs.size()) {
                    for (size_t axis = 0; axis < grid_shape.size(); ++axis) {
                        require(v.origin[axis] == 0, "grid template must use zero program origin");
                        for (const auto &s: v.strides)
                            require(s[axis] == 0, "grid template view cannot span programs");
                    }
                }
                if (grid && v.root == roots.size() - 1)
                    require(v.shape.empty() && v.origin[0] == 0 && v.origin[1] >= 0 &&
                            static_cast<size_t>(v.origin[1]) < grid_shape.size(), "invalid coordinate template view");
                if (roots[v.root].reference) {
                    require(v.shape == roots[v.root].shape, "reference task view must retain its shape");
                    for (size_t j = 0; j < rank; ++j) {
                        require(v.origin[j] == 0, "reference task view must retain its origin");
                        for (size_t k = 0; k < rank; ++k)
                            require(v.strides[j][k] == I(j == k), "reference task view must retain its strides");
                    }
                }
            };
            for (const auto &v: task.inputs) validate_view(v);
            for (const auto &v: task.destinations) {
                validate_view(v);
                require(v.root >= inputs.size() && v.root < inputs.size() + outputs.size() + temporaries.size(),
                        "task destinations must be output or temporary storage");
            }
            add_target(d["target"].cast<py::dict>());
        }
        require(grid ? bool(pool) == !tasks.empty() : (!tasks.empty() && (pool || tasks.size() == 1)),
                "invalid task count");
        if (grid) {
            require(bool(programs) == !tasks.empty(), "native grid template count mismatch");
            require(parents.size() == tasks.size(), "incomplete graph dependency coverage");
            for (size_t i = 0; i < parents.size(); ++i)
                for (auto parent: parents[i]) require(parent < i, "grid dependencies must follow program order");
            if (grid_run) {
                auto pointer_step = [&](const View &v) -> aks_grid_pointer {
                    size_t output_end = inputs.size() + outputs.size();
                    if (v.root == roots.size() - 1) return {0, static_cast<int32_t>(v.origin[1])};
                    if (v.root < inputs.size()) return {0, -1};
                    if (v.root >= output_end) return {static_cast<uint64_t>(program_stride), grid_create_slots ? -2 : -1};
                    const auto &c = roots[v.root];
                    Wide bytes = c10::elementSize(c.type);
                    for (size_t axis = grid_shape.size(); axis < c.shape.size(); ++axis) {
                        bytes *= c.shape[axis];
                        narrow(bytes);
                    }
                    return {static_cast<uint64_t>(narrow(bytes)), -1};
                };
                for (const auto &task: tasks) {
                    input_steps.emplace_back(); output_steps.emplace_back();
                    for (const auto &v: task.inputs) input_steps.back().push_back(pointer_step(v));
                    for (const auto &v: task.destinations) output_steps.back().push_back(pointer_step(v));
                }
            }
        }
        require(tasks.empty() || programs <= std::numeric_limits<size_t>::max() / sizeof(aks_task) / tasks.size(),
                "native grid task count overflow");
        if (run_stages) {
            size_t total = 0;
            for (I count: stage_counts) {
                require(count >= 0 && static_cast<uint64_t>(count) <= tasks.size() - total,
                        "invalid stage task count");
                total += static_cast<size_t>(count);
            }
            require(total == tasks.size(), "incomplete staged task coverage");
        }
        if (graph_run) idle_frame = new_frame();
    }

    void add_target(py::dict target) {
            if (target.contains("features")) for (auto f: target["features"]) {
                std::string feature = py::cast<std::string>(f);
                if (feature == "sve") cap |= 1UL << 22;
                else if (feature == "sve2") cap2 |= 1UL << 1;
                else if (feature == "sve-bf16") cap2 |= 1UL << 12;
                else if (feature == "sme") cap2 |= 1UL << 23;
                else if (feature == "sme2") cap2 |= 1UL << 37;
                else if (feature == "sme-i16i64") cap2 |= 1UL << 24;
                else if (feature == "sme-f64f64") cap2 |= 1UL << 25;
                else if (feature == "sme-i8i32") cap2 |= 1UL << 26;
                else if (feature == "sme-f16f32") cap2 |= 1UL << 27;
                else if (feature == "sme-b16f32") cap2 |= 1UL << 28;
                else if (feature == "sme-f32f32") cap2 |= 1UL << 29;
                else if (feature == "sme-fa64") cap2 |= 1UL << 30;
                else throw py::value_error("unknown target capability: " + feature);
            }
            auto width = [&](const char *name, int &saved) {
                if (target.contains(name) && !target[name].is_none()) {
                    int bits = target[name].cast<int>();
                    require(bits >= 128 && bits <= 2048 && bits % 128 == 0 && (!saved || saved == bits),
                            "incompatible task vector lengths");
                    saved = bits;
                }
            };
            width("sve_bits", sve); width("sme_bits", sme);
    }

    void initialize_shared(py::dict spec) {
        grid = spec["grid"].cast<bool>();
        require(grid, "sequence requires grid semantics");
        grid_shape = spec["grid_shape"].cast<V>();
        source_owner = spec["owner"].cast<py::object>();
        pool = reinterpret_cast<aks_pool*>(spec["pool"].cast<uintptr_t>());
        workspace = spec["workspace"].cast<I>();
        require(pool && workspace > 0, "shared sequence requires a pool and workspace");
        for (auto d: spec["inputs"]) {
            inputs.emplace_back(py::cast<py::dict>(d));
            mutates |= inputs.back().write;
        }
        for (auto d: spec["outputs"]) {
            outputs.emplace_back(py::cast<py::dict>(d));
            const auto &c = outputs.back();
            require(!c.reference && !c.write && c.shape.size() >= grid_shape.size() &&
                    std::equal(grid_shape.begin(), grid_shape.end(), c.shape.begin()), "invalid sequence output contract");
        }
        shared_plan = std::make_unique<TensorGridSequence>(spec, inputs, outputs, grid_shape, workspace);
        for (auto group: spec["shared_domains"])
            for (auto stage: py::cast<py::dict>(group)["stages"])
                add_target(py::cast<py::dict>(stage)["target"].cast<py::dict>());
        idle_shared_frame = std::make_unique<TensorGridSequenceFrame>(*shared_plan, inputs, outputs);
    }

    std::unique_ptr<LaunchFrame> new_frame() const {
        return std::make_unique<LaunchFrame>(tasks, outputs, parents, programs, graph_create, graph_destroy,
            grid_create, grid_shape, input_steps, output_steps, program_stride, grid_create_slots, workspace_slots);
    }

    void check_target() const {
        if (getpid() != pid) throw std::runtime_error("native Tensor entry cannot be reused after fork");
#ifdef __aarch64__
        require((getauxval(16) & cap) == cap && (getauxval(26) & cap2) == cap2, "missing target capabilities");
        auto check = [](int operation, int bits) {
            if (!bits) return;
            int result = prctl(operation, 0UL, 0UL, 0UL, 0UL);
            require(result >= 0 && (result & 65535)*8 == bits, "vector length differs from compiled schedule");
        };
        check(51, sve); check(64, sme);
#else
        require(!cap && !cap2 && !sve && !sme, "Arm target requires AArch64 host");
#endif
    }
};

struct FrameLease {
    Entry *entry;
    std::unique_ptr<LaunchFrame> frame;
    explicit FrameLease(Entry *e): entry(e) {
        if (e->graph_run) {
            std::lock_guard<std::mutex> guard(e->frame_mutex);
            frame = std::move(e->idle_frame);
        }
        if (!frame) frame = e->new_frame();
    }
    ~FrameLease() {
        if (!entry->graph_run) return;
        frame->reset();
        // Keep one idle frame per entry, never retain caller tensors or an
        // unbounded number of frames after a burst of concurrent submissions.
        std::lock_guard<std::mutex> guard(entry->frame_mutex);
        if (!entry->idle_frame) entry->idle_frame = std::move(frame);
    }
};

struct SharedTensorFrameLease {
    Entry *entry;
    std::unique_ptr<TensorGridSequenceFrame> frame;
    explicit SharedTensorFrameLease(Entry *e): entry(e) {
        {
            std::lock_guard<std::mutex> guard(e->frame_mutex);
            frame = std::move(e->idle_shared_frame);
        }
        if (!frame) frame = std::make_unique<TensorGridSequenceFrame>(*e->shared_plan, e->inputs, e->outputs);
    }
    ~SharedTensorFrameLease() {
        frame->reset();
        std::lock_guard<std::mutex> guard(entry->frame_mutex);
        if (!entry->idle_shared_frame) entry->idle_shared_frame = std::move(frame);
    }
};

static at::Tensor tensor(py::handle object) {
    if (!THPVariable_CheckExact(object.ptr())) throw py::type_error("native entry requires plain Tensor or Parameter");
    at::Tensor t = THPVariable_Unpack(object.ptr());
    require(t.device().is_cpu() && t.layout() == at::kStrided && !t.is_conj() && !t.is_neg(),
            "native entry requires strided CPU tensors without conjugate/negative view bits");
    return t;
}

struct Span { uintptr_t low, high; };

// Validate views against storage, including offsets, broadcasts and reversed DSL slices.
static Span span(const at::Tensor &t, const V &shape, const V &strides, I origin, uintptr_t &pointer) {
    Wide low = origin, high = origin;
    bool empty = false;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (!shape[i]) empty = true;
        Wide delta = Wide(shape[i] ? shape[i]-1 : 0)*strides[i];
        low += std::min(Wide(0), delta); high += std::max(Wide(0), delta);
    }
    Wide item = t.element_size();
    Wide offset = Wide(t.storage_offset())*item;
    Wide bytes = t.storage().nbytes();
    auto base = reinterpret_cast<uintptr_t>(t.storage().data_ptr().get());
    if (empty) {
        pointer = reinterpret_cast<uintptr_t>(t.data_ptr());
        return {pointer, pointer};
    }
    low = offset + low*item; high = offset + (high+1)*item;
    require(low >= 0 && high >= low && high <= bytes, "Tensor view exceeds storage bounds");
    Wide address = Wide(base) + offset + Wide(origin)*item;
    require(address >= 0 && Wide(base)+high <= std::numeric_limits<uintptr_t>::max(), "Tensor address overflow");
    pointer = static_cast<uintptr_t>(address);
    require(pointer % t.element_size() == 0, "unaligned input Tensor");
    return {static_cast<uintptr_t>(Wide(base)+low), static_cast<uintptr_t>(Wide(base)+high)};
}

static I dot(const V &coefficients, at::IntArrayRef strides) {
    Wide result = 0;
    for (size_t i = 0; i < coefficients.size(); ++i) result += Wide(coefficients[i])*strides[i];
    return narrow(result);
}

// The source lock protects close/replay, including direct torch.ops calls.
struct SourceLease {
    py::object scope;
    explicit SourceLease(const py::object &owner) {
        if (owner.is_none()) return;
        py::gil_scoped_acquire gil;
        // If __enter__ raises, release its context before the local GIL guard.
        // A member assigned before entry would destruct after that guard on
        // constructor failure, which is unsafe for Python reference counts.
        py::object pending = owner.attr("_borrow")();
        pending.attr("__enter__")();
        scope = std::move(pending);
    }
    ~SourceLease() {
        if (!scope) return;
        py::gil_scoped_acquire gil;
        if (scope) {
            try { scope.attr("__exit__")(py::none(), py::none(), py::none()); }
            catch (py::error_already_set &error) { error.discard_as_unraisable("native Tensor source lease"); }
            scope = py::object();
        }
    }
};

static std::vector<at::Tensor> execute(Entry *e, const std::vector<at::Tensor> &inputs,
                                     const at::Tensor &workspace, bool track_mutation = true) {
    e->check_target();
    require(inputs.size() == e->inputs.size(), "input count mismatch");
    std::vector<at::Tensor> outputs;
    std::vector<Span> spans;
    for (size_t i = 0; i < e->inputs.size(); ++i) {
        const auto &t = inputs[i];
        require(t.device().is_cpu() && t.layout() == at::kStrided && !t.is_conj() && !t.is_neg(),
                "native entry requires strided CPU tensors without conjugate/negative view bits");
        const auto &c = e->inputs[i];
        require(t.scalar_type() == c.type && t.sizes().vec() == c.shape, "input dtype or shape mismatch");
        if (!e->preparation_bindings.empty()) {
            const auto &binding = e->preparation_bindings[i];
            for (size_t axis = 0; axis < binding.strides.size(); ++axis)
                require(Wide(t.stride(axis)) * t.element_size() == binding.strides[axis],
                        "grid preparation input strides changed");
        }
        require(!c.reference || t.is_contiguous(), "reference Tensor inputs must be contiguous");
        require(!c.write || !t.is_inference() || c10::InferenceMode::is_enabled(),
                "inference Tensor updates require an inference_mode scope");
        if (e->mutates) {
            require(!t._fw_grad(0).defined(), "mutable native Tensor entry does not support forward-mode AD");
            require(!c10::GradMode::is_enabled() || !t.requires_grad(),
                    "mutable native Tensor calls with gradients require an explicit no_grad scope");
        }
        uintptr_t pointer;
        spans.push_back(span(t,c.shape,t.strides().vec(),0,pointer));
    }
    // Packing may be shared between aliased operands. Preserve the compiled
    // storage relation while allowing each invocation to use fresh addresses.
    if (!e->preparation_bindings.empty()) for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &left = e->preparation_bindings[i];
        for (size_t j = 0; j < i; ++j) {
            const auto &right = e->preparation_bindings[j];
            if (left.storage == right.storage) {
                Wide delta = Wide(reinterpret_cast<uintptr_t>(inputs[i].data_ptr())) -
                             Wide(reinterpret_cast<uintptr_t>(inputs[j].data_ptr()));
                require(delta == Wide(left.offset) - right.offset, "grid preparation input aliases changed");
            } else {
                const auto a = spans[i], b = spans[j];
                require(a.low == a.high || b.low == b.high || a.high <= b.low || b.high <= a.low,
                        "grid preparation input aliases changed");
            }
        }
    }
    for (size_t i = 0; i < spans.size(); ++i) if (e->inputs[i].reference) {
        for (size_t j = 0; j < spans.size(); ++j) if (i != j) {
            const auto a = spans[i], b = spans[j];
            require(a.low == a.high || b.low == b.high || a.high <= b.low || b.high <= a.low,
                    "reference Tensor inputs cannot alias other inputs");
        }
    }
    require(workspace.device().is_cpu() && workspace.layout() == at::kStrided &&
            !workspace.is_conj() && !workspace.is_neg(), "workspace must be a plain strided CPU Tensor");
    require(workspace.scalar_type() == at::kByte && workspace.is_contiguous() &&
            workspace.numel() >= e->workspace && reinterpret_cast<uintptr_t>(workspace.data_ptr()) % (e->grid ? 8 : 4) == 0,
            "workspace must be uint8, contiguous, float-aligned and large enough");
    uintptr_t scratch_pointer;
    Span scratch_span = span(workspace,workspace.sizes().vec(),workspace.strides().vec(),0,scratch_pointer);
    for (auto s: spans) require(s.low == s.high || scratch_span.low == scratch_span.high ||
        s.high <= scratch_span.low || scratch_span.high <= s.low, "workspace cannot alias inputs");
    aks_pool *execution_pool = e->pool;
    if (!e->choice_plans.empty()) {
        // Shape-specialized dispatcher entries may receive different strides.
        // Select after validating storage and the complete workspace contract.
        V strides;
        strides.reserve(e->choice_stride_count);
        for (const auto &t: inputs) strides.insert(strides.end(), t.strides().begin(), t.strides().end());
        auto selected = e->select_choice(strides);
        execution_pool = e->choice_pools[selected];
        e = e->choice_plans[selected];
    }
    for (const auto &c: e->outputs) outputs.push_back(at::empty(c.shape, at::TensorOptions().dtype(c.type).device(at::kCPU)));
    auto track_writes = [&]() {
        if (track_mutation) for (size_t i = 0; i < inputs.size(); ++i)
            if (e->inputs[i].write && !inputs[i].is_inference()) inputs[i].unsafeGetTensorImpl()->bump_version();
    };
    if (e->shared_plan) {
        SharedTensorFrameLease lease(e);
        lease.frame->bind(inputs, outputs, scratch_pointer);
        track_writes();
        aks_pool_result result{};
        int status = e->shared_plan->run(execution_pool, lease.frame->sequence, lease.frame->bindings.data(),
                                       lease.frame->bindings.size(), &result);
        if (status) {
            std::string message = "native Tensor sequence failed: status=" + std::to_string(status) +
                " task=" + std::to_string(result.failed_task) + " task_status=" + std::to_string(result.task_status);
            if (status == 3) message += e->shared_plan->assertion(result.failed_task, result.task_status);
            throw std::runtime_error(message);
        }
        if (result.completed != e->shared_plan->completed)
            throw std::runtime_error("incomplete native Tensor sequence execution");
        return outputs;
    }
    if (e->grid && e->tasks.empty()) return outputs;
    auto roots = inputs;
    if (e->grid) {
        roots.insert(roots.end(), outputs.begin(), outputs.end());
        for (size_t i = 0; i < e->temporaries.size(); ++i) {
            const auto &c = e->temporaries[i];
            roots.push_back(at::from_blob(reinterpret_cast<void*>(scratch_pointer + e->temporary_offsets[i]),
                c.shape, at::TensorOptions().dtype(c.type).device(at::kCPU)));
        }
        roots.insert(roots.end(), e->constants.begin(), e->constants.end());
    }

    FrameLease lease(e);
    auto &storage = lease.frame->storage;
    auto &tasks = lease.frame->tasks;
    auto view_pointer = [&](const View &v, const at::Tensor &t, const V &strides, size_t program) {
        Wide origin = dot(v.origin, t.strides());
        size_t output_end = e->inputs.size() + e->outputs.size();
        if (e->grid && v.root >= e->inputs.size() && v.root < output_end) {
            const auto *position = e->constants[0].data_ptr<int32_t>() + program * e->grid_shape.size();
            for (size_t axis = 0; axis < e->grid_shape.size(); ++axis)
                origin += Wide(position[axis]) * t.stride(axis);
        } else if (e->grid && v.root == e->roots.size() - 1) {
            origin += Wide(program) * t.stride(0);
        }
        uintptr_t pointer;
        span(t, v.shape, strides, narrow(origin), pointer);
        if (e->grid && v.root >= output_end && v.root < output_end + e->temporaries.size()) {
            Wide address = Wide(pointer) + Wide(program) * e->program_stride;
            require(address <= std::numeric_limits<uintptr_t>::max(), "temporary address overflow");
            pointer = static_cast<uintptr_t>(address);
        }
        return pointer;
    };
    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto &plan = e->tasks[i % e->tasks.size()];
        const size_t program = i / e->tasks.size();
        auto &s = storage[i];
        for (const auto &v: plan.inputs) {
            const auto &t = roots[v.root];
            auto &strides = s.view_strides;
            strides.clear();
            for (const auto &coefficients: v.strides) strides.push_back(dot(coefficients,t.strides()));
            auto pointer = view_pointer(v, t, strides, program);
            s.inputs.push_back(reinterpret_cast<void*>(pointer));
            s.strides.insert(s.strides.end(),strides.begin(),strides.end());
        }
        for (const auto &v: plan.destinations) {
            const auto &t = roots[v.root];
            auto &strides = s.view_strides;
            strides.clear();
            for (const auto &coefficients: v.strides) strides.push_back(dot(coefficients, t.strides()));
            auto pointer = view_pointer(v, t, strides, program);
            s.outputs.push_back(reinterpret_cast<void*>(pointer));
            if (plan.output_strides) s.strides.insert(s.strides.end(), strides.begin(), strides.end());
        }
        for (size_t j = 0; j < plan.outputs.size(); ++j) {
            require(plan.outputs[j] >= 0 && plan.outputs[j] <= outputs[j].numel(), "invalid task output offset");
            auto address = reinterpret_cast<uintptr_t>(outputs[j].data_ptr());
            s.outputs.push_back(reinterpret_cast<void*>(address + plan.outputs[j]*outputs[j].element_size()));
            if (plan.output_strides) {
                auto output_strides = outputs[j].strides();
                s.strides.insert(s.strides.end(), output_strides.begin(), output_strides.end());
            }
        }
        tasks[i] = {plan.function, s.inputs.data(), s.outputs.data(), s.strides.data(),
                    reinterpret_cast<void*>(scratch_pointer + program * e->program_stride + plan.workspace)};
    }
    // Raw pointers bypass PyTorch's in-place tracking. Mark writes immediately
    // before execution so a failing kernel cannot leave saved tensors valid.
    track_writes();
    int status;
    aks_pool_result result{};
    if (e->graph_run) {
        status = e->grid_run ? e->grid_run(execution_pool, lease.frame->graph, tasks.data(), tasks.size(), &result)
                             : e->graph_run(execution_pool, lease.frame->graph, &result);
        if (!status && result.completed != e->programs * e->tasks.size())
            throw std::runtime_error("incomplete native Tensor grid execution");
    }
    else if (e->run_stages) {
        std::vector<aks_stage> stages;
        stages.reserve(e->stage_counts.size());
        size_t offset = 0;
        for (I count: e->stage_counts) {
            stages.push_back({tasks.data() + offset, static_cast<uint64_t>(count), e->policy});
            offset += static_cast<size_t>(count);
        }
        status = e->run_stages(execution_pool,stages.data(),stages.size(),&result);
        if (!status && result.completed != tasks.size())
            throw std::runtime_error("incomplete native Tensor staged execution");
    }
    else if (execution_pool) status = e->run(execution_pool,tasks.data(),tasks.size(),e->policy,&result);
    else status = tasks[0].function(tasks[0].inputs,tasks[0].outputs,tasks[0].strides,tasks[0].workspace);
    if (status) {
        std::string message = "native Tensor execution failed: status="+std::to_string(status)+
            " task="+std::to_string(result.failed_task)+" task_status="+std::to_string(result.task_status);
        // Decode only the failed task; grid task IDs are program-major.
        bool kernel_failure = !e->pool || status == 3;
        uint64_t index = e->pool ? result.failed_task : 0;
        int code = e->pool ? result.task_status : status;
        if (kernel_failure && !e->tasks.empty() && index != UINT64_MAX &&
                index < (e->grid ? e->programs : 1) * e->tasks.size()) {
            const auto &messages = e->tasks[index % e->tasks.size()].assertions;
            auto found = messages.find(code);
            if (found != messages.end()) message += "; kernel assertion failed: " + found->second;
        }
        throw std::runtime_error(message);
    }
    for (const auto &pair: e->copies) outputs[pair[1]].copy_(outputs[pair[0]]);
    return outputs;
}

static Entry *entry_from(py::handle capsule) {
    auto *entry = static_cast<Entry*>(PyCapsule_GetPointer(capsule.ptr(),capsule_name));
    if (!entry) throw py::error_already_set();
    return entry;
}

Entry::Entry(py::tuple capsules, py::dict selector, uintptr_t root_pool, py::object retained,
             uintptr_t create_view, uintptr_t destroy_view):
    owners(py::make_tuple(std::move(retained), capsules)) {
    auto integer = [](py::handle value) -> I {
        require(py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value),
                "choice metadata requires integers");
        return py::cast<I>(value);
    };
    I alias_input = -1, alias_output = -1;
    if (selector.contains("format") && selector["format"].cast<std::string>() == "aks-alias-choice") {
        require(selector.size() == 5 && selector.contains("version") && selector.contains("strides") &&
                selector.contains("input_index") && selector.contains("output_index") &&
                integer(selector["version"]) == 1 && py::isinstance<py::dict>(selector["strides"]),
                "invalid alias choice metadata");
        alias_input = integer(selector["input_index"]);
        alias_output = integer(selector["output_index"]);
        choice_requires_alias = true;
        selector = selector["strides"].cast<py::dict>();
    }
    require(selector.size() == 4 && selector.contains("format") && selector.contains("version") &&
            selector.contains("input_ranks") && selector.contains("guards"), "invalid choice metadata fields");
    require(selector["format"].cast<std::string>() == "aks-stride-choice" && integer(selector["version"]) == 1,
            "unsupported choice metadata version");
    require(py::isinstance<py::list>(selector["input_ranks"]) && py::isinstance<py::list>(selector["guards"]),
            "invalid choice rank or guard list");
    auto ranks = selector["input_ranks"].cast<py::list>();
    auto guards = selector["guards"].cast<py::list>();
    require(ranks.size() >= 1 && ranks.size() <= 64 && guards.size() >= 1 && guards.size() <= 15 &&
            capsules.size() == guards.size() + 1 && root_pool && create_view && destroy_view,
            "invalid choice plan count or pool");
    for (auto capsule: capsules) {
        Entry *plan = entry_from(capsule);
        plan->check_target();
        require(plan->choice_plans.empty() && !plan->grid && plan->pool && !plan->mutates &&
                plan->preparation_bindings.empty(), "choice requires plain parallel Tensor entries");
        choice_plans.push_back(plan);
    }
    inputs = choice_plans.back()->inputs;
    outputs = choice_plans.back()->outputs;
    if (choice_requires_alias) {
        require(alias_input >= 0 && static_cast<size_t>(alias_input) < inputs.size() &&
                alias_output >= 0 && static_cast<size_t>(alias_output) < outputs.size(),
                "alias choice Tensor index differs");
        require(inputs[alias_input].shape == outputs[alias_output].shape &&
                inputs[alias_input].type == outputs[alias_output].type,
                "alias choice Tensor contracts differ");
    }
    require(ranks.size() == inputs.size(), "choice input rank count mismatch");
    for (size_t i = 0; i < inputs.size(); ++i) {
        I rank = integer(ranks[i]);
        require(rank >= 0 && rank <= 64 && static_cast<size_t>(rank) == inputs[i].shape.size(),
                "choice input rank mismatch");
        choice_stride_count += static_cast<uint32_t>(rank);
    }
    auto same_contract = [](const std::vector<Contract> &left, const std::vector<Contract> &right) {
        if (left.size() != right.size()) return false;
        for (size_t i = 0; i < left.size(); ++i) {
            const auto &a = left[i], &b = right[i];
            if (a.shape != b.shape || a.type != b.type || a.reference != b.reference ||
                a.read != b.read || a.write != b.write) return false;
        }
        return true;
    };
    for (Entry *plan: choice_plans) {
        require(same_contract(inputs, plan->inputs) && same_contract(outputs, plan->outputs),
                "choice branch Tensor contracts differ");
        workspace = std::max(workspace, plan->workspace);
        cap |= plan->cap; cap2 |= plan->cap2;
        require(!sve || !plan->sve || sve == plan->sve, "choice SVE vector lengths differ");
        require(!sme || !plan->sme || sme == plan->sme, "choice SME vector lengths differ");
        if (plan->sve) sve = plan->sve;
        if (plan->sme) sme = plan->sme;
    }
    for (auto item: guards) {
        require(py::isinstance<py::list>(item), "invalid choice guard");
        auto guard = py::cast<py::list>(item);
        require(guard.size() >= 1 && guard.size() <= 64 && choice_terms.size() + guard.size() <= 64,
                "invalid choice guard term count");
        choice_guards.push_back({static_cast<uint32_t>(choice_terms.size()), static_cast<uint32_t>(guard.size())});
        for (auto item_term: guard) {
            require(py::isinstance<py::list>(item_term), "invalid choice stride term");
            auto term = py::cast<py::list>(item_term);
            require(term.size() == 2, "invalid choice stride term length");
            I slot = integer(term[0]);
            require(slot >= 0 && slot < choice_stride_count, "invalid choice stride slot");
            choice_terms.push_back({static_cast<uint32_t>(slot), integer(term[1])});
        }
    }
    // Validate all guard branches, even ones that would be unreachable.
    select_choice(V(choice_stride_count, 0));
    pool = reinterpret_cast<aks_pool*>(root_pool);
    auto create = reinterpret_cast<decltype(&aks_pool_view_create)>(create_view);
    auto destroy = reinterpret_cast<decltype(&aks_pool_destroy)>(destroy_view);
    for (Entry *plan: choice_plans) {
        if (plan->pool == pool) {
            choice_pools.push_back(pool);
        } else {
            auto workers = py::len(plan->owners.attr("pool").attr("cpus"));
            require(workers > 0 && workers <= UINT32_MAX, "invalid choice worker count");
            auto view = std::make_unique<OwnedBudgetView>(destroy);
            int status;
            {
                py::gil_scoped_release release;
                status = create(pool, static_cast<uint32_t>(workers), &view->pool);
            }
            require(status == 0, "native choice worker view creation failed");
            choice_pools.push_back(view->pool);
            owned_choice_views.push_back(std::move(view));
        }
    }
}

static py::list call(py::capsule capsule, py::sequence objects, py::handle scratch, bool track_mutation) {
    auto *e = entry_from(capsule);
    SourceLease source(e->source_owner);
    e->check_target();
    std::vector<at::Tensor> inputs, outputs;
    for (auto object: objects) inputs.push_back(tensor(object));
    auto workspace = tensor(scratch);
    {
        py::gil_scoped_release release;
        outputs = execute(e,inputs,workspace,track_mutation);
    }
    py::list returned;
    for (auto &t: outputs) returned.append(py::reinterpret_steal<py::object>(THPVariable_Wrap(t)));
    return returned;
}

// Dispatcher calls may release their final state reference without holding the GIL.
using Owner = std::shared_ptr<PyObject>;
static Owner retain(py::handle object) {
    Py_INCREF(object.ptr());
    return Owner(object.ptr(),[](PyObject *p) {
        if (Py_IsInitialized()) { py::gil_scoped_acquire gil; Py_DECREF(p); }
    });
}

struct Binding { Entry *entry; Owner capsule; };
static std::atomic<uint64_t> next_id{1};
static thread_local std::map<uint64_t,at::Tensor> idle_workspaces;

static V shape_key(const std::vector<at::Tensor> &inputs) {
    V key{static_cast<I>(inputs.size())};
    for (const auto &t: inputs) {
        key.push_back(t.dim());
        key.insert(key.end(),t.sizes().begin(),t.sizes().end());
    }
    return key;
}

static V shape_key(const Entry &e) {
    V key{static_cast<I>(e.inputs.size())};
    for (const auto &c: e.inputs) {
        key.push_back(c.shape.size()); key.insert(key.end(),c.shape.begin(),c.shape.end());
    }
    return key;
}

struct Dispatcher {
    uint64_t id = next_id.fetch_add(1);
    pid_t pid = getpid();
    I cache_limit;
    Owner resolver, pool;
    bool fixed;
    std::mutex mutex;
    std::map<V,Binding> entries;
    Dispatcher(py::object resolve, py::object pool_object, I limit, py::object initial):
        cache_limit(limit),resolver(retain(resolve)),pool(retain(pool_object)),fixed(!initial.is_none()) {
        require(limit >= 0,"negative workspace cache limit");
        if (fixed) add(initial);
    }
    void check_process() const {
        if (getpid()!=pid) throw std::runtime_error("native dispatcher cannot be reused after fork");
    }
    void add(py::handle capsule) {
        check_process();
        auto *e = entry_from(capsule);
        Binding binding{e,retain(capsule)};
        std::lock_guard<std::mutex> guard(mutex);
        entries.emplace(shape_key(*e),std::move(binding));
    }
    Binding resolve(const std::vector<at::Tensor> &inputs) {
        check_process();
        auto key = shape_key(inputs);
        {
            std::lock_guard<std::mutex> guard(mutex);
            if (fixed) return entries.begin()->second;
            auto found=entries.find(key);
            if (found!=entries.end()) return found->second;
        }
        // Do not hold the native cache lock while compiling or acquiring the GIL.
        py::gil_scoped_acquire gil;
        py::list tensors;
        for (const auto &t: inputs) tensors.append(py::reinterpret_steal<py::object>(THPVariable_Wrap(t)));
        auto capsule=py::reinterpret_borrow<py::object>(resolver.get())(tensors);
        auto *entry=entry_from(capsule);
        require(shape_key(*entry)==key,"resolved specialization shape mismatch");
        add(capsule);
        std::lock_guard<std::mutex> guard(mutex);
        return entries.at(key);
    }
    std::vector<at::Tensor> invoke(const std::vector<at::Tensor> &inputs) {
        auto binding=resolve(inputs);
        auto *entry=binding.entry;
        SourceLease source(entry->source_owner);
        entry->check_target();
        auto workspace=std::move(idle_workspaces[id]);
        struct Lease {
            Dispatcher *self; at::Tensor &workspace;
            ~Lease() {
                if (workspace.defined() && workspace.nbytes() <= static_cast<size_t>(self->cache_limit)) {
                    auto &idle=idle_workspaces[self->id];
                    if (!idle.defined() || idle.nbytes() < workspace.nbytes()) idle=std::move(workspace);
                }
            }
        } lease{this,workspace};
        if (!workspace.defined() || workspace.numel()<entry->workspace)
            workspace=at::empty({entry->workspace},at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        bool borrowed=false;
        auto release_pool=[&]() {
            if (borrowed) {
                py::gil_scoped_acquire gil;
                borrowed=false;
                py::reinterpret_borrow<py::object>(pool.get()).attr("_release_borrow")();
            }
        };
        try {
            if (entry->pool) {
                py::gil_scoped_acquire gil;
                require(pool.get()!=Py_None,"missing pool owner");
                py::reinterpret_borrow<py::object>(pool.get()).attr("_acquire_borrow")();
                borrowed=true;
            }
            auto outputs=execute(entry,inputs,workspace);
            release_pool();
            return outputs;
        } catch (...) { release_pool(); throw; }
    }
};

struct BoxedEntry : c10::OperatorKernel {
    std::shared_ptr<Dispatcher> state;
    explicit BoxedEntry(std::shared_ptr<Dispatcher> value):state(std::move(value)) {}
    void operator()(const c10::OperatorHandle &op, c10::DispatchKeySet, torch::jit::Stack *stack) {
        auto inputs=torch::jit::pop(*stack).toTensorVector();
        std::vector<at::Tensor> outputs;
        if (PyGILState_Check()) { py::gil_scoped_release release; outputs=state->invoke(inputs); }
        else outputs=state->invoke(inputs);
        const auto &returns = op.schema().returns();
        if (returns.size() == 1 && returns[0].type()->kind() == c10::TypeKind::ListType)
            torch::jit::push(*stack,std::move(outputs));
        else {
            require(outputs.size() == returns.size(), "native Tensor output arity mismatch");
            for (auto &output: outputs) torch::jit::push(*stack,std::move(output));
        }
    }
};

struct Registration {
    std::shared_ptr<Dispatcher> state;
    torch::Library library;
    Registration(const std::string &name, py::object resolver, py::object pool, I limit, py::object initial):
        state(std::make_shared<Dispatcher>(resolver,pool,limit,initial)),
        library(torch::Library::IMPL,name.substr(0,name.find("::")),c10::DispatchKey::CPU,__FILE__,__LINE__) {
        auto operation=name.substr(name.find("::")+2);
        library.impl(operation.c_str(),torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedEntry>(state)));
    }
};
static constexpr const char *registration_name="aks.native_tensor_dispatch.v1";
static Registration *registration_from(py::handle capsule) {
    auto *registration=static_cast<Registration*>(PyCapsule_GetPointer(capsule.ptr(),registration_name));
    if (!registration) throw py::error_already_set();
    registration->state->check_process();
    return registration;
}

// Keep the no-grad decision native; gradient recording uses a separately
// registered operator with PyTorch's public register_autograd implementation.
struct GradGate : c10::OperatorKernel {
    c10::OperatorHandle autograd;
    explicit GradGate(const std::string &name):
        autograd(c10::Dispatcher::singleton().findSchemaOrThrow(name.c_str(),"")) {}
    void operator()(const c10::OperatorHandle &op, c10::DispatchKeySet keys, torch::jit::Stack *stack) {
        bool needs_grad=false;
        for (const auto &input: torch::jit::peek(*stack,0,1).toTensorVector()) {
            if (input._fw_grad(0).defined())
                throw std::runtime_error("native grad gate does not support forward-mode AD");
            needs_grad |= input.requires_grad();
        }
        if (c10::GradMode::is_enabled() && needs_grad) autograd.callBoxed(stack);
        else op.redispatchBoxed(keys & c10::after_autograd_keyset,stack);
    }
};

struct GradRegistration {
    torch::Library cpu, autograd;
    GradRegistration(const std::string &name,const std::string &helper,std::shared_ptr<Dispatcher> state):
        cpu(torch::Library::IMPL,helper.substr(0,helper.find("::")),c10::DispatchKey::CPU,__FILE__,__LINE__),
        autograd(torch::Library::IMPL,name.substr(0,name.find("::")),c10::DispatchKey::Autograd,__FILE__,__LINE__) {
        cpu.impl(helper.substr(helper.find("::")+2).c_str(),
            torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedEntry>(std::move(state))));
        autograd.impl(name.substr(name.find("::")+2).c_str(),
            torch::CppFunction::makeFromBoxedFunctor(std::make_unique<GradGate>(helper)));
    }
};

PYBIND11_MODULE(_aks_torch_entry, module) {
    module.def("register_grad_gate",[](const std::string &name,const std::string &helper,py::capsule registration) {
        auto value=std::make_unique<GradRegistration>(name,helper,registration_from(registration)->state);
        py::capsule capsule(value.get(),"aks.native_grad_gate.v1",[](PyObject *object) {
            delete static_cast<GradRegistration*>(PyCapsule_GetPointer(object,"aks.native_grad_gate.v1"));
        });
        value.release(); return capsule;
    });
    module.def("make_entry", [](py::dict spec, py::object owners) {
        auto entry = std::make_unique<Entry>(spec,std::move(owners));
        py::capsule capsule(entry.get(),capsule_name,[](PyObject *obj) {
            delete static_cast<Entry*>(PyCapsule_GetPointer(obj,capsule_name));
        });
        entry.release();
        return capsule;
    });
    module.def("make_choice", [](py::tuple branches, py::dict selector, uintptr_t pool, py::object owners,
                                  uintptr_t create_view, uintptr_t destroy_view) {
        auto entry = std::make_unique<Entry>(branches, selector, pool, std::move(owners), create_view, destroy_view);
        py::capsule capsule(entry.get(), capsule_name, [](PyObject *obj) {
            delete static_cast<Entry*>(PyCapsule_GetPointer(obj, capsule_name));
        });
        entry.release();
        return capsule;
    });
    module.def("call", &call, py::arg("entry"), py::arg("inputs"), py::arg("workspace"),
               py::arg("track_mutation") = true);
    module.def("register_dispatch",[](const std::string &name,py::object resolver,py::object pool,I limit,py::object initial) {
        require(name.find("::")!=std::string::npos,"invalid operator name");
        auto value=std::make_unique<Registration>(name,resolver,pool,limit,initial);
        py::capsule capsule(value.get(),registration_name,[](PyObject *object) {
            delete static_cast<Registration*>(PyCapsule_GetPointer(object,registration_name));
        });
        value.release(); return capsule;
    });
    module.def("dispatch_add",[](py::capsule registration,py::capsule entry) {
        registration_from(registration)->state->add(entry);
    });
    module.def("dispatch_workspace_bytes",[](py::capsule registration) {
        auto id=registration_from(registration)->state->id;
        auto found=idle_workspaces.find(id);
        return found==idle_workspaces.end() || !found->second.defined() ? size_t(0) : found->second.nbytes();
    });
    module.def("pool_layout", []() {
        return std::vector<size_t>{sizeof(aks_task), offsetof(aks_task,function), offsetof(aks_task,inputs),
            offsetof(aks_task,outputs), offsetof(aks_task,strides), offsetof(aks_task,workspace),
            sizeof(aks_pool_result), offsetof(aks_pool_result,completed), offsetof(aks_pool_result,failed_task),
            offsetof(aks_pool_result,task_status)};
    });
    module.def("stage_layout", []() {
        return std::vector<size_t>{sizeof(aks_stage), offsetof(aks_stage,tasks),
            offsetof(aks_stage,count), offsetof(aks_stage,policy)};
    });
    module.def("graph_layout", []() {
        return std::vector<size_t>{sizeof(aks_graph_node), offsetof(aks_graph_node,tasks),
            offsetof(aks_graph_node,count), offsetof(aks_graph_node,dependencies),
            offsetof(aks_graph_node,dependency_count)};
    });
}
