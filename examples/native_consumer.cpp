// Run an exported FP32 vector kernel y = 2*x + 1 without Python.
#include <aks/deployment.h>
#include <dlfcn.h>
#include <sched.h>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

class Library {
    void *handle;
public:
    explicit Library(const std::string &path) : handle(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(handle); }
    Library(const Library &) = delete;
    Library &operator=(const Library &) = delete;
    template<class T> T symbol(const char *name) const {
        void *address = dlsym(handle, name);
        require(address != nullptr, name);
        return reinterpret_cast<T>(address);
    }
};

int main(int argc, char **argv) {
    try {
        require(argc == 2, "usage: native-consumer EXPORTED_BUNDLE");
        Library library(std::string(argv[1]) + "/runtime/operator.so");
        auto contract = library.symbol<decltype(&aks_native_contract)>("aks_native_contract");
        auto tensor = library.symbol<decltype(&aks_native_tensor_contract)>("aks_native_tensor_contract");
        auto open = library.symbol<decltype(&aks_native_open)>("aks_native_open");
        auto prepare = library.symbol<decltype(&aks_native_prepare)>("aks_native_prepare");
        auto replay = library.symbol<decltype(&aks_native_replay)>("aks_native_replay");
        auto release = library.symbol<decltype(&aks_native_release)>("aks_native_release");
        auto close = library.symbol<decltype(&aks_native_close)>("aks_native_close");
        aks_operator_contract spec{};
        require(contract(&spec) == 0 && spec.abi == AKS_DEPLOYMENT_ABI &&
                spec.inputs == 1 && spec.outputs == 1, "incompatible operator contract");
        aks_tensor_contract input{}, output{};
        require(tensor(0, 0, &input) == 0 && tensor(1, 0, &output) == 0, "missing tensor contract");
        require(input.dtype == AKS_F32 && output.dtype == AKS_F32 && input.rank == 1 &&
                output.rank == 1 && input.shape[0] == output.shape[0] &&
                input.shape[0] > 0 && input.shape[0] <= 1048576, "expected equal FP32 vectors");
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        require(sched_getaffinity(0, sizeof(allowed), &allowed) == 0, "affinity query failed");
        std::vector<int32_t> cpus;
        for (int cpu = 0; cpu < CPU_SETSIZE && cpus.size() < spec.workers; ++cpu)
            if (CPU_ISSET(cpu, &allowed)) cpus.push_back(cpu);
        require(cpus.size() == spec.workers, "insufficient allocated CPUs");
        char error[1024]{};
        const auto count = static_cast<size_t>(input.shape[0]);
        std::vector<float> x(count * 2), y(count * 2, -123.0f);
        std::vector<float> workspace((spec.workspace_bytes + sizeof(float) - 1) / sizeof(float));
        int64_t shape = input.shape[0], stride = 2;
        // Keep the library alive until both the prepared call and operator close.
        struct Handles {
            decltype(release) release_call;
            decltype(close) close_operator;
            aks_native_operator *op = nullptr;
            aks_native_prepared *call = nullptr;
            ~Handles() {
                if (call) release_call(call);
                if (op) close_operator(op);
            }
        } handles{release, close};
        require(open(argv[1], cpus.data(), static_cast<uint32_t>(cpus.size()),
                     &handles.op, error, sizeof(error)) == 0, error);
        aks_buffer a{x.data(), x.size() * sizeof(float), 0, AKS_F32, 1, &shape, &stride, 0};
        aks_buffer b{y.data(), y.size() * sizeof(float), 0, AKS_F32, 1, &shape, &stride, 1};
        require(prepare(handles.op, &a, 1, &b, 1, workspace.data(), spec.workspace_bytes,
                        &handles.call, error, sizeof(error)) == 0, error);
        require(close(handles.op) == AKS_NATIVE_BUSY, "prepared call did not retain operator");
        for (int iteration = 0; iteration < 3; ++iteration) {
            for (size_t i = 0; i < count; ++i) x[i * 2] = static_cast<float>(i + iteration);
            aks_pool_result result{};
            require(replay(handles.call, &result, error, sizeof(error)) == 0, error);
            for (size_t i = 0; i < count; ++i) {
                require(y[i * 2] == 2 * x[i * 2] + 1, "incorrect replay result");
                require(y[i * 2 + 1] == -123.0f, "strided output guard overwritten");
            }
        }
        require(release(handles.call) == 0, "release failed");
        handles.call = nullptr;
        b.writable = 0;
        require(prepare(handles.op, &a, 1, &b, 1, workspace.data(), spec.workspace_bytes,
                        &handles.call, error, sizeof(error)) == AKS_NATIVE_INVALID && !handles.call,
                "read-only output accepted");
        require(close(handles.op) == 0, "close failed");
        handles.op = nullptr;
        std::puts("NATIVE_CPP_CONSUMER_PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
