#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <new>
#include <vector>
#include <cstddef>
#include <cstring>
#include <limits>
#include <algorithm>
#include <cerrno>
#ifdef __aarch64__
#include <arm_sve.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#endif
#include "graph.h"

static PyObject *query_vector_lengths(PyObject *, PyObject *) {
    int sve = -1, sme = -1;
#ifdef __aarch64__
    const unsigned long caps[] = {getauxval(16), getauxval(26)};
    const unsigned long masks[] = {1UL << 22, 1UL << 23};
    const int operations[] = {51, 64};
    int *lengths[] = {&sve, &sme};
    const char *messages[] = {"cannot query sve vector length", "cannot query sme vector length"};
    for (int i = 0; i < 2; ++i) {
        if (!(caps[i] & masks[i])) continue;
        // Both lengths are per-thread state: query every time, with the GIL
        // held as no Python callback or blocking operation is required here.
        const int value = prctl(operations[i], 0UL, 0UL, 0UL, 0UL);
        if (value < 0) {
            PyObject *error = Py_BuildValue("(is)", errno, messages[i]);
            if (error) { PyErr_SetObject(PyExc_OSError, error); Py_DECREF(error); }
            return nullptr;
        }
        *lengths[i] = (value & 65535) * 8;
    }
#endif
    PyObject *first = sve >= 0 ? PyLong_FromLong(sve) : Py_NewRef(Py_None);
    if (!first) return nullptr;
    PyObject *second = sme >= 0 ? PyLong_FromLong(sme) : Py_NewRef(Py_None);
    if (!second) { Py_DECREF(first); return nullptr; }
    PyObject *result = PyTuple_Pack(2, first, second);
    Py_DECREF(first);
    Py_DECREF(second);
    return result;
}

struct entry {
    PyArrayObject *array = nullptr;
    PyArray_Descr *dtype = nullptr;
    void *data = nullptr;
    int flags = 0;
    std::vector<npy_intp> shape, strides;
};

struct guard {
    PyObject *owners = nullptr;
    std::vector<entry> entries;
    ~guard() {
        for (const auto &e : entries) Py_XDECREF(e.dtype);
        Py_XDECREF(owners);
    }
};

static constexpr const char *capsule_name = "aks.buffer_guard.v1";
static constexpr int checked_flags = NPY_ARRAY_WRITEABLE | NPY_ARRAY_ALIGNED;

static void destroy_guard(PyObject *capsule) {
    delete static_cast<guard *>(PyCapsule_GetPointer(capsule, capsule_name));
}

static PyObject *validate(PyObject *capsule, PyObject *) {
    auto state = static_cast<guard *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!state) return nullptr;
    // Exact ndarrays are inspected while holding the GIL; no NumPy data work
    // or Python metadata dictionaries are constructed on this replay path.
    for (const auto &e : state->entries) {
        auto a = e.array;
        bool same = PyArray_DATA(a) == e.data &&
            PyArray_NDIM(a) == static_cast<int>(e.shape.size()) &&
            (PyArray_FLAGS(a) & checked_flags) == e.flags;
        for (int axis = 0; same && axis < PyArray_NDIM(a); ++axis)
            same = PyArray_DIM(a, axis) == e.shape[axis] && PyArray_STRIDE(a, axis) == e.strides[axis];
        if (same && PyArray_DESCR(a) != e.dtype)
            same = PyArray_EquivTypes(PyArray_DESCR(a), e.dtype);
        if (!same) {
            PyErr_SetString(PyExc_ValueError, "prepared-batch buffer metadata changed; prepare new calls and batch");
            return nullptr;
        }
    }
    Py_RETURN_NONE;
}

static PyMethodDef validate_method = {"validate_buffers", validate, METH_NOARGS,
    "Validate retained ndarray metadata without constructing Python signatures."};

static PyObject *make_guard(PyObject *, PyObject *arrays) {
    guard *state = nullptr;
    try {
        state = new guard;
        state->owners = PySequence_Tuple(arrays);
        if (!state->owners) { delete state; return nullptr; }
        const auto count = PyTuple_GET_SIZE(state->owners);
        state->entries.reserve(count);
        for (Py_ssize_t i = 0; i < count; ++i) {
            PyObject *object = PyTuple_GET_ITEM(state->owners, i);
            if (!PyArray_CheckExact(object)) {
                delete state;
                PyErr_SetString(PyExc_TypeError, "native buffer checks require plain numpy.ndarray buffers");
                return nullptr;
            }
            state->entries.emplace_back();
            auto &e = state->entries.back();
            e.array = reinterpret_cast<PyArrayObject *>(object);
            e.dtype = PyArray_DESCR(e.array);
            Py_INCREF(e.dtype);
            e.data = PyArray_DATA(e.array);
            e.flags = PyArray_FLAGS(e.array) & checked_flags;
            for (int axis = 0; axis < PyArray_NDIM(e.array); ++axis) {
                e.shape.push_back(PyArray_DIM(e.array, axis));
                e.strides.push_back(PyArray_STRIDE(e.array, axis));
            }
        }
        PyObject *capsule = PyCapsule_New(state, capsule_name, destroy_guard);
        if (!capsule) { delete state; return nullptr; }
        PyObject *function = PyCFunction_NewEx(&validate_method, capsule, nullptr);
        Py_DECREF(capsule);
        return function;
    } catch (const std::bad_alloc &) {
        delete state;
        return PyErr_NoMemory();
    } catch (...) {
        delete state;
        PyErr_SetString(PyExc_RuntimeError, "native buffer guard construction failed");
        return nullptr;
    }
}

// Reused expansions are only enabled for SME/SVE programs. Compare raw
// bytes, including signed zeros and NaN payloads, without widening inputs.
#if defined(__aarch64__) && defined(__clang__)
__attribute__((target("sve")))
static bool equal_bytes(const unsigned char *a, const unsigned char *b, size_t bytes) {
    const size_t vl = svcntb();
    svbool_t pg = svptrue_b8();
    svuint8_t v0 = svdup_u8(0), v1 = v0, v2 = v0, v3 = v0;
    size_t i = 0;
    constexpr size_t lookahead = 2048;
    for (; bytes - i >= 4 * vl; i += 4 * vl) {
        if (bytes - i > lookahead) {
            __builtin_prefetch(a + i + lookahead, 0, 0);
            __builtin_prefetch(b + i + lookahead, 0, 0);
        }
        v0 = svorr_u8_x(pg, v0, sveor_u8_x(pg, svld1_vnum_u8(pg, a + i, 0), svld1_vnum_u8(pg, b + i, 0)));
        v1 = svorr_u8_x(pg, v1, sveor_u8_x(pg, svld1_vnum_u8(pg, a + i, 1), svld1_vnum_u8(pg, b + i, 1)));
        v2 = svorr_u8_x(pg, v2, sveor_u8_x(pg, svld1_vnum_u8(pg, a + i, 2), svld1_vnum_u8(pg, b + i, 2)));
        v3 = svorr_u8_x(pg, v3, sveor_u8_x(pg, svld1_vnum_u8(pg, a + i, 3), svld1_vnum_u8(pg, b + i, 3)));
    }
    return !svorv_u8(pg, svorr_u8_x(pg, svorr_u8_x(pg, v0, v1), svorr_u8_x(pg, v2, v3))) && !std::memcmp(a+i, b+i, bytes-i);
}
#else
static bool equal_bytes(const unsigned char *a, const unsigned char *b, size_t bytes) {
    return !std::memcmp(a, b, bytes);
}
#endif

struct retained_span {
    size_t slot;
    std::vector<unsigned char> snapshot;
};

struct serial_dispatch_state {
    PyObject *owners = nullptr;
    aks_task_fn function = nullptr;
    void **inputs = nullptr;
    void **outputs = nullptr;
    const int64_t *strides = nullptr;
    void *workspace = nullptr;
    std::vector<retained_span> dependencies;
    bool valid = false;
    uint64_t fpcr = 0;
    ~serial_dispatch_state() { Py_XDECREF(owners); }
};

static constexpr const char *serial_dispatch_name = "aks.serial_dispatch.v1";

static void destroy_serial_dispatch(PyObject *capsule) {
    delete static_cast<serial_dispatch_state *>(PyCapsule_GetPointer(capsule, serial_dispatch_name));
}

static PyObject *serial_dispatch(PyObject *capsule, PyObject *) {
    auto state = static_cast<serial_dispatch_state *>(PyCapsule_GetPointer(capsule, serial_dispatch_name));
    if (!state) return nullptr;
    int status;
    Py_BEGIN_ALLOW_THREADS
    if (!state->dependencies.empty()) {
        uint64_t mode = 0;
#ifdef __aarch64__
        __asm__ volatile("mrs %0, fpcr" : "=r"(mode));
#endif
        const int32_t reuse = state->valid && state->fpcr == mode &&
            std::all_of(state->dependencies.begin(), state->dependencies.end(),
                [state](const retained_span &s) {
                    return equal_bytes(static_cast<const unsigned char *>(state->inputs[s.slot]),
                                       s.snapshot.data(), s.snapshot.size());
                });
        std::memcpy(state->workspace, &reuse, sizeof(reuse));
        if (!reuse) {
            for (auto &s : state->dependencies)
                std::memcpy(s.snapshot.data(), state->inputs[s.slot], s.snapshot.size());
            state->fpcr = mode;
        }
    }
    status = state->function(state->inputs, state->outputs, state->strides, state->workspace);
    state->valid = status == 0;
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(status);
}

static PyMethodDef serial_dispatch_method = {"dispatch_serial", serial_dispatch, METH_NOARGS,
    "Internal serial dispatch; caller owns validation, claims and buffer lifetimes."};

static PyObject *make_serial_dispatch(PyObject *, PyObject *args) {
    PyObject *function, *inputs, *outputs, *strides, *workspace, *owners;
    PyObject *dependencies = nullptr;
    if (!PyArg_ParseTuple(args, "OOOOOO|O!", &function, &inputs, &outputs, &strides,
                          &workspace, &owners, &PyTuple_Type, &dependencies))
        return nullptr;
    auto state = new (std::nothrow) serial_dispatch_state;
    if (!state) return PyErr_NoMemory();
    state->function = reinterpret_cast<aks_task_fn>(PyLong_AsVoidPtr(function));
    state->inputs = static_cast<void **>(PyLong_AsVoidPtr(inputs));
    state->outputs = static_cast<void **>(PyLong_AsVoidPtr(outputs));
    state->strides = static_cast<const int64_t *>(PyLong_AsVoidPtr(strides));
    state->workspace = workspace == Py_None ? nullptr : PyLong_AsVoidPtr(workspace);
    if (PyErr_Occurred()) { delete state; return nullptr; }
    if (!state->function || !state->inputs || !state->outputs || !state->strides) {
        delete state;
        PyErr_SetString(PyExc_ValueError, "serial dispatch requires non-null function and descriptors");
        return nullptr;
    }
    if (dependencies) {
        if (!state->workspace) {
            delete state;
            PyErr_SetString(PyExc_ValueError, "replay storage missing");
            return nullptr;
        }
        try {
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(dependencies); ++j) {
                auto obj = PyTuple_GET_ITEM(dependencies, j);
                if (obj == Py_None) continue;
                if (!PyArray_CheckExact(obj) || !PyArray_IS_C_CONTIGUOUS(reinterpret_cast<PyArrayObject *>(obj))) {
                    delete state;
                    PyErr_SetString(PyExc_TypeError, "replay requires contiguous buffers");
                    return nullptr;
                }
                auto a = reinterpret_cast<PyArrayObject *>(obj);
                auto bytes = static_cast<size_t>(PyArray_NBYTES(a));
                state->dependencies.push_back({static_cast<size_t>(j), std::vector<unsigned char>(bytes)});
            }
        } catch (const std::bad_alloc &) { delete state; return PyErr_NoMemory(); }
    }
    Py_INCREF(owners);
    state->owners = owners;
    PyObject *capsule = PyCapsule_New(state, serial_dispatch_name, destroy_serial_dispatch);
    if (!capsule) { delete state; return nullptr; }
    PyObject *result = PyCFunction_NewEx(&serial_dispatch_method, capsule, nullptr);
    Py_DECREF(capsule);
    return result;
}

struct dispatch_state {
    PyObject *owners = nullptr;
    void *function = nullptr;
    aks_pool *pool = nullptr;
    void *descriptors = nullptr;
    uint64_t count = 0;
    uint32_t policy = 0;
    uint32_t staged = 0;
    ~dispatch_state() { Py_XDECREF(owners); }
};

static constexpr const char *dispatch_name = "aks.pool_dispatch.v1";

static void destroy_dispatch(PyObject *capsule) {
    delete static_cast<dispatch_state *>(PyCapsule_GetPointer(capsule, dispatch_name));
}

static PyObject *dispatch(PyObject *capsule, PyObject *) {
    auto state = static_cast<dispatch_state *>(PyCapsule_GetPointer(capsule, dispatch_name));
    if (!state) return nullptr;
    aks_pool_result result{0, UINT64_MAX, 0};
    int status = AKS_POOL_INTERNAL;
    // Python owns the lifetime/metadata/claim scope. Release the GIL just as
    // CDLL does, so other threads can request cancellation or close the pool.
    Py_BEGIN_ALLOW_THREADS
    if (state->staged == 2) {
        using entry = int (*)(aks_pool *, aks_graph *, aks_pool_result *);
        status = reinterpret_cast<entry>(state->function)(state->pool,
            static_cast<aks_graph *>(state->descriptors), &result);
    } else if (state->staged == 1) {
        using entry = int (*)(aks_pool *, const aks_stage *, uint64_t, aks_pool_result *);
        status = reinterpret_cast<entry>(state->function)(state->pool,
            static_cast<const aks_stage *>(state->descriptors), state->count, &result);
    } else {
        using entry = int (*)(aks_pool *, const aks_task *, uint64_t, uint32_t, aks_pool_result *);
        status = reinterpret_cast<entry>(state->function)(state->pool,
            static_cast<const aks_task *>(state->descriptors), state->count, state->policy, &result);
    }
    Py_END_ALLOW_THREADS
    if (!status) Py_RETURN_NONE;
    return Py_BuildValue("(iKKi)", status, static_cast<unsigned long long>(result.completed),
        static_cast<unsigned long long>(result.failed_task), result.task_status);
}

static PyMethodDef dispatch_method = {"dispatch_prepared", dispatch, METH_NOARGS,
    "Internal native dispatch; the Python prepared plan owns all validation and lifetime scopes."};

static PyObject *make_dispatch(PyObject *, PyObject *args) {
    PyObject *function, *pool, *descriptors, *owners;
    unsigned long long count;
    int policy, staged;
    if (!PyArg_ParseTuple(args, "OOOKiiO", &function, &pool, &descriptors,
                          &count, &policy, &staged, &owners)) return nullptr;
    if (policy < 0 || policy > 2 || staged < 0 || staged > 2 || !PyTuple_CheckExact(owners)) {
        PyErr_SetString(PyExc_ValueError, "invalid native dispatch preparation");
        return nullptr;
    }
    void *fn = PyLong_AsVoidPtr(function);
    if (PyErr_Occurred()) return nullptr;
    void *p = PyLong_AsVoidPtr(pool);
    if (PyErr_Occurred()) return nullptr;
    void *d = PyLong_AsVoidPtr(descriptors);
    if (PyErr_Occurred()) return nullptr;
    if (!fn || !p || ((count || staged == 2) && !d)) {
        PyErr_SetString(PyExc_ValueError, "null native dispatch pointer");
        return nullptr;
    }
    auto state = new (std::nothrow) dispatch_state;
    if (!state) return PyErr_NoMemory();
    Py_INCREF(owners);
    state->owners = owners;
    state->function = fn;
    state->pool = static_cast<aks_pool *>(p);
    state->descriptors = d;
    state->count = count;
    state->policy = static_cast<uint32_t>(policy);
    state->staged = staged;
    PyObject *capsule = PyCapsule_New(state, dispatch_name, destroy_dispatch);
    if (!capsule) { delete state; return nullptr; }
    PyObject *call = PyCFunction_NewEx(&dispatch_method, capsule, nullptr);
    Py_DECREF(capsule);
    return call;
}

static PyObject *dispatch_layout(PyObject *, PyObject *) {
    return Py_BuildValue("(nnnnnnnnnn)",
        Py_ssize_t(sizeof(aks_task)), Py_ssize_t(offsetof(aks_task, function)),
        Py_ssize_t(offsetof(aks_task, inputs)), Py_ssize_t(offsetof(aks_task, outputs)),
        Py_ssize_t(offsetof(aks_task, strides)), Py_ssize_t(offsetof(aks_task, workspace)),
        Py_ssize_t(sizeof(aks_stage)), Py_ssize_t(offsetof(aks_stage, tasks)),
        Py_ssize_t(offsetof(aks_stage, count)), Py_ssize_t(offsetof(aks_stage, policy)));
}

class owned_ref {
    PyObject *value_;
public:
    explicit owned_ref(PyObject *value = nullptr) : value_(value) {}
    ~owned_ref() { Py_XDECREF(value_); }
    owned_ref(const owned_ref &) = delete;
    owned_ref &operator=(const owned_ref &) = delete;
    PyObject *get() const { return value_; }
    explicit operator bool() const { return value_ != nullptr; }
    void reset(PyObject *value) { Py_XDECREF(value_); value_ = value; }
    PyObject *release() { auto value = value_; value_ = nullptr; return value; }
};

struct operand_spec {
    PyObject *name = nullptr;
    PyArray_Descr *dtype = nullptr;
    std::vector<npy_intp> shape;
    bool reference = false, writable = false;
};

struct ordinary_state {
    aks_task_fn function = nullptr;
    PyObject *owners = nullptr, *shares_memory = nullptr, *check_name = nullptr;
    PyObject *kernel_name = nullptr, *function_name = nullptr, *workspace_name = nullptr;
    std::vector<operand_spec> inputs, outputs;
    npy_intp workspace_bytes = 0;
    bool inplace = false;
    bool strided_outputs = false;
    ~ordinary_state() {
        for (auto specs : {&inputs, &outputs}) for (auto &s : *specs) {
            Py_XDECREF(s.name);
            Py_XDECREF(s.dtype);
        }
        Py_XDECREF(owners);
        Py_XDECREF(shares_memory);
        Py_XDECREF(check_name);
        Py_XDECREF(kernel_name);
        Py_XDECREF(function_name);
        Py_XDECREF(workspace_name);
    }
};

static constexpr const char *ordinary_name = "aks.ordinary_entry.v1";

static void destroy_ordinary(PyObject *capsule) {
    delete static_cast<ordinary_state *>(PyCapsule_GetPointer(capsule, ordinary_name));
}

static bool capture_array(guard &observed, PyObject *object) {
    if (!PyArray_CheckExact(object)) {
        PyErr_SetString(PyExc_TypeError, "native entry requires plain numpy.ndarray buffers");
        return false;
    }
    observed.entries.emplace_back();
    auto &e = observed.entries.back();
    e.array = reinterpret_cast<PyArrayObject *>(object);
    e.dtype = PyArray_DESCR(e.array);
    Py_INCREF(e.dtype);
    e.data = PyArray_DATA(e.array);
    e.flags = PyArray_FLAGS(e.array) & checked_flags;
    for (int axis = 0; axis < PyArray_NDIM(e.array); ++axis) {
        e.shape.push_back(PyArray_DIM(e.array, axis));
        e.strides.push_back(PyArray_STRIDE(e.array, axis));
    }
    return true;
}

static bool matches_spec(const entry &e, const operand_spec &s, bool output, bool strided = false) {
    if (!PyArray_EquivTypes(e.dtype, s.dtype)) {
        PyErr_SetString(output ? PyExc_ValueError : PyExc_TypeError, "buffer dtype mismatch");
        return false;
    }
    if (e.shape != s.shape) {
        PyErr_SetString(PyExc_ValueError, "buffer shape mismatch");
        return false;
    }
    if (!(e.flags & NPY_ARRAY_ALIGNED)) {
        PyErr_SetString(PyExc_ValueError, "unaligned tensor buffer is unsupported");
        return false;
    }
    if (s.reference && !PyArray_IS_C_CONTIGUOUS(e.array)) {
        PyErr_SetString(PyExc_ValueError, "buffer references require aligned, C-contiguous storage");
        return false;
    }
    if (s.writable && !(e.flags & NPY_ARRAY_WRITEABLE)) {
        PyErr_SetString(PyExc_ValueError, "modified buffer reference requires writable storage");
        return false;
    }
    if (output && (!(e.flags & NPY_ARRAY_WRITEABLE) || (!strided && !PyArray_IS_C_CONTIGUOUS(e.array)))) {
        PyErr_SetString(PyExc_ValueError, "outputs must be aligned, writable and C-contiguous");
        return false;
    }
    for (auto stride : e.strides) if (stride % PyArray_ITEMSIZE(e.array)) {
        PyErr_SetString(PyExc_ValueError, "strides must be whole elements");
        return false;
    }
    if (output && strided && PyArray_SIZE(e.array)) {
        std::vector<std::pair<__int128, npy_intp>> dimensions;
        for (size_t i = 0; i < e.shape.size(); ++i) if (e.shape[i] > 1) {
            __int128 stride = e.strides[i];
            dimensions.emplace_back(stride < 0 ? -stride : stride, e.shape[i]);
        }
        std::sort(dimensions.begin(), dimensions.end());
        __int128 span = PyArray_ITEMSIZE(e.array);
        for (auto dimension : dimensions) {
            if (dimension.first < span) {
                PyErr_SetString(PyExc_ValueError, "output layout must have provably non-overlapping elements");
                return false;
            }
            span += (dimension.second - 1) * dimension.first;
            if (span > std::numeric_limits<int64_t>::max()) {
                PyErr_SetString(PyExc_ValueError, "output layout span exceeds signed address range");
                return false;
            }
        }
    }
    return true;
}

struct byte_span { __int128 low = 0, high = 0; };

static bool buffer_span(const entry &e, byte_span &span) {
    for (auto size : e.shape) if (!size) return true;
    span.low = reinterpret_cast<uintptr_t>(e.data);
    span.high = span.low + PyArray_ITEMSIZE(e.array);
    for (size_t axis = 0; axis < e.shape.size(); ++axis) {
        const __int128 distance = __int128(e.shape[axis] - 1) * e.strides[axis];
        if (distance < 0) span.low += distance;
        else span.high += distance;
    }
    if (span.low < 0 || span.high > std::numeric_limits<uintptr_t>::max()) {
        PyErr_SetString(PyExc_ValueError, "buffer byte span overflows the address space");
        return false;
    }
    return true;
}

static int exact_overlap(ordinary_state *state, const entry &a, const byte_span &as,
                         const entry &b, const byte_span &bs) {
    if (as.low == as.high || bs.low == bs.high || as.high <= bs.low || bs.high <= as.low) return 0;
    PyObject *args[] = {reinterpret_cast<PyObject *>(a.array), reinterpret_cast<PyObject *>(b.array)};
    owned_ref overlap(PyObject_Vectorcall(state->shares_memory, args, 2, nullptr));
    return overlap ? PyObject_IsTrue(overlap.get()) : -1;
}

static bool unchanged(const entry &e) {
    auto a = e.array;
    if (PyArray_DATA(a) != e.data || PyArray_NDIM(a) != static_cast<int>(e.shape.size()) ||
        (PyArray_FLAGS(a) & checked_flags) != e.flags || !PyArray_EquivTypes(PyArray_DESCR(a), e.dtype)) return false;
    for (int axis = 0; axis < PyArray_NDIM(a); ++axis)
        if (PyArray_DIM(a, axis) != e.shape[axis] || PyArray_STRIDE(a, axis) != e.strides[axis]) return false;
    return true;
}

static PyObject *ordinary_call(PyObject *capsule, PyObject *const *args, Py_ssize_t nargs) {
    auto state = static_cast<ordinary_state *>(PyCapsule_GetPointer(capsule, ordinary_name));
    if (!state) return nullptr;
    if (nargs != 4 || !PyDict_CheckExact(args[0])) {
        PyErr_SetString(PyExc_TypeError, "native entry requires inputs, outputs, workspace and executable");
        return nullptr;
    }
    try {
        const auto ni = state->inputs.size(), no = state->outputs.size();
        if (PyDict_Size(args[0]) != static_cast<Py_ssize_t>(ni)) {
            PyErr_SetString(PyExc_ValueError, "input names differ");
            return nullptr;
        }
        guard observed;
        observed.owners = PyTuple_New(ni + no + 1);
        if (!observed.owners) return nullptr;
        for (size_t i = 0; i < ni; ++i) {
            PyObject *array = PyDict_GetItemWithError(args[0], state->inputs[i].name);
            if (!array) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "input names differ");
                return nullptr;
            }
            Py_INCREF(array);
            PyTuple_SET_ITEM(observed.owners, i, array);
        }
        owned_ref outputs(args[1] == Py_None ? PyTuple_New(no) : PySequence_Tuple(args[1]));
        if (!outputs) return nullptr;
        if (PyTuple_GET_SIZE(outputs.get()) != static_cast<Py_ssize_t>(no)) {
            PyErr_SetString(PyExc_ValueError, "wrong output count");
            return nullptr;
        }
        for (size_t i = 0; i < no; ++i) {
            if (args[1] == Py_None) {
                auto &s = state->outputs[i];
                Py_INCREF(s.dtype);
                PyObject *array = PyArray_NewFromDescr(&PyArray_Type, s.dtype,
                    s.shape.size(), s.shape.data(), nullptr, nullptr, 0, nullptr);
                if (!array) return nullptr;
                PyTuple_SET_ITEM(outputs.get(), i, array);
            }
            PyObject *array = PyTuple_GET_ITEM(outputs.get(), i);
            Py_INCREF(array);
            PyTuple_SET_ITEM(observed.owners, ni + i, array);
        }
        PyObject *workspace = args[2];
        if (workspace == Py_None) {
            npy_intp count = state->workspace_bytes / 4 + (state->workspace_bytes % 4 != 0);
            workspace = PyArray_SimpleNew(1, &count, NPY_FLOAT32);
            if (!workspace) return nullptr;
        } else Py_INCREF(workspace);
        PyTuple_SET_ITEM(observed.owners, ni + no, workspace);
        observed.entries.reserve(ni + no + 1);
        for (size_t i = 0; i < ni + no + 1; ++i)
            if (!capture_array(observed, PyTuple_GET_ITEM(observed.owners, i))) return nullptr;
        for (size_t i = 0; i < ni; ++i)
            if (!matches_spec(observed.entries[i], state->inputs[i], false)) return nullptr;
        for (size_t i = 0; i < no; ++i)
            if (!matches_spec(observed.entries[ni + i], state->outputs[i], true, state->strided_outputs)) return nullptr;
        auto &scratch = observed.entries.back();
        if (!PyArray_IS_C_CONTIGUOUS(scratch.array) || !(scratch.flags & NPY_ARRAY_WRITEABLE) ||
            PyDataType_FLAGCHK(scratch.dtype, NPY_ITEM_HASOBJECT) ||
            reinterpret_cast<uintptr_t>(scratch.data) % 4 || PyArray_NBYTES(scratch.array) < state->workspace_bytes) {
            PyErr_SetString(PyExc_ValueError, "workspace must be object-free, writable, contiguous, float-aligned and large enough");
            return nullptr;
        }
        std::vector<byte_span> spans(observed.entries.size());
        for (size_t i = 0; i < spans.size(); ++i)
            if (!buffer_span(observed.entries[i], spans[i])) return nullptr;
        for (size_t i = 0; i < ni; ++i) for (size_t j = 0; j < i; ++j) {
            if (!state->inputs[i].reference && !state->inputs[j].reference) continue;
            int overlap = exact_overlap(state, observed.entries[i], spans[i], observed.entries[j], spans[j]);
            if (overlap < 0) return nullptr;
            if (overlap) {
                PyErr_SetString(PyExc_ValueError, "reference buffers cannot alias other ABI input slots");
                return nullptr;
            }
        }
        for (size_t i = ni; i < ni + no; ++i) {
            for (size_t j = 0; j < i; ++j) {
                auto &a = observed.entries[i], &b = observed.entries[j];
                int overlap = exact_overlap(state, a, spans[i], b, spans[j]);
                if (overlap < 0) return nullptr;
                if (overlap && (j >= ni || !state->inplace || a.data != b.data ||
                    a.shape != b.shape || a.strides != b.strides || !PyArray_EquivTypes(a.dtype, b.dtype))) {
                    PyErr_SetString(PyExc_ValueError, "input/output overlap requires an identical view and a single pointwise output");
                    return nullptr;
                }
            }
        }
        for (size_t i = 0; i < ni + no; ++i) {
            int overlap = exact_overlap(state, scratch, spans.back(), observed.entries[i], spans[i]);
            if (overlap < 0) return nullptr;
            if (overlap) {
                PyErr_SetString(PyExc_ValueError, "workspace cannot alias tensor buffers");
                return nullptr;
            }
        }
        // Target requirements remain live. Recheck retained buffers after the
        // Python target callback and exact alias fallback before releasing GIL.
        owned_ref checked(PyObject_CallMethodNoArgs(args[3], state->check_name));
        if (!checked || PyErr_CheckSignals() < 0) return nullptr;
        owned_ref kernel(PyObject_GetAttr(args[3], state->kernel_name));
        owned_ref function(PyObject_GetAttr(args[3], state->function_name));
        owned_ref required(PyObject_GetAttr(args[3], state->workspace_name));
        if (!kernel || !function || !required) return nullptr;
        const auto bytes = PyLong_AsSsize_t(required.get());
        if (PyErr_Occurred()) return nullptr;
        if (kernel.get() != PyTuple_GET_ITEM(state->owners, 2) ||
            function.get() != PyTuple_GET_ITEM(state->owners, 1) || bytes != state->workspace_bytes) {
            PyErr_SetString(PyExc_ValueError, "native entry binding changed; create a new native entry");
            return nullptr;
        }
        for (const auto &e : observed.entries) if (!unchanged(e)) {
            PyErr_SetString(PyExc_ValueError, "buffer metadata changed during native entry preparation");
            return nullptr;
        }
        std::vector<void *> inputs(ni), destinations(no);
        std::vector<int64_t> strides;
        for (size_t i = 0; i < ni; ++i) {
            const auto &e = observed.entries[i];
            inputs[i] = e.data;
            for (auto stride : e.strides) strides.push_back(stride / PyArray_ITEMSIZE(e.array));
        }
        for (size_t i = 0; i < no; ++i) {
            const auto &e = observed.entries[ni + i];
            destinations[i] = e.data;
            if (state->strided_outputs)
                for (auto stride : e.strides) strides.push_back(stride / PyArray_ITEMSIZE(e.array));
        }
        int status;
        Py_BEGIN_ALLOW_THREADS
        status = state->function(inputs.data(), destinations.data(), strides.data(), scratch.data);
        Py_END_ALLOW_THREADS
        if (status) {
            PyErr_Format(PyExc_RuntimeError, "kernel returned status %d", status);
            return nullptr;
        }
        return outputs.release();
    } catch (const std::bad_alloc &) { return PyErr_NoMemory(); }
      catch (...) { PyErr_SetString(PyExc_RuntimeError, "native entry preparation failed"); return nullptr; }
}

static PyMethodDef ordinary_method = {"call_native", reinterpret_cast<PyCFunction>(ordinary_call), METH_FASTCALL,
    "Check current arrays, construct ABI descriptors and execute a synchronous kernel."};

static bool parse_specs(PyObject *records, std::vector<operand_spec> &specs, bool input) {
    if (!PyTuple_CheckExact(records)) {
        PyErr_SetString(PyExc_TypeError, "native operand specifications must be tuples");
        return false;
    }
    specs.reserve(PyTuple_GET_SIZE(records));
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(records); ++i) {
        PyObject *record = PyTuple_GET_ITEM(records, i);
        if (!PyTuple_CheckExact(record) ||
            (PyTuple_GET_SIZE(record) != (input ? 3 : 2) && !(input && PyTuple_GET_SIZE(record) == 5))) {
            PyErr_SetString(PyExc_TypeError, "invalid native operand specification");
            return false;
        }
        const int start = input ? 1 : 0;
        PyObject *dtype = PyTuple_GET_ITEM(record, start), *shape = PyTuple_GET_ITEM(record, start + 1);
        if (!PyArray_DescrCheck(dtype) || !PyTuple_CheckExact(shape) ||
            PyTuple_GET_SIZE(shape) > NPY_MAXDIMS || (input && !PyUnicode_CheckExact(PyTuple_GET_ITEM(record, 0)))) {
            PyErr_SetString(PyExc_TypeError, "invalid native dtype, shape or input name");
            return false;
        }
        specs.emplace_back();
        auto &s = specs.back();
        if (input && PyTuple_GET_SIZE(record) == 5) {
            PyObject *reference = PyTuple_GET_ITEM(record, 3), *writable = PyTuple_GET_ITEM(record, 4);
            if (!PyBool_Check(reference) || !PyBool_Check(writable) || reference != Py_True) {
                PyErr_SetString(PyExc_ValueError, "invalid native reference access flags");
                return false;
            }
            s.reference = true;
            s.writable = writable == Py_True;
        }
        s.dtype = reinterpret_cast<PyArray_Descr *>(dtype);
        Py_INCREF(dtype);
        if (input) { s.name = PyTuple_GET_ITEM(record, 0); Py_INCREF(s.name); }
        for (Py_ssize_t axis = 0; axis < PyTuple_GET_SIZE(shape); ++axis) {
            const auto extent = PyLong_AsSsize_t(PyTuple_GET_ITEM(shape, axis));
            if (PyErr_Occurred()) return false;
            if (extent < 0) { PyErr_SetString(PyExc_ValueError, "negative native shape"); return false; }
            s.shape.push_back(extent);
        }
    }
    return true;
}

static PyObject *make_entry(PyObject *, PyObject *args) {
    PyObject *function, *inputs, *outputs, *owners, *shares_memory;
    Py_ssize_t workspace;
    int inplace, strided = 0;
    if (!PyArg_ParseTuple(args, "OOOnpOO|p", &function, &inputs, &outputs, &workspace,
                          &inplace, &owners, &shares_memory, &strided)) return nullptr;
    if (workspace < 0 || !PyTuple_CheckExact(owners) || PyTuple_GET_SIZE(owners) != 3 || !PyCallable_Check(shares_memory)) {
        PyErr_SetString(PyExc_ValueError, "invalid native entry binding");
        return nullptr;
    }
    void *address = PyLong_AsVoidPtr(function);
    if (PyErr_Occurred()) return nullptr;
    if (!address) { PyErr_SetString(PyExc_ValueError, "null native kernel pointer"); return nullptr; }
    ordinary_state *state = nullptr;
    try {
        state = new ordinary_state;
        state->function = reinterpret_cast<aks_task_fn>(address);
        state->workspace_bytes = workspace;
        state->inplace = inplace;
        state->strided_outputs = strided;
        state->owners = owners; Py_INCREF(owners);
        state->shares_memory = shares_memory; Py_INCREF(shares_memory);
        state->check_name = PyUnicode_InternFromString("_check_target");
        state->kernel_name = PyUnicode_InternFromString("kernel");
        state->function_name = PyUnicode_InternFromString("_call");
        state->workspace_name = PyUnicode_InternFromString("workspace_bytes");
        if (!state->check_name || !state->kernel_name || !state->function_name || !state->workspace_name ||
            !parse_specs(inputs, state->inputs, true) || !parse_specs(outputs, state->outputs, false)) {
            delete state;
            return nullptr;
        }
        owned_ref capsule(PyCapsule_New(state, ordinary_name, destroy_ordinary));
        if (!capsule) { delete state; return nullptr; }
        return PyCFunction_NewEx(&ordinary_method, capsule.get(), nullptr);
    } catch (const std::bad_alloc &) { delete state; return PyErr_NoMemory(); }
      catch (...) { delete state; PyErr_SetString(PyExc_RuntimeError, "native entry binding failed"); return nullptr; }
}

enum replay_name {
    pool_name, borrow_name, return_name, locks_name, acquire_name, release_name,
    executables_name, check_target_name, target_name, metadata_name, entries_name, name_count
};

struct replay_names { PyObject *values[name_count]; };

static PyObject *call_no_args(PyObject *object, PyObject *name) {
    return PyObject_CallMethodNoArgs(object, name);
}

// Preserve the original failure while attempting every acquired-lock release
// and the pool return. A cleanup failure is propagated if no earlier error exists.
struct replay_error {
    PyObject *type = nullptr, *value = nullptr, *traceback = nullptr;
    void capture() {
        if (!PyErr_Occurred()) return;
        if (type) PyErr_Clear();
        else PyErr_Fetch(&type, &value, &traceback);
    }
    bool restore() {
        if (!type) return false;
        PyErr_Restore(type, value, traceback);
        type = value = traceback = nullptr;
        return true;
    }
};

static PyObject *replay_checked(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "checked replay requires a plan and policy");
        return nullptr;
    }
    const long policy = PyLong_AsLong(args[1]);
    if (PyErr_Occurred()) return nullptr;
    if (policy < 0 || policy > 2) {
        PyErr_SetString(PyExc_ValueError, "invalid checked replay policy");
        return nullptr;
    }
    auto names = static_cast<replay_names *>(PyModule_GetState(module));
    PyObject *plan = args[0];
    owned_ref pool(PyObject_GetAttr(plan, names->values[pool_name]));
    if (!pool) return nullptr;
    owned_ref borrowed(call_no_args(pool.get(), names->values[borrow_name]));
    if (!borrowed) return nullptr;
    owned_ref locks, executables, failure;
    Py_ssize_t acquired = 0;
    bool ready = false;
    do {
        locks.reset(PyObject_GetAttr(plan, names->values[locks_name]));
        if (!locks) break;
        if (!PyTuple_CheckExact(locks.get())) {
            PyErr_SetString(PyExc_TypeError, "prepared claim locks must be a tuple");
            break;
        }
        for (; acquired < PyTuple_GET_SIZE(locks.get());) {
            PyObject *lock = PyTuple_GET_ITEM(locks.get(), acquired);
            owned_ref result(PyObject_CallMethodOneArg(lock, names->values[acquire_name], Py_False));
            if (!result) break;
            int held = PyObject_IsTrue(result.get());
            if (held < 0) break;
            if (!held) {
                PyErr_SetString(PyExc_RuntimeError, "prepared call is already in use");
                break;
            }
            ++acquired;
        }
        if (PyErr_Occurred() || PyErr_CheckSignals() < 0) break;
        executables.reset(PyObject_GetAttr(plan, names->values[executables_name]));
        if (!executables) break;
        if (!PyTuple_CheckExact(executables.get())) {
            PyErr_SetString(PyExc_TypeError, "prepared executables must be a tuple");
            break;
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(executables.get()); ++i) {
            PyObject *executable = PyTuple_GET_ITEM(executables.get(), i);
            owned_ref target(PyObject_GetAttr(pool.get(), names->values[target_name]));
            if (!target) break;
            owned_ref result(PyObject_CallMethodOneArg(executable, names->values[check_target_name], target.get()));
            if (!result) break;
        }
        if (PyErr_Occurred()) break;
        owned_ref checked(call_no_args(plan, names->values[metadata_name]));
        if (!checked) break;
        owned_ref entries(PyObject_GetAttr(plan, names->values[entries_name]));
        if (!entries) break;
        if (!PyTuple_CheckExact(entries.get()) || PyTuple_GET_SIZE(entries.get()) != 3) {
            PyErr_SetString(PyExc_TypeError, "prepared native entries must be a three-item tuple");
            break;
        }
        failure.reset(PyObject_CallNoArgs(PyTuple_GET_ITEM(entries.get(), policy)));
        if (!failure) break;
        ready = true;
    } while (false);

    replay_error error;
    error.capture();
    while (acquired > 0) {
        --acquired;
        owned_ref released(call_no_args(PyTuple_GET_ITEM(locks.get(), acquired), names->values[release_name]));
        if (!released) error.capture();
    }
    owned_ref returned(call_no_args(pool.get(), names->values[return_name]));
    if (!returned) error.capture();
    if (error.restore()) return nullptr;
    if (!ready) {
        PyErr_SetString(PyExc_RuntimeError, "checked replay failed without an exception");
        return nullptr;
    }
    return failure.release();
}

static PyMethodDef methods[] = {
    {"query_vector_lengths", query_vector_lengths, METH_NOARGS, "Read current-thread SVE/SME vector lengths."},
    {"make_serial_dispatch", make_serial_dispatch, METH_VARARGS, "Bind an internal serial kernel entry point."},
    {"make_entry", make_entry, METH_VARARGS, "Bind a checked ordinary synchronous kernel entry."},
    {"make_guard", make_guard, METH_O, "Retain exact ndarray metadata for checked replay."},
    {"make_dispatch", make_dispatch, METH_VARARGS, "Bind an internal native pool entry point."},
    {"dispatch_layout", dispatch_layout, METH_NOARGS, "Report native descriptor sizes and offsets."},
    {"replay_checked", reinterpret_cast<PyCFunction>(replay_checked), METH_FASTCALL,
        "Execute the existing borrowed, claimed, validated replay scope in one compiled entry."},
    {nullptr, nullptr, 0, nullptr}
};
static int module_traverse(PyObject *module, visitproc visit, void *arg) {
    auto names = static_cast<replay_names *>(PyModule_GetState(module));
    if (names) for (auto value : names->values) Py_VISIT(value);
    return 0;
}

static int module_clear(PyObject *module) {
    auto names = static_cast<replay_names *>(PyModule_GetState(module));
    if (names) for (auto &value : names->values) Py_CLEAR(value);
    return 0;
}

static void module_free(void *module) { module_clear(static_cast<PyObject *>(module)); }

static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_aks_buffer_guard", nullptr,
    sizeof(replay_names), methods, nullptr, module_traverse, module_clear, module_free};

PyMODINIT_FUNC PyInit__aks_buffer_guard() {
    if (_import_array() < 0) return nullptr;
    owned_ref result(PyModule_Create(&module));
    if (!result) return nullptr;
    auto names = static_cast<replay_names *>(PyModule_GetState(result.get()));
    const char *labels[name_count] = {"_pool", "_acquire_borrow", "_release_borrow", "_claim_locks",
        "acquire", "release", "_executables", "_check_target", "target", "_validate_metadata", "_native_dispatch"};
    for (int i = 0; i < name_count; ++i) {
        names->values[i] = PyUnicode_InternFromString(labels[i]);
        if (!names->values[i]) return nullptr;
    }
    return result.release();
}
