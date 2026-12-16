#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include "dlpack.h"

// The producer owns its allocation; this object owns the consumed lifetime token.
struct Tensor {
    PyObject_HEAD
    void* managed;
    bool versioned;
    bool readonly;
    bool copied;
    Py_buffer buffer;
    bool has_buffer;
    void* allocation;
    void* data;
    DLDataType dtype;
    int ndim;
    int64_t shape[64];
    int64_t strides[64];
    Py_ssize_t bytes;
};
static PyTypeObject tensor_type = {PyVarObject_HEAD_INIT(nullptr, 0)};
static char empty_storage;

static void release(Tensor* self) {
    PyObject *error_type, *error_value, *error_traceback;
    PyErr_Fetch(&error_type, &error_value, &error_traceback);
    if (self->managed) {
        if (self->versioned) {
            auto* p = static_cast<DLManagedTensorVersioned*>(self->managed);
            if (p->deleter) p->deleter(p);
        } else {
            auto* p = static_cast<DLManagedTensor*>(self->managed);
            if (p->deleter) p->deleter(p);
        }
    }
    if (self->has_buffer) PyBuffer_Release(&self->buffer);
    PyMem_Free(self->allocation);
    if (PyErr_Occurred()) PyErr_WriteUnraisable(reinterpret_cast<PyObject*>(self));
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
    PyErr_Restore(error_type, error_value, error_traceback);
}

static bool fail(const char* message) {
    PyErr_SetString(PyExc_BufferError, message);
    return false;
}

static bool validate(Tensor* self, const DLTensor& t) {
    if (t.device.device_type != kDLCPU || t.device.device_id != 0)
        return fail("DLPack requires CPU device (1, 0)");
    if (t.ndim < 0 || t.ndim > 64 || (t.ndim && !t.shape))
        return fail("invalid DLPack rank or missing shape (maximum rank 64)");
    const auto d = t.dtype;
    bool supported = d.lanes == 1 && (
        ((d.code == kDLInt || d.code == kDLUInt) &&
         (d.bits == 8 || d.bits == 16 || d.bits == 32 || d.bits == 64)) ||
        (d.code == kDLFloat && (d.bits == 16 || d.bits == 32 || d.bits == 64)) ||
        (d.code == kDLBfloat && d.bits == 16) || (d.code == kDLBool && d.bits == 8) ||
        (d.code == kDLComplex && (d.bits == 64 || d.bits == 128)));
    if (!supported) return fail("unsupported DLPack dtype or vector lanes");
    self->dtype = d;
    self->ndim = t.ndim;
    bool empty = false;
    for (int i = 0; i < t.ndim; ++i) {
        if (t.shape[i] < 0) return fail("negative DLPack extent");
        self->shape[i] = t.shape[i];
        empty |= t.shape[i] == 0;
    }
    const int item = d.bits / 8;
    const auto limit = std::numeric_limits<Py_ssize_t>::max();
    __int128 size = item, compact = 1, low = 0, high = 0;
    for (int i = t.ndim - 1; i >= 0; --i) {
        if (compact > limit) return fail("DLPack compact strides overflow");
        self->strides[i] = t.strides ? t.strides[i] : static_cast<int64_t>(compact);
        __int128 stride_bytes = static_cast<__int128>(self->strides[i]) * item;
        if (stride_bytes > limit || stride_bytes < -limit)
            return fail("DLPack byte strides overflow");
        if (!empty) {
            size *= t.shape[i];
            if (size > limit) return fail("DLPack logical size overflow");
            __int128 delta = stride_bytes * (t.shape[i] - 1);
            if (delta < 0) low += delta; else high += delta;
            if (low < -limit || high > limit || high - low + item > limit)
                return fail("DLPack address span overflow");
        }
        compact *= t.shape[i] ? t.shape[i] : 1;
        if (compact > limit) return fail("DLPack compact size overflow");
    }
    __int128 pointer = reinterpret_cast<uintptr_t>(t.data);
    pointer += t.byte_offset;
    const auto address_max = std::numeric_limits<uintptr_t>::max();
    if (pointer > address_max || (!empty && (!t.data || pointer + low <= 0 ||
        pointer + high + item - 1 > address_max))) return fail("invalid DLPack data address");
    self->data = empty && !pointer ? &empty_storage : reinterpret_cast<void*>(static_cast<uintptr_t>(pointer));
    self->bytes = empty ? 0 : static_cast<Py_ssize_t>(size);
    return true;
}

static PyObject* consume(PyObject*, PyObject* capsule) {
    bool versioned = PyCapsule_IsValid(capsule, "dltensor_versioned");
    if (!versioned && !PyCapsule_IsValid(capsule, "dltensor")) {
        PyErr_SetString(PyExc_ValueError, "expected an unconsumed DLPack capsule");
        return nullptr;
    }
    auto* self = PyObject_New(Tensor, &tensor_type);
    if (!self) return nullptr;
    std::memset(reinterpret_cast<char*>(self) + sizeof(PyObject), 0, sizeof(Tensor) - sizeof(PyObject));
    void* managed = PyCapsule_GetPointer(capsule, versioned ? "dltensor_versioned" : "dltensor");
    if (PyCapsule_SetName(capsule, versioned ? "used_dltensor_versioned" : "used_dltensor")) {
        Py_DECREF(self);
        return nullptr;
    }
    self->managed = managed;
    self->versioned = versioned;
    const DLTensor* tensor;
    if (versioned) {
        auto* p = static_cast<DLManagedTensorVersioned*>(managed);
        // Only the stable prefix (through deleter) is read on major mismatch.
        if (p->version.major != 1) {
            fail("unsupported DLPack major version");
            Py_DECREF(self);
            return nullptr;
        }
        if (p->flags & ~(DLPACK_FLAG_BITMASK_READ_ONLY | DLPACK_FLAG_BITMASK_IS_COPIED)) {
            fail("unsupported DLPack flags");
            Py_DECREF(self);
            return nullptr;
        }
        self->readonly = p->flags & DLPACK_FLAG_BITMASK_READ_ONLY;
        self->copied = p->flags & DLPACK_FLAG_BITMASK_IS_COPIED;
        tensor = &p->dl_tensor;
    } else tensor = &static_cast<DLManagedTensor*>(managed)->dl_tensor;
    if (!validate(self, *tensor)) { Py_DECREF(self); return nullptr; }
    return reinterpret_cast<PyObject*>(self);
}

static PyObject* from_buffer(PyObject*, PyObject* object) {
    auto* self = PyObject_New(Tensor, &tensor_type);
    if (!self) return nullptr;
    std::memset(reinterpret_cast<char*>(self) + sizeof(PyObject), 0, sizeof(Tensor) - sizeof(PyObject));
    if (PyObject_GetBuffer(object, &self->buffer, PyBUF_STRIDES | PyBUF_FORMAT)) {
        Py_DECREF(self); return nullptr;
    }
    self->has_buffer = true;
    const auto& b = self->buffer;
    if (b.suboffsets || b.ndim < 0 || b.ndim > 64 || !b.format || !b.itemsize) {
        fail("unsupported indirect buffer or rank"); Py_DECREF(self); return nullptr;
    }
    const char* f = b.format;
    if (*f == '@' || *f == '=') ++f;
    uint8_t code = 255;
    if (!std::strcmp(f, "?")) code = kDLBool;
    else if (std::strchr("bhilqn", *f) && *f && !f[1]) code = kDLInt;
    else if (std::strchr("BHILQN", *f) && *f && !f[1]) code = kDLUInt;
    else if (std::strchr("efd", *f) && *f && !f[1]) code = kDLFloat;
    else if (!std::strcmp(f, "Zf") || !std::strcmp(f, "Zd")) code = kDLComplex;
    if (code == 255 || b.itemsize > 16) {
        fail("buffer requires a supported native-endian scalar format"); Py_DECREF(self); return nullptr;
    }
    int64_t shape[64], strides[64];
    for (int i = 0; i < b.ndim; ++i) {
        if (!b.shape || !b.strides || b.strides[i] % b.itemsize) {
            fail("buffer strides must be whole elements"); Py_DECREF(self); return nullptr;
        }
        shape[i] = b.shape[i]; strides[i] = b.strides[i] / b.itemsize;
    }
    self->readonly = b.readonly;
    DLTensor t{b.buf, {kDLCPU, 0}, b.ndim, {code, static_cast<uint8_t>(b.itemsize * 8), 1}, shape, strides, 0};
    if (!validate(self, t)) { Py_DECREF(self); return nullptr; }
    return reinterpret_cast<PyObject*>(self);
}

static PyObject* from_bfloat_buffer(PyObject* module, PyObject* object) {
    auto* result = from_buffer(module, object);
    if (!result) return nullptr;
    auto* tensor = reinterpret_cast<Tensor*>(result);
    if (tensor->dtype.code != kDLUInt || tensor->dtype.bits != 16) {
        fail("BF16 backing view must contain native uint16 elements");
        Py_DECREF(result); return nullptr;
    }
    tensor->dtype.code = kDLBfloat;
    return result;
}

static PyObject* metadata(Tensor* self, PyObject*) {
    PyObject* shape = PyTuple_New(self->ndim);
    PyObject* strides = PyTuple_New(self->ndim);
    if (!shape || !strides) { Py_XDECREF(shape); Py_XDECREF(strides); return nullptr; }
    for (int i = 0; i < self->ndim; ++i) {
        auto* s = PyLong_FromLongLong(self->shape[i]);
        auto* t = PyLong_FromLongLong(self->strides[i]);
        if (!s || !t) { Py_XDECREF(s); Py_XDECREF(t); Py_DECREF(shape); Py_DECREF(strides); return nullptr; }
        PyTuple_SET_ITEM(shape, i, s); PyTuple_SET_ITEM(strides, i, t);
    }
    return Py_BuildValue("{s:N,s:N,s:(iii),s:K,s:O,s:O,s:n}", "shape", shape, "strides", strides,
        "dtype", self->dtype.code, self->dtype.bits, self->dtype.lanes,
        "pointer", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(self->data)),
        "readonly", self->readonly ? Py_True : Py_False, "copied", self->copied ? Py_True : Py_False,
        "nbytes", self->bytes);
}

static PyObject* copy_tensor(Tensor* self, PyObject*) {
    auto* result = PyObject_New(Tensor, &tensor_type);
    if (!result) return nullptr;
    std::memset(reinterpret_cast<char*>(result) + sizeof(PyObject), 0, sizeof(Tensor) - sizeof(PyObject));
    result->dtype = self->dtype; result->ndim = self->ndim;
    result->bytes = self->bytes; result->copied = true;
    result->allocation = PyMem_Malloc(self->bytes ? self->bytes : 1);
    if (!result->allocation) { Py_DECREF(result); return PyErr_NoMemory(); }
    result->data = result->allocation;
    int64_t step = 1;
    for (int i = self->ndim - 1; i >= 0; --i) {
        result->shape[i] = self->shape[i]; result->strides[i] = step;
        step *= self->shape[i] ? self->shape[i] : 1;
    }
    const int item = self->dtype.bits / 8;
    for (Py_ssize_t index = 0; index < self->bytes / item; ++index) {
        Py_ssize_t remaining = index;
        int64_t offset = 0;
        for (int i = self->ndim - 1; i >= 0; --i) {
            offset += (remaining % self->shape[i]) * self->strides[i];
            remaining /= self->shape[i];
        }
        std::memcpy(static_cast<char*>(result->data) + index * item,
                    static_cast<char*>(self->data) + offset * item, item);
    }
    return reinterpret_cast<PyObject*>(result);
}

template<class T> static void exported_delete(T* tensor) {
    // Foreign consumers may release on a non-Python thread or after shutdown.
    if (!Py_IsInitialized()) return;
    PyGILState_STATE gil = PyGILState_Ensure();
    Py_DECREF(static_cast<PyObject*>(tensor->manager_ctx));
    delete tensor;
    PyGILState_Release(gil);
}

static void capsule_delete(PyObject* capsule) {
    if (PyCapsule_IsValid(capsule, "dltensor_versioned")) {
        auto* p = static_cast<DLManagedTensorVersioned*>(PyCapsule_GetPointer(capsule, "dltensor_versioned"));
        p->deleter(p);
    } else if (PyCapsule_IsValid(capsule, "dltensor")) {
        auto* p = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
        p->deleter(p);
    }
}

static PyObject* export_tensor(Tensor* self, PyObject* args) {
    int versioned, copied;
    if (!PyArg_ParseTuple(args, "pp", &versioned, &copied)) return nullptr;
    if (self->readonly && !versioned) {
        fail("legacy DLPack cannot represent readonly storage; request version 1 or copy=True");
        return nullptr;
    }
    DLTensor view{self->bytes ? self->data : nullptr, {kDLCPU, 0}, self->ndim,
        self->dtype, self->shape, self->strides, 0};
    Py_INCREF(self);
    PyObject* result = nullptr;
    if (versioned) {
        auto* p = new (std::nothrow) DLManagedTensorVersioned{};
        if (!p) { Py_DECREF(self); return PyErr_NoMemory(); }
        p->version = {1, 0}; p->manager_ctx = self; p->deleter = exported_delete<DLManagedTensorVersioned>;
        p->flags = (self->readonly ? DLPACK_FLAG_BITMASK_READ_ONLY : 0) |
                   (copied ? DLPACK_FLAG_BITMASK_IS_COPIED : 0);
        p->dl_tensor = view;
        result = PyCapsule_New(p, "dltensor_versioned", capsule_delete);
        if (!result) p->deleter(p);
    } else {
        auto* p = new (std::nothrow) DLManagedTensor{};
        if (!p) { Py_DECREF(self); return PyErr_NoMemory(); }
        p->dl_tensor = view; p->manager_ctx = self; p->deleter = exported_delete<DLManagedTensor>;
        result = PyCapsule_New(p, "dltensor", capsule_delete);
        if (!result) p->deleter(p);
    }
    return result;
}

static PyMethodDef tensor_methods[] = {
    {"metadata", reinterpret_cast<PyCFunction>(metadata), METH_NOARGS, nullptr},
    {"copy", reinterpret_cast<PyCFunction>(copy_tensor), METH_NOARGS, nullptr},
    {"export", reinterpret_cast<PyCFunction>(export_tensor), METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};
static PyMethodDef methods[] = {
    {"consume", consume, METH_O, nullptr}, {"from_buffer", from_buffer, METH_O, nullptr},
    {"from_bfloat_buffer", from_bfloat_buffer, METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_aks_dlpack", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__aks_dlpack() {
    tensor_type.tp_name = "_aks_dlpack.Tensor";
    tensor_type.tp_basicsize = sizeof(Tensor);
    tensor_type.tp_flags = Py_TPFLAGS_DEFAULT;
    tensor_type.tp_dealloc = reinterpret_cast<destructor>(release);
    tensor_type.tp_methods = tensor_methods;
    if (PyType_Ready(&tensor_type)) return nullptr;
    return PyModule_Create(&module);
}
