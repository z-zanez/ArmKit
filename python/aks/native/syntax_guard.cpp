#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

struct ref {
    PyObject *value = nullptr;
    explicit ref(PyObject *value = nullptr): value(value) {}
    ref(const ref &) = delete;
    ref &operator=(const ref &) = delete;
    ref(ref &&other) noexcept: value(std::exchange(other.value, nullptr)) {}
    ~ref() { Py_XDECREF(value); }
};

struct field {
    PyObject *key, *previous, *type;
    uintptr_t address;
    bool container;
};

struct record {
    PyObject *type, *fields;
    std::vector<field> entries;
    uint64_t checked_version = 0;
};

struct recipe {
    ref owners, fields_name, dict_name, module_name, ast_name, get_name, missing;
    std::vector<record> records;
    explicit recipe(PyObject *records): owners(Py_NewRef(records)),
        fields_name(PyUnicode_InternFromString("_fields")),
        dict_name(PyUnicode_InternFromString("__dict__")),
        module_name(PyUnicode_InternFromString("__module__")),
        ast_name(PyUnicode_InternFromString("ast")),
        get_name(PyUnicode_InternFromString("get")), missing(PyObject_CallNoArgs((PyObject *)&PyBaseObject_Type)) {}
};

static constexpr const char *capsule_name = "aks.syntax_guard.v1";

static void destroy(PyObject *capsule) {
    delete static_cast<recipe *>(PyCapsule_GetPointer(capsule, capsule_name));
}

static PyObject *match(PyObject *capsule, PyObject *root) {
    auto state = static_cast<recipe *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!state) return nullptr;
    try {
        // Traversal scratch is invocation-local; reuse capacity across nodes.
        std::vector<ref> pending, children;
        pending.emplace_back(Py_NewRef(root));
        for (auto &r: state->records) {
            if (pending.empty()) Py_RETURN_FALSE;
            ref node(std::move(pending.back()));
            pending.pop_back();
            if ((PyObject *)Py_TYPE(node.value) != r.type) Py_RETURN_FALSE;
            ref values;
            if (r.fields == Py_None) {
                values.value = Py_NewRef(node.value);
            } else {
                ref module(PyObject_GetAttr(r.type, state->module_name.value));
                if (!module.value) return nullptr;
                int different = PyObject_RichCompareBool(module.value, state->ast_name.value, Py_NE);
                if (different < 0) return nullptr;
                if (different) Py_RETURN_FALSE;
                ref fields(PyObject_GetAttr(node.value, state->fields_name.value));
                if (!fields.value) return nullptr;
                if (fields.value != r.fields) Py_RETURN_FALSE;
                values.value = PyObject_GetAttr(node.value, state->dict_name.value);
                if (!values.value) {
                    // Match vars(), including its missing-__dict__ diagnostic.
                    if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                        PyErr_Clear();
                        PyErr_SetString(PyExc_TypeError, "vars() argument must have __dict__ attribute");
                    }
                    return nullptr;
                }
                int contains = PySequence_Contains(values.value, state->fields_name.value);
                if (contains < 0) return nullptr;
                if (contains) Py_RETURN_FALSE;
            }
            Py_ssize_t size = PyObject_Size(values.value);
            if (size < 0) return nullptr;
            if (size != static_cast<Py_ssize_t>(r.entries.size())) Py_RETURN_FALSE;
            children.clear();
            // On CPython versions with a process-wide dict mutation tag, an
            // unchanged node dictionary only needs its child containers visited.
            uint64_t version = 0;
#if PY_VERSION_HEX >= 0x03080000 && PY_VERSION_HEX < 0x030D0000 && !defined(Py_LIMITED_API)
            if (PyDict_CheckExact(values.value))
                version = reinterpret_cast<PyDictObject *>(values.value)->ma_version_tag;
#endif
            for (const auto &f: r.entries) {
                if (version && version == r.checked_version && !f.container) continue;
                ref value;
                if (r.fields == Py_None) {
                    value.value = PyObject_GetItem(values.value, f.key);
                } else if (PyDict_CheckExact(values.value)) {
                    PyObject *found = PyDict_GetItemWithError(values.value, f.key);
                    if (!found && PyErr_Occurred()) return nullptr;
                    value.value = Py_NewRef(found ? found : state->missing.value);
                } else {
                    ref get(PyObject_GetAttr(values.value, state->get_name.value));
                    if (!get.value) return nullptr;
                    value.value = PyObject_CallFunctionObjArgs(get.value, f.key, state->missing.value, nullptr);
                }
                if (!value.value) return nullptr;
                if (f.container) {
                    if ((PyObject *)Py_TYPE(value.value) != f.type ||
                        reinterpret_cast<uintptr_t>(value.value) != f.address) Py_RETURN_FALSE;
                    children.push_back(std::move(value));
                } else if (value.value != f.previous) {
                    Py_RETURN_FALSE;
                }
            }
            r.checked_version = version;
            for (auto i = children.rbegin(); i != children.rend(); ++i)
                pending.push_back(std::move(*i));
        }
        return PyBool_FromLong(pending.empty());
    } catch (const std::bad_alloc &) {
        return PyErr_NoMemory();
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "syntax guard execution failed");
        return nullptr;
    }
}

static PyMethodDef match_method = {"matches", match, METH_O, "Check live syntax against an immutable recipe."};

static PyObject *make_guard(PyObject *, PyObject *input) {
    ref owners(PySequence_Tuple(input));
    if (!owners.value) return nullptr;
    recipe *state = nullptr;
    try {
        state = new recipe(owners.value);
        if (PyErr_Occurred()) { delete state; return nullptr; }
        Py_ssize_t remaining = 1;
        for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(owners.value); ++i) {
            PyObject *row = PyTuple_GET_ITEM(owners.value, i);
            if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3 || remaining-- <= 0)
                throw 1;
            PyObject *cls=PyTuple_GET_ITEM(row,0), *fields=PyTuple_GET_ITEM(row,1), *entries=PyTuple_GET_ITEM(row,2);
            if (!PyType_Check(cls) || (fields != Py_None && !PyTuple_CheckExact(fields)) ||
                !PyTuple_CheckExact(entries) || (fields == Py_None && cls != (PyObject *)&PyList_Type)) throw 1;
            record r{cls, fields, {}};
            for (Py_ssize_t j=0; j<PyTuple_GET_SIZE(entries); ++j) {
                PyObject *entry=PyTuple_GET_ITEM(entries,j);
                if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry)!=3) throw 1;
                PyObject *key=PyTuple_GET_ITEM(entry,0), *container=PyTuple_GET_ITEM(entry,1), *previous=PyTuple_GET_ITEM(entry,2);
                if (!PyBool_Check(container) || !(PyUnicode_CheckExact(key) || PyLong_CheckExact(key))) throw 1;
                field f{key, previous, nullptr, 0, container==Py_True};
                if (f.container) {
                    if (!PyTuple_CheckExact(previous) || PyTuple_GET_SIZE(previous)!=2 ||
                        !PyType_Check(PyTuple_GET_ITEM(previous,0))) throw 1;
                    f.type=PyTuple_GET_ITEM(previous,0);
                    f.address=PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(previous,1));
                    if (PyErr_Occurred()) { delete state; return nullptr; }
                    ++remaining;
                }
                r.entries.push_back(f);
            }
            state->records.push_back(std::move(r));
        }
        if (remaining) throw 1;
        ref capsule(PyCapsule_New(state, capsule_name, destroy));
        if (!capsule.value) { delete state; return nullptr; }
        state=nullptr;
        return PyCFunction_New(&match_method,capsule.value);
    } catch (const std::bad_alloc &) {
        delete state;
        return PyErr_NoMemory();
    } catch (...) {
        delete state;
        PyErr_SetString(PyExc_ValueError, "invalid syntax guard recipe");
        return nullptr;
    }
}

static PyMethodDef methods[] = {{"make_guard", make_guard, METH_O, "Build checked syntax recipe."}, {nullptr,nullptr,0,nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_aks_syntax_guard", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__aks_syntax_guard() { return PyModule_Create(&module); }
