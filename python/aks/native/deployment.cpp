#include "deployment_internal.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <openssl/evp.h>
#include <stdexcept>
#include <string>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using I = int64_t;
using V = std::vector<I>;
using Wide = __int128;
struct Error: std::runtime_error {
    int code;
    Error(int code, const std::string &text): std::runtime_error(text), code(code) {}
};
static void require(bool condition, const char *text, int code=AKS_NATIVE_INVALID) {
    if (!condition) throw Error(code, text);
}
static I narrow(Wide value) {
    require(value >= std::numeric_limits<I>::min() && value <= std::numeric_limits<I>::max(),
            "address/stride overflow");
    return static_cast<I>(value);
}
static uint32_t itemsize(uint32_t type) {
    switch (type) {
        case AKS_F64: return 8;
        case AKS_F32: case AKS_I32: return 4;
        case AKS_F16: case AKS_BF16: return 2;
        case AKS_I8: case AKS_U8: case AKS_BOOL: return 1;
        default: throw Error(AKS_NATIVE_INVALID, "unsupported dtype");
    }
}
static void message(char *output, size_t capacity, const char *text) {
    if (output && capacity) std::snprintf(output, capacity, "%s", text);
}
template<class F> static int checked(char *error, size_t capacity, F action) {
    message(error, capacity, "");
    try { action(); return AKS_NATIVE_OK; }
    catch (const Error &e) { message(error, capacity, e.what()); return e.code; }
    catch (const std::exception &e) { message(error, capacity, e.what()); return AKS_NATIVE_INTERNAL; }
    catch (...) { message(error, capacity, "unknown native failure"); return AKS_NATIVE_INTERNAL; }
}
static std::string file_path(const std::string &root, const char *relative) {
    require(relative && *relative, "empty artifact path", AKS_NATIVE_IO);
    std::string result=root, path=relative;
    size_t start=0;
    while (start < path.size()) {
        size_t end=path.find('/', start);
        if (end == std::string::npos) end=path.size();
        auto part=path.substr(start,end-start);
        require(!part.empty() && part!="." && part!=".." && part.find_first_of("\\:")==std::string::npos,
                "invalid artifact path", AKS_NATIVE_IO);
        result += "/"+part;
        struct stat st{};
        require(lstat(result.c_str(), &st)==0 && !S_ISLNK(st.st_mode), "missing or linked artifact", AKS_NATIVE_IO);
        require(end==path.size() ? S_ISREG(st.st_mode) : S_ISDIR(st.st_mode), "invalid artifact kind", AKS_NATIVE_IO);
        start=end+1;
    }
    require(path.back()!='/', "trailing artifact separator", AKS_NATIVE_IO);
    return result;
}
static void check_hash(const std::string &path, const char *expected) {
    require(expected && std::strlen(expected)==64, "invalid expected digest", AKS_NATIVE_IO);
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream), "cannot read artifact", AKS_NATIVE_IO);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(hash && EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr)==1, "digest initialization failed", AKS_NATIVE_IO);
    char buffer[65536];
    while (stream) {
        stream.read(buffer,sizeof(buffer));
        auto count=stream.gcount();
        if (count) require(EVP_DigestUpdate(hash.get(),buffer,static_cast<size_t>(count))==1, "digest update failed", AKS_NATIVE_IO);
    }
    require(stream.eof() && !stream.bad(), "artifact read failed", AKS_NATIVE_IO);
    unsigned char bytes[EVP_MAX_MD_SIZE]; unsigned count=0;
    require(EVP_DigestFinal_ex(hash.get(),bytes,&count)==1 && count==32, "digest finalization failed", AKS_NATIVE_IO);
    char actual[65];
    for (unsigned i=0;i<32;++i) std::snprintf(actual+2*i,3,"%02x",bytes[i]);
    require(std::strcmp(actual,expected)==0, "artifact hash mismatch", AKS_NATIVE_IO);
}
static void check_target(const aks_deployment_spec &s, bool caller) {
#ifdef __aarch64__
    require(s.machine==183, "wrong export architecture", AKS_NATIVE_TARGET);
    static const unsigned long caps = getauxval(16), caps2 = getauxval(26);
    require((caps&s.hwcap)==s.hwcap && (caps2&s.hwcap2)==s.hwcap2,
            "missing target capabilities", AKS_NATIVE_TARGET);
    if (caller) {
        // The deployment ABI enters in non-streaming mode. VL and SVL
        // belong to the calling thread and can change after preparation.
        if (s.sve_bytes) {
            require(caps & (1UL << 22), "missing SVE", AKS_NATIVE_TARGET);
            register unsigned long length asm("x0");
            asm volatile(".inst 0x04bf5020" : "=r"(length)); // rdvl x0, #1
            require(length==s.sve_bytes, "caller vector length differs from export", AKS_NATIVE_TARGET);
        }
        if (s.sme_bytes) {
            require(caps2 & (1UL << 23), "missing SME", AKS_NATIVE_TARGET);
            register unsigned long length asm("x0");
            asm volatile(".inst 0x04bf5820" : "=r"(length)); // rdsvl x0, #1
            require(length==s.sme_bytes, "caller vector length differs from export", AKS_NATIVE_TARGET);
        }
    }
#else
    require(s.machine==62 && !s.hwcap && !s.hwcap2 && !s.sve_bytes && !s.sme_bytes,
            "Arm export requires AArch64 host", AKS_NATIVE_TARGET);
#endif
}
template<class T> static T symbol(void *handle, const char *name) {
    dlerror(); void *value=dlsym(handle,name); const char *error=dlerror();
    if (error || !value) throw Error(AKS_NATIVE_IO,std::string("missing symbol: ")+name);
    return reinterpret_cast<T>(value);
}
struct NativePoolView {
    aks_native_operator *owner;
    aks_pool *pool;
    uint32_t workers;
};
struct aks_native_operator {
    const aks_deployment_spec *spec=nullptr;
    bool host_team=false;
    pid_t pid=getpid();
    std::mutex mutex;
    std::mutex references_mutex, submission_mutex, activity_mutex;
    size_t bindings=0;
    size_t attachments=0;
    const void *active=nullptr;
    aks_native_pool_interface shared{};
    std::vector<void*> libraries;
    std::vector<aks_task_fn> functions;
    using Resolver = aks_task_fn (*)(const int64_t *, uint64_t);
    std::vector<Resolver> resolvers;
    aks_pool *pool=nullptr;
    void *pool_library=nullptr;
    uint32_t pool_sve_bytes=0,pool_sme_bytes=0;
    std::vector<std::unique_ptr<NativePoolView>> pool_views;
    decltype(&aks_pool_run_stages) run=nullptr;
    decltype(&aks_pool_cancel) cancel=nullptr;
    decltype(&aks_pool_destroy) destroy=nullptr;
    int (*run_sequence)(aks_pool *,aks_graph_sequence *,aks_pool_result *)=nullptr;
    ~aks_native_operator() {
        if (shared.context && pid==getpid()) shared.release(shared.context);
        if (pid==getpid()) for (auto &view:pool_views) destroy(view->pool);
        if (pool && pid==getpid()) destroy(pool);
        for (auto it=libraries.rbegin();it!=libraries.rend();++it) dlclose(*it);
    }
    void *load(const std::string &path) {
        void *handle=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
        if (!handle) throw Error(AKS_NATIVE_IO,std::string("cannot load artifact: ")+dlerror());
        try { libraries.push_back(handle); } catch (...) { dlclose(handle); throw; }
        return handle;
    }
};
static bool compatible_shared_pool_header(const char *provided, const char *required) {
    if (std::strcmp(provided, required) == 0) return true;
    // New ABI-1 providers retain all predecessor task and state layouts.
    return std::strcmp(provided, "efd06826bbc424806bb20a5fd176ae7f87a479139a1950f753b369526678f101") == 0 &&
           std::strcmp(required, "c701acb17ed2dd3c7c42d01f793b603db23db1dc7a8a2a07cfbc49248614c705") == 0;
}
static const char *pool_header(const aks_deployment_spec &s) {
    for (uint32_t i=0;i<s.files;++i)
        if (std::strcmp(s.file_specs[i].path,"include/aks/pool.h")==0) return s.file_specs[i].sha256;
    throw Error(AKS_NATIVE_INVALID,"missing pool header identity");
}
static int describe_requirements(const aks_deployment_spec &s,aks_execution_requirements *out,
                                 bool include_pool=true) {
    if (out) *out={};
    return checked(nullptr,0,[&] {
        require(out,"missing execution requirements output");
        *out={AKS_EXECUTION_REQUIREMENTS_ABI,sizeof(*out),s.machine,s.contract.workers,
              s.sve_bytes,s.sme_bytes,s.hwcap,s.hwcap2,{},{}};
        if (s.contract.workers && include_pool) {
            require(s.pool_file>=0 && static_cast<uint32_t>(s.pool_file)<s.files,"missing pool runtime");
            std::memcpy(out->header_sha256,pool_header(s),65);
            std::memcpy(out->runtime_sha256,s.file_specs[s.pool_file].sha256,65);
        }
    });
}
static void check_execution_state(const aks_deployment_spec &s,const aks_execution_requirements &r) {
    require(r.abi==AKS_EXECUTION_REQUIREMENTS_ABI && r.size==sizeof(r) &&
            s.contract.workers && r.workers==s.contract.workers && r.machine==s.machine,
            "incompatible execution requirements");
    require((r.hwcap&s.hwcap)==s.hwcap && (r.hwcap2&s.hwcap2)==s.hwcap2 &&
            (!s.sve_bytes || r.sve_bytes==s.sve_bytes) && (!s.sme_bytes || r.sme_bytes==s.sme_bytes),
            "execution requirements weaken the export",AKS_NATIVE_TARGET);
    for (auto length:{r.sve_bytes,r.sme_bytes})
        require(!length || (length>=16 && length<=256 && length%16==0),"invalid execution vector length");
    require((!r.sve_bytes || (r.hwcap&(uint64_t(1)<<22))) &&
            (!r.sme_bytes || (r.hwcap2&(uint64_t(1)<<23))),"vector state without hardware capability");
    require(r.header_sha256[64]==0 && r.runtime_sha256[64]==0 &&
            !std::strcmp(r.header_sha256,pool_header(s)) && s.pool_file>=0 &&
            static_cast<uint32_t>(s.pool_file)<s.files &&
            !std::strcmp(r.runtime_sha256,s.file_specs[s.pool_file].sha256),"execution runtime identity mismatch");
    auto required=s; required.hwcap=r.hwcap; required.hwcap2=r.hwcap2;
    required.sve_bytes=r.sve_bytes; required.sme_bytes=r.sme_bytes;
    check_target(required,false);
}
static int retain_pool(void *context) {
    return checked(nullptr,0,[&] {
        auto *e=static_cast<aks_native_operator*>(context);
        require(e && e->pid==getpid(),"pool inherited across fork",AKS_NATIVE_FORKED);
        std::lock_guard<std::mutex> lock(e->references_mutex);
        require(e->pool && e->attachments<std::numeric_limits<size_t>::max(),"invalid pool provider");
        ++e->attachments;
    });
}
static void release_pool(void *context) {
    auto *e=static_cast<aks_native_operator*>(context);
    if (!e || e->pid!=getpid()) return;
    try { std::lock_guard<std::mutex> lock(e->references_mutex); --e->attachments; }
    catch (...) { /* Leave the provider retained if its mutex fails. */ }
}
template<class Run> static int submit_pool(aks_native_operator *e,aks_pool *pool,const void *token,
                    Run run,char *error,size_t capacity) {
    return checked(error,capacity,[&] {
        require(e && pool && token && e->pid==getpid(),"pool inherited across fork",AKS_NATIVE_FORKED);
        std::unique_lock<std::mutex> submission(e->submission_mutex,std::try_to_lock);
        require(submission.owns_lock(),"shared pool already running",AKS_NATIVE_BUSY);
        { std::lock_guard<std::mutex> lock(e->activity_mutex); e->active=token; }
        int status;
        try { status=run(pool); }
        catch (...) {
            std::lock_guard<std::mutex> lock(e->activity_mutex); e->active=nullptr;
            throw;
        }
        { std::lock_guard<std::mutex> lock(e->activity_mutex); e->active=nullptr; }
        if (status) throw Error(AKS_NATIVE_EXECUTION,"native pool execution failed: pool status="+std::to_string(status));
    });
}
static int run_pool_on(aks_native_operator *e,aks_pool *pool,const void *token,
                    const aks_stage *stages,uint64_t count,aks_pool_result *result,char *error,size_t capacity) {
    return submit_pool(e,pool,token,[&](aks_pool *p) { return e->run(p,stages,count,result); },error,capacity);
}
static int run_sequence_on(aks_native_operator *e,aks_pool *pool,const void *token,
                    aks_graph_sequence *sequence,aks_pool_result *result,char *error,size_t capacity) {
    return submit_pool(e,pool,token,[&](aks_pool *p) {
        require(e->run_sequence && sequence && result,"missing graph sequence submission");
        return e->run_sequence(p,sequence,result);
    },error,capacity);
}
static int run_sequence_pool(void *context,const void *token,aks_graph_sequence *sequence,
                    aks_pool_result *result,char *error,size_t capacity) {
    auto *e=static_cast<aks_native_operator*>(context);
    return run_sequence_on(e,e?e->pool:nullptr,token,sequence,result,error,capacity);
}
static int run_pool(void *context,const void *token,const aks_stage *stages,uint64_t count,
                    aks_pool_result *result,char *error,size_t capacity) {
    auto *e=static_cast<aks_native_operator*>(context);
    return run_pool_on(e,e?e->pool:nullptr,token,stages,count,result,error,capacity);
}
static int cancel_pool(void *context,const void *token) {
    auto *e=static_cast<aks_native_operator*>(context);
    if (!e || !token) return -AKS_NATIVE_INVALID;
    if (e->pid!=getpid()) return -AKS_NATIVE_FORKED;
    try {
        std::lock_guard<std::mutex> lock(e->activity_mutex);
        return e->active==token ? e->cancel(e->pool) : 0;
    } catch (...) { return -AKS_NATIVE_INTERNAL; }
}
static int retain_pool_view(void *context) {
    auto *view=static_cast<NativePoolView*>(context);
    return view ? retain_pool(view->owner) : AKS_NATIVE_INVALID;
}
static void release_pool_view(void *context) {
    auto *view=static_cast<NativePoolView*>(context);
    if (view) release_pool(view->owner);
}
static int run_pool_view(void *context,const void *token,const aks_stage *stages,uint64_t count,
                    aks_pool_result *result,char *error,size_t capacity) {
    auto *view=static_cast<NativePoolView*>(context);
    return run_pool_on(view?view->owner:nullptr,view?view->pool:nullptr,
                       token,stages,count,result,error,capacity);
}
static int cancel_pool_view(void *context,const void *token) {
    auto *view=static_cast<NativePoolView*>(context);
    return view ? cancel_pool(view->owner,token) : -AKS_NATIVE_INVALID;
}
static int run_sequence_view(void *context,const void *token,aks_graph_sequence *sequence,
                    aks_pool_result *result,char *error,size_t capacity) {
    auto *view=static_cast<NativePoolView*>(context);
    return run_sequence_on(view?view->owner:nullptr,view?view->pool:nullptr,
                           token,sequence,result,error,capacity);
}
struct Span { uintptr_t low, high; };
static bool overlaps(Span a, Span b) {
    return a.low<a.high && b.low<b.high && a.low<b.high && b.low<a.high;
}
struct Tensor {
    const aks_buffer *buffer;
    V shape, strides;
    uint32_t item;
    uintptr_t pointer;
    Span extent;
};
static Span bounds(const aks_buffer &b, const V &shape, const V &strides, I origin, uint32_t item, uintptr_t &pointer) {
    I low=origin, high=origin;
    bool empty=false;
    for (size_t i=0;i<shape.size();++i) {
        require(shape[i]>=0, "negative extent");
        empty |= !shape[i];
        I delta=narrow(Wide(shape[i] ? shape[i]-1 : 0)*strides[i]);
        low=narrow(Wide(low)+std::min(I(0),delta));
        high=narrow(Wide(high)+std::max(I(0),delta));
    }
    Wide base=reinterpret_cast<uintptr_t>(b.storage);
    Wide address=base+b.byte_offset+Wide(origin)*item;
    require(b.storage_bytes<=static_cast<uint64_t>(std::numeric_limits<I>::max())
            && b.byte_offset<=b.storage_bytes, "invalid storage extent");
    require(base+b.storage_bytes<=std::numeric_limits<uintptr_t>::max(), "storage address overflow");
    if (empty) {
        pointer=static_cast<uintptr_t>(base+b.byte_offset);
        return {pointer,pointer};
    }
    Wide lo=Wide(b.byte_offset)+Wide(low)*item, hi=Wide(b.byte_offset)+(Wide(high)+1)*item;
    require(b.storage && lo>=0 && hi>=lo && hi<=b.storage_bytes, "tensor view exceeds storage");
    require(address>=base && address<=base+b.storage_bytes && address%item==0, "unaligned or invalid tensor pointer");
    pointer=static_cast<uintptr_t>(address);
    return {static_cast<uintptr_t>(base+lo),static_cast<uintptr_t>(base+hi)};
}
static Tensor tensor(const aks_buffer &b, const aks_tensor_contract &c, bool output, bool strided_outputs) {
    require(b.dtype==c.dtype && b.rank==c.rank && b.rank<=64 && (!b.rank || b.shape), "tensor dtype/rank mismatch");
    require(!output || b.writable==1, "output is readonly");
    Tensor t{&b, {}, {}, itemsize(b.dtype), 0, {0,0}};
    I compact=1;
    t.shape.resize(b.rank); t.strides.resize(b.rank);
    bool empty=false;
    for (uint32_t i=0;i<b.rank;++i) {
        require(b.shape[i]==c.shape[i], "tensor shape mismatch"); t.shape[i]=b.shape[i]; empty |= !b.shape[i];
    }
    for (uint32_t i=b.rank;i-->0;) {
        t.strides[i]=b.strides ? b.strides[i] : compact;
        narrow(Wide(t.strides[i])*t.item);
        if (output && !strided_outputs && t.shape[i]>1 && !empty)
            require(t.strides[i]==compact, "output must be C-contiguous");
        compact=narrow(Wide(compact)*std::max(I(1),t.shape[i]));
    }
    t.extent=bounds(b,t.shape,t.strides,0,t.item,t.pointer);
    if (output && !empty) {
        std::vector<std::pair<I,I>> axes;
        for (size_t i=0;i<t.shape.size();++i) if (t.shape[i]>1) {
            require(t.strides[i]!=std::numeric_limits<I>::min(), "output stride overflow");
            axes.emplace_back(std::abs(t.strides[i]),t.shape[i]);
        }
        std::sort(axes.begin(),axes.end()); I span=1;
        for (auto axis:axes) {
            require(axis.first>=span,"overlapping output elements");
            span=narrow(Wide(span)+Wide(axis.second-1)*axis.first);
        }
    }
    return t;
}
static I dot(const I *coefficients, const V &values) {
    I result=0;
    for (size_t i=0;i<values.size();++i) result=narrow(Wide(result)+Wide(coefficients[i])*values[i]);
    return result;
}
static uintptr_t view(const aks_view_spec &v, const Tensor &t, V &strides,Span *used=nullptr) {
    require(v.rank<=64 && (!v.rank || (v.shape && v.strides)) && (t.shape.empty() || v.origin), "invalid affine view");
    V shape;
    if (v.rank) shape.assign(v.shape,v.shape+v.rank);
    for (uint32_t i=0;i<v.rank;++i) strides.push_back(dot(v.strides+i*t.shape.size(),t.strides));
    uintptr_t pointer;
    Span extent=bounds(*t.buffer,shape,strides,dot(v.origin,t.strides),t.item,pointer);
    if (used) *used=extent;
    return pointer;
}
#ifndef AKS_PROGRAM_RUNTIME
extern "C" int aks_native_contract(aks_operator_contract *out) {
    if (!out) return AKS_NATIVE_INVALID;
    *out=aks_exported_plan.contract; return AKS_NATIVE_OK;
}
extern "C" int aks_native_requirements(aks_execution_requirements *out) {
    return describe_requirements(aks_exported_plan,out);
}
extern "C" int aks_native_tensor_contract(uint32_t output,uint32_t index,aks_tensor_contract *out) {
    const auto &s=aks_exported_plan;
    if (!out || output>1 || index>=(output?s.contract.outputs:s.contract.inputs)) return AKS_NATIVE_INVALID;
    *out=(output?s.outputs:s.inputs)[index]; return AKS_NATIVE_OK;
}
#endif
static int open_operator(const aks_deployment_spec &s,const char *root,const int32_t *cpus,uint32_t count,
    const aks_native_pool_interface *shared,aks_native_operator **out,char *error,size_t capacity,
    const aks_execution_requirements *resources=nullptr,bool host_team=false) {
    if (out) *out=nullptr;
    return checked(error,capacity,[&] {
        require(root && *root && out && s.contract.abi==AKS_DEPLOYMENT_ABI, "invalid open arguments");
        if (resources) {
            require(!shared,"configured execution requires an owning pool");
            check_execution_state(s,*resources);
        }
        if (shared) {
            require(s.contract.workers && shared->abi==AKS_NATIVE_POOL_INTERFACE && shared->size==sizeof(*shared)
                    && shared->workers==s.contract.workers && shared->context && shared->retain && shared->release
                    && shared->run && shared->cancel,"incompatible shared pool interface");
            require(shared->header_sha256[64]==0 && compatible_shared_pool_header(shared->header_sha256,pool_header(s)),
                    "shared pool header mismatch");
            require((!s.sve_bytes || s.sve_bytes==shared->sve_bytes) &&
                    (!s.sme_bytes || s.sme_bytes==shared->sme_bytes),"shared pool vector lengths differ",AKS_NATIVE_TARGET);
        } else if (!host_team) require(count==s.contract.workers && (!count || cpus), "CPU count differs from export");
        std::string root_path=root;
        while (root_path.size()>1 && root_path.back()=='/') root_path.pop_back();
        struct stat st{};
        require(lstat(root_path.c_str(),&st)==0 && S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode), "missing or linked bundle root", AKS_NATIVE_IO);
        check_target(s,!s.contract.workers);
        std::vector<std::string> paths;
        for (uint32_t i=0;i<s.files;++i) {
            paths.push_back(file_path(root_path,s.file_specs[i].path));
            check_hash(paths.back(),s.file_specs[i].sha256);
        }
        auto instance=std::make_unique<aks_native_operator>();
        instance->spec=&s;
        instance->host_team=host_team;
        for (uint32_t i=0;i<s.libraries;++i) {
            const auto &spec=s.library_specs[i];
            require(spec.file<paths.size(),"invalid library index");
            void *library=instance->load(paths[spec.file]);
            require(symbol<uint64_t(*)()>(library,"aks_workspace_size")()==spec.workspace, "library workspace mismatch", AKS_NATIVE_IO);
            instance->functions.push_back(symbol<aks_task_fn>(library,"aks_kernel"));
            instance->resolvers.push_back(reinterpret_cast<aks_native_operator::Resolver>(
                dlsym(library,"aks_resolve_kernel")));
        }
        if (shared) {
            int status=shared->retain(shared->context);
            require(status==AKS_NATIVE_OK,"cannot retain shared pool",status);
            instance->shared=*shared;
        } else if (count) {
            require(s.pool_file>=0 && static_cast<uint32_t>(s.pool_file)<s.files,"invalid pool file");
            void *library=instance->load(paths[s.pool_file]);
            require(symbol<unsigned(*)()>(library, "aks_openmp_execution_abi")() == 1,
                    "incompatible OpenMP execution library", AKS_NATIVE_IO);
            instance->pool_library=library;
            auto create=symbol<decltype(&aks_pool_create)>(library,"aks_pool_create");
            instance->run=symbol<decltype(instance->run)>(library,"aks_pool_run_stages");
            instance->destroy=symbol<decltype(instance->destroy)>(library,"aks_pool_destroy");
            instance->cancel=symbol<decltype(instance->cancel)>(library,"aks_pool_cancel");
            instance->pool_sve_bytes=resources?resources->sve_bytes:s.sve_bytes;
            instance->pool_sme_bytes=resources?resources->sme_bytes:s.sme_bytes;
            aks_pool_config config{AKS_POOL_ABI,count,cpus,instance->pool_sve_bytes,instance->pool_sme_bytes};
            require(create(&config,&instance->pool)==0, "native pool creation failed", AKS_NATIVE_TARGET);
        }
        *out=instance.release();
    });
}
#ifndef AKS_PROGRAM_RUNTIME
extern "C" int aks_native_open_host(const char *root,aks_native_operator **out,char *error,size_t capacity) {
    return open_operator(aks_exported_plan,root,nullptr,0,nullptr,out,error,capacity,nullptr,true);
}
extern "C" int aks_native_open(const char *root,const int32_t *cpus,uint32_t count,
                                aks_native_operator **out,char *error,size_t capacity) {
    return open_operator(aks_exported_plan,root,cpus,count,nullptr,out,error,capacity);
}
extern "C" int aks_native_open_configured(const char *root,const int32_t *cpus,uint32_t count,
    const aks_execution_requirements *resources,aks_native_operator **out,char *error,size_t capacity) {
    if (!resources) {
        if (out) *out=nullptr;
        message(error,capacity,"missing execution requirements"); return AKS_NATIVE_INVALID;
    }
    return open_operator(aks_exported_plan,root,cpus,count,nullptr,out,error,capacity,resources);
}
extern "C" int aks_native_open_shared(const char *root,const aks_native_pool_interface *shared,
                                      aks_native_operator **out,char *error,size_t capacity) {
    if (!shared) {
        if (out) *out=nullptr;
        message(error,capacity,"missing shared pool interface"); return AKS_NATIVE_INVALID;
    }
    return open_operator(aks_exported_plan,root,nullptr,0,shared,out,error,capacity);
}
#endif
static int describe_pool(aks_native_operator *e,aks_native_pool_interface *out,char *error,size_t capacity) {
    if (out) *out={};
    return checked(error,capacity,[&] {
        require(e && out,"missing pool provider/output");
        require(e->pid==getpid(),"pool inherited across fork",AKS_NATIVE_FORKED);
        require(e->pool,"operator does not own a worker pool");
        const auto &s=*e->spec;
        *out={AKS_NATIVE_POOL_INTERFACE,sizeof(*out),s.contract.workers,e->pool_sve_bytes,e->pool_sme_bytes,{},
              e,retain_pool,release_pool,run_pool,cancel_pool};
        std::memcpy(out->header_sha256,pool_header(s),65);
    });
}
static int describe_pool_view(aks_native_operator *e,uint32_t workers,
                    aks_native_pool_interface *out,char *error,size_t capacity) {
    if (out) *out={};
    return checked(error,capacity,[&] {
        require(e && out,"missing pool provider/output");
        require(e->pid==getpid(),"pool inherited across fork",AKS_NATIVE_FORKED);
        std::unique_lock<std::mutex> control(e->mutex,std::try_to_lock);
        require(control.owns_lock(),"operator already running",AKS_NATIVE_BUSY);
        require(e->pool && e->pool_library,"operator does not own a worker pool");
        const auto &s=*e->spec;
        require(workers && workers<=s.contract.workers,"invalid worker budget");
        if (workers==s.contract.workers) {
            *out={AKS_NATIVE_POOL_INTERFACE,sizeof(*out),workers,e->pool_sve_bytes,e->pool_sme_bytes,{},
                  e,retain_pool,release_pool,run_pool,cancel_pool};
        } else {
            std::unique_lock<std::mutex> submission(e->submission_mutex,std::try_to_lock);
            require(submission.owns_lock(),"shared pool already running",AKS_NATIVE_BUSY);
            NativePoolView *view=nullptr;
            for (auto &existing:e->pool_views) if (existing->workers==workers) view=existing.get();
            if (!view) {
                auto create=symbol<decltype(&aks_pool_view_create)>(e->pool_library,"aks_pool_view_create");
                auto owned=std::make_unique<NativePoolView>(NativePoolView{e,nullptr,workers});
                int status=create(e->pool,workers,&owned->pool);
                require(!status,"native pool view creation failed",AKS_NATIVE_EXECUTION);
                view=owned.get();
                aks_pool *created=owned->pool;
                try { e->pool_views.push_back(std::move(owned)); }
                catch (...) { e->destroy(created); throw; }
            }
            *out={AKS_NATIVE_POOL_INTERFACE,sizeof(*out),workers,e->pool_sve_bytes,e->pool_sme_bytes,{},
                  view,retain_pool_view,release_pool_view,run_pool_view,cancel_pool_view};
        }
        std::memcpy(out->header_sha256,pool_header(s),65);
    });
}
static int describe_executor(aks_native_operator *e,uint32_t workers,
                    aks_native_executor_interface *out,char *error,size_t capacity) {
    if (out) *out={};
    return checked(error,capacity,[&] {
        require(out,"missing executor output");
        aks_native_pool_interface lease{}; char detail[512]{};
        int status=describe_pool_view(e,workers,&lease,detail,sizeof(detail));
        require(!status,detail,status);
        std::unique_lock<std::mutex> control(e->mutex,std::try_to_lock);
        require(control.owns_lock(),"operator already running",AKS_NATIVE_BUSY);
        const auto &s=*e->spec;
        require(s.pool_file>=0 && static_cast<uint32_t>(s.pool_file)<s.files,"missing pool runtime identity");
        if (!e->run_sequence)
            e->run_sequence=symbol<decltype(e->run_sequence)>(e->pool_library,"aks_pool_run_graph_sequence");
        *out={AKS_NATIVE_EXECUTOR_INTERFACE,sizeof(*out),lease,{},e->pool_library,
              workers==s.contract.workers?run_sequence_pool:run_sequence_view};
        std::memcpy(out->runtime_sha256,s.file_specs[s.pool_file].sha256,65);
    });
}
#ifndef AKS_PROGRAM_RUNTIME
extern "C" int aks_native_get_pool(aks_native_operator *e,aks_native_pool_interface *out,char *error,size_t capacity) {
    return describe_pool(e,out,error,capacity);
}
extern "C" int aks_native_get_pool_view(aks_native_operator *e,uint32_t workers,
                    aks_native_pool_interface *out,char *error,size_t capacity) {
    return describe_pool_view(e,workers,out,error,capacity);
}
extern "C" int aks_native_get_executor(aks_native_operator *e,uint32_t workers,
                    aks_native_executor_interface *out,char *error,size_t capacity) {
    return describe_executor(e,workers,out,error,capacity);
}
#endif
struct TaskStorage { std::vector<void*> inputs,outputs; V strides; };
struct HostRoot {
    uintptr_t base;
    I low, high;
    uint32_t item, dtype;
    V shape,strides;
    bool writable;
    std::vector<std::pair<void**,I>> slots;
};
struct aks_native_prepared {
    aks_native_operator *owner=nullptr;
    std::vector<TaskStorage> storage;
    std::vector<aks_task> tasks;
    std::vector<aks_stage> stages;
    std::vector<HostRoot> roots;
    std::vector<uintptr_t> next;
    std::vector<Span> spans;
};
static void bind(aks_native_prepared &plan, aks_native_operator *e,const aks_buffer *inputs,uint32_t input_count,
    const aks_buffer *outputs,uint32_t output_count,void *workspace,uint64_t workspace_bytes,
    bool check=true) {
        const auto &s=*e->spec;
        if (check) check_target(s,!s.contract.workers);
        require(input_count==s.contract.inputs && output_count==s.contract.outputs
            && (!input_count || inputs) && (!output_count || outputs),"tensor count mismatch");
        std::vector<Tensor> in,out;
        for (uint32_t i=0;i<input_count;++i) in.push_back(tensor(inputs[i],s.inputs[i],false,s.strided_outputs));
        if (s.input_access) for (uint32_t i=0;i<input_count;++i) {
            const auto flags=s.input_access[i];
            require(flags==1 || flags==2 || flags==3 || flags==5 || flags==7,"invalid input access flags");
            if (!(flags&1)) continue;
            require(!(flags&4) || inputs[i].writable==1,"modified input is readonly");
            bool empty=std::any_of(in[i].shape.begin(),in[i].shape.end(),[](I extent){return extent==0;});
            I compact=1;
            for (size_t axis=in[i].shape.size();axis-->0;) {
                if (!empty && in[i].shape[axis]>1)
                    require(in[i].strides[axis]==compact,"reference input must be C-contiguous");
                compact=narrow(Wide(compact)*std::max(I(1),in[i].shape[axis]));
            }
            for (uint32_t j=0;j<input_count;++j) if (i!=j)
                require(!overlaps(in[i].extent,in[j].extent),"reference input aliases another input");
        }
        for (uint32_t i=0;i<output_count;++i) out.push_back(tensor(outputs[i],s.outputs[i],true,s.strided_outputs));
        uintptr_t scratch=reinterpret_cast<uintptr_t>(workspace);
        require(workspace_bytes>=s.contract.workspace_bytes && (!workspace_bytes || workspace)
                && scratch%4==0 && Wide(scratch)+workspace_bytes<=std::numeric_limits<uintptr_t>::max(),"invalid workspace");
        Span scratch_span{scratch,scratch+workspace_bytes};
        for (const auto &t:in) require(!overlaps(scratch_span,t.extent),"workspace overlaps input");
        for (size_t i=0;i<out.size();++i) {
            require(!overlaps(scratch_span,out[i].extent),"workspace overlaps output");
            if (s.output_aliases) {
                const auto a=s.output_aliases[i];
                require(a<=i && s.output_aliases[a]==a,"invalid output alias");
                if (a!=i) require(out[i].pointer==out[a].pointer && out[i].shape==out[a].shape &&
                    out[i].strides==out[a].strides && out[i].buffer->dtype==out[a].buffer->dtype,
                    "repeated results require the same output view");
            }
            for (size_t j=0;j<i;++j) require(!overlaps(out[i].extent,out[j].extent) ||
                (s.output_aliases && s.output_aliases[i]==s.output_aliases[j]),"outputs overlap");
            for (const auto &t:in) if (overlaps(out[i].extent,t.extent))
                require(s.inplace && out[i].pointer==t.pointer && out[i].shape==t.shape && out[i].strides==t.strides
                        && out[i].buffer->dtype==t.buffer->dtype,"invalid input/output alias");
        }
        std::vector<Tensor> roots;
        std::vector<aks_buffer> temporary_buffers(s.temporaries);
        require(s.unified_roots<=1 && (!s.temporaries || (s.unified_roots && s.temporary_specs)),
                "invalid temporary root contract");
        if (s.unified_roots) {
            require(scratch%8==0,"composition workspace requires 8-byte alignment");
            roots=in; roots.insert(roots.end(),out.begin(),out.end());
            for (uint32_t i=0;i<s.temporaries;++i) {
                const auto &temp=s.temporary_specs[i]; auto &b=temporary_buffers[i];
                b={workspace,s.contract.workspace_bytes,temp.offset,temp.tensor.dtype,temp.tensor.rank,
                   temp.tensor.shape,temp.strides,1};
                roots.push_back(tensor(b,temp.tensor,true,true));
            }
        }
        const auto &input_roots=s.unified_roots?roots:in;
        const auto &output_roots=s.unified_roots?roots:out;
        plan.storage.resize(s.tasks);
        plan.tasks.resize(s.tasks);
        auto &storage=plan.storage;
        auto &tasks=plan.tasks;
        if (e->host_team) {
            auto remember=[&](const Tensor &t,bool writable) {
                plan.roots.push_back({t.pointer,narrow(Wide(t.extent.low)-t.pointer),
                    narrow(Wide(t.extent.high)-t.pointer),t.item,t.buffer->dtype,t.shape,t.strides,writable,{}});
            };
            for (uint32_t i=0;i<input_count;++i) remember(in[i],s.input_access && (s.input_access[i]&4));
            for (const auto &t:out) remember(t,true);
            plan.roots.push_back({scratch,0,narrow(s.contract.workspace_bytes),s.unified_roots?8u:4u,0,{},{},true,{}});
            plan.next.resize(plan.roots.size());
            plan.spans.resize(plan.roots.size());
        }
        auto remember_slot=[&](uint32_t root,void **slot,Span used) {
            auto &r=plan.roots[std::min<size_t>(root,plan.roots.size()-1)];
            r.low=std::min(r.low,narrow(Wide(used.low)-r.base));
            r.high=std::max(r.high,narrow(Wide(used.high)-r.base));
            r.slots.emplace_back(slot,narrow(Wide(reinterpret_cast<uintptr_t>(*slot))-r.base));
        };
        for (uint32_t i=0;i<s.tasks;++i) {
            const auto &t=s.task_specs[i]; auto &d=storage[i];
            require(t.library<e->functions.size() && t.workspace<=s.contract.workspace_bytes
                    && s.library_specs[t.library].workspace<=s.contract.workspace_bytes-t.workspace,"invalid task workspace");
            d.inputs.reserve(t.inputs); d.outputs.reserve(t.outputs);
            for (uint32_t j=0;j<t.inputs;++j) {
                const auto &v=t.input_views[j]; require(v.root<input_roots.size(),"invalid task input"); V strides;
                Span used;
                d.inputs.push_back(reinterpret_cast<void*>(view(v,input_roots[v.root],strides,&used)));
                if (e->host_team) remember_slot(v.root,&d.inputs.back(),used);
                d.strides.insert(d.strides.end(),strides.begin(),strides.end());
            }
            for (uint32_t j=0;j<t.outputs;++j) {
                const auto &v=t.output_views[j]; require(v.root<output_roots.size(),"invalid task output"); V strides;
                Span used;
                d.outputs.push_back(reinterpret_cast<void*>(view(v,output_roots[v.root],strides,&used)));
                if (e->host_team) remember_slot(s.unified_roots?v.root:input_count+v.root,&d.outputs.back(),used);
                if (t.abi==3) d.strides.insert(d.strides.end(),strides.begin(),strides.end());
            }
            auto function=e->functions[t.library];
            if (auto resolve=e->resolvers[t.library]) {
                function=resolve(d.strides.data(),d.strides.size());
                require(function,"compiled layout entry rejected stride descriptors");
            }
            tasks[i]={function,d.inputs.data(),d.outputs.data(),d.strides.data(),
                      reinterpret_cast<void*>(scratch+t.workspace)};
            if (e->host_team)
                plan.roots.back().slots.emplace_back(&tasks[i].workspace,narrow(t.workspace));
        }
        if (e->pool || e->shared.context || e->host_team) {
            size_t offset=0;
            for (uint32_t i=0;i<s.stages;++i) {
                const auto &stage=s.stage_specs[i];
                require(stage.count<=tasks.size()-offset && stage.policy<=AKS_POOL_STATIC_PARTICIPANT &&
                    (stage.policy!=AKS_POOL_STATIC_COMPANION || stage.count>=2) &&
                    (stage.policy!=AKS_POOL_STATIC_PARTICIPANT || (s.contract.workers>=2 &&
                     stage.count>=s.contract.workers && stage.count%s.contract.workers==0)),"invalid stage");
                plan.stages.push_back({tasks.data()+offset,stage.count,stage.policy}); offset+=stage.count;
            }
            require(offset==tasks.size(),"incomplete task plan");
        } else require(tasks.size()==1,"serial task count mismatch");
        plan.owner=e;
}
static void execute(aks_native_prepared &plan,aks_pool_result *result) {
        auto *e=plan.owner;
        require(!e->host_team,"use the host-team phase entry for this handle");
        const auto &tasks=plan.tasks;
        check_target(*e->spec,!e->spec->contract.workers);
        if (e->pool || e->shared.context) {
            char error[256];
            int status=e->pool ? run_pool(e,e,plan.stages.data(),plan.stages.size(),result,error,sizeof(error)) :
                e->shared.run(e->shared.context,e,plan.stages.data(),plan.stages.size(),result,error,sizeof(error));
            if (status) throw Error(status,error);
        } else {
            require(tasks.size()==1,"serial task count mismatch");
            const auto &t=tasks[0]; int status=t.function(t.inputs,t.outputs,t.strides,t.workspace);
            *result={status?0u:1u,status?0u:UINT64_MAX,status};
            require(!status,"native serial execution failed",AKS_NATIVE_EXECUTION);
        }
        require(result->completed==tasks.size(),"incomplete native execution",AKS_NATIVE_EXECUTION);
}
static std::unique_lock<std::mutex> acquire(aks_native_operator *e) {
    require(e,"missing operator handle");
    require(e->pid==getpid(),"handle inherited across fork",AKS_NATIVE_FORKED);
    std::unique_lock<std::mutex> lock(e->mutex,std::try_to_lock);
    require(lock.owns_lock(),"operator already running",AKS_NATIVE_BUSY);
    return lock;
}
#ifndef AKS_PROGRAM_RUNTIME
extern "C" int aks_native_host_worker_check(aks_native_operator *e,char *error,size_t capacity) {
    return checked(error,capacity,[&] {
        require(e && e->host_team,"missing host-team operator");
        require(e->pid==getpid(),"operator inherited across fork",AKS_NATIVE_FORKED);
        check_target(*e->spec,true);
    });
}
extern "C" int aks_native_host_phases(const aks_native_prepared *call,uint32_t *phases) {
    if (!call || !phases || !call->owner->host_team) return AKS_NATIVE_INVALID;
    *phases=static_cast<uint32_t>(call->stages.size());
    return AKS_NATIVE_OK;
}
extern "C" int aks_native_host_rebind(aks_native_prepared *call,const aks_storage_binding *roots,
        uint32_t count,void *workspace,uint64_t bytes,char *error,size_t capacity) {
    return checked(error,capacity,[&] {
        require(call && call->owner->host_team,"missing host-team call");
        auto lock=acquire(call->owner);
        const auto &spec=*call->owner->spec;
        require(size_t(count)+1==call->roots.size() && (!count || roots),"root count mismatch");
        const uintptr_t scratch=reinterpret_cast<uintptr_t>(workspace);
        require(bytes>=spec.contract.workspace_bytes && (!bytes || workspace) &&
                !(scratch%call->roots.back().item) &&
                Wide(scratch)+bytes<=std::numeric_limits<uintptr_t>::max(),"invalid workspace");
        call->next.back()=scratch;
        const Span scratch_span{scratch,scratch+bytes};
        // Preflight into retained storage. A failed check leaves every live slot untouched.
        for (size_t i=0;i<count;++i) {
            const auto &b=roots[i];
            const auto &r=call->roots[i];
            const uintptr_t base=reinterpret_cast<uintptr_t>(b.storage);
            require(b.byte_offset<=b.storage_bytes && Wide(base)+b.storage_bytes<=
                std::numeric_limits<uintptr_t>::max(),"invalid tensor storage");
            const uintptr_t ptr=base+b.byte_offset;
            const Wide low=Wide(b.byte_offset)+r.low, high=Wide(b.byte_offset)+r.high;
            require(low>=0 && high<=b.storage_bytes &&
                    (low==high || (b.storage && ptr%r.item==0)),"view exceeds new storage or is unaligned");
            require(!r.writable || b.writable==1,"new storage is readonly");
            call->next[i]=ptr;
            call->spans[i]={static_cast<uintptr_t>(Wide(base)+low),static_cast<uintptr_t>(Wide(base)+high)};
            require(!overlaps(call->spans[i],scratch_span),"workspace overlaps tensor");
        }
        const size_t ni=spec.contract.inputs;
        for (size_t i=0;i<count;++i) {
            if (i>=ni && spec.output_aliases && spec.output_aliases[i-ni]!=i-ni)
                require(call->next[i]==call->next[ni+spec.output_aliases[i-ni]],"repeated outputs differ");
            for (size_t j=0;j<i;++j) {
                if (!overlaps(call->spans[i],call->spans[j])) continue;
                if (i<ni) {
                    require(!spec.input_access || !((spec.input_access[i]|spec.input_access[j])&1),
                            "reference input aliases another input");
                } else if (j>=ni) {
                    require(spec.output_aliases && spec.output_aliases[i-ni]==spec.output_aliases[j-ni],
                            "outputs overlap");
                } else {
                    const auto &a=call->roots[i], &b=call->roots[j];
                    require(spec.inplace && call->next[i]==call->next[j] && a.dtype==b.dtype &&
                            a.shape==b.shape && a.strides==b.strides,"invalid input/output alias");
                }
            }
        }
        for (size_t i=0;i<call->roots.size();++i) {
            auto &r=call->roots[i];
            const auto base=call->next[i];
            if (r.base==base) continue;
            for (const auto &entry:r.slots)
                *entry.first=reinterpret_cast<void*>(static_cast<uintptr_t>(Wide(base)+entry.second));
            r.base=base;
        }
    });
}
extern "C" int aks_native_host_extent(const aks_native_prepared *call,uint32_t phase,aks_phase_extent *extent) {
    if (!extent || !call || !call->owner->host_team || phase>=call->stages.size())
        return AKS_NATIVE_INVALID;
    const aks_stage &stage=call->stages[phase];
    const bool serial=stage.policy==AKS_POOL_CALLER || stage.policy==AKS_POOL_AUTO_SERIAL;
    *extent={serial ? std::min<uint64_t>(1,stage.count) : stage.count,
             std::max(1u,call->owner->spec->contract.workers)};
    return AKS_NATIVE_OK;
}
static int run_host_tasks(const aks_native_prepared *call,const aks_stage &stage,
        uint64_t start,uint64_t limit,aks_pool_result *result) {
    for (uint64_t i=start;i<limit;++i) {
        const auto &task=stage.tasks[i];
        const int status=task.function(task.inputs,task.outputs,task.strides,task.workspace);
        if (status) {
            result->failed_task=static_cast<uint64_t>(stage.tasks-call->tasks.data())+i;
            result->task_status=status;
            return AKS_NATIVE_EXECUTION;
        }
        ++result->completed;
    }
    return AKS_NATIVE_OK;
}
extern "C" int aks_native_host_run_range(const aks_native_prepared *call,uint32_t phase,uint32_t slot,
        uint64_t begin,uint64_t end,aks_pool_result *result) {
    if (!result) return AKS_NATIVE_INVALID;
    *result={0,UINT64_MAX,0};
    aks_phase_extent extent{};
    if (aks_native_host_extent(call,phase,&extent) || begin>end || end>extent.count)
        return AKS_NATIVE_INVALID;
    if (begin==end) return AKS_NATIVE_OK;
    if (slot>=extent.slots) return AKS_NATIVE_INVALID;
    const auto &stage=call->stages[phase];
    return run_host_tasks(call,stage,begin,extent.count==stage.count ? end : stage.count,result);
}
extern "C" int aks_native_host_run_worker(const aks_native_prepared *call,uint32_t phase,
        uint32_t lane,uint32_t team,aks_pool_result *result) {
    if (!result) return AKS_NATIVE_INVALID;
    *result={0,UINT64_MAX,0};
    aks_phase_extent extent{};
    if (aks_native_host_extent(call,phase,&extent) || lane>=team || team>extent.slots)
        return AKS_NATIVE_INVALID;
    const uint64_t width=extent.count/team, extra=extent.count%team;
    const uint64_t begin=width*lane+std::min<uint64_t>(lane,extra);
    const uint64_t end=begin+width+(lane<extra);
    if (begin==end) return AKS_NATIVE_OK;
    const auto &stage=call->stages[phase];
    return run_host_tasks(call,stage,begin,extent.count==stage.count ? end : stage.count,result);
}
extern "C" int aks_native_run(aks_native_operator *e,const aks_buffer *inputs,uint32_t input_count,
    const aks_buffer *outputs,uint32_t output_count,void *workspace,uint64_t workspace_bytes,
    aks_pool_result *result,char *error,size_t capacity) {
    if (result) *result={0,UINT64_MAX,0};
    return checked(error,capacity,[&] {
        require(result,"missing result");
        auto lock=acquire(e);
        aks_native_prepared plan;
        bind(plan,e,inputs,input_count,outputs,output_count,workspace,workspace_bytes,false);
        execute(plan,result);
    });
}
extern "C" int aks_native_prepare(aks_native_operator *e,const aks_buffer *inputs,uint32_t input_count,
    const aks_buffer *outputs,uint32_t output_count,void *workspace,uint64_t workspace_bytes,
    aks_native_prepared **out,char *error,size_t capacity) {
    if (out) *out=nullptr;
    return checked(error,capacity,[&] {
        require(out,"missing prepared output");
        auto lock=acquire(e);
        auto plan=std::make_unique<aks_native_prepared>();
        bind(*plan,e,inputs,input_count,outputs,output_count,workspace,workspace_bytes);
        require(e->bindings<std::numeric_limits<size_t>::max(),"too many prepared calls");
        ++e->bindings;
        *out=plan.release();
    });
}
extern "C" int aks_native_replay(aks_native_prepared *plan,aks_pool_result *result,char *error,size_t capacity) {
    if (result) *result={0,UINT64_MAX,0};
    return checked(error,capacity,[&] {
        require(plan && result,"missing prepared handle/result");
        auto lock=acquire(plan->owner);
        execute(*plan,result);
    });
}
extern "C" int aks_native_release(aks_native_prepared *plan) {
    return checked(nullptr,0,[&] {
        require(plan,"missing prepared handle");
        auto lock=acquire(plan->owner);
        --plan->owner->bindings;
        delete plan;
    });
}
extern "C" int aks_native_cancel(aks_native_operator *e) {
    if (!e) return -AKS_NATIVE_INVALID;
    if (e->pid!=getpid()) return -AKS_NATIVE_FORKED;
    try { return e->pool ? cancel_pool(e,e) : (e->shared.context ? e->shared.cancel(e->shared.context,e) : 0); }
    catch (...) { return -AKS_NATIVE_INTERNAL; }
}
extern "C" int aks_native_close(aks_native_operator *e) {
    if (!e) return AKS_NATIVE_INVALID;
    if (e->pid!=getpid()) return AKS_NATIVE_FORKED;
    return checked(nullptr,0,[&] {
        auto lock=acquire(e);
        require(!e->bindings,"operator has prepared calls",AKS_NATIVE_BUSY);
        { std::lock_guard<std::mutex> references(e->references_mutex);
          require(!e->attachments,"operator has pool borrowers",AKS_NATIVE_BUSY); }
        lock.unlock(); delete e;
    });
}
#endif
