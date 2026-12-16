#include "choice_internal.h"
// Reuse the checked operator binder and its pool-budget ownership protocol.
#include "deployment.cpp"

struct aks_native_choice {
    pid_t pid=getpid();
    std::mutex mutex, activity_mutex;
    size_t bindings=0;
    aks_native_operator *active=nullptr;
    // Declaration order ensures borrowers are destroyed before their provider.
    std::unique_ptr<aks_native_operator> provider;
    std::vector<std::unique_ptr<aks_native_operator>> branches;
    aks_native_operator *branch(uint32_t index) {
        return index==aks_exported_choice_plan.owner ? provider.get() : branches[index].get();
    }
};
struct aks_choice_prepared {
    aks_native_choice *owner=nullptr;
    uint32_t selected=0;
    aks_native_prepared plan;
};
static std::unique_lock<std::mutex> acquire_choice(aks_native_choice *e) {
    require(e,"missing choice handle");
    require(e->pid==getpid(),"choice inherited across fork",AKS_NATIVE_FORKED);
    std::unique_lock<std::mutex> lock(e->mutex,std::try_to_lock);
    require(lock.owns_lock(),"choice already running",AKS_NATIVE_BUSY);
    return lock;
}
extern "C" int aks_choice_get_contract(aks_choice_contract *out) {
    if (!out) return AKS_NATIVE_INVALID;
    *out=aks_exported_choice_plan.contract;
    return AKS_NATIVE_OK;
}
extern "C" int aks_choice_get_tensor(uint32_t output,uint32_t index,aks_tensor_contract *out) {
    const auto &c=aks_exported_choice_plan;
    const auto &s=*c.plans[c.owner];
    if (!out || output>1 || index>=(output?s.contract.outputs:s.contract.inputs)) return AKS_NATIVE_INVALID;
    *out=(output?s.outputs:s.inputs)[index];
    return AKS_NATIVE_OK;
}
static int open_choice(const char *root,const int32_t *cpus,uint32_t count,
                       aks_native_choice **out,char *error,size_t capacity,bool host_team) {
    if (out) *out=nullptr;
    return checked(error,capacity,[&] {
        const auto &c=aks_exported_choice_plan;
        require(root && *root && out && (!count || cpus) && count==c.contract.workers,"invalid choice open arguments");
        require(!host_team || (!c.contract.workers && !c.alias_selector),
                "host choice requires serial stride selection");
        require(c.contract.abi==1 && c.contract.branches>=2 && c.contract.branches<=16
                && c.owner<c.contract.branches && c.selector
                && c.selector->branch_count+1==c.contract.branches,"invalid choice specification");
        std::string path=root;
        while (path.size()>1 && path.back()=='/') path.pop_back();
        struct stat st{};
        require(lstat(path.c_str(),&st)==0 && S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode),
                "missing or linked choice root",AKS_NATIVE_IO);
        // Authenticate every plan before loading any library or creating threads.
        for (uint32_t i=0;i<c.files;++i)
            check_hash(file_path(path,c.file_specs[i].path),c.file_specs[i].sha256);
        for (uint32_t i=0;i<c.contract.branches;++i) check_target(*c.plans[i],false);
        auto e=std::make_unique<aks_native_choice>();
        e->branches.resize(c.contract.branches);
        aks_native_operator *provider=nullptr;
        char detail[1024];
        int status=open_operator(*c.plans[c.owner],(path+"/"+c.paths[c.owner]).c_str(),
                                 cpus,count,nullptr,&provider,detail,sizeof(detail),nullptr,host_team);
        if (status) throw Error(status,detail);
        e->provider.reset(provider);
        for (uint32_t i=0;i<c.contract.branches;++i) if (i!=c.owner) {
            aks_native_pool_interface pool{};
            if (c.contract.workers) {
                status=aks_native_get_pool_view(provider,c.plans[i]->contract.workers,&pool,detail,sizeof(detail));
                if (status) throw Error(status,detail);
            }
            aks_native_operator *branch=nullptr;
            status=open_operator(*c.plans[i],(path+"/"+c.paths[i]).c_str(),nullptr,0,
                                 c.contract.workers?&pool:nullptr,&branch,detail,sizeof(detail),nullptr,host_team);
            if (status) throw Error(status,detail);
            e->branches[i].reset(branch);
        }
        *out=e.release();
    });
}
extern "C" int aks_choice_open(const char *root,const int32_t *cpus,uint32_t count,
                               aks_native_choice **out,char *error,size_t capacity) {
    return open_choice(root,cpus,count,out,error,capacity,false);
}
extern "C" int aks_choice_open_host(const char *root,aks_native_choice **out,char *error,size_t capacity) {
    return open_choice(root,nullptr,0,out,error,capacity,true);
}
extern "C" int aks_choice_host_worker_check(aks_native_choice *e,char *error,size_t capacity) {
    return aks_native_host_worker_check(e ? e->provider.get() : nullptr,error,capacity);
}
extern "C" int aks_choice_host_binding(aks_choice_prepared *p,aks_native_prepared **out) {
    if (out) *out=nullptr;
    if (!p || !out || !p->plan.owner->host_team) return AKS_NATIVE_INVALID;
    if (p->owner->pid!=getpid()) return AKS_NATIVE_FORKED;
    *out=&p->plan;
    return AKS_NATIVE_OK;
}
extern "C" int aks_choice_prepare(aks_native_choice *e,const aks_buffer *inputs,uint32_t input_count,
    const aks_buffer *outputs,uint32_t output_count,void *workspace,uint64_t workspace_bytes,
    aks_choice_prepared **out,char *error,size_t capacity) {
    if (out) *out=nullptr;
    return checked(error,capacity,[&] {
        require(out,"missing prepared output");
        auto lock=acquire_choice(e);
        const auto &c=aks_exported_choice_plan;
        const auto &s=*c.plans[c.owner];
        require(input_count==c.contract.inputs && (!input_count || inputs),"choice input count differs");
        require(workspace_bytes>=c.contract.workspace_bytes,"choice workspace is too small");
        require(e->bindings<std::numeric_limits<size_t>::max(),"too many prepared choices");
        V strides;
        for (uint32_t i=0;i<input_count;++i) {
            auto t=tensor(inputs[i],s.inputs[i],false,s.strided_outputs);
            strides.insert(strides.end(),t.strides.begin(),t.strides.end());
        }
        if (c.selector->stride_count!=strides.size()) {
            require(!c.alias_selector && output_count==c.contract.outputs && (!output_count || outputs),
                    "choice output count differs");
            for (uint32_t i=0;i<output_count;++i) {
                auto t=tensor(outputs[i],s.outputs[i],true,s.strided_outputs);
                strides.insert(strides.end(),t.strides.begin(),t.strides.end());
            }
        }
        uint32_t selected;
        if (c.alias_selector) {
            const auto &alias=*c.alias_selector;
            require(alias.strides==c.selector && alias.input_index<input_count
                    && output_count==c.contract.outputs && outputs && alias.output_index<output_count,
                    "invalid alias choice binding");
            auto input=tensor(inputs[alias.input_index],s.inputs[alias.input_index],false,s.strided_outputs);
            auto output=tensor(outputs[alias.output_index],s.outputs[alias.output_index],true,s.strided_outputs);
            bool identical=input.pointer==output.pointer && input.shape==output.shape
                && input.strides==output.strides && input.buffer->dtype==output.buffer->dtype;
            require(!aks_choose_alias(&alias,strides.data(),strides.size(),input_count,output_count,
                                      identical,&selected),"invalid alias choice selector");
        } else {
            require(!aks_choose_strides(c.selector,strides.data(),strides.size(),&selected),"invalid choice selector");
        }
        auto p=std::make_unique<aks_choice_prepared>();
        bind(p->plan,e->branch(selected),inputs,input_count,outputs,output_count,workspace,workspace_bytes);
        p->selected=selected;
        p->owner=e;
        ++e->bindings;
        *out=p.release();
    });
}
extern "C" int aks_choice_selected(aks_choice_prepared *p,uint32_t *out) {
    return checked(nullptr,0,[&] {
        require(p && out,"missing choice handle/index");
        require(p->owner->pid==getpid(),"choice inherited across fork",AKS_NATIVE_FORKED);
        *out=p->selected;
    });
}
extern "C" int aks_choice_replay(aks_choice_prepared *p,aks_pool_result *result,char *error,size_t capacity) {
    if (result) *result={0,UINT64_MAX,0};
    return checked(error,capacity,[&] {
        require(p && result,"missing choice handle/result");
        auto *e=p->owner;
        auto lock=acquire_choice(e);
        { std::lock_guard<std::mutex> activity(e->activity_mutex); e->active=p->plan.owner; }
        try { execute(p->plan,result); }
        catch (...) {
            std::lock_guard<std::mutex> activity(e->activity_mutex); e->active=nullptr;
            throw;
        }
        { std::lock_guard<std::mutex> activity(e->activity_mutex); e->active=nullptr; }
    });
}
extern "C" int aks_choice_release(aks_choice_prepared *p) {
    return checked(nullptr,0,[&] {
        require(p,"missing prepared choice");
        auto lock=acquire_choice(p->owner);
        --p->owner->bindings;
        delete p;
    });
}
extern "C" int aks_choice_cancel(aks_native_choice *e) {
    if (!e) return -AKS_NATIVE_INVALID;
    if (e->pid!=getpid()) return -AKS_NATIVE_FORKED;
    try {
        std::lock_guard<std::mutex> activity(e->activity_mutex);
        return e->active ? aks_native_cancel(e->active) : 0;
    } catch (...) { return -AKS_NATIVE_INTERNAL; }
}
extern "C" int aks_choice_close(aks_native_choice *e) {
    return checked(nullptr,0,[&] {
        auto lock=acquire_choice(e);
        require(!e->bindings,"choice has prepared calls",AKS_NATIVE_BUSY);
        lock.unlock();
        delete e;
    });
}
