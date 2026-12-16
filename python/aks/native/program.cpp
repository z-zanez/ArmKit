#include "program_internal.h"
// Share the single-operator binder without exposing its global-plan entrypoints.
#define AKS_PROGRAM_RUNTIME
#include "deployment.cpp"

struct aks_native_program {
    pid_t pid=getpid();
    std::mutex mutex;
    size_t bindings=0;
    std::unique_ptr<aks_native_operator> provider;
    std::vector<std::unique_ptr<aks_native_operator>> operators;
    decltype(&aks_graph_create) create_graph=nullptr;
    decltype(&aks_pool_run_graph) run_graph=nullptr;
    decltype(&aks_graph_destroy) destroy_graph=nullptr;
    ~aks_native_program() { operators.clear(); provider.reset(); }
};
struct aks_program_prepared {
    aks_native_program *owner=nullptr;
    std::vector<std::vector<uint8_t>> private_storage;
    std::vector<Span> spans;
    std::vector<aks_buffer> views;
    std::vector<std::unique_ptr<aks_native_prepared>> calls;
    std::vector<std::vector<aks_task>> tasks;
    std::vector<aks_stage> stages;
    aks_graph *graph=nullptr;
    uint64_t task_count=0;
    ~aks_program_prepared() {
        if (graph && owner && owner->pid==getpid()) owner->destroy_graph(graph);
    }
};
static std::unique_lock<std::mutex> acquire_program(aks_native_program *program) {
    require(program,"missing program handle");
    require(program->pid==getpid(),"program inherited across fork",AKS_NATIVE_FORKED);
    std::unique_lock<std::mutex> lock(program->mutex,std::try_to_lock);
    require(lock.owns_lock(),"program already in use",AKS_NATIVE_BUSY);
    return lock;
}
extern "C" int aks_program_get_contract(aks_program_contract *out) {
    if (!out) return AKS_NATIVE_INVALID;
    *out=aks_exported_program.contract; return AKS_NATIVE_OK;
}
extern "C" int aks_program_get_binding(uint32_t index,aks_program_binding_contract *out) {
    const auto &s=aks_exported_program;
    if (!out || index>=s.contract.bindings) return AKS_NATIVE_INVALID;
    const auto &binding=s.binding_specs[index];
    if (binding.view>=s.views) return AKS_NATIVE_INVALID;
    const auto &view=s.view_specs[binding.view];
    if (view.storage>=s.storages) return AKS_NATIVE_INVALID;
    *out={binding.name,view.tensor,view.strides,view.writable,view.storage,s.storage_specs[view.storage].bytes,view.offset};
    return AKS_NATIVE_OK;
}
extern "C" int aks_program_open(const char *root,const int32_t *cpus,uint32_t count,
    aks_native_program **out,char *error,size_t capacity) {
    if (out) *out=nullptr;
    return checked(error,capacity,[&] {
        const auto &s=aks_exported_program;
        require(out && root && s.contract.abi==AKS_PROGRAM_ABI,"invalid program open");
        require(count==s.contract.workers && count && cpus,"program CPU budget mismatch");
        auto program=std::make_unique<aks_native_program>();
        aks_native_operator *provider=nullptr;
        char detail[512];
        int status=open_operator(*s.pool,root,cpus,count,nullptr,&provider,detail,sizeof(detail));
        require(status==0,detail,status);
        program->provider.reset(provider);
        aks_native_pool_interface shared{AKS_NATIVE_POOL_INTERFACE,sizeof(shared),count,s.pool->sve_bytes,s.pool->sme_bytes,{},
            provider,retain_pool,release_pool,run_pool,cancel_pool};
        std::memcpy(shared.header_sha256,pool_header(*s.pool),65);
        if (s.contract.ready) {
            void *library=provider->libraries.back();
            program->create_graph=symbol<decltype(program->create_graph)>(library,"aks_graph_create");
            program->run_graph=symbol<decltype(program->run_graph)>(library,"aks_pool_run_graph");
            program->destroy_graph=symbol<decltype(program->destroy_graph)>(library,"aks_graph_destroy");
        }
        for (uint32_t i=0;i<s.operators;++i) {
            const auto &child=s.operator_specs[i];
            std::string path=std::string(root)+"/"+child.path;
            aks_native_operator *op=nullptr;
            status=open_operator(*child.spec,path.c_str(),nullptr,0,
                child.spec->contract.workers?&shared:nullptr,&op,detail,sizeof(detail));
            require(status==0,detail,status);
            std::unique_ptr<aks_native_operator> retained(op);
            program->operators.push_back(std::move(retained));
        }
        *out=program.release();
    });
}
static void bind_program(aks_program_prepared &p,const aks_buffer *buffers,uint32_t count,uint64_t budget) {
    const auto &s=aks_exported_program;
    require(count==s.contract.bindings && (!count || buffers),"program binding count mismatch");
    require(s.contract.private_bytes<=budget,"program private memory budget exceeded");
    std::vector<Tensor> public_views;
    for (uint32_t i=0;i<count;++i) {
        require(s.binding_specs[i].view<s.views,"invalid binding view");
        const auto &v=s.view_specs[s.binding_specs[i].view];
        auto t=tensor(buffers[i],v.tensor,false,true);
        require(buffers[i].writable==v.writable,"program writeability differs");
        for (uint32_t axis=0;axis<v.tensor.rank;++axis)
            require(t.strides[axis]==v.strides[axis],"program binding strides differ");
        public_views.push_back(std::move(t));
    }
    p.private_storage.resize(s.storages);
    for (uint32_t i=0;i<s.storages;++i) {
        const auto &slot=s.storage_specs[i];
        Span span{};
        require(slot.bytes<=static_cast<uint64_t>(std::numeric_limits<I>::max()),"program storage overflow");
        if (slot.anchor<0) {
            p.private_storage[i].resize(slot.bytes);
            auto base=reinterpret_cast<uintptr_t>(p.private_storage[i].data());
            require(Wide(base)+slot.bytes<=std::numeric_limits<uintptr_t>::max(),"private storage overflow");
            span={base,base+slot.bytes};
        } else {
            require(static_cast<uint32_t>(slot.anchor)<count,"invalid program storage anchor");
            span=public_views[slot.anchor].extent;
            require(span.high-span.low==slot.bytes,"program anchor span differs");
        }
        for (const auto &other:p.spans) require(!overlaps(span,other),"distinct program storage slots overlap");
        p.spans.push_back(span);
    }
    for (uint32_t i=0;i<count;++i) {
        const auto &v=s.view_specs[s.binding_specs[i].view];
        require(v.storage<p.spans.size(),"invalid public storage slot");
        const auto &observed=public_views[i];
        if (observed.extent.low!=observed.extent.high)
            require(Wide(p.spans[v.storage].low)+v.offset==observed.pointer,"program alias relationship differs");
    }
    for (uint32_t i=0;i<s.views;++i) {
        const auto &v=s.view_specs[i];
        require(v.storage<p.spans.size(),"invalid internal storage slot");
        const auto &span=p.spans[v.storage];
        aks_buffer b{reinterpret_cast<void*>(span.low),span.high-span.low,v.offset,v.tensor.dtype,v.tensor.rank,
                     v.tensor.shape,v.strides,v.writable};
        tensor(b,v.tensor,false,true);
        if (v.writable && s.storage_specs[v.storage].anchor>=0)
            require(buffers[s.storage_specs[v.storage].anchor].writable==1,"readonly anchor cannot grant write access");
        p.views.push_back(b);
    }
    for (uint32_t i=0;i<s.calls;++i) {
        const auto &c=s.call_specs[i];
        require(c.op<p.owner->operators.size() && c.workspace<p.views.size(),"invalid program call");
        std::vector<aks_buffer> inputs,outputs;
        for (uint32_t j=0;j<c.inputs;++j) {
            require(c.input_views[j]<p.views.size(),"invalid program input");
            inputs.push_back(p.views[c.input_views[j]]);
        }
        for (uint32_t j=0;j<c.outputs;++j) {
            require(c.output_views[j]<p.views.size(),"invalid program output");
            outputs.push_back(p.views[c.output_views[j]]);
        }
        const auto &w=p.views[c.workspace];
        I elements=1;
        bool empty=false;
        for (uint32_t j=0;j<w.rank;++j) empty|=w.shape[j]==0;
        for (uint32_t j=w.rank;j-->0;) {
            if (w.shape[j]>1 && !empty) require(w.strides[j]==elements,"workspace is not contiguous");
            elements=narrow(Wide(elements)*w.shape[j]);
        }
        require(w.writable==1,"readonly program workspace");
        auto bytes=narrow(Wide(elements)*itemsize(w.dtype));
        auto call=std::make_unique<aks_native_prepared>();
        bind(*call,p.owner->operators[c.op].get(),inputs.data(),inputs.size(),outputs.data(),outputs.size(),
             reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(w.storage)+w.byte_offset),bytes);
        p.calls.push_back(std::move(call));
    }
    p.tasks.resize(s.groups);
    std::vector<aks_graph_node> nodes;
    for (uint32_t i=0;i<s.groups;++i) {
        const auto &g=s.group_specs[i]; auto &tasks=p.tasks[i];
        for (uint32_t j=0;j<g.pieces;++j) {
            const auto &piece=g.piece_specs[j];
            require(piece.call<p.calls.size(),"invalid program task source");
            const auto &source=p.calls[piece.call]->tasks;
            require(piece.first<=source.size() && piece.count<=source.size()-piece.first,"program task range overflow");
            tasks.insert(tasks.end(),source.begin()+piece.first,source.begin()+piece.first+piece.count);
        }
        require(g.policy<=AKS_POOL_STATIC_PARTICIPANT && tasks.size()<=UINT64_MAX-p.task_count,
                "invalid program task group");
        require(g.policy!=AKS_POOL_STATIC_COMPANION || (!s.contract.ready && tasks.size()>=2),
                "invalid program companion group");
        require(g.policy!=AKS_POOL_STATIC_PARTICIPANT || (!s.contract.ready && s.contract.workers>=2 &&
                tasks.size()>=s.contract.workers && tasks.size()%s.contract.workers==0),
                "invalid program participant group");
        p.task_count+=tasks.size();
        p.stages.push_back({tasks.data(),tasks.size(),g.policy});
        nodes.push_back({tasks.data(),tasks.size(),g.parents,g.dependencies});
    }
    if (s.contract.ready)
        require(p.owner->create_graph(nodes.data(),nodes.size(),&p.graph)==0,"native program graph creation failed");
}
extern "C" int aks_program_prepare(aks_native_program *program,const aks_buffer *buffers,uint32_t count,
    uint64_t budget,aks_program_prepared **out,char *error,size_t capacity) {
    if (out) *out=nullptr;
    return checked(error,capacity,[&] {
        require(out,"missing prepared program output");
        auto lock=acquire_program(program);
        auto prepared=std::make_unique<aks_program_prepared>();
        prepared->owner=program;
        bind_program(*prepared,buffers,count,budget);
        require(program->bindings<std::numeric_limits<size_t>::max(),"too many program bindings");
        ++program->bindings;
        *out=prepared.release();
    });
}
extern "C" int aks_program_replay(aks_program_prepared *prepared,aks_pool_result *result,char *error,size_t capacity) {
    if (result) *result={0,UINT64_MAX,0};
    return checked(error,capacity,[&] {
        require(prepared && result,"missing prepared program/result");
        auto *program=prepared->owner;
        auto lock=acquire_program(program);
        auto *provider=program->provider.get();
        check_target(*aks_exported_program.pool,!aks_exported_program.contract.ready);
        if (prepared->graph) {
            { std::lock_guard<std::mutex> activity(provider->activity_mutex); provider->active=program; }
            int status=program->run_graph(provider->pool,prepared->graph,result);
            { std::lock_guard<std::mutex> activity(provider->activity_mutex); provider->active=nullptr; }
            if (status) throw Error(AKS_NATIVE_EXECUTION,"native program ready execution failed: pool status="+std::to_string(status));
        } else {
            char detail[512];
            int status=run_pool(provider,program,prepared->stages.data(),prepared->stages.size(),result,detail,sizeof(detail));
            require(!status,detail,status);
        }
        require(result->completed==prepared->task_count,"incomplete native program",AKS_NATIVE_EXECUTION);
    });
}
extern "C" int aks_program_release(aks_program_prepared *prepared) {
    return checked(nullptr,0,[&] {
        require(prepared,"missing prepared program");
        auto lock=acquire_program(prepared->owner);
        --prepared->owner->bindings;
        delete prepared;
    });
}
extern "C" int aks_program_cancel(aks_native_program *program) {
    if (!program) return -AKS_NATIVE_INVALID;
    if (program->pid!=getpid()) return -AKS_NATIVE_FORKED;
    return cancel_pool(program->provider.get(),program);
}
extern "C" int aks_program_close(aks_native_program *program) {
    return checked(nullptr,0,[&] {
        auto lock=acquire_program(program);
        require(!program->bindings,"program has prepared bindings",AKS_NATIVE_BUSY);
        lock.unlock(); delete program;
    });
}
