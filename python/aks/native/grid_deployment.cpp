#include "grid_deployment_internal.h"
#include "grid_program.h"
#define AKS_PROGRAM_RUNTIME
#include "deployment.cpp"

struct aks_source_grid {
    pid_t pid=getpid();
    std::mutex mutex;
    size_t bindings=0;
    std::unique_ptr<aks_native_operator> provider;
    aks_grid_partition_fn partition=nullptr;
    aks_detail::bound_range_fn direct_range=nullptr;
    decltype(&aks_grid_set_partition) set_partition=nullptr;
    aks_native_executor_interface shared{};
    decltype(&aks_grid_create) create=nullptr;
    decltype(&aks_grid_create_slots) create_slots=nullptr;
    decltype(&aks_graph_destroy) destroy=nullptr;
    decltype(&aks_graph_sequence_create) create_sequence=nullptr;
    decltype(&aks_graph_sequence_destroy) destroy_sequence=nullptr;
    decltype(&aks_pool_run_graph_sequence) run_sequence=nullptr;
};
struct GridFrame {
    std::vector<TaskStorage> storage;
    std::vector<std::vector<aks_grid_pointer>> inputs,outputs;
    std::vector<aks_grid_stage> stages;
};
struct GridCopy { uintptr_t source,destination; size_t bytes; };
struct aks_source_grid_call {
    aks_source_grid *owner=nullptr;
    std::vector<GridFrame> frames;
    std::vector<aks_graph*> graphs;
    std::vector<std::unique_ptr<aks_detail::grid_program>> host_grids;
    aks_graph_sequence *sequence=nullptr;
    std::vector<aks_grid_stage> local_stages;
    void *local_inputs[2]={nullptr,nullptr};
    std::vector<GridCopy> copies;
    std::vector<V> binding_strides;
    uint64_t tasks=0;
    ~aks_source_grid_call() {
        if (owner && owner->pid==getpid()) {
            if (sequence) owner->destroy_sequence(sequence);
            for (auto *graph:graphs) owner->destroy(graph);
        }
    }
};
static std::unique_lock<std::mutex> acquire_grid(aks_source_grid *e) {
    require(e,"missing source grid");
    require(e->pid==getpid(),"grid inherited across fork",AKS_NATIVE_FORKED);
    std::unique_lock<std::mutex> lock(e->mutex,std::try_to_lock);
    require(lock.owns_lock(),"source grid already in use",AKS_NATIVE_BUSY);
    return lock;
}
extern "C" int aks_source_grid_contract(aks_operator_contract *out) {
    if (!out) return AKS_NATIVE_INVALID;
    *out=aks_exported_grid.provider->contract; return 0;
}
extern "C" int aks_source_grid_requirements(aks_execution_requirements *out) {
    const auto &spec=*aks_exported_grid.provider;
    return describe_requirements(spec,out,spec.pool_file>=0);
}
extern "C" int aks_source_grid_tensor_contract(uint32_t output,uint32_t index,aks_tensor_contract *out) {
    const auto &s=*aks_exported_grid.provider;
    if (!out || output>1 || index>=(output?s.contract.outputs:s.contract.inputs)) return AKS_NATIVE_INVALID;
    *out=(output?s.outputs:s.inputs)[index]; return 0;
}
static int open_grid(const char *root,const int32_t *cpus,uint32_t count,
    const aks_native_executor_interface *shared,aks_source_grid **out,char *error,size_t capacity,
    const aks_execution_requirements *resources=nullptr,bool host_team=false) {
    if (out) *out=nullptr;
    return checked(error,capacity,[&] {
        require(out,"missing grid output");
        const auto &spec=*aks_exported_grid.provider;
        require(host_team || !aks_exported_grid.programs || spec.pool_file>=0,
                "this grid requires a host thread team");
        if (shared) {
            require(aks_exported_grid.programs && shared->abi==AKS_NATIVE_EXECUTOR_INTERFACE &&
                    shared->size==sizeof(*shared) && shared->runtime_library && shared->run_sequence,
                    "incompatible grid executor interface");
            require(spec.pool_file>=0 && static_cast<uint32_t>(spec.pool_file)<spec.files &&
                    shared->runtime_sha256[64]==0 &&
                    !std::strcmp(shared->runtime_sha256,spec.file_specs[spec.pool_file].sha256),
                    "shared grid runtime identity mismatch");
        }
        auto e=std::make_unique<aks_source_grid>();
        aks_native_operator *provider=nullptr;
        char detail[512];
        int status=open_operator(spec,root,cpus,count,shared?&shared->stages:nullptr,&provider,detail,sizeof(detail),resources,host_team);
        require(!status,detail,status);
        e->provider.reset(provider);
        if (aks_exported_grid.has_partition) {
            auto *library=provider->load(file_path(root,"runtime/partition.so"));
            e->partition=symbol<aks_grid_partition_fn>(library,"armkit_run_grid_partition");
            e->direct_range=reinterpret_cast<aks_detail::bound_range_fn>(dlsym(library,"armkit_run_bound_range"));
        }
        if (shared) e->shared=*shared;
        if (aks_exported_grid.programs && !host_team) {
            require(shared || provider->pool_library,"nonempty grid needs grid runtime");
            auto *lib=shared?shared->runtime_library:provider->pool_library;
            if (e->partition)
                e->set_partition=symbol<decltype(e->set_partition)>(lib,"aks_grid_set_partition");
            e->create=symbol<decltype(e->create)>(lib,"aks_grid_create");
            e->create_slots=symbol<decltype(e->create_slots)>(lib,"aks_grid_create_slots");
            e->destroy=symbol<decltype(e->destroy)>(lib,"aks_graph_destroy");
            e->create_sequence=symbol<decltype(e->create_sequence)>(lib,"aks_graph_sequence_create");
            e->destroy_sequence=symbol<decltype(e->destroy_sequence)>(lib,"aks_graph_sequence_destroy");
            e->run_sequence=symbol<decltype(e->run_sequence)>(lib,"aks_pool_run_graph_sequence");
            if (!shared) provider->run_sequence=e->run_sequence;
        }
        *out=e.release();
    });
}
extern "C" int aks_source_grid_open(const char *root,const int32_t *cpus,uint32_t count,
    aks_source_grid **out,char *error,size_t capacity) {
    return open_grid(root,cpus,count,nullptr,out,error,capacity);
}
extern "C" int aks_source_grid_open_host(const char *root,aks_source_grid **out,char *error,size_t capacity) {
    return open_grid(root,nullptr,0,nullptr,out,error,capacity,nullptr,true);
}
extern "C" int aks_source_grid_host_worker_check(aks_source_grid *e,char *error,size_t capacity) {
    return checked(error,capacity,[&] {
        require(e && e->provider->host_team && e->pid==getpid(),"invalid host grid");
        check_target(*e->provider->spec,true);
    });
}
extern "C" int aks_source_grid_open_configured(const char *root,const int32_t *cpus,uint32_t count,
    const aks_execution_requirements *resources,aks_source_grid **out,char *error,size_t capacity) {
    if (!resources) {
        if (out) *out=nullptr;
        message(error,capacity,"missing execution requirements"); return AKS_NATIVE_INVALID;
    }
    return open_grid(root,cpus,count,nullptr,out,error,capacity,resources);
}
extern "C" int aks_source_grid_open_shared(const char *root,const aks_native_executor_interface *shared,
    aks_source_grid **out,char *error,size_t capacity) {
    if (!shared) {
        if (out) *out=nullptr;
        message(error,capacity,"missing grid executor interface"); return AKS_NATIVE_INVALID;
    }
    return open_grid(root,nullptr,0,shared,out,error,capacity);
}
extern "C" int aks_source_grid_get_pool_view(aks_source_grid *e,uint32_t workers,
    aks_native_pool_interface *out,char *error,size_t capacity) {
    if (out) *out={};
    return checked(error,capacity,[&] {
        auto lock=acquire_grid(e); char detail[512]{};
        int status=describe_pool_view(e->provider.get(),workers,out,detail,sizeof(detail));
        require(!status,detail,status);
    });
}
extern "C" int aks_source_grid_get_executor(aks_source_grid *e,uint32_t workers,
    aks_native_executor_interface *out,char *error,size_t capacity) {
    if (out) *out={};
    return checked(error,capacity,[&] {
        auto lock=acquire_grid(e); char detail[512]{};
        int status=describe_executor(e->provider.get(),workers,out,detail,sizeof(detail));
        require(!status,detail,status);
    });
}
static uint64_t extent_bytes(const Tensor &t) {
    I n=1;
    for (auto extent:t.shape) n=narrow(Wide(n)*extent);
    return static_cast<uint64_t>(narrow(Wide(n)*t.item));
}
static bool duplicate_output(uint32_t i,uint32_t j) {
    const auto &s=aks_exported_grid;
    for (uint32_t k=0;k<s.copies;++k) {
        auto c=s.copy_specs[k];
        if ((c.source==i && c.destination==j) || (c.source==j && c.destination==i)) return true;
        for (uint32_t q=0;q<k;++q) if (c.source==s.copy_specs[q].source &&
            ((c.destination==i && s.copy_specs[q].destination==j) ||
             (c.destination==j && s.copy_specs[q].destination==i))) return true;
    }
    return false;
}
using PhaseBindings = std::vector<std::vector<aks_task>>;
static void append_grid(aks_source_grid_call &call, const aks_grid_stage *stages,
        uint64_t count, const uint64_t *shape, uint32_t rank, uint64_t slots,
        PhaseBindings *replacement) {
    if (replacement) {
        replacement->emplace_back();
        for (size_t i=0;i<count;++i) replacement->back().push_back(stages[i].task);
        return;
    }
    auto *e = call.owner;
    if (e->provider->host_team) {
        uint64_t programs;
        require(!aks_detail::grid_extent(stages, count, shape, rank, slots, programs),
                "invalid host grid template", AKS_NATIVE_EXECUTION);
        auto grid = std::make_unique<aks_detail::grid_program>(stages, count, shape, rank, programs, slots);
        grid->prepare_host(e->provider->spec->contract.workers);
        if (e->partition) require(grid->set_partition(e->partition,e->direct_range),"invalid grid partition");
        call.host_grids.push_back(std::move(grid));
    } else {
        aks_graph *graph = nullptr;
        int status = slots ? e->create_slots(stages, count, shape, rank, slots, &graph)
                           : e->create(stages, count, shape, rank, &graph);
        require(!status, "grid template creation failed", AKS_NATIVE_EXECUTION);
        call.graphs.push_back(graph);
        if (e->partition)
            require(!e->set_partition(graph,e->partition),"grid partition binding failed",AKS_NATIVE_EXECUTION);
    }
}

static void bind_grid(aks_source_grid_call &call,aks_source_grid *e,
    const aks_buffer *inputs,uint32_t ni,const aks_buffer *outputs,uint32_t no,
    void *workspace,uint64_t bytes,PhaseBindings *replacement=nullptr) {
    const auto &s=aks_exported_grid;
    const auto &p=*s.provider;
    call.owner=e;
    check_target(p,!p.contract.workers);
    require(ni==p.contract.inputs && no==p.contract.outputs && (!ni||inputs) && (!no||outputs),"grid tensor count mismatch");
    require(s.rank>0 && s.rank<=3,"invalid grid rank");
    std::vector<Tensor> roots;
    roots.reserve(ni+no+s.temporaries);
    for (uint32_t i=0;i<ni;++i) roots.push_back(tensor(inputs[i],p.inputs[i],false,false));
    for (uint32_t i=0;i<no;++i) roots.push_back(tensor(outputs[i],p.outputs[i],true,false));
    if (e->provider->host_team && !replacement) {
        for (const auto &root:roots) call.binding_strides.push_back(root.strides);
    }
    uintptr_t scratch=reinterpret_cast<uintptr_t>(workspace);
    require(bytes>=p.contract.workspace_bytes && (!bytes||workspace) && scratch%s.workspace_alignment==0 &&
        Wide(scratch)+bytes<=std::numeric_limits<uintptr_t>::max(),"invalid grid workspace");
    Span scratch_span{scratch,scratch+bytes};
    for (auto &t:roots) require(!overlaps(scratch_span,t.extent),"workspace overlaps tensor");
    for (uint32_t i=0;i<ni;++i) {
        const auto &t=roots[i];
        uint8_t flags=p.input_access?p.input_access[i]:2;
        if (flags&1) {
            require(!(flags&4)||inputs[i].writable==1,"modified input is readonly");
            I compact=1; bool empty=extent_bytes(t)==0;
            for (size_t a=t.shape.size();a-->0;) {
                require(empty || t.shape[a]<=1 || t.strides[a]==compact,"reference input must be contiguous");
                compact=narrow(Wide(compact)*std::max(I(1),t.shape[a]));
            }
            for (uint32_t j=0;j<ni;++j) if (i!=j)
                require(!overlaps(t.extent,roots[j].extent),"reference input aliases another input");
        }
        if (s.binding_guards) {
            const auto &g=s.binding_guards[i];
            for (size_t a=0;a<t.shape.size();++a)
                require(Wide(t.strides[a])*t.item==g.byte_strides[a],"preparation input strides changed");
            for (uint32_t j=0;j<i;++j) {
                const auto &h=s.binding_guards[j];
                if (g.storage==h.storage)
                    require(Wide(t.pointer)-roots[j].pointer==Wide(g.offset)-h.offset,"preparation input aliases changed");
                else require(!overlaps(t.extent,roots[j].extent),"preparation input aliases changed");
            }
        }
    }
    for (uint32_t i=0;i<no;++i) {
        const auto &t=roots[ni+i];
        for (uint32_t j=0;j<ni;++j) require(!overlaps(t.extent,roots[j].extent),"grid output aliases input");
        for (uint32_t j=0;j<i;++j) if (overlaps(t.extent,roots[ni+j].extent)) {
            const auto &v=roots[ni+j];
            require(duplicate_output(i,j) && t.pointer==v.pointer && t.shape==v.shape &&
                t.strides==v.strides && t.item==v.item,"grid outputs overlap");
        }
    }
    for (uint32_t i=0;i<s.copies;++i) {
        auto c=s.copy_specs[i];
        require(c.source<no && c.destination<no,"invalid grid output copy");
        const auto &a=roots[ni+c.source], &b=roots[ni+c.destination];
        require(a.shape==b.shape && a.item==b.item,"grid copy contracts differ");
        call.copies.push_back({a.pointer,b.pointer,static_cast<size_t>(extent_bytes(a))});
    }
    if (!s.programs) return;
    if (s.aligned_workspace) scratch+=(uint64_t(0)-scratch)&63;
    std::vector<aks_buffer> temporary_buffers(s.temporaries);
    for (uint32_t i=0;i<s.temporaries;++i) {
        const auto &temp=s.temporary_specs[i];
        require(temp.offset<=bytes,"invalid grid temporary offset");
        auto &b=temporary_buffers[i];
        b={workspace,bytes,temp.offset,temp.tensor.dtype,temp.tensor.rank,temp.tensor.shape,nullptr,1};
        auto t=tensor(b,temp.tensor,true,false);
        require(temp.offset+extent_bytes(t)<=s.program_stride,"temporary exceeds program workspace");
        roots.push_back(std::move(t));
    }
    call.frames.resize(s.groups);
    call.graphs.reserve(s.groups+1);
    auto pointer=[&](const aks_grid_bind_spec &v,TaskStorage &storage,bool output,aks_grid_pointer &step,uint32_t abi) -> void* {
        step=v.step;
        if (v.kind==2) { require(step.coordinate_axis>=0 && step.coordinate_axis<3,"invalid grid coordinate"); return nullptr; }
        if (v.kind==1) {
            require(step.coordinate_axis>=0 && step.coordinate_axis<=64,"invalid unused operand rank");
            if (!output) storage.strides.insert(storage.strides.end(),step.coordinate_axis,0);
            step={0,-1}; return nullptr;
        }
        if (v.kind==3) { step={0,-1}; return reinterpret_cast<void*>(scratch); }
        require(v.kind==0 && v.view.root<roots.size(),"invalid grid tensor binding");
        V strides;
        auto value=view(v.view,roots[v.view.root],strides);
        if (!output || abi==3) storage.strides.insert(storage.strides.end(),strides.begin(),strides.end());
        return reinterpret_cast<void*>(value);
    };
    for (uint32_t d=0;d<s.groups;++d) {
        const auto &domain=s.group_specs[d]; auto &frame=call.frames[d];
        frame.storage.resize(domain.tasks); frame.inputs.resize(domain.tasks); frame.outputs.resize(domain.tasks);
        frame.stages.resize(domain.tasks);
        uint64_t programs=1;
        require(domain.rank>0 && domain.rank<=3,"invalid domain rank");
        for (uint32_t a=0;a<domain.rank;++a) programs=narrow(Wide(programs)*domain.shape[a]);
        for (uint32_t i=0;i<domain.tasks;++i) {
            const auto &t=domain.task_specs[i]; auto &storage=frame.storage[i];
            require(t.library<e->provider->functions.size(),"invalid grid library");
            auto &in=frame.inputs[i]; auto &out=frame.outputs[i];
            in.resize(t.inputs); out.resize(t.outputs);
            for (uint32_t j=0;j<t.inputs;++j) storage.inputs.push_back(pointer(t.input_specs[j],storage,false,in[j],t.abi));
            for (uint32_t j=0;j<t.outputs;++j) storage.outputs.push_back(pointer(t.output_specs[j],storage,true,out[j],t.abi));
            require(t.workspace<=bytes && Wide(scratch)+t.workspace<=scratch_span.high,"grid stage exceeds workspace");
            aks_task task{e->provider->functions[t.library],storage.inputs.data(),storage.outputs.data(),storage.strides.data(),reinterpret_cast<void*>(scratch+t.workspace)};
            frame.stages[i]={task,in.data(),in.size(),out.data(),out.size(),t.workspace_step,t.dependencies,t.parents};
        }
        if (s.domain_library<0) {
            append_grid(call,frame.stages.data(),domain.tasks,domain.shape,domain.rank,domain.slots,replacement);
            call.tasks=narrow(Wide(call.tasks)+Wide(programs)*domain.tasks);
        }
    }
    if (s.domain_library>=0) {
        require(static_cast<size_t>(s.domain_library)<e->provider->functions.size(),"invalid domain adapter");
        for (const auto &frame:call.frames) for (auto stage:frame.stages) call.local_stages.push_back(stage);
        call.local_inputs[0]=call.local_stages.data();
        aks_task task{e->provider->functions[s.domain_library],call.local_inputs,nullptr,nullptr,reinterpret_cast<void*>(scratch)};
        aks_grid_pointer rules[2]={{0,-1},{0,0}};
        aks_grid_stage wrapper{task,rules,2,nullptr,0,s.domain_stride,nullptr,0};
        append_grid(call,&wrapper,1,&s.domain_count,1,s.domain_slots,replacement);
        call.tasks=s.domain_count;
    }
    if (!e->provider->host_team) {
        require(!e->create_sequence(call.graphs.data(),call.graphs.size(),&call.sequence),"grid sequence creation failed",AKS_NATIVE_EXECUTION);
    }
}
extern "C" int aks_source_grid_host_rebind(aks_source_grid_call *call,const aks_storage_binding *bindings,
        uint32_t count,void *workspace,uint64_t bytes,char *error,size_t capacity) {
    return checked(error,capacity,[&] {
        require(call && call->owner->provider->host_team,"missing host grid call");
        auto lock=acquire_grid(call->owner);
        const auto &p=*aks_exported_grid.provider;
        require(count==call->binding_strides.size() && (!count || bindings),"grid root count mismatch");
        std::vector<aks_buffer> descriptors(count);
        for (size_t i=0;i<count;++i) {
            const auto &b=bindings[i];
            const auto &t=i<p.contract.inputs?p.inputs[i]:p.outputs[i-p.contract.inputs];
            descriptors[i]={b.storage,b.storage_bytes,b.byte_offset,t.dtype,t.rank,t.shape,
                            call->binding_strides[i].data(),b.writable};
        }
        aks_source_grid_call staged;
        PhaseBindings phases;
        bind_grid(staged,call->owner,descriptors.data(),p.contract.inputs,
                  p.contract.outputs?descriptors.data()+p.contract.inputs:nullptr,p.contract.outputs,
                  workspace,bytes,&phases);
        require(phases.size()==call->host_grids.size(),"grid phase count changed");
        for (size_t i=0;i<phases.size();++i)
            require(call->host_grids[i]->valid_binding(phases[i].data(),phases[i].size()),"invalid grid phase binding");
        // All phases passed preflight. Rebind copies their bases and borrows the
        // stride arrays; keep the replacement storage alive for the next replay.
        for (size_t i=0;i<phases.size();++i)
            call->host_grids[i]->rebind(phases[i].data(),phases[i].size());
        call->frames.swap(staged.frames);
        call->local_stages.swap(staged.local_stages);
        call->local_inputs[0]=call->local_stages.data();
        call->copies.swap(staged.copies);
    });
}
extern "C" int aks_source_grid_host_phases(const aks_source_grid_call *call,uint32_t *out) {
    if (!call || !out || !call->owner->provider->host_team) return AKS_NATIVE_INVALID;
    *out=static_cast<uint32_t>(call->host_grids.size()+!call->copies.empty());
    return AKS_NATIVE_OK;
}
extern "C" int aks_source_grid_host_extent(const aks_source_grid_call *call,uint32_t phase,aks_phase_extent *extent) {
    if (!call || !extent || !call->owner->provider->host_team) return AKS_NATIVE_INVALID;
    if (phase<call->host_grids.size()) {
        const auto &grid=*call->host_grids[phase];
        *extent={grid.program_count(),grid.host_slots()};
    } else if (phase==call->host_grids.size() && !call->copies.empty()) {
        *extent={1,1};
    } else return AKS_NATIVE_INVALID;
    return AKS_NATIVE_OK;
}
static void finish_copies(aks_source_grid_call *call) {
    for (const auto &copy:call->copies) if (copy.bytes && copy.source!=copy.destination)
        std::memcpy(reinterpret_cast<void*>(copy.destination),reinterpret_cast<void*>(copy.source),copy.bytes);
}
extern "C" int aks_source_grid_host_run_range(aks_source_grid_call *call,uint32_t phase,uint32_t slot,
        uint64_t begin,uint64_t end,aks_pool_result *result) {
    if (!result) return AKS_NATIVE_INVALID;
    *result={0,UINT64_MAX,0};
    aks_phase_extent extent{};
    if (aks_source_grid_host_extent(call,phase,&extent) || begin>end || end>extent.count)
        return AKS_NATIVE_INVALID;
    if (begin==end) return AKS_NATIVE_OK;
    if (slot>=extent.slots) return AKS_NATIVE_INVALID;
    if (phase==call->host_grids.size()) finish_copies(call);
    else if (call->host_grids[phase]->host_range(slot,begin,end,*result)) return AKS_NATIVE_EXECUTION;
    return AKS_NATIVE_OK;
}
extern "C" int aks_source_grid_host_run_worker(aks_source_grid_call *call,uint32_t phase,
        uint32_t lane,uint32_t team,aks_pool_result *result) {
    if (!result) return AKS_NATIVE_INVALID;
    *result={0,UINT64_MAX,0};
    if (!call || !call->owner->provider->host_team || lane>=team ||
        team>std::max(1u,call->owner->provider->spec->contract.workers)) return AKS_NATIVE_INVALID;
    if (phase<call->host_grids.size()) {
        return call->host_grids[phase]->host_worker(lane,team,*result) ? AKS_NATIVE_EXECUTION : AKS_NATIVE_OK;
    }
    if (phase!=call->host_grids.size() || call->copies.empty()) return AKS_NATIVE_INVALID;
    if (!lane) finish_copies(call);
    return AKS_NATIVE_OK;
}
static void execute_grid(aks_source_grid_call &call,aks_pool_result *result) {
    auto *e=call.owner; auto *p=e->provider.get();
    require(!p->host_team,"use the host-team phase entry for this grid");
    check_target(*p->spec,!p->spec->contract.workers);
    if (call.sequence) {
        char detail[512]{};
        int status=e->shared.stages.context
            ? e->shared.run_sequence(e->shared.stages.context,e,call.sequence,result,detail,sizeof(detail))
            : run_sequence_pool(p,e,call.sequence,result,detail,sizeof(detail));
        require(!status,detail,status);
    }
    require(result->completed==call.tasks,"incomplete grid execution",AKS_NATIVE_EXECUTION);
    for (const auto &copy:call.copies) if (copy.bytes && copy.source!=copy.destination)
        std::memcpy(reinterpret_cast<void*>(copy.destination),reinterpret_cast<void*>(copy.source),copy.bytes);
}
extern "C" int aks_source_grid_prepare(aks_source_grid *e,const aks_buffer *in,uint32_t ni,
    const aks_buffer *out,uint32_t no,void *work,uint64_t bytes,aks_source_grid_call **result,char *error,size_t capacity) {
    if (result) *result=nullptr;
    return checked(error,capacity,[&] {
        require(result,"missing prepared output"); auto lock=acquire_grid(e);
        auto call=std::make_unique<aks_source_grid_call>(); bind_grid(*call,e,in,ni,out,no,work,bytes);
        require(e->bindings<std::numeric_limits<size_t>::max(),"too many prepared calls");
        ++e->bindings; *result=call.release();
    });
}
extern "C" int aks_source_grid_replay(aks_source_grid_call *call,aks_pool_result *result,char *error,size_t capacity) {
    if (result) *result={0,UINT64_MAX,0};
    return checked(error,capacity,[&] {
        require(call && result,"missing prepared call/result"); auto lock=acquire_grid(call->owner);
        execute_grid(*call,result);
    });
}
extern "C" int aks_source_grid_run(aks_source_grid *e,const aks_buffer *in,uint32_t ni,const aks_buffer *out,uint32_t no,
    void *work,uint64_t bytes,aks_pool_result *result,char *error,size_t capacity) {
    if (result) *result={0,UINT64_MAX,0};
    return checked(error,capacity,[&] {
        require(result,"missing result"); auto lock=acquire_grid(e);
        aks_source_grid_call call; bind_grid(call,e,in,ni,out,no,work,bytes); execute_grid(call,result);
    });
}
extern "C" int aks_source_grid_release(aks_source_grid_call *call) {
    return checked(nullptr,0,[&] {
        require(call,"missing grid call"); auto lock=acquire_grid(call->owner);
        --call->owner->bindings; delete call;
    });
}
extern "C" int aks_source_grid_cancel(aks_source_grid *e) {
    if (!e) return -AKS_NATIVE_INVALID;
    if (e->pid!=getpid()) return -AKS_NATIVE_FORKED;
    return e->shared.stages.context ? e->shared.stages.cancel(e->shared.stages.context,e)
                                    : cancel_pool(e->provider.get(),e);
}
extern "C" int aks_source_grid_close(aks_source_grid *e) {
    return checked(nullptr,0,[&] {
        auto lock=acquire_grid(e); require(!e->bindings,"grid has prepared calls",AKS_NATIVE_BUSY);
        { std::lock_guard<std::mutex> references(e->provider->references_mutex);
          require(!e->provider->attachments,"grid has pool borrowers",AKS_NATIVE_BUSY); }
        lock.unlock(); delete e;
    });
}
