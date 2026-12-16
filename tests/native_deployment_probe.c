#define _GNU_SOURCE
#include <aks/deployment.h>
#include <dlfcn.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef AKS_NATIVE_SHARED_POOL_PROBE
#include <dirent.h>
#include <pthread.h>
static int thread_count(void) {
    DIR *directory=opendir("/proc/self/task");
    if (!directory) return -1;
    int count=0; struct dirent *entry;
    while ((entry=readdir(directory))) if (entry->d_name[0]!='.') ++count;
    closedir(directory); return count;
}
typedef struct {
    aks_native_prepared *call;
    int (*replay)(aks_native_prepared*,aks_pool_result*,char*,size_t);
    pthread_barrier_t *barrier;
    unsigned good,busy,bad;
} stress_state;
static void *stress(void *raw) {
    stress_state *state=raw;
    pthread_barrier_wait(state->barrier);
    for (unsigned i=0;i<256;++i) {
        char error[128]; aks_pool_result result;
        int status=state->replay(state->call,&result,error,sizeof(error));
        if (!status && result.completed) ++state->good;
        else if (status==AKS_NATIVE_BUSY && !result.completed) ++state->busy;
        else ++state->bad;
        sched_yield();
    }
    return NULL;
}
#ifdef AKS_NATIVE_BUDGET_POOL_PROBE
static int record_cpu(void **inputs,void **outputs,const int64_t *strides,void *workspace) {
    (void)inputs; (void)strides; (void)workspace;
    *(int*)outputs[0]=sched_getcpu();
    return 0;
}
typedef struct {
    aks_native_pool_interface view;
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    int entered,proceed,status;
    aks_pool_result result;
} blocked_view;
static int block_task(void **inputs,void **outputs,const int64_t *strides,void *workspace) {
    (void)outputs; (void)strides; (void)workspace;
    blocked_view *state=inputs[0];
    pthread_mutex_lock(&state->mutex);
    state->entered=1;
    pthread_cond_signal(&state->condition);
    while (!state->proceed) pthread_cond_wait(&state->condition,&state->mutex);
    pthread_mutex_unlock(&state->mutex);
    return 0;
}
static void *run_blocked_view(void *raw) {
    blocked_view *state=raw;
    void *inputs[]={state};
    aks_task task={block_task,inputs,NULL,NULL,NULL};
    aks_stage stage={&task,1,AKS_POOL_STATIC};
    char error[128];
    state->status=state->view.run(state->view.context,state,&stage,1,
                                  &state->result,error,sizeof(error));
    return NULL;
}
#endif
#endif

#define CHECK(c) do { if (!(c)) { fprintf(stderr,"probe failed line %d: %s\n",__LINE__,error); return 1; } } while (0)
static unsigned itemsize(unsigned type) {
    return type==AKS_F64?8:(type==AKS_F32 || type==AKS_I32)?4:(type==AKS_F16 || type==AKS_BF16)?2:1;
}
static uint64_t elements(const aks_buffer *b) {
    uint64_t n=1; for (unsigned i=0;i<b->rank;++i) n*=b->shape[i]; return n;
}
static uint64_t address(const aks_buffer *b,uint64_t linear) {
    int64_t offset=0;
    for (unsigned i=b->rank;i-->0;) { offset+=(int64_t)(linear%b->shape[i])*b->strides[i]; linear/=b->shape[i]; }
    return b->byte_offset+offset*itemsize(b->dtype);
}
static void store(void *p,unsigned type,int value) {
    if (type==AKS_F32) *(float*)p=(float)value;
    else if (type==AKS_F64) *(double*)p=(double)value;
    else if (type==AKS_I32) *(int32_t*)p=value;
    else if (type==AKS_F16) *(uint16_t*)p=value==1?0x3c00:0x4000;
    else if (type==AKS_BF16) *(uint16_t*)p=value==1?0x3f80:0x4000;
    else *(int8_t*)p=(int8_t)value;
}
static double load(void *p,unsigned type) {
    if (type==AKS_F32) return *(float*)p;
    if (type==AKS_F64) return *(double*)p;
    if (type==AKS_I32) return *(int32_t*)p;
    if (type==AKS_F16) return *(uint16_t*)p==0x3c00?1:2;
    if (type==AKS_BF16) return *(uint16_t*)p==0x3f80?1:2;
    return *(int8_t*)p;
}
int main(int argc,char **argv) {
    char error[1024]={0};
#ifdef AKS_NATIVE_SHARED_POOL_PROBE
    CHECK(argc==6);
#else
    CHECK(argc==4);
#endif
    void *library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if (!library) { fprintf(stderr,"%s\n",dlerror()); return 2; }
    int (*contract)(aks_operator_contract*)=dlsym(library,"aks_native_contract");
    int (*tensor_contract)(uint32_t,uint32_t,aks_tensor_contract*)=dlsym(library,"aks_native_tensor_contract");
    int (*open_op)(const char*,const int32_t*,uint32_t,aks_native_operator**,char*,size_t)=dlsym(library,"aks_native_open");
    int (*run)(aks_native_operator*,const aks_buffer*,uint32_t,const aks_buffer*,uint32_t,void*,uint64_t,aks_pool_result*,char*,size_t)=dlsym(library,"aks_native_run");
    int (*close_op)(aks_native_operator*)=dlsym(library,"aks_native_close");
    CHECK(contract && tensor_contract && open_op && run && close_op);
#ifdef AKS_NATIVE_REPLAY_PROBE
    int (*prepare)(aks_native_operator*,const aks_buffer*,uint32_t,const aks_buffer*,uint32_t,void*,uint64_t,aks_native_prepared**,char*,size_t)=dlsym(library,"aks_native_prepare");
    int (*replay)(aks_native_prepared*,aks_pool_result*,char*,size_t)=dlsym(library,"aks_native_replay");
    int (*release)(aks_native_prepared*)=dlsym(library,"aks_native_release");
    CHECK(prepare && replay && release);
#endif
    aks_operator_contract spec;
    CHECK(!contract(&spec) && spec.abi==AKS_DEPLOYMENT_ABI && spec.inputs<=8 && spec.outputs<=8 && spec.workers<=256);
    cpu_set_t allowed; CPU_ZERO(&allowed); CHECK(!sched_getaffinity(0,sizeof(allowed),&allowed));
    int32_t cpus[256]; unsigned selected=0;
    for (unsigned i=0;i<CPU_SETSIZE && selected<spec.workers;++i) if (CPU_ISSET(i,&allowed)) cpus[selected++]=i;
    CHECK(selected==spec.workers);
    aks_native_operator *operator=NULL;
#ifdef AKS_NATIVE_SHARED_POOL_PROBE
    int (*get_pool)(aks_native_operator*,aks_native_pool_interface*,char*,size_t)=dlsym(library,"aks_native_get_pool");
    int (*open_shared)(const char*,const aks_native_pool_interface*,aks_native_operator**,char*,size_t)=dlsym(library,"aks_native_open_shared");
    int (*cancel_op)(aks_native_operator*)=dlsym(library,"aks_native_cancel");
    void *provider_library=dlopen(argv[4],RTLD_NOW|RTLD_LOCAL); CHECK(provider_library);
    int (*provider_open)(const char*,const int32_t*,uint32_t,aks_native_operator**,char*,size_t)=dlsym(provider_library,"aks_native_open");
    int (*provider_pool)(aks_native_operator*,aks_native_pool_interface*,char*,size_t)=dlsym(provider_library,"aks_native_get_pool");
    int (*provider_close)(aks_native_operator*)=dlsym(provider_library,"aks_native_close");
    int (*provider_cancel)(aks_native_operator*)=dlsym(provider_library,"aks_native_cancel");
    CHECK(get_pool && open_shared && cancel_op && provider_open && provider_pool && provider_close && provider_cancel);
    unsigned provider_workers=spec.workers;
#ifdef AKS_NATIVE_BUDGET_POOL_PROBE
    int (*provider_contract)(aks_operator_contract*)=dlsym(provider_library,"aks_native_contract");
    int (*provider_view)(aks_native_operator*,uint32_t,aks_native_pool_interface*,char*,size_t)=dlsym(provider_library,"aks_native_get_pool_view");
    int (*borrower_view)(aks_native_operator*,uint32_t,aks_native_pool_interface*,char*,size_t)=dlsym(library,"aks_native_get_pool_view");
    CHECK(provider_contract && provider_view && borrower_view);
    aks_operator_contract provider_spec;
    CHECK(!provider_contract(&provider_spec));
    provider_workers=provider_spec.workers;
    CHECK(provider_workers>spec.workers && provider_workers<=256 && spec.workers>0);
    selected=0;
    for (unsigned i=0;i<CPU_SETSIZE && selected<provider_workers;++i) if (CPU_ISSET(i,&allowed)) cpus[selected++]=i;
    CHECK(selected==provider_workers);
#endif
    aks_native_operator *provider=NULL,*sibling=NULL;
    int threads_before=thread_count(); CHECK(threads_before>0);
    CHECK(!provider_open(argv[5],cpus,selected,&provider,error,sizeof(error)));
    CHECK(thread_count()==threads_before+(int)provider_workers);
    aks_native_pool_interface pool,bad;
    CHECK(!provider_pool(provider,&pool,error,sizeof(error)));
#ifdef AKS_NATIVE_BUDGET_POOL_PROBE
    CHECK(provider_view(provider,0,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad.context);
    CHECK(provider_view(provider,provider_workers+1,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad.context);
    CHECK(provider_view(NULL,1,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad.context);
    CHECK(provider_view(provider,1,NULL,error,sizeof(error))==AKS_NATIVE_INVALID);
    for (unsigned workers=1;workers<=provider_workers;++workers) {
        aks_native_pool_interface view,again;
        CHECK(!provider_view(provider,workers,&view,error,sizeof(error)) && view.workers==workers);
        CHECK(!provider_view(provider,workers,&again,error,sizeof(error)) && view.context==again.context);
        CHECK(thread_count()==threads_before+(int)provider_workers);
        aks_task tasks[256]; void *outputs[256]; int observed[256];
        for (unsigned i=0;i<provider_workers;++i) {
            observed[i]=-1; outputs[i]=observed+i;
            tasks[i]=(aks_task){record_cpu,NULL,outputs+i,NULL,NULL};
        }
        aks_stage stage={tasks,provider_workers,AKS_POOL_STATIC};
        aks_pool_result counts;
        CHECK(!view.run(view.context,&view,&stage,1,&counts,error,sizeof(error)));
        CHECK(counts.completed==provider_workers);
        for (unsigned i=0;i<provider_workers;++i) {
            int found=0;
            for (unsigned j=0;j<workers;++j) if (observed[i]==cpus[j]) found=1;
            CHECK(found);
        }
        CHECK(view.cancel(view.context,&view)==0);
    }
    /* Hold a task open to check cross-budget exclusion without timing races. */
    for (unsigned active=0;active<2;++active) for (unsigned cancel=0;cancel<2;++cancel) {
        blocked_view state={0};
        aks_native_pool_interface other;
        CHECK(!provider_view(provider,active?provider_workers:1,&state.view,error,sizeof(error)));
        CHECK(!provider_view(provider,active?1:provider_workers,&other,error,sizeof(error)));
        CHECK(!pthread_mutex_init(&state.mutex,NULL) && !pthread_cond_init(&state.condition,NULL));
        pthread_t thread;
        CHECK(!pthread_create(&thread,NULL,run_blocked_view,&state));
        CHECK(!pthread_mutex_lock(&state.mutex));
        while (!state.entered) CHECK(!pthread_cond_wait(&state.condition,&state.mutex));
        CHECK(!pthread_mutex_unlock(&state.mutex));
        aks_pool_result counts={0};
        CHECK(other.run(other.context,&other,NULL,0,&counts,error,sizeof(error))==AKS_NATIVE_BUSY);
        CHECK(provider_view(provider,1,&bad,error,sizeof(error))==AKS_NATIVE_BUSY && !bad.context);
        CHECK(other.cancel(other.context,&other)==0 && provider_cancel(provider)==0);
        if (cancel) CHECK(state.view.cancel(state.view.context,&state)==1);
        CHECK(!pthread_mutex_lock(&state.mutex));
        state.proceed=1;
        CHECK(!pthread_cond_signal(&state.condition) && !pthread_mutex_unlock(&state.mutex));
        CHECK(!pthread_join(thread,NULL));
        CHECK(state.status==(cancel?AKS_NATIVE_EXECUTION:AKS_NATIVE_OK) && state.result.completed==1);
        CHECK(!other.run(other.context,&other,NULL,0,&counts,error,sizeof(error)));
        CHECK(!pthread_cond_destroy(&state.condition) && !pthread_mutex_destroy(&state.mutex));
    }
    puts("NATIVE_BUDGET_EXCLUSION_CANCEL_PASS");
    CHECK(!provider_view(provider,spec.workers,&pool,error,sizeof(error)));
    puts("NATIVE_BUDGET_VIEWS_CPU_PASS");
#endif
    for (unsigned i=0;i<6;++i) {
        bad=pool;
        if (i==0) ++bad.workers;
        if (i==1) ++bad.abi;
        if (i==2) --bad.size;
        if (i==3) bad.header_sha256[0]=bad.header_sha256[0]=='0'?'1':'0';
        if (i==4) bad.sme_bytes=0;
        if (i==5) bad.context=NULL;
        int rejected=open_shared(argv[2],&bad,&operator,error,sizeof(error));
        CHECK((rejected==AKS_NATIVE_INVALID || rejected==AKS_NATIVE_TARGET) && !operator);
    }
    CHECK(open_shared(argv[2],NULL,&operator,error,sizeof(error))==AKS_NATIVE_INVALID && !operator);
    int status=open_shared(argv[2],&pool,&operator,error,sizeof(error));
    CHECK(!status && operator);
    CHECK(!open_shared(argv[2],&pool,&sibling,error,sizeof(error)) && sibling);
    CHECK(thread_count()==threads_before+(int)provider_workers);
    CHECK(provider_close(provider)==AKS_NATIVE_BUSY);
    CHECK(get_pool(operator,&bad,error,sizeof(error))==AKS_NATIVE_INVALID);
#ifdef AKS_NATIVE_BUDGET_POOL_PROBE
    CHECK(borrower_view(operator,1,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad.context);
#endif
    CHECK(cancel_op(operator)==0 && provider_cancel(provider)==0);
#else
    int status=open_op(argv[2],cpus,selected,&operator,error,sizeof(error));
#endif
    if (!strcmp(argv[3],"reject")) { CHECK(status==AKS_NATIVE_IO && operator==NULL); puts("NATIVE_DEPLOYMENT_REJECT_PASS"); dlclose(library); return 0; }
    CHECK(!status && operator);
    aks_buffer inputs[8]={0},outputs[8]={0};
    for (unsigned output=0;output<2;++output) {
        unsigned count=output?spec.outputs:spec.inputs;
        aks_buffer *buffers=output?outputs:inputs;
        for (unsigned i=0;i<count;++i) {
            aks_tensor_contract t; CHECK(!tensor_contract(output,i,&t));
            int64_t *shape=calloc(t.rank?t.rank:1,sizeof(int64_t)),*strides=calloc(t.rank?t.rank:1,sizeof(int64_t));
            CHECK(shape && strides);
            uint64_t n=1; int64_t compact=2;
            for (unsigned j=0;j<t.rank;++j) { shape[j]=t.shape[j]; n*=shape[j]; }
            for (unsigned j=t.rank;j-->0;) { strides[j]=compact; compact*=shape[j]?shape[j]:1; }
            uint64_t bytes=n*2*itemsize(t.dtype),offset=0;
            if (!output && n && t.rank && shape[t.rank-1]>0) {
                offset=(shape[t.rank-1]-1)*2*itemsize(t.dtype); strides[t.rank-1]=-2;
            }
            void *storage=malloc(bytes?bytes:16); CHECK(storage); memset(storage,0xA7,bytes);
            buffers[i]=(aks_buffer){storage,bytes,offset,t.dtype,t.rank,shape,strides,1};
        }
    }
    unsigned char *scratch=malloc(spec.workspace_bytes+128); CHECK(scratch);
    memset(scratch,0xC3,spec.workspace_bytes+128);
    aks_pool_result result;
#ifdef AKS_NATIVE_REPLAY_PROBE
    aks_native_prepared *bound=NULL,*second=NULL;
    CHECK(!prepare(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&bound,error,sizeof(error)) && bound);
    CHECK(!prepare(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&second,error,sizeof(error)) && second);
    CHECK(close_op(operator)==AKS_NATIVE_BUSY);
    for (unsigned i=0;i<spec.workspace_bytes+128;++i) CHECK(scratch[i]==0xC3);
    for (unsigned i=0;i<spec.outputs;++i) for (uint64_t j=0;j<outputs[i].storage_bytes;++j)
        CHECK(((unsigned char*)outputs[i].storage)[j]==0xA7);
#endif
    for (int repeat=0;repeat<3;++repeat) {
        int value=repeat%2+1;
        for (unsigned i=0;i<spec.inputs;++i) for (uint64_t j=0;j<elements(inputs+i);++j)
#ifdef AKS_NATIVE_REPLAY_PROBE
            store((char*)inputs[i].storage+address(inputs+i,j),inputs[i].dtype,1+(j+repeat+i)%2);
#else
            store((char*)inputs[i].storage+address(inputs+i,j),inputs[i].dtype,value);
#endif
        for (unsigned i=0;i<spec.outputs;++i) memset(outputs[i].storage,0xA7,outputs[i].storage_bytes);
        memset(scratch+64,0xA5,spec.workspace_bytes);
#ifdef AKS_NATIVE_REPLAY_PROBE
        /* The prepared call owns metadata, not the caller's descriptor arrays. */
        aks_buffer saved=inputs[0];
        int64_t old_shape=saved.rank?saved.shape[0]:0,old_stride=saved.rank?saved.strides[0]:0;
        if (saved.rank) { ((int64_t*)saved.shape)[0]=-1; ((int64_t*)saved.strides)[0]=INT64_MAX; }
        memset(inputs,0,sizeof(inputs[0]));
        CHECK(!replay(repeat==1?second:bound,&result,error,sizeof(error)));
        inputs[0]=saved;
        if (saved.rank) { ((int64_t*)saved.shape)[0]=old_shape; ((int64_t*)saved.strides)[0]=old_stride; }
#else
        CHECK(!run(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&result,error,sizeof(error)));
#endif
        double expected=!strcmp(argv[3],"pointwise")?2*value+1:37*value*value*(spec.inputs==4?value*value:1);
        for (unsigned i=0;i<spec.outputs;++i) for (uint64_t j=0;j<elements(outputs+i);++j) {
#ifdef AKS_NATIVE_REPLAY_PROBE
            if (!strcmp(argv[3],"pointwise")) {
                expected=2*load((char*)inputs[0].storage+address(inputs,j),inputs[0].dtype)+1;
            } else {
                expected=0;
                uint64_t row=j/19,col=j%19;
                for (uint64_t k=0;k<37;++k) {
                    double a=load((char*)inputs[0].storage+address(inputs,row*37+k),inputs[0].dtype);
                    double b=load((char*)inputs[1].storage+address(inputs+1,k*19+col),inputs[1].dtype);
                    if (spec.inputs==4) {
                        a*=load((char*)inputs[2].storage+address(inputs+2,(row/8)*3+k/16),inputs[2].dtype);
                        b*=load((char*)inputs[3].storage+address(inputs+3,(k/16)*3+col/8),inputs[3].dtype);
                    }
                    expected+=a*b;
                }
            }
#endif
            CHECK(load((char*)outputs[i].storage+address(outputs+i,j),outputs[i].dtype)==expected);
            unsigned item=itemsize(outputs[i].dtype);
            for (unsigned k=0;k<item;++k) CHECK(((unsigned char*)outputs[i].storage)[j*2*item+item+k]==0xA7);
        }
        for (unsigned i=0;i<64;++i) CHECK(scratch[i]==0xC3 && scratch[spec.workspace_bytes+64+i]==0xC3);
    }
    uint32_t type=inputs[0].dtype; inputs[0].dtype=99;
    CHECK(run(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&result,error,sizeof(error))==AKS_NATIVE_INVALID && result.completed==0);
    inputs[0].dtype=type;
#ifdef AKS_NATIVE_REPLAY_PROBE
    aks_native_prepared *invalid=(aks_native_prepared*)1;
    inputs[0].dtype=99;
    CHECK(prepare(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&invalid,error,sizeof(error))==AKS_NATIVE_INVALID && !invalid);
    inputs[0].dtype=type;
#endif
    outputs[0].writable=0;
    CHECK(run(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&result,error,sizeof(error))==AKS_NATIVE_INVALID);
    outputs[0].writable=1;
#ifdef AKS_NATIVE_REPLAY_PROBE
    outputs[0].writable=0;
    CHECK(prepare(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&invalid,error,sizeof(error))==AKS_NATIVE_INVALID && !invalid);
    outputs[0].writable=1;
    if (spec.workspace_bytes) CHECK(prepare(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes-1,&invalid,error,sizeof(error))==AKS_NATIVE_INVALID && !invalid);
    if (elements(inputs)>0) {
        uint64_t bytes=inputs[0].storage_bytes; inputs[0].storage_bytes=0;
        CHECK(prepare(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&invalid,error,sizeof(error))==AKS_NATIVE_INVALID && !invalid);
        inputs[0].storage_bytes=bytes;
    }
    CHECK(replay(NULL,&result,error,sizeof(error))==AKS_NATIVE_INVALID && result.completed==0);
    CHECK(replay(bound,NULL,error,sizeof(error))==AKS_NATIVE_INVALID);
    CHECK(release(NULL)==AKS_NATIVE_INVALID);
#endif
    if (elements(inputs)>0) {
        uint64_t bytes=inputs[0].storage_bytes; inputs[0].storage_bytes=0;
        CHECK(run(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&result,error,sizeof(error))==AKS_NATIVE_INVALID);
        inputs[0].storage_bytes=bytes;
    }
    if (spec.workspace_bytes) CHECK(run(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes-1,&result,error,sizeof(error))==AKS_NATIVE_INVALID);
    pid_t child=fork(); CHECK(child>=0);
    if (!child) {
#ifdef AKS_NATIVE_SHARED_POOL_PROBE
        aks_native_pool_interface inherited;
#ifdef AKS_NATIVE_BUDGET_POOL_PROBE
        if (provider_view(provider,1,&inherited,error,sizeof(error))!=AKS_NATIVE_FORKED) _exit(1);
#endif
        _exit(replay(bound,&result,error,sizeof(error))==AKS_NATIVE_FORKED &&
              provider_pool(provider,&inherited,error,sizeof(error))==AKS_NATIVE_FORKED &&
              provider_cancel(provider)==-AKS_NATIVE_FORKED &&
              release(bound)==AKS_NATIVE_FORKED && close_op(operator)==AKS_NATIVE_FORKED?0:1);
#elif defined(AKS_NATIVE_REPLAY_PROBE)
        _exit(replay(bound,&result,error,sizeof(error))==AKS_NATIVE_FORKED &&
              release(bound)==AKS_NATIVE_FORKED && close_op(operator)==AKS_NATIVE_FORKED?0:1);
#else
        _exit(run(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&result,error,sizeof(error))==AKS_NATIVE_FORKED?0:1);
#endif
    }
    int child_status; CHECK(waitpid(child,&child_status,0)==child && WIFEXITED(child_status) && WEXITSTATUS(child_status)==0);
    CHECK(!run(operator,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&result,error,sizeof(error)));
#ifdef AKS_NATIVE_SHARED_POOL_PROBE
    aks_native_prepared *sibling_call=NULL;
    CHECK(!prepare(sibling,inputs,spec.inputs,outputs,spec.outputs,scratch+64,spec.workspace_bytes,&sibling_call,error,sizeof(error)));
    pthread_barrier_t barrier; CHECK(!pthread_barrier_init(&barrier,NULL,3));
    stress_state states[2]={{bound,replay,&barrier,0,0,0},{sibling_call,replay,&barrier,0,0,0}};
    pthread_t threads[2];
    CHECK(!pthread_create(threads,NULL,stress,states) && !pthread_create(threads+1,NULL,stress,states+1));
    pthread_barrier_wait(&barrier);
    for (unsigned i=0;i<256;++i) { CHECK(provider_cancel(provider)==0); sched_yield(); }
    CHECK(!pthread_join(threads[0],NULL) && !pthread_join(threads[1],NULL));
    CHECK(!pthread_barrier_destroy(&barrier));
    CHECK(!states[0].bad && !states[1].bad && states[0].good+states[1].good>0 && states[0].busy+states[1].busy>0);
    for (unsigned i=0;i<64;++i) CHECK(scratch[i]==0xC3 && scratch[spec.workspace_bytes+64+i]==0xC3);
    printf("NATIVE_SHARED_POOL_STRESS %u %u\n",states[0].good+states[1].good,states[0].busy+states[1].busy);
    CHECK(!release(sibling_call));
    CHECK(!close_op(sibling));
    CHECK(provider_close(provider)==AKS_NATIVE_BUSY);
#endif
#ifdef AKS_NATIVE_REPLAY_PROBE
    CHECK(!release(bound));
    CHECK(close_op(operator)==AKS_NATIVE_BUSY);
    CHECK(!replay(second,&result,error,sizeof(error)));
    CHECK(!release(second));
#endif
    CHECK(!close_op(operator));
#ifdef AKS_NATIVE_SHARED_POOL_PROBE
    CHECK(!provider_close(provider));
    CHECK(thread_count()==threads_before);
    dlclose(provider_library);
#endif
    for (unsigned output=0;output<2;++output) for (unsigned i=0;i<(output?spec.outputs:spec.inputs);++i) {
        aks_buffer *b=(output?outputs:inputs)+i; free(b->storage); free((void*)b->shape); free((void*)b->strides);
    }
    free(scratch); dlclose(library);
#ifdef AKS_NATIVE_SHARED_POOL_PROBE
#ifdef AKS_NATIVE_BUDGET_POOL_PROBE
    puts("NATIVE_BUDGET_POOL_C_PASS");
#endif
    puts("NATIVE_SHARED_POOL_C_PASS");
#elif defined(AKS_NATIVE_REPLAY_PROBE)
    puts("NATIVE_REPLAY_C_PASS");
#else
    puts("NATIVE_DEPLOYMENT_C_PASS");
#endif
    return 0;
}
