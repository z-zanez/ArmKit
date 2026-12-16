#define _GNU_SOURCE
#include <aks/choice.h>
#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr,"choice probe line %d: %s\n",__LINE__,error); return 1; } } while (0)

static int threads(void) {
    DIR *directory=opendir("/proc/self/task");
    if (!directory) return -1;
    int count=0; struct dirent *entry;
    while ((entry=readdir(directory))) if (entry->d_name[0]!='.') ++count;
    closedir(directory); return count;
}
static float *element(aks_buffer *b,int64_t i,int64_t j) {
    int64_t first=b->strides?b->strides[0]:b->shape[1];
    int64_t second=b->strides?b->strides[1]:1;
    return (float*)((char*)b->storage+b->byte_offset)+i*first+j*second;
}
typedef struct {
    aks_choice_prepared *call;
    int (*replay)(aks_choice_prepared*,aks_pool_result*,char*,size_t);
    pthread_barrier_t *barrier;
    unsigned good,busy,cancelled,bad;
    atomic_int done;
} stress_state;
static void *stress(void *raw) {
    stress_state *s=raw;
    pthread_barrier_wait(s->barrier);
    for (unsigned i=0;i<128;++i) {
        char error[256]; aks_pool_result result;
        int status=s->replay(s->call,&result,error,sizeof(error));
        if (!status && result.completed) ++s->good;
        else if (status==AKS_NATIVE_BUSY && !result.completed) ++s->busy;
        else if (status==AKS_NATIVE_EXECUTION) ++s->cancelled;
        else ++s->bad;
        sched_yield();
    }
    atomic_store(&s->done,1);
    return NULL;
}
typedef struct {
    aks_buffer inputs[2],output;
    int64_t strides[6];
    void *a,*x,*y,*scratch;
    aks_choice_prepared *prepared;
} fixture;

int main(int argc,char **argv) {
    char error[1024]={0};
    CHECK(argc==4);
    alarm(90);
    void *library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if (!library) { fprintf(stderr,"%s\n",dlerror()); return 2; }
    int (*contract)(aks_choice_contract*)=dlsym(library,"aks_choice_get_contract");
    int (*tensor)(uint32_t,uint32_t,aks_tensor_contract*)=dlsym(library,"aks_choice_get_tensor");
    int (*open_c)(const char*,const int32_t*,uint32_t,aks_native_choice**,char*,size_t)=dlsym(library,"aks_choice_open");
    int (*prepare)(aks_native_choice*,const aks_buffer*,uint32_t,const aks_buffer*,uint32_t,void*,uint64_t,aks_choice_prepared**,char*,size_t)=dlsym(library,"aks_choice_prepare");
    int (*selected)(aks_choice_prepared*,uint32_t*)=dlsym(library,"aks_choice_selected");
    int (*replay)(aks_choice_prepared*,aks_pool_result*,char*,size_t)=dlsym(library,"aks_choice_replay");
    int (*release)(aks_choice_prepared*)=dlsym(library,"aks_choice_release");
    int (*cancel)(aks_native_choice*)=dlsym(library,"aks_choice_cancel");
    int (*close_c)(aks_native_choice*)=dlsym(library,"aks_choice_close");
    CHECK(contract && tensor && open_c && prepare && selected && replay && release && cancel && close_c);
    aks_choice_contract spec;
    CHECK(!contract(&spec) && spec.abi==1 && spec.branches==2 && spec.inputs==2 && spec.outputs==1 && spec.workers<=256);
    cpu_set_t allowed; CPU_ZERO(&allowed); CHECK(!sched_getaffinity(0,sizeof(allowed),&allowed));
    int32_t cpus[256]; unsigned count=0;
    for (unsigned cpu=0;cpu<CPU_SETSIZE && count<spec.workers;++cpu) if (CPU_ISSET(cpu,&allowed)) cpus[count++]=cpu;
    CHECK(count==spec.workers);
    int before=threads(); CHECK(before>0);
    aks_native_choice *choice=NULL;
    int status=open_c(argv[2],cpus,count,&choice,error,sizeof(error));
    if (!strcmp(argv[3],"reject")) {
        CHECK(status==AKS_NATIVE_IO && !choice && threads()==before);
        CHECK(!dlclose(library)); puts("NATIVE_CHOICE_REJECT_PASS"); return 0;
    }
    CHECK(!status && choice && threads()==before+(int)count);
    CHECK(cancel(choice)==0);
    aks_tensor_contract a_spec,x_spec,y_spec;
    CHECK(!tensor(0,0,&a_spec) && !tensor(0,1,&x_spec) && !tensor(1,0,&y_spec));
    CHECK(a_spec.dtype==AKS_F32 && x_spec.dtype==AKS_F32 && y_spec.dtype==AKS_F32);
    CHECK(a_spec.rank==2 && x_spec.rank==2 && y_spec.rank==2);
    int64_t k=a_spec.shape[0],m=a_spec.shape[1];
    CHECK(x_spec.shape[0]==k && x_spec.shape[1]==1 && y_spec.shape[0]==m && y_spec.shape[1]==1);
    fixture cases[5]={0};
    aks_pool_result result;
    for (unsigned layout=0;layout<5;++layout) {
        fixture *f=cases+layout;
        size_t a_bytes=(size_t)k*m*8+128,x_bytes=(size_t)k*8+128,y_bytes=(size_t)m*4+128;
        f->a=malloc(a_bytes); f->x=malloc(x_bytes); f->y=malloc(y_bytes); f->scratch=malloc(spec.workspace_bytes+128);
        CHECK(f->a && f->x && f->y && f->scratch);
        memset(f->a,0xA7,a_bytes); memset(f->x,0xA7,x_bytes); memset(f->y,0xC3,y_bytes);
        memset(f->scratch,0xC3,spec.workspace_bytes+128);
        f->strides[0]=m; f->strides[1]=1; f->strides[2]=1; f->strides[3]=1;
        f->strides[4]=1; f->strides[5]=1;
        uint64_t ao=64,xo=64;
        if (layout==1) { f->strides[0]=1; f->strides[1]=k; }
        if (layout==2) { f->strides[0]=-m; ao+=4*(k-1)*m; f->strides[2]=-1; xo+=4*(k-1); }
        if (layout==3) { f->strides[1]=-1; ao+=4*(m-1); }
        if (layout==4) { f->strides[0]=2*m; f->strides[1]=2; f->strides[2]=2; }
        f->inputs[0]=(aks_buffer){f->a,a_bytes,ao,AKS_F32,2,a_spec.shape,layout?f->strides:NULL,1};
        f->inputs[1]=(aks_buffer){f->x,x_bytes,xo,AKS_F32,2,x_spec.shape,layout?f->strides+2:NULL,1};
        f->output=(aks_buffer){f->y,y_bytes,64,AKS_F32,2,y_spec.shape,f->strides+4,1};
        unsigned char *workspace=(unsigned char*)f->scratch+64;
        aks_choice_prepared *bad=(aks_choice_prepared*)1;
        CHECK(prepare(choice,f->inputs,2,&f->output,1,workspace,spec.workspace_bytes-1,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad);
        uint32_t dtype=f->inputs[0].dtype; f->inputs[0].dtype=99;
        CHECK(prepare(choice,f->inputs,2,&f->output,1,workspace,spec.workspace_bytes,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad);
        f->inputs[0].dtype=dtype;
        f->output.writable=0;
        CHECK(prepare(choice,f->inputs,2,&f->output,1,workspace,spec.workspace_bytes,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad);
        f->output.writable=1;
        uint64_t extent=f->inputs[0].storage_bytes; f->inputs[0].storage_bytes=0;
        CHECK(prepare(choice,f->inputs,2,&f->output,1,workspace,spec.workspace_bytes,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad);
        f->inputs[0].storage_bytes=extent;
        CHECK(prepare(choice,f->inputs,2,&f->output,1,f->a,spec.workspace_bytes,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad);
        aks_buffer alias=f->output; alias.storage=f->a; alias.storage_bytes=a_bytes;
        CHECK(prepare(choice,f->inputs,2,&alias,1,workspace,spec.workspace_bytes,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad);
        CHECK(!prepare(choice,f->inputs,2,&f->output,1,workspace,spec.workspace_bytes,&f->prepared,error,sizeof(error)));
        uint32_t branch=99;
        CHECK(!selected(f->prepared,&branch) && branch==(layout?1:0));
        CHECK(close_c(choice)==AKS_NATIVE_BUSY && threads()==before+(int)count);
        for (unsigned step=0;step<3;++step) {
            for (int64_t i=0;i<k;++i) {
                *element(f->inputs+1,i,0)=(float)(1+(i+step)%2);
                for (int64_t j=0;j<m;++j) *element(f->inputs,i,j)=(float)(1+(i+j+step)%2);
            }
            // The bound plan owns metadata and does not select again on replay.
            aks_buffer saved=f->inputs[0]; f->inputs[0].dtype=99;
            int64_t old_stride=f->strides[0]; f->strides[0]=INT64_MAX;
            CHECK(!replay(f->prepared,&result,error,sizeof(error)) && result.completed);
            f->strides[0]=old_stride; f->inputs[0]=saved;
            for (int64_t j=0;j<m;++j) {
                float expected=0;
                for (int64_t i=0;i<k;++i) expected+=*element(f->inputs,i,j)* *element(f->inputs+1,i,0);
                CHECK(*element(&f->output,j,0)==expected);
            }
            for (unsigned i=0;i<64;++i) {
                CHECK(((unsigned char*)f->y)[i]==0xC3 && ((unsigned char*)f->y)[y_bytes-1-i]==0xC3);
                CHECK(((unsigned char*)f->scratch)[i]==0xC3 && ((unsigned char*)f->scratch)[spec.workspace_bytes+64+i]==0xC3);
            }
        }
        printf("NATIVE_CHOICE_LAYOUT_PASS %u %u\n",layout,branch);
    }
    CHECK(replay(NULL,&result,error,sizeof(error))==AKS_NATIVE_INVALID && !result.completed);
    CHECK(replay(cases[0].prepared,NULL,error,sizeof(error))==AKS_NATIVE_INVALID);
    CHECK(release(NULL)==AKS_NATIVE_INVALID && cancel(NULL)==-AKS_NATIVE_INVALID);
    pid_t child=fork(); CHECK(child>=0);
    if (!child) {
        uint32_t branch;
        _exit(replay(cases[0].prepared,&result,error,sizeof(error))==AKS_NATIVE_FORKED &&
              selected(cases[0].prepared,&branch)==AKS_NATIVE_FORKED &&
              release(cases[0].prepared)==AKS_NATIVE_FORKED &&
              cancel(choice)==-AKS_NATIVE_FORKED && close_c(choice)==AKS_NATIVE_FORKED?0:1);
    }
    int waited; CHECK(waitpid(child,&waited,0)==child && WIFEXITED(waited) && !WEXITSTATUS(waited));
    for (unsigned cancellations=0;cancellations<2;++cancellations) {
        pthread_barrier_t barrier; CHECK(!pthread_barrier_init(&barrier,NULL,3));
        stress_state states[2]={{.call=cases[0].prepared,.replay=replay,.barrier=&barrier},
                               {.call=cases[1].prepared,.replay=replay,.barrier=&barrier}};
        atomic_init(&states[0].done,0); atomic_init(&states[1].done,0);
        pthread_t workers[2];
        CHECK(!pthread_create(workers,NULL,stress,states) && !pthread_create(workers+1,NULL,stress,states+1));
        pthread_barrier_wait(&barrier);
        unsigned cancelled=0;
        while (!atomic_load(&states[0].done) || !atomic_load(&states[1].done)) {
            if (cancellations) { int stopped=cancel(choice); CHECK(stopped==0 || stopped==1); cancelled+=stopped; }
            sched_yield();
        }
        CHECK(!pthread_join(workers[0],NULL) && !pthread_join(workers[1],NULL));
        CHECK(!pthread_barrier_destroy(&barrier));
        CHECK(!states[0].bad && !states[1].bad);
        if (!cancellations) CHECK(states[0].good+states[1].good>0 && !states[0].cancelled && !states[1].cancelled);
        else CHECK(cancelled>0 && states[0].cancelled+states[1].cancelled>0);
        CHECK(!replay(cases[0].prepared,&result,error,sizeof(error)));
        printf("NATIVE_CHOICE_STRESS_PASS %u %u %u\n",cancellations,states[0].good+states[1].good,cancelled);
    }
    for (unsigned i=0;i<5;++i) CHECK(!release(cases[i].prepared));
    CHECK(!close_c(choice) && threads()==before);
    for (unsigned i=0;i<5;++i) { free(cases[i].a); free(cases[i].x); free(cases[i].y); free(cases[i].scratch); }
    CHECK(!dlclose(library));
    puts("NATIVE_CHOICE_C_PASS");
    return 0;
}
