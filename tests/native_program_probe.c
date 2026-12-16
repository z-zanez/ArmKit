#define _GNU_SOURCE
#include <aks/program.h>
#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr,"program probe line %d: %s\n",__LINE__,error); return 1; } } while (0)
static unsigned itemsize(unsigned t) { return t==AKS_F64?8:(t==AKS_F32 || t==AKS_I32)?4:(t==AKS_F16 || t==AKS_BF16)?2:1; }
static uint64_t elements(const aks_buffer *b) { uint64_t n=1; for (unsigned i=0;i<b->rank;++i) n*=b->shape[i]; return n; }
static void *element(const aks_buffer *b,uint64_t index) {
    int64_t offset=0;
    for (unsigned i=b->rank;i-->0;) { offset+=(int64_t)(index%b->shape[i])*b->strides[i]; index/=b->shape[i]; }
    return (char*)b->storage+b->byte_offset+offset*itemsize(b->dtype);
}
static void store(void *p,unsigned t,int value) {
    if (t==AKS_F32) *(float*)p=(float)value;
    else if (t==AKS_I32) *(int32_t*)p=value;
    else if (t==AKS_F16) *(uint16_t*)p=value==1?0x3c00:0x4000;
    else if (t==AKS_BF16) *(uint16_t*)p=value==1?0x3f80:0x4000;
    else *(int8_t*)p=value;
}
static double load(void *p,unsigned t) {
    if (t==AKS_F32) return *(float*)p;
    if (t==AKS_I32) return *(int32_t*)p;
    if (t==AKS_F16) return *(uint16_t*)p==0x3c00?1:2;
    if (t==AKS_BF16) return *(uint16_t*)p==0x3f80?1:2;
    return *(int8_t*)p;
}
static int threads(void) {
    DIR *dir=opendir("/proc/self/task"); if (!dir) return -1;
    int count=0; struct dirent *entry;
    while ((entry=readdir(dir))) if (entry->d_name[0]!='.') ++count;
    closedir(dir); return count;
}
typedef struct {
    aks_program_prepared *p;
    int (*replay)(aks_program_prepared*,aks_pool_result*,char*,size_t);
    unsigned ok,busy,bad;
} stress_state;
static void *stress(void *raw) {
    stress_state *s=raw;
    for (unsigned i=0;i<128;++i) {
        aks_pool_result result; char error[256];
        int status=s->replay(s->p,&result,error,sizeof(error));
        if (!status && result.completed) ++s->ok;
        else if (status==AKS_NATIVE_BUSY && !result.completed) ++s->busy;
        else ++s->bad;
        sched_yield();
    }
    return NULL;
}
int main(int argc,char **argv) {
    char error[1024]={0}; CHECK(argc==4);
    void *library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if (!library) { fprintf(stderr,"%s\n",dlerror()); return 2; }
    int (*contract)(aks_program_contract*)=dlsym(library,"aks_program_get_contract");
    int (*binding)(uint32_t,aks_program_binding_contract*)=dlsym(library,"aks_program_get_binding");
    int (*open_p)(const char*,const int32_t*,uint32_t,aks_native_program**,char*,size_t)=dlsym(library,"aks_program_open");
    int (*prepare)(aks_native_program*,const aks_buffer*,uint32_t,uint64_t,aks_program_prepared**,char*,size_t)=dlsym(library,"aks_program_prepare");
    int (*replay)(aks_program_prepared*,aks_pool_result*,char*,size_t)=dlsym(library,"aks_program_replay");
    int (*release)(aks_program_prepared*)=dlsym(library,"aks_program_release");
    int (*close_p)(aks_native_program*)=dlsym(library,"aks_program_close");
    int (*cancel)(aks_native_program*)=dlsym(library,"aks_program_cancel");
    CHECK(contract && binding && open_p && prepare && replay && release && close_p && cancel);
    aks_program_contract spec; CHECK(!contract(&spec) && spec.abi==1 && spec.bindings<=16 && spec.storages<=64 && spec.workers<=8);
    cpu_set_t allowed; CPU_ZERO(&allowed); CHECK(!sched_getaffinity(0,sizeof(allowed),&allowed));
    int32_t cpus[8]; unsigned count=0;
    for (unsigned i=0;i<CPU_SETSIZE && count<spec.workers;++i) if (CPU_ISSET(i,&allowed)) cpus[count++]=i;
    CHECK(count==spec.workers);
    int before=threads(); CHECK(before>0);
    aks_native_program *program=NULL;
    int status=open_p(argv[2],cpus,count,&program,error,sizeof(error));
    if (!strcmp(argv[3],"reject")) { CHECK(status==AKS_NATIVE_IO && !program); puts("NATIVE_PROGRAM_REJECT_PASS"); return 0; }
    CHECK(!status && program && threads()==before+(int)count);
    aks_program_binding_contract contracts[16]; aks_buffer buffers[16];
    void *owners[64]={0}; uint64_t sizes[64]={0};
    int la=-1,lb=-1,ra=-1,rb=-1,out=-1,scaled=0;
    for (unsigned i=0;i<spec.bindings;++i) {
        CHECK(!binding(i,contracts+i)); const aks_program_binding_contract *c=contracts+i;
        CHECK(c->storage<64 && c->tensor.rank<=8);
        if (!owners[c->storage]) {
            sizes[c->storage]=c->storage_bytes+128;
            owners[c->storage]=malloc(sizes[c->storage]); CHECK(owners[c->storage]);
            memset(owners[c->storage],0xC3,sizes[c->storage]);
        }
        buffers[i]=(aks_buffer){owners[c->storage],sizes[c->storage],c->byte_offset+64,c->tensor.dtype,
                                c->tensor.rank,c->tensor.shape,c->strides,c->writable};
        if (!strcmp(c->name,"left_a")) la=i;
        if (!strcmp(c->name,"left_b")) lb=i;
        if (!strcmp(c->name,"right_a")) ra=i;
        if (!strcmp(c->name,"right_b")) rb=i;
        if (!strcmp(c->name,"result")) out=i;
        if (!strcmp(c->name,"left_sa")) scaled=1;
    }
    CHECK(la>=0 && lb>=0 && ra>=0 && rb>=0 && out>=0);
    aks_program_prepared *p=NULL,*other=NULL; aks_pool_result result;
    CHECK(spec.private_bytes>0);
    CHECK(prepare(program,buffers,spec.bindings,spec.private_bytes-1,&p,error,sizeof(error))==AKS_NATIVE_INVALID && !p);
    aks_buffer saved=buffers[la];
    buffers[la].byte_offset=0;
    CHECK(prepare(program,buffers,spec.bindings,spec.private_bytes,&p,error,sizeof(error))==AKS_NATIVE_INVALID && !p);
    buffers[la]=saved;
    buffers[la].writable=!saved.writable;
    CHECK(prepare(program,buffers,spec.bindings,spec.private_bytes,&p,error,sizeof(error))==AKS_NATIVE_INVALID && !p);
    buffers[la]=saved;
    CHECK(!prepare(program,buffers,spec.bindings,spec.private_bytes,&p,error,sizeof(error)) && p);
    CHECK(!prepare(program,buffers,spec.bindings,spec.private_bytes,&other,error,sizeof(error)) && other);
    CHECK(close_p(program)==AKS_NATIVE_BUSY && cancel(program)==0);
    for (unsigned step=0;step<3;++step) {
        for (unsigned i=0;i<spec.bindings;++i) if ((int)i!=out) {
            int scale=strstr(contracts[i].name,"_sa") || strstr(contracts[i].name,"_sb");
            for (uint64_t j=0;j<elements(buffers+i);++j) {
                if (scale) *(float*)element(buffers+i,j)=.5f;
                else store(element(buffers+i,j),buffers[i].dtype,1+(j+step+i)%2);
            }
        }
        /* Replay must not consult caller-owned descriptor structures. */
        buffers[la].dtype=99;
        CHECK(!replay(p,&result,error,sizeof(error)) && result.completed);
        buffers[la]=saved;
        uint64_t m=buffers[out].shape[0],n=buffers[out].shape[1],k=buffers[la].shape[1];
        for (uint64_t row=0;row<m;++row) for (uint64_t column=0;column<n;++column) {
            double expected=0;
            for (uint64_t z=0;z<k;++z)
                expected+=load(element(buffers+la,row*k+z),buffers[la].dtype)*load(element(buffers+lb,z*n+column),buffers[lb].dtype)
                    +load(element(buffers+ra,row*k+z),buffers[ra].dtype)*load(element(buffers+rb,z*n+column),buffers[rb].dtype);
            if (scaled) expected*=.25;
            CHECK(load(element(buffers+out,row*n+column),buffers[out].dtype)==expected);
        }
        for (unsigned i=0;i<64;++i) if (owners[i]) for (unsigned j=0;j<64;++j)
            CHECK(((unsigned char*)owners[i])[j]==0xC3 && ((unsigned char*)owners[i])[sizes[i]-1-j]==0xC3);
    }
    pid_t child=fork(); CHECK(child>=0);
    if (!child) {
        int good=replay(p,&result,error,sizeof(error))==AKS_NATIVE_FORKED && release(p)==AKS_NATIVE_FORKED
            && close_p(program)==AKS_NATIVE_FORKED && cancel(program)==-AKS_NATIVE_FORKED;
        _exit(good?0:1);
    }
    int waited; CHECK(waitpid(child,&waited,0)==child && WIFEXITED(waited) && !WEXITSTATUS(waited));
    stress_state states[2]={{p,replay,0,0,0},{other,replay,0,0,0}}; pthread_t workers[2];
    for (unsigned i=0;i<2;++i) CHECK(!pthread_create(workers+i,NULL,stress,states+i));
    for (unsigned i=0;i<2;++i) CHECK(!pthread_join(workers[i],NULL));
    CHECK(!states[0].bad && !states[1].bad && states[0].ok+states[1].ok>0);
    CHECK(!release(p) && close_p(program)==AKS_NATIVE_BUSY);
    CHECK(!release(other) && !close_p(program) && threads()==before);
    for (unsigned i=0;i<64;++i) free(owners[i]);
    CHECK(!dlclose(library));
    printf("NATIVE_PROGRAM_C_PASS %u %u\n",states[0].ok+states[1].ok,states[0].busy+states[1].busy);
    return 0;
}
