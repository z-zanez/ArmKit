#define _GNU_SOURCE
#include <aks/choice.h>
#include <dlfcn.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr,"alias probe line %d: %s\n",__LINE__,error); return 1; } } while (0)

int main(int argc,char **argv) {
    char error[1024]={0};
    CHECK(argc==3 || argc==4); alarm(90);
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if (!lib) { fprintf(stderr,"%s\n",dlerror()); return 2; }
    int (*contract)(aks_choice_contract*)=dlsym(lib,"aks_choice_get_contract");
    int (*tensor)(uint32_t,uint32_t,aks_tensor_contract*)=dlsym(lib,"aks_choice_get_tensor");
    int (*open_c)(const char*,const int32_t*,uint32_t,aks_native_choice**,char*,size_t)=dlsym(lib,"aks_choice_open");
    int (*prepare)(aks_native_choice*,const aks_buffer*,uint32_t,const aks_buffer*,uint32_t,void*,uint64_t,aks_choice_prepared**,char*,size_t)=dlsym(lib,"aks_choice_prepare");
    int (*selected)(aks_choice_prepared*,uint32_t*)=dlsym(lib,"aks_choice_selected");
    int (*replay)(aks_choice_prepared*,aks_pool_result*,char*,size_t)=dlsym(lib,"aks_choice_replay");
    int (*release)(aks_choice_prepared*)=dlsym(lib,"aks_choice_release");
    int (*close_c)(aks_native_choice*)=dlsym(lib,"aks_choice_close");
    CHECK(contract && tensor && open_c && prepare && selected && replay && release && close_c);
    aks_choice_contract spec;
    CHECK(!contract(&spec) && spec.branches==2 && spec.inputs==2 && spec.outputs==1 && spec.workers<=256);
    cpu_set_t allowed; CPU_ZERO(&allowed); CHECK(!sched_getaffinity(0,sizeof(allowed),&allowed));
    int32_t cpus[256]; unsigned count=0;
    for (unsigned i=0;i<CPU_SETSIZE && count<spec.workers;++i) if (CPU_ISSET(i,&allowed)) cpus[count++]=i;
    CHECK(count==spec.workers);
    aks_native_choice *choice=NULL;
    CHECK(!open_c(argv[2],cpus,count,&choice,error,sizeof(error)));
    aks_tensor_contract xs,as,ys;
    CHECK(!tensor(0,0,&xs) && !tensor(0,1,&as) && !tensor(1,0,&ys));
    unsigned vector_index=xs.rank==1?0:1, scalar_index=1-vector_index;
    if (vector_index) { aks_tensor_contract temp=xs; xs=as; as=temp; }
    CHECK(xs.rank==1 && as.rank==0 && ys.rank==1 && xs.shape[0]==ys.shape[0]);
    size_t n=xs.shape[0], bytes=(2*n+32)*sizeof(float);
    float *x=malloc(bytes), *y=malloc(bytes), a=.5f;
    unsigned char *scratch=malloc(spec.workspace_bytes+128);
    CHECK(x && y && scratch);
    int64_t stride=1;
    aks_buffer inputs[2];
    inputs[vector_index]=(aks_buffer){x,bytes,64,AKS_F32,1,xs.shape,&stride,1};
    inputs[scalar_index]=(aks_buffer){&a,4,0,AKS_F32,0,NULL,NULL,1};
    for (unsigned mode=0;mode<5;++mode) {
        stride=mode==2?2:1;
        memset(x,0xA7,bytes); memset(y,0xC3,bytes); memset(scratch,0xB5,spec.workspace_bytes+128);
        for (size_t i=0;i<n;++i) x[16+i*stride]=1.25f;
        aks_buffer out={y,bytes,64,AKS_F32,1,ys.shape,NULL,1};
        if (mode==1 || mode==3 || mode==4) out.storage=x;
        if (mode==3) out.byte_offset+=4;
        if (mode==4) out.writable=0;
        aks_choice_prepared *p=NULL;
        int status=prepare(choice,inputs,2,&out,1,scratch+64,spec.workspace_bytes,&p,error,sizeof(error));
        if (mode>=3) { CHECK(status==AKS_NATIVE_INVALID && !p); continue; }
        CHECK(!status && p);
        uint32_t branch=99;
        CHECK(!selected(p,&branch) && branch==(argc==4?(mode==2?1:0):(mode==1?0:1)));
        for (unsigned repeat=0;repeat<3;++repeat) {
            aks_pool_result result;
            a=repeat==1?2.0f:.5f;
            CHECK(!replay(p,&result,error,sizeof(error)) && result.completed);
            float expected=mode==1?(repeat==1?1.25f:.625f):1.25f*a;
            float *actual=(float*)out.storage+16;
            for (size_t i=0;i<n;++i) CHECK(actual[i]==expected);
            if (mode!=1) for (size_t i=0;i<n;++i) CHECK(x[16+i*stride]==1.25f);
            for (unsigned i=0;i<64;++i) {
                CHECK(((unsigned char*)x)[i]==0xA7 && ((unsigned char*)x)[bytes-1-i]==0xA7);
                CHECK(((unsigned char*)y)[i]==0xC3 && ((unsigned char*)y)[bytes-1-i]==0xC3);
                CHECK(scratch[i]==0xB5 && scratch[spec.workspace_bytes+64+i]==0xB5);
            }
        }
        CHECK(!release(p));
    }
    CHECK(!close_c(choice)); free(x); free(y); free(scratch); CHECK(!dlclose(lib));
    puts("NATIVE_ALIAS_CHOICE_PASS 3 bindings 9 replays 2 rejections");
    return 0;
}
