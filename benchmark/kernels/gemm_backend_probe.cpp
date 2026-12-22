// Experimental CBLAS DGEMM interposer for fixed-work contraction comparisons.
// Build as a shared library and preload only into the benchmark process.
#include <mkl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using Gemm = decltype(&cblas_dgemm);

struct Backend {Gemm original,selected;int(*max_threads)();bool single_only;};

static Backend select_gemm(){
    auto original=reinterpret_cast<Gemm>(dlsym(RTLD_NEXT,"cblas_dgemm"));
    if(!original){std::fprintf(stderr,"Cannot resolve the original DGEMM\n");std::abort();}
    const char* name=std::getenv("AIFORDMRG_GEMM_LIBRARY");
    if(!name||!std::strcmp(name,"mkl"))return {original,original,nullptr,false};
    int flags=RTLD_NOW|RTLD_LOCAL;
    if(!std::getenv("AIFORDMRG_GEMM_NO_DEEPBIND"))flags|=RTLD_DEEPBIND;
    void* library=dlopen(name,flags);
    if(!library){std::fprintf(stderr,"DGEMM backend: %s\n",dlerror());std::abort();}
    if(auto set=reinterpret_cast<void(*)(int)>(dlsym(library,"openblas_set_num_threads")))set(1);
    if(auto set=reinterpret_cast<void(*)(long long)>(dlsym(library,"bli_thread_set_num_threads")))set(1);
    if(auto get=reinterpret_cast<int(*)()>(dlsym(library,"openblas_get_num_threads")))std::fprintf(stderr,"OpenBLAS threads: %d\n",get());
    if(auto get=reinterpret_cast<long long(*)()>(dlsym(library,"bli_thread_get_num_threads")))std::fprintf(stderr,"BLIS threads: %lld\n",get());
    auto gemm=reinterpret_cast<Gemm>(dlsym(library,"cblas_dgemm"));
    if(!gemm){std::fprintf(stderr,"Backend does not provide DGEMM: %s\n",name);std::abort();}
    Dl_info info{};
    if(dladdr(reinterpret_cast<void*>(gemm),&info))std::fprintf(stderr,"DGEMM backend: %s\n",info.dli_fname);
    bool single_only=std::getenv("AIFORDMRG_GEMM_SINGLE_ONLY")!=nullptr;
    auto max_threads=reinterpret_cast<int(*)()>(dlsym(RTLD_NEXT,"MKL_Get_Max_Threads"));
    if(single_only&&!max_threads){std::fprintf(stderr,"Cannot query MKL thread budget\n");std::abort();}
    return {original,gemm,max_threads,single_only};
}

extern "C" void cblas_dgemm(CBLAS_LAYOUT layout,CBLAS_TRANSPOSE transa,CBLAS_TRANSPOSE transb,
    MKL_INT m,MKL_INT n,MKL_INT k,double alpha,const double* a,MKL_INT lda,
    const double* b,MKL_INT ldb,double beta,double* c,MKL_INT ldc) noexcept{
    static Backend backend=select_gemm();
    Gemm gemm=backend.single_only&&backend.max_threads()>1?backend.original:backend.selected;
    gemm(layout,transa,transb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
}
