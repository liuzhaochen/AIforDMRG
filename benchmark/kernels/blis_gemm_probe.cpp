// Experimental adapter from CBLAS to the BLIS typed interface, including a
// worker-local BLIS runtime so independent GEMMs do not share thread settings.
#include <blis.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

static_assert(sizeof(f77_int)==sizeof(int),"The probe requires the LP64 CBLAS ABI");

struct NativeBlis {
    decltype(&bli_dgemm_ex) gemm;
    decltype(&bli_rntm_init_from_global) init;
    decltype(&bli_rntm_set_num_threads) set_threads;
    decltype(&cblas_dgemm) original;
    int (*mkl_threads)();
    bool single_only;
};

static NativeBlis load_blis(){
    const char* path=std::getenv("AIFORDMRG_BLIS_LIBRARY");
    if(!path)path="libblis.so.4";
    void* library=dlopen(path,RTLD_NOW|RTLD_LOCAL);
    if(!library){std::fprintf(stderr,"BLIS: %s\n",dlerror());std::abort();}
    NativeBlis backend{
        reinterpret_cast<decltype(&bli_dgemm_ex)>(dlsym(library,"bli_dgemm_ex")),
        reinterpret_cast<decltype(&bli_rntm_init_from_global)>(dlsym(library,"bli_rntm_init_from_global")),
        reinterpret_cast<decltype(&bli_rntm_set_num_threads)>(dlsym(library,"bli_rntm_set_num_threads")),
        reinterpret_cast<decltype(&cblas_dgemm)>(dlsym(RTLD_NEXT,"cblas_dgemm")),
        reinterpret_cast<int(*)()>(dlsym(RTLD_NEXT,"MKL_Get_Max_Threads")),
        std::getenv("AIFORDMRG_GEMM_SINGLE_ONLY")!=nullptr};
    if(!backend.gemm||!backend.init||!backend.set_threads||
        (backend.single_only&&(!backend.original||!backend.mkl_threads))){
        std::fprintf(stderr,"BLIS typed interface or MKL thread query unavailable\n");std::abort();
    }
    Dl_info info{};
    if(dladdr(reinterpret_cast<void*>(backend.gemm),&info))std::fprintf(stderr,"BLIS typed DGEMM: %s\n",info.dli_fname);
    return backend;
}

extern "C" void cblas_dgemm(enum CBLAS_ORDER layout,enum CBLAS_TRANSPOSE transa,enum CBLAS_TRANSPOSE transb,
    f77_int m,f77_int n,f77_int k,double alpha,const double* a,f77_int lda,
    const double* b,f77_int ldb,double beta,double* c,f77_int ldc){
    static NativeBlis backend=load_blis();
    if(backend.single_only&&backend.mkl_threads()>1){
        backend.original(layout,transa,transb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
        return;
    }
    thread_local rntm_t runtime;
    thread_local bool initialized=[](){backend.init(&runtime);backend.set_threads(1,&runtime);return true;}();
    (void)initialized;
    auto ta=transa==CblasTrans||transa==CblasConjTrans?BLIS_TRANSPOSE:BLIS_NO_TRANSPOSE;
    auto tb=transb==CblasTrans||transb==CblasConjTrans?BLIS_TRANSPOSE:BLIS_NO_TRANSPOSE;
    bool col=layout==CblasColMajor;
    backend.gemm(ta,tb,m,n,k,&alpha,a,col?1:lda,col?lda:1,b,col?1:ldb,col?ldb:1,
        &beta,c,col?1:ldc,col?ldc:1,nullptr,&runtime);
}
