#include <mkl.h>
#include <omp.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Gemm = decltype(&cblas_dgemm);
using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point start){
    return std::chrono::duration<double>(Clock::now()-start).count();
}

static double sample_error(const double* a,const double* b,const double* c,int m,int n,int k){
    double error=0;
    for(int sample=0;sample<12;++sample){
        int i=int(17LL*sample%m),j=int(23LL*sample%n);
        double expected=0;
        for(int p=0;p<k;++p)expected+=a[size_t(p)*m+i]*b[size_t(j)*k+p];
        double relative=std::abs(c[size_t(j)*m+i]-expected)/std::max(1.0,std::abs(expected));
        if(!std::isfinite(relative))return INFINITY;
        error=std::max(error,relative);
    }
    return error;
}

int main(int argc,char** argv){
    try{
        if(argc!=9)throw std::invalid_argument("blas_calibrate LIB dense|batch M N K THREADS REPETITIONS TRIALS");
        std::string mode=argv[2];
        int m=std::stoi(argv[3]),n=std::stoi(argv[4]),k=std::stoi(argv[5]);
        int threads=std::stoi(argv[6]),reps=std::stoi(argv[7]),trials=std::stoi(argv[8]);
        if((mode!="dense"&&mode!="batch")||m<1||n<1||k<1||threads<1||reps<1||trials<1)
            throw std::invalid_argument("invalid calibration dimensions");
        void* library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
        if(!library)throw std::runtime_error(dlerror());
        auto gemm=reinterpret_cast<Gemm>(dlsym(library,"cblas_dgemm"));
        if(!gemm)throw std::runtime_error("BLAS library does not export cblas_dgemm");
        int inner=mode=="dense"?threads:1;
        if(auto set=reinterpret_cast<void(*)(int)>(dlsym(library,"openblas_set_num_threads")))set(inner);
        if(auto set=reinterpret_cast<void(*)(int)>(dlsym(library,"MKL_Set_Num_Threads")))set(inner);
        if(auto set=reinterpret_cast<void(*)(long long)>(dlsym(library,"bli_thread_set_num_threads")))set(inner);
        auto library_threads=[&](){
            if(auto get=reinterpret_cast<int(*)()>(dlsym(library,"openblas_get_num_threads")))return get();
            if(auto get=reinterpret_cast<int(*)()>(dlsym(library,"MKL_Get_Max_Threads")))return get();
            if(auto get=reinterpret_cast<long long(*)()>(dlsym(library,"bli_thread_get_num_threads")))return int(get());
            return 0;
        };
        int configured=library_threads();
        if(configured&&configured!=inner){
            std::cout<<"{\"test\":\"blas-"<<mode<<"\",\"status\":\"unsupported-thread-count\",\"threads\":"<<threads
                <<",\"library_threads\":"<<configured<<",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<"}\n";
            return 0;
        }
        omp_set_dynamic(0);omp_set_num_threads(threads);
        const size_t as=size_t(m)*k,bs=size_t(k)*n,cs=size_t(m)*n;
        std::vector<double> elapsed(trials);
        double error=0;
        int actual_threads=0;
        if(mode=="dense"){
            std::unique_ptr<double[]> a(new double[as]),b(new double[bs]),c(new double[cs]);
            #pragma omp parallel
            {
                #pragma omp single
                {actual_threads=omp_get_num_threads();}
                #pragma omp for
                for(size_t i=0;i<as;++i)a[i]=(int(i%101)-50)/101.0;
                #pragma omp for
                for(size_t i=0;i<bs;++i)b[i]=(int(i%113)-56)/113.0;
                #pragma omp for
                for(size_t i=0;i<cs;++i)c[i]=0;
            }
            auto apply=[&](){gemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,n,k,1,a.get(),m,b.get(),k,0,c.get(),m);};
            apply();error=sample_error(a.get(),b.get(),c.get(),m,n,k);
            if(int actual=library_threads();actual&&actual!=inner){
                std::cout<<"{\"test\":\"blas-dense\",\"status\":\"unsupported-thread-count\",\"threads\":"<<threads
                    <<",\"library_threads\":"<<actual<<",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<"}\n";
                return 0;
            }
            for(int trial=0;trial<trials;++trial){
                auto start=Clock::now();for(int rep=0;rep<reps;++rep)apply();elapsed[trial]=seconds(start);
            }
        }else{
            std::vector<double> times(threads),errors(threads);
            #pragma omp parallel
            {
                int tid=omp_get_thread_num();
                #pragma omp single
                {actual_threads=omp_get_num_threads();}
                std::vector<double>a(as),b(bs),c(cs);
                for(size_t i=0;i<as;++i)a[i]=(int((i+tid)%101)-50)/101.0;
                for(size_t i=0;i<bs;++i)b[i]=(int((i+tid)%113)-56)/113.0;
                auto apply=[&](double beta){gemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,n,k,1,a.data(),m,b.data(),k,beta,c.data(),m);};
                apply(0);errors[tid]=sample_error(a.data(),b.data(),c.data(),m,n,k);
                for(int trial=0;trial<trials;++trial){
                    #pragma omp barrier
                    auto start=Clock::now();for(int rep=0;rep<reps;++rep)apply(1);times[tid]=seconds(start);
                    #pragma omp barrier
                    #pragma omp single
                    {elapsed[trial]=*std::max_element(times.begin(),times.end());}
                }
            }
            error=*std::max_element(errors.begin(),errors.end());
        }
        if(actual_threads!=threads)throw std::runtime_error("OpenMP thread count mismatch");
        if(!(error<1e-10))throw std::runtime_error("BLAS sample check failed");
        std::sort(elapsed.begin(),elapsed.end());
        double median=elapsed[elapsed.size()/2];
        std::cout<<std::setprecision(17)<<"{\"test\":\"blas-"<<mode<<"\",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k
            <<",\"threads\":"<<threads<<",\"library_threads\":"<<library_threads()<<",\"repetitions\":"<<reps<<",\"seconds_median\":"<<median
            <<",\"seconds_min\":"<<elapsed.front()<<",\"seconds_max\":"<<elapsed.back()
            <<",\"GFLOPS\":"<<2.0*m*n*k*reps*(mode=="batch"?threads:1)/median/1e9<<",\"sample_error\":"<<error<<"}\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
