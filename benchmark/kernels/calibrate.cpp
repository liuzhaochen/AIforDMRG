#include <mkl.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>
#include <stdexcept>
#include <string_view>
#include "fast_plan.hpp"
#include "packed_gemm.hpp"
#include "band_evd.hpp"
#include "tridiagonal.hpp"
#include <random>
using Clock=std::chrono::steady_clock;
static double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static double median(std::vector<double> t){std::sort(t.begin(),t.end());return t[t.size()/2];}
static void gemm(int n,int threads){
    size_t size=size_t(n)*n;
    std::unique_ptr<double[]> a(new double[size]),b(new double[size]),c(new double[size]);
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<size;++i){a[i]=double(i%101)/101.0;b[i]=double(i%113)/113.0;c[i]=0;}
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,n,n,n,1,a.get(),n,b.get(),n,0,c.get(),n);
    std::vector<double> times;double checksum=0;
    for(int k=0;k<5;++k){
        auto start=Clock::now();
        cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,n,n,n,1,a.get(),n,b.get(),n,0,c.get(),n);
        times.push_back(seconds(start));checksum+=c[size_t(k)*n+k];
    }
    auto med=median(times);
    std::cout<<"{\"test\":\"dense_gemm\",\"threads\":"<<threads<<",\"n\":"<<n<<",\"seconds_median\":"<<med
        <<",\"seconds_min\":"<<*std::min_element(times.begin(),times.end())<<",\"seconds_max\":"<<*std::max_element(times.begin(),times.end())
        <<",\"GFLOPS\":"<<2.0*n*n*n/med/1e9<<",\"checksum\":"<<checksum<<"}\n";
}
static void triad(size_t n,int threads){
    std::unique_ptr<double[]> a(new double[n]),b(new double[n]),c(new double[n]);
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<n;++i){a[i]=0;b[i]=double(i%91)*0.01;c[i]=double(i%79)*0.01;}
    std::vector<double> times;double checksum=0;
    for(int k=0;k<8;++k){
        auto start=Clock::now();
        const double alpha=1.3+0.001*k;
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;++i)a[i]=b[i]+alpha*c[i];
        double t=seconds(start);if(k)times.push_back(t);
        checksum+=a[123456+k];
    }
    auto med=median(times);
    std::cout<<"{\"test\":\"triad\",\"threads\":"<<threads<<",\"elements\":"<<n
        <<",\"seconds_median\":"<<med<<",\"seconds_min\":"<<*std::min_element(times.begin(),times.end())
        <<",\"seconds_max\":"<<*std::max_element(times.begin(),times.end())
        <<",\"useful_GBps\":"<<24.0*n/med/1e9<<",\"checksum\":"<<checksum<<"}\n";
}
static void shape(int m,int n,int k,int threads,int repetitions,int cutoff){
    using namespace aifordmrg;
    int ld=fast::pad4(m),ldb=fast::pad4(k);
    std::vector<double> times;
    double checksum=0;
    mkl_set_num_threads(1);mkl_set_dynamic(0);omp_set_dynamic(0);
    std::vector<double> durations(threads),checks(threads);
    #pragma omp parallel num_threads(threads)
    {
        int tid=omp_get_thread_num();
        std::vector<double>a(size_t(ld)*k),b(size_t(ldb)*n),c(size_t(ld)*n);
        for(int j=0;j<k;++j)for(int i=0;i<m;++i)a[size_t(j)*ld+i]=double((i+3*j+tid)%79)/79;
        for(int j=0;j<n;++j)for(int i=0;i<k;++i)b[size_t(j)*ldb+i]=double((i+7*j+tid)%83)/83;
        for(int trial=0;trial<6;++trial){
            std::fill(c.begin(),c.end(),0);
            #pragma omp barrier
            auto t=Clock::now();
            for(int r=0;r<repetitions;++r)
                fast::mm<true>(ld,n,k,a.data(),ld,b.data(),ldb,c.data(),ld,0.125,cutoff);
            durations[tid]=seconds(t);checks[tid]=c[tid%c.size()];
            #pragma omp barrier
            #pragma omp single
            {if(trial)times.push_back(*std::max_element(durations.begin(),durations.end()));
             checksum+=std::accumulate(checks.begin(),checks.end(),0.0);}
        }
    }
    double med=median(times);
    std::cout<<"{\"test\":\"shape\",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"padded_m\":"<<ld
       <<",\"threads\":"<<threads<<",\"repetitions\":"<<repetitions<<",\"cutoff\":"<<cutoff
       <<",\"seconds_median\":"<<med<<",\"seconds_min\":"<<*std::min_element(times.begin(),times.end())
       <<",\"seconds_max\":"<<*std::max_element(times.begin(),times.end())<<",\"useful_GFLOPS\":"<<2.0*m*n*k*threads*repetitions/med/1e9
       <<",\"executed_GFLOPS\":"<<2.0*ld*n*k*threads*repetitions/med/1e9<<",\"checksum\":"<<checksum<<"}\n";
}
static void packed_shape(int m,int n,int k,int threads,int repetitions,bool panel=false){
    mkl_set_num_threads(1);mkl_set_dynamic(0);omp_set_dynamic(0);
    if(panel&&m%4)throw std::invalid_argument("panel GEMM m must be a multiple of four");
    int modes=panel?5:3;
    std::vector<std::array<double,5>> durations(threads),errors(threads);
    std::array<std::vector<double>,5> times;
    #pragma omp parallel num_threads(threads)
    {
        int tid=omp_get_thread_num();
        std::vector<double>a(size_t(m)*k),b(size_t(k)*n),c(size_t(m)*n),reference(c.size());
        for(size_t i=0;i<a.size();++i)a[i]=(int((i+tid)%79)-39)/79.0;
        for(size_t i=0;i<b.size();++i)b[i]=(int((i+3*tid)%83)-41)/83.0;
        auto alloc=[&](CBLAS_IDENTIFIER role){
            auto bytes=cblas_dgemm_pack_get_size(role,m,n,k);
            return std::unique_ptr<double,aifordmrg::fast::Free>(static_cast<double*>(mkl_malloc(bytes,64)));
        };
        auto pa=alloc(CblasAMatrix),pb=alloc(CblasBMatrix);
        cblas_dgemm_pack(CblasColMajor,CblasAMatrix,CblasNoTrans,m,n,k,0.125,a.data(),m,pa.get());
        cblas_dgemm_pack(CblasColMajor,CblasBMatrix,CblasNoTrans,m,n,k,0.125,b.data(),k,pb.get());
        cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,n,k,0.125,a.data(),m,b.data(),k,0,reference.data(),m);
        std::vector<double> ap(panel?aifordmrg::fast::panel_a_words(m,k):0),bp(panel?aifordmrg::fast::panel_b_words(n,k):0);
        if(panel){
            aifordmrg::fast::pack_panel_a(m,k,a.data(),m,ap.data());
            aifordmrg::fast::pack_panel_b(n,k,b.data(),k,bp.data());
        }
        auto apply=[&](int mode,double beta){
            if(mode==0)cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,n,k,0.125,a.data(),m,b.data(),k,beta,c.data(),m);
            else if(mode==1)cblas_dgemm_compute(CblasColMajor,CblasPacked,CblasNoTrans,m,n,k,pa.get(),m,b.data(),k,beta,c.data(),m);
            else if(mode==2)cblas_dgemm_compute(CblasColMajor,CblasNoTrans,CblasPacked,m,n,k,a.data(),m,pb.get(),k,beta,c.data(),m);
            else{
                if(mode==4)aifordmrg::fast::pack_panel_b(n,k,b.data(),k,bp.data());
                if(beta)aifordmrg::fast::panel_gemm<true>(m,n,k,ap.data(),bp.data(),c.data(),m,0.125);
                else aifordmrg::fast::panel_gemm<false>(m,n,k,ap.data(),bp.data(),c.data(),m,0.125);
            }
        };
        for(int mode=0;mode<modes;++mode){
            apply(mode,0);
            double delta=0,norm=0;
            for(size_t i=0;i<c.size();++i){delta=std::max(delta,std::abs(c[i]-reference[i]));norm=std::max(norm,std::abs(reference[i]));}
            errors[tid][mode]=delta/std::max(1.0,norm);
        }
        for(int trial=0;trial<5;++trial)for(int mode=0;mode<modes;++mode){
            std::fill(c.begin(),c.end(),0);
            #pragma omp barrier
            auto start=Clock::now();
            for(int j=0;j<repetitions;++j)apply(mode,1);
            durations[tid][mode]=seconds(start);
            #pragma omp barrier
            #pragma omp single
            {if(trial){double t=0;for(auto& ds:durations)t=std::max(t,ds[mode]);times[mode].push_back(t);}}
        }
    }
    for(int mode=0;mode<modes;++mode){
        double error=0;for(auto& e:errors)error=std::max(error,e[mode]);
        double t=median(times[mode]);
        std::cout<<"{\"test\":\"packed-shape\",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"threads\":"<<threads
            <<",\"mode\":\""<<(mode==0?"dgemm":mode==1?"packed-A":mode==2?"packed-B":mode==3?"panel-AB":"panel-A")<<"\",\"seconds\":"<<t
            <<",\"GFLOPS\":"<<2.0*m*n*k*threads*repetitions/t/1e9<<",\"error\":"<<error
            <<",\"packed_a_bytes\":"<<cblas_dgemm_pack_get_size(CblasAMatrix,m,n,k)<<",\"packed_b_bytes\":"<<cblas_dgemm_pack_get_size(CblasBMatrix,m,n,k)<<"}\n";
        if(!(error<1e-12))throw std::runtime_error("packed GEMM mismatch");
    }
}
// One Strassen level with seven fixed packed A combinations. Scratch
// contains a dynamic B combination and one product at a time.
struct StrassenA {
    int m,n,k,hm,hn,hk;
    std::array<std::unique_ptr<double,aifordmrg::fast::Free>,7> packed;
    std::vector<double> bwork,product;
    static constexpr int a0[7]={0,2,0,3,0,2,1};
    static constexpr int a1[7]={3,3,-1,-1,1,0,3};
    static constexpr int as[7]={1,1,0,0,1,-1,-1};
    static constexpr int b0[7]={0,0,1,2,3,0,2};
    static constexpr int b1[7]={3,-1,3,0,-1,1,3};
    static constexpr int bs[7]={1,0,-1,-1,0,1,1};
    StrassenA(int M,int N,int K,const double* a,double alpha):m(M),n(N),k(K),
        hm((M+1)/2),hn((N+1)/2),hk((K+1)/2),bwork(size_t(hk)*hn),product(size_t(hm)*hn){
        std::vector<double> temp(size_t(hm)*hk);
        for(int p=0;p<7;++p){
            combine(a,m,k,hm,hk,a0[p],a1[p],as[p],temp.data());
            size_t bytes=cblas_dgemm_pack_get_size(CblasAMatrix,hm,hn,hk);
            packed[p].reset(static_cast<double*>(mkl_malloc(bytes,64)));
            if(!packed[p])throw std::bad_alloc();
            cblas_dgemm_pack(CblasColMajor,CblasAMatrix,CblasNoTrans,hm,hn,hk,alpha,temp.data(),hm,packed[p].get());
        }
    }
    static void combine(const double* src,int rows,int cols,int hr,int hc,int first,int second,int scale,double* dst){
        int r0=first/2*hr,c0=first%2*hc;
        int r1=second<0?0:second/2*hr,c1=second<0?0:second%2*hc;
        for(int j=0;j<hc;++j){
            double* out=dst+size_t(j)*hr;
            int n0=c0+j<cols?std::min(hr,rows-r0):0;
            int n1=second>=0&&c1+j<cols?std::min(hr,rows-r1):0;
            const double* x=n0?src+size_t(c0+j)*rows+r0:nullptr;
            const double* y=n1?src+size_t(c1+j)*rows+r1:nullptr;
            int common=std::min(n0,n1);
            for(int i=0;i<common;++i)out[i]=x[i]+scale*y[i];
            for(int i=common;i<n0;++i)out[i]=x[i];
            for(int i=common;i<n1;++i)out[i]=scale*y[i];
            for(int i=std::max(n0,n1);i<hr;++i)out[i]=0;
        }
    }
    void accumulate(double* c,int quadrant,double sign){
        int r=quadrant/2*hm,j0=quadrant%2*hn;
        int rows=std::min(hm,m-r),cols=std::min(hn,n-j0);
        for(int j=0;j<cols;++j){
            double* y=c+size_t(j0+j)*m+r;
            const double* x=product.data()+size_t(j)*hm;
            for(int i=0;i<rows;++i)y[i]+=sign*x[i];
        }
    }
    void apply(const double* b,double* c,bool add){
        if(!add)std::fill_n(c,size_t(m)*n,0);
        for(int p=0;p<7;++p){
            combine(b,k,n,hk,hn,b0[p],b1[p],bs[p],bwork.data());
            cblas_dgemm_compute(CblasColMajor,CblasPacked,CblasNoTrans,hm,hn,hk,
                packed[p].get(),hm,bwork.data(),hk,0,product.data(),hm);
            switch(p){
                case 0:accumulate(c,0,1);accumulate(c,3,1);break;
                case 1:accumulate(c,2,1);accumulate(c,3,-1);break;
                case 2:accumulate(c,1,1);accumulate(c,3,1);break;
                case 3:accumulate(c,0,1);accumulate(c,2,1);break;
                case 4:accumulate(c,0,-1);accumulate(c,1,1);break;
                case 5:accumulate(c,3,1);break;
                case 6:accumulate(c,0,1);break;
            }
        }
    }
};
static void strassen_shape(int m,int n,int k,int threads,int repetitions){
    mkl_set_num_threads(1);mkl_set_dynamic(0);omp_set_dynamic(0);
    std::array<std::vector<double>,3> times;
    std::vector<std::array<double,3>> durations(threads),errors(threads);
    #pragma omp parallel num_threads(threads)
    {
        int tid=omp_get_thread_num();
        std::vector<double>a(size_t(m)*k),b(size_t(k)*n),c(size_t(m)*n),ref(c.size());
        for(size_t i=0;i<a.size();++i)a[i]=(int((i+tid)%79)-39)/79.0;
        for(size_t i=0;i<b.size();++i)b[i]=(int((i+3*tid)%83)-41)/83.0;
        auto pa=std::unique_ptr<double,aifordmrg::fast::Free>(static_cast<double*>(mkl_malloc(cblas_dgemm_pack_get_size(CblasAMatrix,m,n,k),64)));
        cblas_dgemm_pack(CblasColMajor,CblasAMatrix,CblasNoTrans,m,n,k,0.125,a.data(),m,pa.get());
        StrassenA fast(m,n,k,a.data(),0.125);
        cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,n,k,0.125,a.data(),m,b.data(),k,0,ref.data(),m);
        auto apply=[&](int mode,bool add){
            if(mode==0)cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,n,k,0.125,a.data(),m,b.data(),k,add?1:0,c.data(),m);
            else if(mode==1)cblas_dgemm_compute(CblasColMajor,CblasPacked,CblasNoTrans,m,n,k,pa.get(),m,b.data(),k,add?1:0,c.data(),m);
            else fast.apply(b.data(),c.data(),add);
        };
        for(int mode=0;mode<3;++mode){
            apply(mode,false);
            double error=0,norm=0;
            for(size_t i=0;i<c.size();++i){error=std::max(error,std::abs(c[i]-ref[i]));norm=std::max(norm,std::abs(ref[i]));}
            errors[tid][mode]=error/std::max(1.0,norm);
        }
        for(int trial=0;trial<5;++trial)for(int mode=0;mode<3;++mode){
            std::fill(c.begin(),c.end(),0);
            #pragma omp barrier
            auto t=Clock::now();
            for(int r=0;r<repetitions;++r)apply(mode,true);
            durations[tid][mode]=seconds(t);
            #pragma omp barrier
            #pragma omp single
            {if(trial){double max=0;for(auto& ds:durations)max=std::max(max,ds[mode]);times[mode].push_back(max);}}
        }
    }
    for(int mode=0;mode<3;++mode){
        double error=0;for(auto& e:errors)error=std::max(error,e[mode]);
        double t=median(times[mode]);
        std::cout<<"{\"test\":\"strassen-shape\",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"threads\":"<<threads
            <<",\"mode\":\""<<(mode==0?"dgemm":mode==1?"packed-A":"strassen-packed-A")<<"\",\"seconds\":"<<t
            <<",\"equivalent_GFLOPS\":"<<2.0*m*n*k*threads*repetitions/t/1e9<<",\"error\":"<<error<<"}\n";
        if(!(error<1e-12))throw std::runtime_error("Strassen GEMM mismatch");
    }
}
static void evd_shape(int n,int keep,int threads,std::string_view selected_mode={}){
    mkl_set_num_threads(threads);mkl_set_dynamic(0);omp_set_dynamic(0);
    std::vector<double> a(size_t(n)*n),rho(size_t(n)*n);
    for(size_t j=0;j<a.size();++j)a[j]=double(int((j*17431+j/17)%997)-498)/997;
    cblas_dsyrk(CblasColMajor,CblasLower,CblasNoTrans,n,n,1,a.data(),n,0,rho.data(),n);
    for(int j=0;j<n;++j)for(int i=0;i<j;++i)rho[size_t(j)*n+i]=rho[size_t(i)*n+j];
    for(auto mode:{"evd","evd-upper","dc-tail","dc-tail-upper","mrrr-tail","range-tail","inverse-tail","twist-tail","evd-2stage"}){
        if(!selected_mode.empty()&&selected_mode!=mode)continue;
        std::vector<double> timings,factor_times,back_times;
        int info=0;
        for(int trial=0;trial<3;++trial){
            std::vector<double> matrix=rho,w(n),e(n),tau(n),vectors;
            std::string_view kind(mode);
            auto t=Clock::now();
            if(kind=="evd")info=LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','L',n,matrix.data(),n,w.data());
            else if(kind=="evd-upper")info=LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','U',n,matrix.data(),n,w.data());
            else if(kind=="evd-2stage")info=LAPACKE_dsyevd_2stage(LAPACK_COL_MAJOR,'V','L',n,matrix.data(),n,w.data());
            else{
                char uplo=kind=="dc-tail-upper"?'U':'L';
                bool partial=kind=="mrrr-tail"||kind=="range-tail"||kind=="inverse-tail"||kind=="twist-tail";
                info=LAPACKE_dsytrd(LAPACK_COL_MAJOR,uplo,n,matrix.data(),n,w.data(),e.data(),tau.data());
                double* selected=nullptr;
                if(!info&&partial){
                    auto diagonal=w,off=e;
                    info=LAPACKE_dsterf(n,w.data(),e.data());
                    factor_times.push_back(seconds(t));auto back=Clock::now();
                    vectors.resize(size_t(n)*keep);int found=0;
                    std::vector<int> support(2*n);
                    if(!info&&kind=="mrrr-tail"){
                        lapack_logical tryrac=1;
                        info=LAPACKE_dstemr(LAPACK_COL_MAJOR,'V','I',n,diagonal.data(),off.data(),
                            0,0,n-keep+1,n,&found,w.data(),vectors.data(),n,keep,support.data(),&tryrac);
                    }else if(!info&&kind=="range-tail"){
                        info=LAPACKE_dstevr(LAPACK_COL_MAJOR,'V','I',n,diagonal.data(),off.data(),
                            0,0,n-keep+1,n,0,&found,w.data(),vectors.data(),n,support.data());
                    }else if(!info&&kind=="twist-tail"){
                        aifordmrg::Mat selected(n,keep);
                        if(!aifordmrg::tridiagonal::twisted_vectors(diagonal,off,{w.data()+n-keep,size_t(keep)},selected,threads))info=-101;
                        else{vectors=std::move(selected.data);found=keep;}
                    }else if(!info){
                        info=LAPACKE_dstevx(LAPACK_COL_MAJOR,'V','I',n,diagonal.data(),off.data(),
                            0,0,n-keep+1,n,0,&found,w.data(),vectors.data(),n,support.data());
                    }
                    if(!info&&found!=keep)info=-100;
                    selected=vectors.data();
                    if(!info)info=LAPACKE_dormtr(LAPACK_COL_MAJOR,'L',uplo,'N',n,keep,matrix.data(),n,tau.data(),selected,n);
                    back_times.push_back(seconds(back));
                }else if(!info){
                    vectors.resize(size_t(n)*n);
                    info=LAPACKE_dstedc(LAPACK_COL_MAJOR,'I',n,w.data(),e.data(),vectors.data(),n);
                    factor_times.push_back(seconds(t));auto back=Clock::now();
                    selected=vectors.data()+size_t(n-keep)*n;
                    if(!info)info=LAPACKE_dormtr(LAPACK_COL_MAJOR,'L',uplo,'N',n,keep,matrix.data(),n,tau.data(),selected,n);
                    back_times.push_back(seconds(back));
                }
            }
            if(info)break;
            timings.push_back(seconds(t));
        }
        std::cout<<"{\"test\":\"evd-shape\",\"mode\":\""<<mode<<"\",\"n\":"<<n<<",\"keep\":"<<keep<<",\"threads\":"<<threads<<",\"info\":"<<info;
        if(!timings.empty())std::cout<<",\"seconds\":"<<median(timings);
        if(!factor_times.empty())std::cout<<",\"factor_seconds\":"<<median(factor_times)<<",\"back_seconds\":"<<median(back_times);
        std::cout<<"}\n";
    }
}
static void svd_shape(int m,int n,int keep,int threads){
    mkl_set_num_threads(threads);mkl_set_dynamic(0);omp_set_dynamic(0);omp_set_num_threads(threads);
    std::vector<double>a(size_t(m)*n),reference(n);
    std::mt19937_64 random(41);
    for(auto& x:a)x=std::generate_canonical<double,53>(random)-0.5;
    for(auto mode:{"direct","gram"}){
        std::vector<double> timings,factors,backs;
        double error=0;
        for(int trial=0;trial<4;++trial){
            std::vector<double> matrix=a,s(n),u(size_t(m)*(mode==std::string_view("direct")?n:keep));
            std::vector<double> v(size_t(n)*n);
            auto start=Clock::now();
            int info=0;
            if(mode==std::string_view("direct")){
                info=LAPACKE_dgesdd(LAPACK_COL_MAJOR,'S',m,n,matrix.data(),m,s.data(),u.data(),m,v.data(),n);
                if(!info&&trial==0)reference=s;
            }else{
                cblas_dsyrk(CblasColMajor,CblasLower,CblasTrans,n,m,1,matrix.data(),m,0,v.data(),n);
                info=LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','L',n,v.data(),n,s.data());
                if(!info){
                    std::reverse(s.begin(),s.end());
                    for(auto& value:s)value=std::sqrt(std::max(0.0,value));
                    if(trial)factors.push_back(seconds(start));
                    auto back=Clock::now();
                    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,keep,n,1,
                        matrix.data(),m,v.data()+size_t(n-keep)*n,n,0,u.data(),m);
                    for(int j=0;j<keep;++j)cblas_dscal(m,1/s[keep-1-j],u.data()+size_t(j)*m,1);
                    if(trial)backs.push_back(seconds(back));
                }
            }
            if(info)throw std::runtime_error("SVD calibration LAPACK failure");
            if(trial)timings.push_back(seconds(start));
            for(int j=0;j<keep;++j)error=std::max(error,std::abs(s[j]-reference[j])/reference[0]);
        }
        std::cout<<"{\"test\":\"svd-shape\",\"mode\":\""<<mode<<"\",\"m\":"<<m<<",\"n\":"<<n
            <<",\"keep\":"<<keep<<",\"threads\":"<<threads<<",\"seconds\":"<<median(timings)<<",\"singular_error\":"<<error;
        if(!factors.empty())std::cout<<",\"factor_seconds\":"<<median(factors)<<",\"back_seconds\":"<<median(backs);
        std::cout<<"}\n";
        if(!(error<1e-12))throw std::runtime_error("SVD calibration singular value mismatch");
    }
}
static void band_shape(int n,int keep,int threads,int bandwidth){
    using namespace aifordmrg;
    mkl_set_num_threads(threads);mkl_set_dynamic(0);omp_set_dynamic(0);
    Mat a(n,n),rho(n,n);
    std::mt19937_64 rng(2026);std::normal_distribution<Real> random;
    for(auto& x:a.data)x=random(rng)/std::sqrt(Real(n));
    cblas_dsyrk(CblasColMajor,CblasLower,CblasNoTrans,n,n,1,a.data.data(),n,0,rho.data.data(),n);
    std::vector<Real> reference;
    for(bool band:{false,true}){
        std::vector<double> timings,dense,btrd,eig,back;
        Real worst_vector=0,worst_value=0,worst_norm=0;
        for(int repeat=0;repeat<2;++repeat){
            auto matrix=rho;
            std::vector<Real> d(n),e(n),tau(n);
            band_evd::Reduction reduction;
            auto start=Clock::now(),t=start;
            if(band){
                reduction.reduce(matrix,bandwidth);
                d=reduction.diagonal;e=reduction.off;
                dense.push_back(reduction.dense_seconds);btrd.push_back(reduction.band_seconds);
            }else{
                int info=LAPACKE_dsytrd(LAPACK_COL_MAJOR,'L',n,matrix.data.data(),n,d.data(),e.data(),tau.data());
                if(info)throw std::runtime_error("calibration dsytrd");
                dense.push_back(seconds(t));btrd.push_back(0);
            }
            t=Clock::now();Mat z(n,n);
            if(LAPACKE_dstedc(LAPACK_COL_MAJOR,'I',n,d.data(),e.data(),z.data.data(),n))
                throw std::runtime_error("calibration dstedc");
            eig.push_back(seconds(t));
            Mat selected(n,keep);
            std::copy_n(z.data.data()+size_t(n-keep)*n,size_t(n)*keep,selected.data.data());
            t=Clock::now();
            if(band)reduction.backtransform(selected);
            else if(LAPACKE_dormtr(LAPACK_COL_MAJOR,'L','L','N',n,keep,matrix.data.data(),n,tau.data(),selected.data.data(),n))
                throw std::runtime_error("calibration dormtr");
            back.push_back(seconds(t));timings.push_back(seconds(start));
            if(!band)reference=d;
            Mat residual(n,keep),norm(keep,keep);
            cblas_dsymm(CblasColMajor,CblasLeft,CblasLower,n,keep,1,rho.data.data(),n,selected.data.data(),n,0,residual.data.data(),n);
            cblas_dsyrk(CblasColMajor,CblasLower,CblasTrans,keep,n,1,selected.data.data(),n,0,norm.data.data(),keep);
            for(int j=0;j<keep;++j){
                for(int i=0;i<n;++i)worst_vector=std::max(worst_vector,std::abs(residual(i,j)-d[n-keep+j]*selected(i,j))/d.back());
                for(int i=j;i<keep;++i)worst_norm=std::max(worst_norm,std::abs(norm(i,j)-(i==j?1.0:0.0)));
            }
            for(int j=0;j<n;++j)worst_value=std::max(worst_value,std::abs(d[j]-reference[j])/reference.back());
        }
        std::cout<<"{\"test\":\"band-evd\",\"mode\":\""<<(band?"band":"dense")<<"\",\"n\":"<<n<<",\"keep\":"<<keep
            <<",\"bandwidth\":"<<bandwidth<<",\"threads\":"<<threads<<",\"seconds\":"<<median(timings)
            <<",\"dense_seconds\":"<<median(dense)<<",\"band_seconds\":"<<median(btrd)<<",\"eig_seconds\":"<<median(eig)
            <<",\"back_seconds\":"<<median(back)<<",\"value_error\":"<<worst_value<<",\"vector_error\":"<<worst_vector
            <<",\"orthogonality_error\":"<<worst_norm<<"}\n"<<std::flush;
        if(!(worst_vector<1e-10&&worst_value<1e-10&&worst_norm<1e-10))throw std::runtime_error("band EVD reconstruction mismatch");
    }
}
int main(int argc,char**argv){
    try{
        std::cout<<std::setprecision(17);
        if(argc>1&&std::string(argv[1])=="band"){
            if(argc!=6)throw std::invalid_argument("calibrate band N KEEP THREADS BANDWIDTH");
            int n=std::stoi(argv[2]),keep=std::stoi(argv[3]),threads=std::stoi(argv[4]),bw=std::stoi(argv[5]);
            if(n<2||keep<1||keep>n||threads<1||bw<1||bw>=n)throw std::invalid_argument("band shape parameter");
            band_shape(n,keep,threads,bw);return 0;
        }
        if(argc>1&&std::string(argv[1])=="evd"){
            if(argc!=5&&argc!=6)throw std::invalid_argument("calibrate evd N KEEP THREADS [MODE]");
            int n=std::stoi(argv[2]),keep=std::stoi(argv[3]),threads=std::stoi(argv[4]);
            if(n<1||keep<1||keep>n||threads<1)throw std::invalid_argument("evd shape parameter");
            evd_shape(n,keep,threads,argc==6?argv[5]:"");return 0;
        }
        if(argc>1&&std::string(argv[1])=="svd"){
            if(argc!=6)throw std::invalid_argument("calibrate svd M N KEEP THREADS");
            int m=std::stoi(argv[2]),n=std::stoi(argv[3]),keep=std::stoi(argv[4]),threads=std::stoi(argv[5]);
            if(n<1||m<n||keep<1||keep>n||threads<1)throw std::invalid_argument("svd shape parameter");
            svd_shape(m,n,keep,threads);return 0;
        }
        if(argc>1&&(std::string(argv[1])=="dense"||std::string(argv[1])=="triad")){
            if(argc!=4)throw std::invalid_argument("calibrate dense|triad THREADS SIZE");
            int threads=std::stoi(argv[2]);
            if(threads<1)throw std::invalid_argument("threads");
            mkl_set_dynamic(0);mkl_set_num_threads(threads);omp_set_dynamic(0);omp_set_num_threads(threads);
            if(std::string(argv[1])=="dense"){
                int n=std::stoi(argv[3]);if(n<1)throw std::invalid_argument("matrix dimension");gemm(n,threads);
            }else{
                size_t n=std::stoull(argv[3]);if(n<123464)throw std::invalid_argument("triad length");triad(n,threads);
            }
            return 0;
        }
        if(argc>1&&(std::string(argv[1])=="shape"||std::string(argv[1])=="packed"||std::string(argv[1])=="strassen"||std::string(argv[1])=="panel")){
            if(argc!=7)throw std::invalid_argument("calibrate shape M N K THREADS REPETITIONS");
            int m=std::stoi(argv[2]),n=std::stoi(argv[3]),k=std::stoi(argv[4]),threads=std::stoi(argv[5]),rep=std::stoi(argv[6]);
            if(m<1||n<1||k<1||threads<1||rep<1)throw std::invalid_argument("shape parameter");
            if(std::string(argv[1])=="packed")packed_shape(m,n,k,threads,rep);
            else if(std::string(argv[1])=="panel")packed_shape(m,n,k,threads,rep,true);
            else if(std::string(argv[1])=="strassen")strassen_shape(m,n,k,threads,rep);
            else{shape(m,n,k,threads,rep,0);shape(m,n,k,threads,rep,std::numeric_limits<int>::max());}
            return 0;
        }
        int threads=argc>1?std::stoi(argv[1]):1,n=argc>2?std::stoi(argv[2]):1536;
        if(threads<1||n<1)throw std::invalid_argument("threads or matrix size");
        mkl_set_dynamic(0);mkl_set_num_threads(threads);omp_set_dynamic(0);omp_set_num_threads(threads);
        std::cout<<std::setprecision(17);
        gemm(n,threads);triad(size_t(8)*1024*1024,threads);
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
