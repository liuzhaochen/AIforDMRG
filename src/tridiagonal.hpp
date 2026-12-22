#pragma once
#include "model.hpp"
#include <omp.h>
#include <atomic>
#include <limits>

namespace aifordmrg::tridiagonal {
// Twisted LDL factorizations for selected eigenvalues of a symmetric
// tridiagonal matrix. The caller verifies the eigenpair residuals and
// mutual orthogonality, and can fall back to divide and conquer for clusters.
inline bool twisted_vectors(ArrayView<const Real> diagonal,ArrayView<const Real> off,
        ArrayView<const Real> eigenvalues,Mat& vectors,int threads){
    int n=int(diagonal.size()),k=int(eigenvalues.size());
    if(n<1||vectors.rows!=n||vectors.cols!=k)return false;
    long double scale=0;
    for(int j=0;j<n;++j)scale=std::max(scale,std::abs((long double)diagonal[j]));
    for(int j=0;j<n-1;++j)scale=std::max(scale,std::abs((long double)off[j]));
    if(!(scale>0)||!std::isfinite(scale))return false;
    std::vector<long double> d(n),e(std::max(0,n-1));
    for(int j=0;j<n;++j)d[j]=diagonal[j]/scale;
    for(int j=0;j<n-1;++j)e[j]=off[j]/scale;
    std::vector<int> valid(k);
    std::atomic<int> next{0};
    #pragma omp parallel num_threads(threads) if(threads>1&&k>=16)
    {
        std::vector<long double> left(n),right(n),x(n);
        auto pivot=[](long double v){return std::abs(v)<1e-30L?std::copysign(1e-30L,v):v;};
        for(int j=next.fetch_add(1,std::memory_order_relaxed);j<k;j=next.fetch_add(1,std::memory_order_relaxed)){
            long double lambda=eigenvalues[j]/scale;
            left[0]=pivot(d[0]-lambda);
            for(int i=1;i<n;++i)left[i]=pivot(d[i]-lambda-e[i-1]*(e[i-1]/left[i-1]));
            right[n-1]=pivot(d[n-1]-lambda);
            for(int i=n-2;i>=0;--i)right[i]=pivot(d[i]-lambda-e[i]*(e[i]/right[i+1]));
            int r=0;long double best=std::numeric_limits<long double>::infinity();
            for(int i=0;i<n;++i){
                long double gamma=d[i]-lambda;
                if(i)gamma-=e[i-1]*(e[i-1]/left[i-1]);
                if(i+1<n)gamma-=e[i]*(e[i]/right[i+1]);
                if(std::abs(gamma)<best){best=std::abs(gamma);r=i;}
            }
            x[r]=1;
            for(int i=r-1;i>=0;--i)x[i]=-e[i]/left[i]*x[i+1];
            for(int i=r+1;i<n;++i)x[i]=-e[i-1]/right[i]*x[i-1];
            long double maxval=0;
            for(auto v:x)maxval=std::max(maxval,std::abs(v));
            if(!(maxval>0)||!std::isfinite(maxval))continue;
            long double norm=0;
            for(auto& v:x){v/=maxval;norm+=v*v;}
            if(!(norm>0)||!std::isfinite(norm))continue;
            norm=1/std::sqrt(norm);
            for(int i=0;i<n;++i)vectors(i,j)=Real(norm*x[i]);
            valid[j]=1;
        }
    }
    return std::all_of(valid.begin(),valid.end(),[](int v){return v!=0;});
}
}
