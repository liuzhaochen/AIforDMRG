#pragma once
#include "model.hpp"
#include <immintrin.h>
#include <algorithm>

namespace aifordmrg::fast {

// Each micro-panel is independent of the dimension of the other operand.
// A panels contain K contiguous groups of eight rows. B panels contain K
// contiguous groups of six columns.
inline size_t panel_a_words(int m,int k){return size_t((m+7)/8)*k*8;}
inline size_t panel_b_words(int n,int k){return size_t((n+5)/6)*k*6;}

inline void pack_panel_a(int m,int k,const Real* src,int ld,Real* dst){
    for(int i=0;i<m;i+=8){
        int rows=std::min(8,m-i);
        for(int p=0;p<k;++p){
            std::copy_n(src+size_t(p)*ld+i,rows,dst);
            std::fill(dst+rows,dst+8,0);
            dst+=8;
        }
    }
}
inline void pack_panel_b(int n,int k,const Real* src,int ld,Real* dst){
    for(int j=0;j<n;j+=6){
        int cols=std::min(6,n-j);
        for(int p=0;p<k;++p){
            for(int c=0;c<cols;++c)dst[c]=src[size_t(j+c)*ld+p];
            std::fill(dst+cols,dst+6,0);
            dst+=6;
        }
    }
}

template<int V,int J,bool Add>
inline void panel_kernel(int k,const Real* a,const Real* b,Real* c,int ld,Real alpha){
    __m256d acc[J][V];
    #pragma unroll
    for(int j=0;j<J;++j)
        #pragma unroll
        for(int v=0;v<V;++v)acc[j][v]=_mm256_setzero_pd();
    for(int p=0;p<k;++p){
        __m256d av[V];
        #pragma unroll
        for(int v=0;v<V;++v)av[v]=_mm256_loadu_pd(a+size_t(p)*8+4*v);
        #pragma unroll
        for(int j=0;j<J;++j){
            __m256d bv=_mm256_broadcast_sd(b+size_t(p)*6+j);
            #pragma unroll
            for(int v=0;v<V;++v)acc[j][v]=_mm256_fmadd_pd(av[v],bv,acc[j][v]);
        }
    }
    __m256d x=_mm256_set1_pd(alpha);
    #pragma unroll
    for(int j=0;j<J;++j)
        #pragma unroll
        for(int v=0;v<V;++v){
            Real* out=c+size_t(j)*ld+4*v;
            if constexpr(Add)_mm256_storeu_pd(out,_mm256_fmadd_pd(acc[j][v],x,_mm256_loadu_pd(out)));
            else _mm256_storeu_pd(out,_mm256_mul_pd(acc[j][v],x));
        }
}
template<bool Add>
inline void panel_kernel_8x6(int depth,const Real* a,const Real* b,Real* c,int ld,Real alpha){
    size_t stride=size_t(ld)*sizeof(Real);
    constexpr int add=Add;
#define AIFODMRG_Z(r) "vxorpd %%ymm" #r ", %%ymm" #r ", %%ymm" #r "\n\t"
#define AIFODMRG_F(off,r,s) "vbroadcastsd " #off "(%[b]), %%ymm14\n\t" \
    "vfmadd231pd %%ymm12, %%ymm14, %%ymm" #r "\n\t" \
    "vfmadd231pd %%ymm13, %%ymm14, %%ymm" #s "\n\t"
#define AIFODMRG_ACC(r,s) "vfmadd213pd (%[c]), %%ymm15, %%ymm" #r "\n\t" \
    "vfmadd213pd 32(%[c]), %%ymm15, %%ymm" #s "\n\t" \
    "vmovupd %%ymm" #r ", (%[c])\n\t" "vmovupd %%ymm" #s ", 32(%[c])\n\t" \
    "addq %[stride], %[c]\n\t"
#define AIFODMRG_SET(r,s) "vmulpd %%ymm15, %%ymm" #r ", %%ymm" #r "\n\t" \
    "vmulpd %%ymm15, %%ymm" #s ", %%ymm" #s "\n\t" \
    "vmovupd %%ymm" #r ", (%[c])\n\t" "vmovupd %%ymm" #s ", 32(%[c])\n\t" \
    "addq %[stride], %[c]\n\t"
    asm volatile(
        AIFODMRG_Z(0) AIFODMRG_Z(1) AIFODMRG_Z(2) AIFODMRG_Z(3)
        AIFODMRG_Z(4) AIFODMRG_Z(5) AIFODMRG_Z(6) AIFODMRG_Z(7)
        AIFODMRG_Z(8) AIFODMRG_Z(9) AIFODMRG_Z(10) AIFODMRG_Z(11)
        "1:\n\t"
        "vmovupd (%[a]), %%ymm12\n\t" "vmovupd 32(%[a]), %%ymm13\n\t"
        AIFODMRG_F(0,0,1) AIFODMRG_F(8,2,3) AIFODMRG_F(16,4,5)
        AIFODMRG_F(24,6,7) AIFODMRG_F(32,8,9) AIFODMRG_F(40,10,11)
        "addq $64, %[a]\n\t" "addq $48, %[b]\n\t" "decl %[depth]\n\t" "jnz 1b\n\t"
        "vbroadcastsd %[alpha], %%ymm15\n\t"
        "testl %[add], %[add]\n\t" "jz 2f\n\t"
        AIFODMRG_ACC(0,1) AIFODMRG_ACC(2,3) AIFODMRG_ACC(4,5)
        AIFODMRG_ACC(6,7) AIFODMRG_ACC(8,9) AIFODMRG_ACC(10,11)
        "jmp 3f\n\t" "2:\n\t"
        AIFODMRG_SET(0,1) AIFODMRG_SET(2,3) AIFODMRG_SET(4,5)
        AIFODMRG_SET(6,7) AIFODMRG_SET(8,9) AIFODMRG_SET(10,11)
        "3:\n\t"
        : [a]"+&r"(a),[b]"+&r"(b),[c]"+&r"(c),[depth]"+&r"(depth)
        : [stride]"r"(stride),[alpha]"m"(alpha),[add]"r"(add)
        : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
#undef AIFODMRG_Z
#undef AIFODMRG_F
#undef AIFODMRG_ACC
#undef AIFODMRG_SET
}
template<int V,bool Add>
inline void panel_columns(int n,int k,const Real* a,const Real* b,Real* c,int ldc,Real alpha){
    switch(n){
        case 6:if constexpr(V==2)panel_kernel_8x6<Add>(k,a,b,c,ldc,alpha);else panel_kernel<V,6,Add>(k,a,b,c,ldc,alpha);break;
        case 5:panel_kernel<V,5,Add>(k,a,b,c,ldc,alpha);break;
        case 4:panel_kernel<V,4,Add>(k,a,b,c,ldc,alpha);break;
        case 3:panel_kernel<V,3,Add>(k,a,b,c,ldc,alpha);break;
        case 2:panel_kernel<V,2,Add>(k,a,b,c,ldc,alpha);break;
        case 1:panel_kernel<V,1,Add>(k,a,b,c,ldc,alpha);break;
    }
}
template<bool Add>
inline void panel_gemm(int m,int n,int k,const Real* a,const Real* b,Real* c,int ldc,Real alpha){
    constexpr int KB=128,MB=64,NB=48;
    for(int jc=0;jc<n;jc+=NB)
        for(int pc=0;pc<k;pc+=KB){
            int depth=std::min(KB,k-pc);
            bool add=Add||pc>0;
            for(int ic=0;ic<m;ic+=MB)
                for(int j=jc;j<std::min(n,jc+NB);j+=6){
                    const Real* bp=b+size_t(j/6)*k*6+size_t(pc)*6;
                    int cols=std::min(6,n-j);
                    for(int i=ic;i<std::min(m,ic+MB);i+=8){
                        const Real* ap=a+size_t(i/8)*k*8+size_t(pc)*8;
                        Real* cp=c+size_t(j)*ldc+i;
                        if(i+8<=m){
                            if(add)panel_columns<2,true>(cols,depth,ap,bp,cp,ldc,alpha);
                            else panel_columns<2,false>(cols,depth,ap,bp,cp,ldc,alpha);
                        }else{
                            if(add)panel_columns<1,true>(cols,depth,ap,bp,cp,ldc,alpha);
                            else panel_columns<1,false>(cols,depth,ap,bp,cp,ldc,alpha);
                        }
                    }
                }
        }
}
}
