#pragma once
#include "model.hpp"

namespace aifordmrg::su2 {
inline bool triangle(int a,int b,int c){
    return a>=0&&b>=0&&c>=std::abs(a-b)&&c<=a+b&&((a+b-c)&1)==0;
}
inline bool fuses(Q a,Q b,Q c){return a.n+b.n==c.n&&triangle(a.z,b.z,c.z);}
inline std::vector<Q> fuse(Q a,Q b){
    std::vector<Q> result;
    for(int j=std::abs(a.z-b.z);j<=a.z+b.z;j+=2)result.push_back({a.n+b.n,j});
    return result;
}
struct Magnetic {int irrep,m;};
inline Magnetic magnetic(SiteKind kind,int p){
    if(kind==SiteKind::SpinHalf){
        if(p<0||p>=2)throw std::invalid_argument("invalid local spin state");
        return {0,p==0?1:-1};
    }
    if(p<0||p>=4)throw std::invalid_argument("invalid local electron state");
    if(p==0)return {0,0};
    if(p==3)return {2,0};
    return {1,p==1?1:-1};
}
inline int magnetic_index(SiteKind kind,int p,int m){
    if(kind==SiteKind::SpinHalf)return m==1?0:1;
    return p==0?0:p==2?3:m==1?1:2;
}
struct CGTable {
    int a,b,c;
    std::vector<long double> data;
    long double at(int ma,int mb)const{
        if(std::abs(ma)>a||std::abs(mb)>b||std::abs(ma+mb)>c||
           ((a-ma)&1)||((b-mb)&1))return 0;
        return data[size_t((ma+a)/2)*(b+1)+(mb+b)/2];
    }
};
class ClebschGordan {
    std::map<std::array<int,3>,CGTable> tables;
public:
    const CGTable& table(int a,int b,int c);
    long double operator()(int a,int ma,int b,int mb,int c){return table(a,b,c).at(ma,mb);}
};
class Recoupling {
    ClebschGordan cg;
    std::map<std::array<int,9>,Real> cache;
public:
    // The local reduced operator and the left environment have CG factors
    // C(ket, rank -> bra); project their product onto the outgoing CG.
    Real operator()(int lk,int lb,int pk,int pb,int rk,int rb,int a,int op,int b);
};
Compiled compile_reduced(const OpSum&,Sector,const std::string& compression="auto",bool observable=false,int adjoint_sign=1);
Real matrix_element(const Compiled&,ArrayView<const int>,ArrayView<const int>);
}
namespace aifordmrg {
// The imaginary part of a complex Hermitian operator is real skew symmetric.
Compiled compile_skew(const OpSum&,Sector);
}
