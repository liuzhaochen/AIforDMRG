#pragma once
#include "model.hpp"
#include <set>
namespace aifordmrg {
struct Bond {int i,j;Real t=1,V=0;};
inline std::vector<Bond> cylinder_bonds(int length,int width,bool periodic){
    std::set<std::pair<int,int>> pairs;
    auto add=[&](int a,int b){if(a!=b){if(a>b)std::swap(a,b);pairs.emplace(a,b);}};
    for(int x=0;x<length;++x)for(int y=0;y<width;++y){
        int i=x*width+y;
        if(x+1<length)add(i,i+width);
        if(y+1<width)add(i,i+1);
        else if(periodic)add(i,x*width);
    }
    std::vector<Bond> bonds;for(auto[i,j]:pairs)bonds.push_back({i,j});return bonds;
}
inline OpSum hubbard(int L,ArrayView<const Bond>bonds,ArrayView<const Real>U,ArrayView<const Real>mu){
    OpSum H(electron_sites(L));
    if(U.size()!=size_t(L)||mu.size()!=size_t(L))throw std::invalid_argument("onsite arrays must match site count");
    for(auto b:bonds){
        for(auto spin:{Up,Down}){
            H.add(-b.t,cdag(b.i,spin),c(b.j,spin));
            H.add(-b.t,cdag(b.j,spin),c(b.i,spin));
        }
        H.add(b.V,n(b.i),n(b.j));
    }
    for(int i=0;i<L;++i){H.add(U[i],nup(i),ndn(i));H.add(mu[i],n(i));}
    return H;
}
}
