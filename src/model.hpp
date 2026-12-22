#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace aifordmrg {
using Real = double;
// This cluster has a C++20 compiler and a GCC 8 standard library.
template<class T> struct ArrayView {
    T* pointer=nullptr;
    size_t count=0;
    ArrayView()=default;
    ArrayView(T* p,size_t n):pointer(p),count(n){}
    template<class U,typename std::enable_if<std::is_convertible<U*,T*>::value,int>::type=0>
    ArrayView(ArrayView<U> v):pointer(v.data()),count(v.size()){}
    template<class U,class A,typename std::enable_if<std::is_convertible<U*,T*>::value,int>::type=0>
    ArrayView(std::vector<U,A>& v):pointer(v.data()),count(v.size()){}
    template<class U,class A,typename std::enable_if<std::is_convertible<const U*,T*>::value,int>::type=0>
    ArrayView(const std::vector<U,A>& v):pointer(v.data()),count(v.size()){}
    T* data()const{return pointer;}
    size_t size()const{return count;}
    size_t size_bytes()const{return count*sizeof(T);}
    T* begin()const{return pointer;}
    T* end()const{return pointer+count;}
    T& operator[](size_t i)const{return pointer[i];}
};
struct Mat {
    int rows=0, cols=0;
    std::vector<Real> data;
    Mat()=default;
    Mat(int r,int c):rows(r),cols(c),data(size_t(r)*c,0) {}
    Real& operator()(int i,int j){return data[size_t(j)*rows+i];}
    Real operator()(int i,int j)const{return data[size_t(j)*rows+i];}
};
struct Q {
    int n=0,z=0;
    bool operator==(const Q&b)const{return n==b.n&&z==b.z;}
    bool operator!=(const Q&b)const{return !(*this==b);}
    bool operator<(const Q&b)const{return std::tie(n,z)<std::tie(b.n,b.z);}
    Q operator+(Q b)const{return {n+b.n,z+b.z};}
    Q operator-(Q b)const{return {n-b.n,z-b.z};}
};
enum class SiteKind {Electron,SpinHalf};
struct Sites {SiteKind kind; int count;};
inline Sites electron_sites(int L){return {SiteKind::Electron,L};}
inline Sites spin_half_sites(int L){return {SiteKind::SpinHalf,L};}
enum Spin {Up,Down};
enum class Code {Id,C,Cdag,N,Nup,Ndn,Double,Sz,Sp,Sm,Registered};
struct LocalOp {
    int site; Code code; Spin spin=Up; Mat matrix; bool odd=false; std::string name;
};
inline LocalOp Id(int i){return {i,Code::Id};}
inline LocalOp c(int i,Spin s){return {i,Code::C,s};}
inline LocalOp cdag(int i,Spin s){return {i,Code::Cdag,s};}
inline LocalOp n(int i){return {i,Code::N};}
inline LocalOp nup(int i){return {i,Code::Nup};}
inline LocalOp ndn(int i){return {i,Code::Ndn};}
inline LocalOp double_occ(int i){return {i,Code::Double};}
inline LocalOp Sz(int i){return {i,Code::Sz};}
inline LocalOp Sp(int i){return {i,Code::Sp};}
inline LocalOp Sm(int i){return {i,Code::Sm};}
inline LocalOp local_matrix(int i,Mat matrix,bool odd=false,std::string name="custom"){
    return {i,Code::Registered,Up,std::move(matrix),odd,std::move(name)};
}
struct Term {Real weight; std::vector<LocalOp> ops;};
struct OpSum {
    Sites sites;
    std::vector<Term> terms;
    explicit OpSum(Sites s):sites(s){if(s.count<2)throw std::invalid_argument("DMRG needs at least two sites");}
    template<class... Ops> void add(Real coefficient,Ops&&... ops){
        add_product(coefficient,{std::forward<Ops>(ops)...});
    }
    void add_product(Real coefficient,std::vector<LocalOp> ops);
};
struct ChargeSz {int N=0,twoSz=0;};
struct Charge {int N=0;};
struct SpinSz {int twoSz=0;};
struct ChargeSpinSU2 {int N=0,twoS=0;};
struct SpinSU2 {int twoS=0;};
enum class Mode {ChargeSz,Charge,SpinSz,ChargeSpinSU2,SpinSU2};
inline bool reduced_spin(Mode m){return m==Mode::ChargeSpinSU2||m==Mode::SpinSU2;}
struct Sector {Mode mode; Q target;};
inline Sector sector(ChargeSz q){return {Mode::ChargeSz,{q.N,q.twoSz}};}
inline Sector sector(Charge q){return {Mode::Charge,{q.N,0}};}
inline Sector sector(SpinSz q){return {Mode::SpinSz,{0,q.twoSz}};}
inline Sector sector(ChargeSpinSU2 q){return {Mode::ChargeSpinSU2,{q.N,q.twoS}};}
inline Sector sector(SpinSU2 q){return {Mode::SpinSU2,{0,q.twoS}};}
struct Element {int out,in; Real value;};
struct LocalMatrix {Mat matrix; Q delta; std::vector<Element> entries;};
struct Edge {int from,to,op; Real weight;};
struct Product {std::vector<int> ops; Real weight;};
struct ScalarChannel {bool identity=false;Real scale=0;};
struct ReducedOperator {
    Q rank;
    std::vector<Element> reduced;
    std::vector<Mat> components;
};
struct Compiled {
    Sites sites;
    Sector sector;
    std::vector<Q> physical;
    std::vector<LocalMatrix> operators;
    std::vector<std::vector<Q>> flux;
    std::vector<std::vector<Edge>> edges;
    std::vector<std::vector<ScalarChannel>> prefix_identity,suffix_identity;
    std::vector<Product> products;
    std::vector<ReducedOperator> tensors;
    Real matrix_element(ArrayView<const int> out,ArrayView<const int> in) const;
};
Mat identity(int d);
Mat local_operator(SiteKind, const LocalOp&);
Compiled compile(const OpSum&,Sector);
// Project an arbitrary real observable onto the conserved scalar sector.
Compiled compile_observable(const OpSum&,Sector);
std::vector<Q> physical_charges(SiteKind,Mode);
}
