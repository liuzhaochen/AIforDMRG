#include "complex.hpp"
#include "su2.hpp"
#include "environment_disk.hpp"
#include <complex>
#define MKL_Complex16 std::complex<double>
#include <mkl.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <omp.h>

namespace aifordmrg {
namespace {
using Z=Complex;
using ZMat=ComplexMat;
using ZBlock=ComplexTensorBlock;
using Clock=std::chrono::steady_clock;
using Key=std::pair<int,int>;
Real elapsed(Clock::time_point t){return std::chrono::duration<Real>(Clock::now()-t).count();}
bool finite(Z v){return std::isfinite(v.real())&&std::isfinite(v.imag());}
void checked(int info,const char* operation){if(info)throw std::runtime_error(std::string(operation)+" failed: "+std::to_string(info));}
struct BlasThreads {
    int old;
    explicit BlasThreads(int n):old(mkl_set_num_threads_local(std::max(1,n))){}
    ~BlasThreads(){mkl_set_num_threads_local(old);}
};
constexpr int chunk=std::numeric_limits<int>::max();
Z dot(ArrayView<const Z> a,ArrayView<const Z> b){
    if(a.size()!=b.size())throw std::logic_error("complex dot shape");
    Z result{};
    for(size_t i=0;i<a.size();i+=chunk){Z part;cblas_zdotc_sub(int(std::min<size_t>(chunk,a.size()-i)),a.data()+i,1,b.data()+i,1,&part);result+=part;}
    return result;
}
Real norm(ArrayView<const Z> x){
    Real n=0;for(size_t i=0;i<x.size();i+=chunk)n=std::hypot(n,cblas_dznrm2(int(std::min<size_t>(chunk,x.size()-i)),x.data()+i,1));return n;
}
void scale(Z a,ArrayView<Z> x){for(size_t i=0;i<x.size();i+=chunk)cblas_zscal(int(std::min<size_t>(chunk,x.size()-i)),&a,x.data()+i,1);}
void axpy(Z a,ArrayView<const Z> x,ArrayView<Z> y){
    if(x.size()!=y.size())throw std::logic_error("complex axpy shape");
    for(size_t i=0;i<x.size();i+=chunk)cblas_zaxpy(int(std::min<size_t>(chunk,x.size()-i)),&a,x.data()+i,1,y.data()+i,1);
}
void normalize(ArrayView<Z> x){Real n=norm(x);if(!(n>0)||!std::isfinite(n))throw std::runtime_error("invalid complex wavefunction norm");scale(1/n,x);}
Real real_value(Z z,const char* label){
    if(!finite(z)||std::abs(z.imag())>2e-10*std::max(Real(1),std::abs(z.real())))throw std::runtime_error(std::string("non-real ")+label);
    return z.real();
}
ZMat eye(int n){ZMat a(n,n);for(int i=0;i<n;++i)a(i,i)=1;return a;}
ZMat conjugate(const ZMat&a){ZMat b(a.rows,a.cols);for(size_t i=0;i<a.data.size();++i)b.data[i]=std::conj(a.data[i]);return b;}
void gemm(CBLAS_TRANSPOSE at,CBLAS_TRANSPOSE bt,int m,int n,int k,const Z* a,int lda,const Z* b,int ldb,Z* c,int ldc,Z alpha=1,Z beta=0){
    cblas_zgemm(CblasColMajor,at,bt,m,n,k,&alpha,a,lda,b,ldb,&beta,c,ldc);
}
void gemm(const ZMat&a,CBLAS_TRANSPOSE at,const ZMat&b,CBLAS_TRANSPOSE bt,ZMat&c,Z alpha=1,Z beta=0){
    int m=at==CblasNoTrans?a.rows:a.cols,k=at==CblasNoTrans?a.cols:a.rows,n=bt==CblasNoTrans?b.cols:b.rows;
    if(k!=(bt==CblasNoTrans?b.rows:b.cols)||m!=c.rows||n!=c.cols)throw std::logic_error("complex GEMM shape");
    gemm(at,bt,m,n,k,a.data.data(),a.rows,b.data.data(),b.rows,c.data.data(),c.rows,alpha,beta);
}
template<class Work> void parallel_jobs(size_t count,int threads,Work work){
    if(!count)return;
    int outer=std::min<size_t>(std::max(1,threads),count),inner=std::max(1,threads/outer);
    std::vector<std::exception_ptr> errors(count);
    #pragma omp parallel for schedule(dynamic,1) num_threads(outer) if(outer>1)
    for(size_t i=0;i<count;++i)try{BlasThreads budget(inner);work(i);}catch(...){errors[i]=std::current_exception();}
    for(const auto&e:errors)if(e)std::rethrow_exception(e);
}
ZMat orthogonal_columns(ZMat a){
    int k=std::min(a.rows,a.cols);
    if(!k)return {};
    std::vector<Z> tau(k);
    checked(LAPACKE_zgeqrf(LAPACK_COL_MAJOR,a.rows,a.cols,a.data.data(),a.rows,tau.data()),"zgeqrf");
    checked(LAPACKE_zungqr(LAPACK_COL_MAJOR,a.rows,k,k,a.data.data(),a.rows,tau.data()),"zungqr");
    a.cols=k;a.data.resize(size_t(a.rows)*k);return a;
}
struct SVD {ZMat u,vt;std::vector<Real> values;};
SVD svd(ZMat a){
    int k=std::min(a.rows,a.cols);SVD s{ZMat(a.rows,k),ZMat(k,a.cols),std::vector<Real>(k)};
    if(k)checked(LAPACKE_zgesdd(LAPACK_COL_MAJOR,'S',a.rows,a.cols,a.data.data(),a.rows,s.values.data(),s.u.data.data(),s.u.rows,s.vt.data.data(),s.vt.rows),"zgesdd");
    return s;
}
std::vector<Real> evd(ZMat& a,bool vectors=true){
    if(a.rows!=a.cols)throw std::logic_error("non-square Hermitian matrix");
    std::vector<Real> values(a.rows);
    if(a.rows)checked(LAPACKE_zheevd(LAPACK_COL_MAJOR,vectors?'V':'N','L',a.rows,a.data.data(),a.rows,values.data()),"zheevd");
    return values;
}
// The two real component expressions share the existing fermion and SU(2)
// compilers. The imaginary component of a Hermitian H obeys B^T=-B.
std::array<OpSum,2> real_components(const ComplexOpSum& h){
    std::array<OpSum,2> out{OpSum(h.sites),OpSum(h.sites)};
    for(const auto& term:h.terms){
        std::vector<LocalOp> factors;factors.reserve(term.ops.size());
        std::function<void(size_t,Z)> expand=[&](size_t i,Z w){
            if(w==Z{})return;
            if(i==term.ops.size()){
                if(w.real()!=0)out[0].add_product(w.real(),factors);
                if(w.imag()!=0)out[1].add_product(w.imag(),factors);
                return;
            }
            const auto& op=term.ops[i];
            if(op.real.code!=Code::Registered||std::any_of(op.real.matrix.data.begin(),op.real.matrix.data.end(),[](Real x){return x!=0;})){
                factors.push_back(op.real);expand(i+1,w);factors.pop_back();
            }else if(op.real.matrix.rows==0)throw std::invalid_argument("invalid complex local matrix");
            if(!op.imaginary.data.empty()&&std::any_of(op.imaginary.data.begin(),op.imaginary.data.end(),[](Real x){return x!=0;})){
                factors.push_back(local_matrix(op.real.site,op.imaginary,op.real.odd,op.real.name));expand(i+1,w*Z(0,1));factors.pop_back();
            }
        };
        expand(0,term.weight);
    }
    return out;
}
struct Transition {int from,to,p,po,rank;Z weight;};
struct ScalarProof {bool identity=false;Z scale=0;};
struct MPO {
    Sites sites;
    Sector symmetry;
    std::vector<Q> physical;
    std::vector<std::vector<Q>> flux;
    std::vector<std::vector<Transition>> terms;
    std::vector<std::vector<ScalarProof>> prefix,suffix;
};
void merge_transitions(std::vector<Transition>& site){
    std::map<std::array<int,5>,Z> merged;
    for(auto t:site)merged[{t.from,t.to,t.p,t.po,t.rank}]+=t.weight;
    site.clear();for(auto&[k,w]:merged)if(w!=Z{})site.push_back({k[0],k[1],k[2],k[3],k[4],w});
}
// The real and imaginary component MPOs have many common channels. Merge
// proportional transition rows with the same symmetry irrep, absorbing
// their complex scales into the neighboring site.
void compress_cut(MPO& h,int cut,bool suffix){
    auto& primary=h.terms[suffix?cut:cut-1];auto& adjacent=h.terms[suffix?cut-1:cut];
    int count=int(h.flux[cut].size());std::vector<std::vector<Transition>> rows(count);
    for(auto t:primary)rows[suffix?t.from:t.to].push_back(t);
    using Signature=std::vector<std::tuple<int,int,int,int,Real,Real>>;
    std::map<std::pair<Q,Signature>,int> unique;
    std::vector<Q> flux;std::vector<Transition> next;std::vector<int> mapping(count,-1);std::vector<Z> scales(count);
    for(int c=0;c<count;++c){
        auto& row=rows[c];if(row.empty())continue;
        auto order=[&](const Transition&t){return std::tuple(suffix?t.to:t.from,t.p,t.po,t.rank);};
        std::sort(row.begin(),row.end(),[&](auto a,auto b){return order(a)<order(b);});
        Z pivot{};for(auto t:row)if(std::abs(t.weight)>std::abs(pivot))pivot=t.weight;
        if(pivot==Z{})continue;scales[c]=pivot;Signature sig;
        for(auto& t:row){t.weight/=pivot;auto [other,p,po,rank]=order(t);sig.emplace_back(other,p,po,rank,t.weight.real(),t.weight.imag());}
        auto [it,inserted]=unique.emplace(std::make_pair(h.flux[cut][c],std::move(sig)),int(flux.size()));mapping[c]=it->second;
        if(inserted){flux.push_back(h.flux[cut][c]);for(auto t:row){if(suffix)t.from=it->second;else t.to=it->second;next.push_back(t);}}
    }
    primary=std::move(next);next.clear();
    for(auto t:adjacent){int c=suffix?t.to:t.from;if(mapping[c]<0)continue;t.weight*=scales[c];if(suffix)t.to=mapping[c];else t.from=mapping[c];next.push_back(t);}
    adjacent=std::move(next);h.flux[cut]=std::move(flux);merge_transitions(primary);merge_transitions(adjacent);
}
void rebuild_scalar_proofs(MPO& h){
    int L=h.sites.count,d=int(h.physical.size());
    for(int i=0;i<=L;++i){h.prefix[i].assign(h.flux[i].size(),{true,0});h.suffix[i].assign(h.flux[i].size(),{true,0});}
    h.prefix[0][0]={true,1};h.suffix[L][0]={true,1};
    struct Local {bool identity=true;std::vector<Z> diagonal;};
    std::vector<std::map<Key,ScalarProof>> scalar(L);
    for(int i=0;i<L;++i){std::map<Key,Local> pairs;
        for(auto t:h.terms[i]){auto& p=pairs[{t.from,t.to}];if(p.diagonal.empty())p.diagonal.resize(d);
            if(t.p!=t.po||t.rank!=0)p.identity=false;else p.diagonal[t.p]+=t.weight;}
        for(auto&[key,p]:pairs){Z v=p.diagonal[0];for(auto w:p.diagonal)p.identity&=w==v;scalar[i][key]={p.identity,v};}
    }
    auto add=[](ScalarProof in,ScalarProof local,ScalarProof& out){
        if(in.identity&&in.scale==Z{})return;
        if(!in.identity||!local.identity)out.identity=false;else if(out.identity)out.scale+=in.scale*local.scale;
    };
    for(int i=0;i<L;++i)for(auto [k,p]:scalar[i])add(h.prefix[i][k.first],p,h.prefix[i+1][k.second]);
    for(int i=L-1;i>=0;--i)for(auto [k,p]:scalar[i])add(h.suffix[i+1][k.second],p,h.suffix[i][k.first]);
}
MPO make_mpo(const ComplexOpSum&model,Sector sym,bool observable=false){
    const int L=model.sites.count;
    MPO result{model.sites,sym,physical_charges(model.sites.kind,sym.mode)};
    result.flux.resize(L+1);result.terms.resize(L);result.prefix.resize(L+1);result.suffix.resize(L+1);
    result.flux.front().push_back({});result.flux.back().push_back({});
    result.prefix.front().push_back({true,1});result.suffix.back().push_back({true,1});
    result.prefix.back().push_back({true,0});result.suffix.front().push_back({true,0});
    auto components=real_components(model);
    for(int part=0;part<2;++part){
        if(components[part].terms.empty()&&(part==1||!components[1].terms.empty()))continue;
        auto h=observable?compile_observable(components[part],sym):part==0?compile(components[part],sym):compile_skew(components[part],sym);
        Z coefficient=part?Z(0,1):Z(1,0);
        std::vector<int> offsets(L+1);
        for(int i=1;i<L;++i){
            offsets[i]=int(result.flux[i].size());
            result.flux[i].insert(result.flux[i].end(),h.flux[i].begin(),h.flux[i].end());
            for(auto p:h.prefix_identity[i])result.prefix[i].push_back({p.identity,p.scale*coefficient});
            for(auto p:h.suffix_identity[i])result.suffix[i].push_back({p.identity,p.scale});
        }
        result.prefix.back()[0].identity&=h.prefix_identity[L][0].identity;
        result.prefix.back()[0].scale+=coefficient*h.prefix_identity[L][0].scale;
        result.suffix.front()[0].identity&=h.suffix_identity[0][0].identity;
        result.suffix.front()[0].scale+=coefficient*h.suffix_identity[0][0].scale;
        for(int i=0;i<L;++i)for(auto e:h.edges[i]){
            Z weight=e.weight*(i==0?coefficient:Z(1,0));
            auto append=[&](auto v,int rank){if(weight*v.value!=Z{})result.terms[i].push_back({e.from+offsets[i],e.to+offsets[i+1],v.in,v.out,rank,weight*v.value});};
            if(reduced_spin(sym.mode))for(auto v:h.tensors[e.op].reduced)append(v,h.tensors[e.op].rank.z);
            else for(auto v:h.operators[e.op].entries)append(v,0);
        }
    }
    for(auto& site:result.terms)merge_transitions(site);
    if(!components[0].terms.empty()&&!components[1].terms.empty()){
        for(int i=L-1;i>0;--i)compress_cut(result,i,true);
        for(int i=1;i<L;++i)compress_cut(result,i,false);
        rebuild_scalar_proofs(result);
    }
    return result;
}
bool allowed(bool reduced,Q l,Q p,Q r){return reduced?su2::fuses(l,p,r):l+p==r;}
std::vector<Q> matches(bool reduced,Q a,Q b){if(reduced)return su2::fuse(a,b);return {a+b};}
struct Env {
    std::vector<std::map<Key,ZMat>> channels;
    explicit Env(int n=0):channels(n){}
    const ZMat* get(int c,int ket,int bra)const{
        auto it=channels[c].find({ket,bra});return it==channels[c].end()?nullptr:&it->second;
    }
    static Env boundary(){Env e(1);e.channels[0].emplace(Key{0,0},eye(1));return e;}
    uint64_t bytes()const{uint64_t n=0;for(const auto&c:channels)for(const auto&[k,m]:c)n+=m.data.capacity()*sizeof(Z);return n;}
};
// Bra index is the row and ket index the column. Right transfers require
// conjugating the bra, and transposing (without conjugation) the ket.
Env transfer(const ComplexState&s,const MPO& h,int i,const Env& prev,bool forward,int threads,su2::Recoupling& recoupling,bool canonical,Timing* timing=nullptr){
    auto begin=Clock::now();
    bool reduced=reduced_spin(h.symmetry.mode);
    const auto& l=s.bonds[i];const auto& r=s.bonds[i+1];const auto& a=s.sites[i];
    const auto& input=forward?l:r;const auto& output=forward?r:l;
    int d=int(h.physical.size()),ns=int(input.dims.size()),cut=forward?i+1:i;
    Env next(int(h.flux[cut].size()));
    std::vector<std::vector<int>> by(size_t(d)*ns);
    for(int j=0;j<int(a.blocks.size());++j){const auto& b=a.blocks[j];by[size_t(b.p)*ns+(forward?b.left:b.right)].push_back(j);}
    std::vector<ZMat> conjugated;
    if(!forward){conjugated.reserve(a.blocks.size());for(const auto& b:a.blocks)conjugated.push_back(conjugate(b.a));}
    const auto& proof=forward?h.prefix[cut]:h.suffix[cut];
    if(canonical)for(int c=0;c<int(proof.size());++c)if(proof[c].identity&&proof[c].scale!=Z{}){
        for(int k=0;k<int(output.dims.size());++k){auto m=eye(output.dims[k]);scale(proof[c].scale,m.data);next.channels[c].emplace(Key{k,k},std::move(m));}
    }
    const auto& input_proof=forward?h.prefix[i]:h.suffix[i+1];
    struct Term {const ZMat* bra,*ket,*environment;Z weight;bool scalar;};
    struct Job {ZMat* dest;std::vector<Term> ops;uint64_t work=0;};
    std::vector<Job> jobs;std::map<ZMat*,size_t> ids;
    for(auto t:h.terms[i]){
        int from=forward?t.from:t.to,to=forward?t.to:t.from;
        if(canonical&&proof[to].identity)continue;
        for(const auto&[key,env]:prev.channels[from]){
            for(int j:by[size_t(t.p)*ns+key.first])for(int k:by[size_t(t.po)*ns+key.second]){
                const auto& ket=a.blocks[j];const auto& bra=a.blocks[k];
                int ok=forward?ket.right:ket.left,ob=forward?bra.right:bra.left;
                if(!allowed(reduced,output.labels[ok],h.flux[cut][to],output.labels[ob]))continue;
                Z w=t.weight;
                if(reduced)w*=recoupling(l.labels[ket.left].z,l.labels[bra.left].z,h.physical[t.p].z,h.physical[t.po].z,
                    r.labels[ket.right].z,r.labels[bra.right].z,h.flux[i][t.from].z,t.rank,h.flux[i+1][t.to].z);
                bool scalar=canonical&&input_proof[from].identity;
                if(scalar)w*=input_proof[from].scale;
                if(w==Z{})continue;
                auto [it,newblock]=next.channels[to].try_emplace(Key{ok,ob});
                if(newblock)it->second=ZMat(output.dims[ob],output.dims[ok]);
                auto& dest=it->second;auto [id,fresh]=ids.emplace(&dest,jobs.size());if(fresh)jobs.push_back({&dest,{}});
                auto& job=jobs[id->second];job.ops.push_back({forward?&bra.a:&conjugated[k],&ket.a,&env,w,scalar});
                uint64_t left=uint64_t(dest.rows)*env.cols*(env.rows+dest.cols),right=uint64_t(env.rows)*dest.cols*(env.cols+dest.rows);
                job.work+=scalar?uint64_t(dest.rows)*dest.cols*env.rows:std::min(left,right);
            }
        }
    }
    std::sort(jobs.begin(),jobs.end(),[](const auto&a,const auto&b){return a.work>b.work;});
    parallel_jobs(jobs.size(),threads,[&](size_t j){
        const auto& job=jobs[j];auto& dest=*job.dest;ZMat tmp;
        for(auto t:job.ops){
            const auto& b=*t.bra;const auto& k=*t.ket;const auto& e=*t.environment;
            auto bt=forward?CblasConjTrans:CblasNoTrans,kt=forward?CblasNoTrans:CblasTrans;
            if(t.scalar){gemm(b,bt,k,kt,dest,t.weight,1);continue;}
            uint64_t left=uint64_t(dest.rows)*e.cols*(e.rows+dest.cols),right=uint64_t(e.rows)*dest.cols*(e.cols+dest.rows);
            if(left<=right){tmp.rows=dest.rows;tmp.cols=e.cols;tmp.data.resize(size_t(tmp.rows)*tmp.cols);gemm(b,bt,e,CblasNoTrans,tmp);gemm(tmp,CblasNoTrans,k,kt,dest,t.weight,1);}
            else{tmp.rows=e.rows;tmp.cols=dest.cols;tmp.data.resize(size_t(tmp.rows)*tmp.cols);gemm(e,CblasNoTrans,k,kt,tmp);gemm(b,bt,tmp,CblasNoTrans,dest,t.weight,1);}
        }
    });
    if(timing){timing->environment+=elapsed(begin);for(const auto&j:jobs){for(auto t:j.ops)timing->environment_gemms+=t.scalar?1:2;timing->environment_flops+=8*j.work;}}
    return next;
}
struct WaveBlock {int p,q,l,r,m,n;size_t offset;Q mid;};
struct Layout {
    int d,nl,nr,sites;
    size_t size=0;
    std::vector<WaveBlock> blocks;
    std::vector<std::vector<int>> by;
    std::map<std::tuple<int,int,int,int,Q>,int> lookup;
    Layout(const ComplexState&s,const MPO&h,int i,int count):d(int(h.physical.size())),nl(int(s.bonds[i].dims.size())),nr(int(s.bonds[i+count].dims.size())),sites(count),by(size_t(d)*(count==1?1:d)){
        bool reduced=reduced_spin(s.symmetry.mode);const auto& l=s.bonds[i];const auto&r=s.bonds[i+count];
        auto add=[&](int a,int p,int q,int b,Q mid){int j=int(blocks.size());by[size_t(p)*(sites==1?1:d)+(sites==1?0:q)].push_back(j);lookup[{p,q,a,b,mid}]=j;
            blocks.push_back({p,q,a,b,l.dims[a],r.dims[b],size,mid});size_t n=size_t(l.dims[a])*r.dims[b];if(n>std::numeric_limits<size_t>::max()/sizeof(Z)-size)throw std::length_error("complex local vector too large");size+=n;};
        for(int a=0;a<nl;++a)for(int p=0;p<d;++p)for(auto mid:matches(reduced,l.labels[a],h.physical[p])){
            if(count==1){int b=r.find(mid);if(b>=0)add(a,p,-1,b,mid);}
            else for(int q=0;q<d;++q)for(auto end:matches(reduced,mid,h.physical[q])){int b=r.find(end);if(b>=0)add(a,p,q,b,mid);}
        }
        if(!size)throw std::runtime_error("empty complex local space");
    }
    int find(int p,int q,int l,int r,Q mid)const{auto it=lookup.find({p,q,l,r,mid});return it==lookup.end()?-1:it->second;}
};
std::vector<Z> join(const ComplexState&s,int i,const Layout&layout,int threads){
    std::vector<Z> x(layout.size);
    parallel_jobs(layout.blocks.size(),threads,[&](size_t j){auto b=layout.blocks[j];
        if(layout.sites==1){if(auto a=s.sites[i].find(b.p,b.l,b.r))std::copy(a->data.begin(),a->data.end(),x.begin()+b.offset);return;}
        int k=s.bonds[i+1].find(b.mid);auto a=s.sites[i].find(b.p,b.l,k);auto c=s.sites[i+1].find(b.q,k,b.r);
        if(a&&c)gemm(CblasNoTrans,CblasNoTrans,b.m,b.n,a->cols,a->data.data(),a->rows,c->data.data(),c->rows,x.data()+b.offset,b.m);
    });return x;
}
struct Pair {Transition a,b;Z weight;};
std::vector<Pair> make_pairs(const MPO&h,int i){
    std::vector<std::vector<Transition>> after(h.flux[i+1].size());for(auto t:h.terms[i+1])after[t.from].push_back(t);
    std::map<std::array<int,9>,Z> combined;
    for(auto a:h.terms[i])for(auto b:after[a.to])combined[{a.from,a.to,b.to,a.p,b.p,a.po,b.po,a.rank,b.rank}]+=a.weight*b.weight;
    std::vector<Pair> result;result.reserve(combined.size());
    for(auto&[k,w]:combined)if(w!=Z{})result.push_back({{k[0],k[1],k[3],k[5],k[7],1},{k[1],k[2],k[4],k[6],k[8],1},w});
    return result;
}
struct Plan {
    struct Op {const ZMat*l,*r;int in;Z w;bool left_identity=false,right_identity=false,left_first=true;int cached=-1;};
    struct Product {const ZMat* matrix;int in;bool left;int uses=0;mutable ZMat value;};
    using ProductKey=std::tuple<bool,int,uintptr_t>;
    const Layout& layout;
    std::vector<std::vector<Op>> outputs;
    std::vector<int> order;
    std::vector<Product> products;
    mutable std::vector<ZMat> scratch;
    uint64_t flops=0,gemms=0;
    int threads;
    Plan(const ComplexState&s,const MPO&h,int i,const Layout&lay,const Env&le,const Env&re,su2::Recoupling&cg,int nt,bool identities,bool optimized):layout(lay),outputs(lay.blocks.size()),threads(nt){
        const auto& l=s.bonds[i];const auto& r=s.bonds[i+lay.sites];bool reduced=reduced_spin(s.symmetry.mode);
        std::map<std::array<int,4>,Z> links;
        if(lay.sites==1){
            for(auto t:h.terms[i])for(int j:lay.by[t.p]){const auto& in=lay.blocks[j];
                for(Q bl:matches(reduced,l.labels[in.l],h.flux[i][t.from])){int a=l.find(bl);if(a<0||!le.get(t.from,in.l,a))continue;
                    for(Q br:matches(reduced,r.labels[in.r],h.flux[i+1][t.to])){int b=r.find(br);if(b<0||!re.get(t.to,in.r,b))continue;
                        int k=lay.find(t.po,-1,a,b,br);if(k<0)continue;Z w=t.weight;
                        if(reduced)w*=cg(l.labels[in.l].z,bl.z,h.physical[t.p].z,h.physical[t.po].z,r.labels[in.r].z,br.z,h.flux[i][t.from].z,t.rank,h.flux[i+1][t.to].z);
                        if(w!=Z{})links[{t.from,t.to,j,k}]+=w;
                    }
                }
            }
        }else for(auto t:make_pairs(h,i))for(int j:lay.by[size_t(t.a.p)*lay.d+t.b.p]){const auto& in=lay.blocks[j];
            for(Q bl:matches(reduced,l.labels[in.l],h.flux[i][t.a.from])){int a=l.find(bl);if(a<0||!le.get(t.a.from,in.l,a))continue;
                for(Q mid:matches(reduced,bl,h.physical[t.a.po])){
                    if(!allowed(reduced,in.mid,h.flux[i+1][t.a.to],mid))continue;
                    Z w=t.weight;if(reduced)w*=cg(l.labels[in.l].z,bl.z,h.physical[t.a.p].z,h.physical[t.a.po].z,in.mid.z,mid.z,h.flux[i][t.a.from].z,t.a.rank,h.flux[i+1][t.a.to].z);
                    if(w==Z{})continue;
                    for(Q br:matches(reduced,r.labels[in.r],h.flux[i+2][t.b.to])){int b=r.find(br);if(b<0||!re.get(t.b.to,in.r,b))continue;
                        int k=lay.find(t.a.po,t.b.po,a,b,mid);if(k<0)continue;Z z=w;
                        if(reduced)z*=cg(in.mid.z,mid.z,h.physical[t.b.p].z,h.physical[t.b.po].z,r.labels[in.r].z,br.z,h.flux[i+1][t.a.to].z,t.b.rank,h.flux[i+2][t.b.to].z);
                        if(z!=Z{})links[{t.a.from,t.b.to,j,k}]+=z;
                    }
                }
            }
        }
        std::map<ProductKey,int> frequency;
        auto key=[](bool left,int in,const ZMat* matrix){return ProductKey{left,in,reinterpret_cast<uintptr_t>(matrix)};};
        for(auto&[link,w]:links)if(w!=Z{}){
            auto [from,to,j,k]=link;const auto& in=lay.blocks[j];const auto& out=lay.blocks[k];
            auto L=le.get(from,in.l,out.l);auto R=re.get(to,in.r,out.r);if(!L||!R)continue;
            const ScalarProof lp=identities?h.prefix[i][from]:ScalarProof{},rp=identities?h.suffix[i+lay.sites][to]:ScalarProof{};
            Z coefficient=w;if(lp.identity)coefficient*=lp.scale;if(rp.identity)coefficient*=rp.scale;
            if(coefficient==Z{})continue;
            outputs[k].push_back({L,R,j,coefficient,lp.identity,rp.identity});
            if(!lp.identity&&!rp.identity){++frequency[key(true,j,L)];++frequency[key(false,j,R)];}
        }
        // Choose the contraction order using the actual matrix shapes and
        // the number of potential consumers of each first product.
        std::map<ProductKey,int> product_ids;
        for(size_t k=0;k<outputs.size();++k)for(auto& op:outputs[k]){
            if(op.left_identity||op.right_identity)continue;
            const auto& in=lay.blocks[op.in];const auto& out=lay.blocks[k];
            Real left=Real(out.m)*in.n*in.m/frequency[key(true,op.in,op.l)]+Real(out.m)*in.n*out.n;
            Real right=Real(in.m)*out.n*in.n/frequency[key(false,op.in,op.r)]+Real(in.m)*out.n*out.m;
            op.left_first=left<=right;
            auto id=key(op.left_first,op.in,op.left_first?op.l:op.r);
            auto [it,inserted]=product_ids.emplace(id,int(products.size()));
            if(inserted)products.push_back({op.left_first?op.l:op.r,op.in,op.left_first});
            op.cached=it->second;++products[op.cached].uses;
        }
        std::vector<int> remap(products.size(),-1);std::vector<Product> shared;
        std::vector<size_t> candidates;
        if(optimized)for(size_t i=0;i<products.size();++i)if(products[i].uses>1)candidates.push_back(i);
        auto value=[&](size_t i){const auto& p=products[i];const auto& in=lay.blocks[p.in];return uint64_t(p.uses-1)*(p.left?in.m:in.n);};
        std::sort(candidates.begin(),candidates.end(),[&](size_t a,size_t b){return value(a)>value(b);});
        // Bound cached intermediates by two local vectors. Prioritize the
        // greatest arithmetic saving per stored scalar.
        size_t remaining=2*lay.size;
        for(size_t i:candidates){
            auto& p=products[i];const auto& in=lay.blocks[p.in];
            int m=p.left?p.matrix->rows:in.m,n=p.left?in.n:p.matrix->rows;
            size_t words=size_t(m)*n;if(words>remaining||value(i)<4)continue;remaining-=words;
            remap[i]=int(shared.size());p.value=ZMat(m,n);
            flops+=8ULL*m*n*(p.left?in.m:in.n);++gemms;shared.push_back(std::move(p));
        }
        products=std::move(shared);
        std::vector<uint64_t> cost(outputs.size());
        for(size_t k=0;k<outputs.size();++k)for(auto&op:outputs[k]){
            const auto& in=lay.blocks[op.in];const auto& out=lay.blocks[k];
            if(op.left_identity&&op.right_identity){cost[k]+=uint64_t(out.m)*out.n;continue;}
            if(op.left_identity){cost[k]+=uint64_t(in.m)*out.n*in.n;++gemms;continue;}
            if(op.right_identity){cost[k]+=uint64_t(out.m)*in.n*in.m;++gemms;continue;}
            op.cached=remap[op.cached];
            if(op.cached<0)op.left_first=uint64_t(out.m)*in.n*(uint64_t(in.m)+out.n)<=uint64_t(in.m)*out.n*(uint64_t(in.n)+out.m);
            cost[k]+=op.left_first?uint64_t(out.m)*out.n*in.n:uint64_t(out.m)*out.n*in.m;++gemms;
            if(op.cached<0){cost[k]+=op.left_first?uint64_t(out.m)*in.m*in.n:uint64_t(in.m)*in.n*out.n;++gemms;}
        }
        order.resize(outputs.size());std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){return cost[a]>cost[b];});
        flops+=8*std::accumulate(cost.begin(),cost.end(),uint64_t(0));scratch.resize(std::max(1,threads));
    }
    uint64_t workspace_bytes()const{
        uint64_t bytes=0;for(const auto& p:products)bytes+=p.value.data.capacity()*sizeof(Z);for(const auto& m:scratch)bytes+=m.data.capacity()*sizeof(Z);return bytes;
    }
    void apply(ArrayView<const Z> x,ArrayView<Z> y)const{
        parallel_jobs(products.size(),threads,[&](size_t j){
            const auto& p=products[j];const auto& in=layout.blocks[p.in];const auto* src=x.data()+in.offset;
            if(p.left)gemm(CblasNoTrans,CblasNoTrans,p.value.rows,p.value.cols,in.m,p.matrix->data.data(),p.matrix->rows,src,in.m,p.value.data.data(),p.value.rows);
            else gemm(CblasNoTrans,CblasTrans,p.value.rows,p.value.cols,in.n,src,in.m,p.matrix->data.data(),p.matrix->rows,p.value.data.data(),p.value.rows);
        });
        parallel_jobs(order.size(),threads,[&](size_t job){
            int k=order[job];const auto& out=layout.blocks[k];auto dest=y.data()+out.offset;
            std::fill_n(dest,size_t(out.m)*out.n,Z{});auto& tmp=scratch[omp_get_thread_num()];
            for(const auto& op:outputs[k]){
                const auto& in=layout.blocks[op.in];const auto* src=x.data()+in.offset;
                if(op.left_identity&&op.right_identity){
                    axpy(op.w,{src,size_t(in.m)*in.n},{dest,size_t(out.m)*out.n});continue;
                }
                if(op.left_identity){gemm(CblasNoTrans,CblasTrans,in.m,out.n,in.n,src,in.m,op.r->data.data(),op.r->rows,dest,out.m,op.w,1);continue;}
                if(op.right_identity){gemm(CblasNoTrans,CblasNoTrans,out.m,in.n,in.m,op.l->data.data(),op.l->rows,src,in.m,dest,out.m,op.w,1);continue;}
                const Z* first=nullptr;
                if(op.cached>=0)first=products[op.cached].value.data.data();
                else if(op.left_first){
                    tmp.data.resize(size_t(out.m)*in.n);
                    gemm(CblasNoTrans,CblasNoTrans,out.m,in.n,in.m,op.l->data.data(),op.l->rows,src,in.m,tmp.data.data(),out.m);first=tmp.data.data();
                }else{
                    tmp.data.resize(size_t(in.m)*out.n);
                    gemm(CblasNoTrans,CblasTrans,in.m,out.n,in.n,src,in.m,op.r->data.data(),op.r->rows,tmp.data.data(),in.m);first=tmp.data.data();
                }
                if(op.left_first)gemm(CblasNoTrans,CblasTrans,out.m,out.n,in.n,first,out.m,op.r->data.data(),op.r->rows,dest,out.m,op.w,1);
                else gemm(CblasNoTrans,CblasNoTrans,out.m,out.n,in.m,op.l->data.data(),op.l->rows,first,in.m,dest,out.m,op.w,1);
            }
        });
    }
};
struct Eigen {std::vector<Z> vector;Real energy=0,residual=0;};
Eigen solve_large(std::vector<Z> x,const Plan&plan,const Options&o,Timing&t){
    auto begin=Clock::now();normalize(x);Eigen best;best.residual=std::numeric_limits<Real>::infinity();
    size_t n=x.size();int limit=o.fixed_krylov?o.fixed_krylov:o.max_matvec;
    int dimension=int(std::min<size_t>(o.fixed_krylov?o.fixed_krylov:o.krylov,n));
    auto apply=[&](const std::vector<Z>&x,std::vector<Z>&y){auto start=Clock::now();plan.apply(x,y);t.matvec+=elapsed(start);++t.calls;t.gemms+=plan.gemms;t.flops+=plan.flops;t.executed_flops+=plan.flops;t.baseline_flops+=plan.flops;};
    for(int used=0;used<limit;){
        std::vector<std::vector<Z>> v,hv;v.reserve(dimension);hv.reserve(dimension);v.push_back(std::move(x));
        ZMat projected(dimension,dimension);
        for(int k=0;k<dimension&&used<limit;++k){
            hv.emplace_back(n);apply(v[k],hv[k]);++used;
            for(int j=0;j<=k;++j){Z w=dot(v[j],hv[k]);if(j==k)w=real_value(w,"complex Ritz diagonal");projected(j,k)=w;projected(k,j)=std::conj(w);}
            ZMat small(k+1,k+1);for(int j=0;j<=k;++j)std::copy_n(projected.data.data()+size_t(j)*dimension,k+1,small.data.data()+size_t(j)*(k+1));
            auto eig=evd(small);std::vector<Z> r(n),ritz(n);
            for(int j=0;j<=k;++j){Z w=small(j,0);axpy(w,v[j],ritz);axpy(w,hv[j],r);}
            axpy(-eig[0],ritz,r);Real residual=norm(r);
            if(residual<best.residual||eig[0]<best.energy){best={ritz,eig[0],residual};}
            if(residual<=o.local_tol||k+1==dimension||used==limit){if(residual<=o.local_tol||o.fixed_krylov||used==limit){t.solve+=elapsed(begin);return {std::move(ritz),eig[0],residual};}x=std::move(ritz);normalize(x);break;}
            auto next=hv[k];for(int pass=0;pass<2;++pass)for(auto& q:v)axpy(-dot(q,next),q,next);
            Real beta=norm(next);if(!(beta>32*std::numeric_limits<Real>::epsilon()*std::max(Real(1),norm(hv[k])))){t.solve+=elapsed(begin);return {std::move(ritz),eig[0],residual};}
            scale(1/beta,next);v.push_back(std::move(next));
        }
    }
    t.solve+=elapsed(begin);return best;
}
Eigen solve(std::vector<Z> x,const Plan&plan,const Options&o,Timing&t){
    size_t n=x.size();if(n>size_t(chunk))return solve_large(std::move(x),plan,o,t);
    auto begin=Clock::now();int limit=o.fixed_krylov?o.fixed_krylov:o.max_matvec;
    int width=int(std::min<size_t>(o.fixed_krylov?o.fixed_krylov:o.krylov,n));
    width=std::min(width,limit);
    if(n>std::numeric_limits<size_t>::max()/sizeof(Z)/size_t(width))throw std::length_error("complex Krylov panel overflow");
    // Use BLAS matrix-vector products over the contiguous basis and H*V
    // panels. The actual Ritz residual is formed only at a candidate exit.
    int vector_threads=n*size_t(width)>=1048576?std::min(o.threads,8):1;
    BlasThreads budget(vector_threads);normalize(x);
    std::vector<Z> basis(n*width),images(n*width),coeff(width),correction(width);
    const Z one=1,minus=-1;
    auto multiply=[&](CBLAS_TRANSPOSE tr,const Z* a,int m,const Z* v,Z* y,Z alpha=1,Z beta=0){
        cblas_zgemv(CblasColMajor,tr,int(n),m,&alpha,a,int(n),v,1,&beta,y,1);
    };
    auto finish=[&](const ZMat& z,int m){
        Eigen result;result.vector.resize(n);std::vector<Z> hx(n);
        multiply(CblasNoTrans,basis.data(),m,z.data.data(),result.vector.data());
        multiply(CblasNoTrans,images.data(),m,z.data.data(),hx.data());
        Real nrm=norm(result.vector);if(!(nrm>0))throw std::runtime_error("invalid complex Ritz norm");
        result.energy=real_value(dot(result.vector,hx)/(nrm*nrm),"complex Ritz energy");
        axpy(-result.energy,result.vector,hx);result.residual=norm(hx)/nrm;scale(1/nrm,result.vector);return result;
    };
    for(int used=0;used<limit;){
        std::copy(x.begin(),x.end(),basis.begin());x.clear();ZMat projected(width,width);
        for(int k=0;k<width&&used<limit;++k){
            int m=k+1;Z* v=basis.data()+size_t(k)*n;Z* hv=images.data()+size_t(k)*n;
            auto start=Clock::now();plan.apply({v,n},{hv,n});t.matvec+=elapsed(start);++t.calls;++used;
            t.gemms+=plan.gemms;t.flops+=plan.flops;t.executed_flops+=plan.flops;t.baseline_flops+=plan.flops;
            start=Clock::now();multiply(CblasConjTrans,basis.data(),m,hv,coeff.data());
            for(int j=0;j<m;++j){Z w=coeff[j];if(j==k)w=real_value(w,"complex Ritz diagonal");projected(j,k)=w;projected(k,j)=std::conj(w);}
            bool last=m==width||used==limit;Real beta=0;
            if(!last){Z* next=basis.data()+size_t(m)*n;std::copy_n(hv,n,next);
                multiply(CblasNoTrans,basis.data(),m,coeff.data(),next,minus,one);
                multiply(CblasConjTrans,basis.data(),m,next,correction.data());
                multiply(CblasNoTrans,basis.data(),m,correction.data(),next,minus,one);
                beta=norm({next,n});t.orthog_passes+=2;++t.orthog_iterations;
            }
            ZMat small(m,m);for(int j=0;j<m;++j)std::copy_n(projected.data.data()+size_t(j)*width,m,small.data.data()+size_t(j)*m);
            auto values=evd(small);(void)values;
            bool breakdown=!last&&beta<=32*std::numeric_limits<Real>::epsilon()*std::max(Real(1),norm({hv,n}));
            if(last||breakdown||beta*std::abs(small(k,0))<=o.local_tol){
                auto r=finish(small,m);t.orthogonalization+=elapsed(start);
                if(r.residual<=o.local_tol||breakdown||used==limit||(last&&o.fixed_krylov)){t.solve+=elapsed(begin);return r;}
                if(last){x=std::move(r.vector);break;}
            }else t.orthogonalization+=elapsed(start);
            scale(1/beta,{basis.data()+size_t(m)*n,n});
        }
    }
    throw std::logic_error("complex Krylov solver exhausted without a Ritz vector");
}

struct Segment {int offset,dim;};
struct SplitGroup {
    int rows=0,cols=0,keep=0;
    std::map<Key,Segment> left,right;
    std::vector<const WaveBlock*> blocks;
    SVD factors;
    ZMat input,eigenvectors;
    bool gram=false;
    Real retained=0,discarded=0;
};
struct Rank {Real value;int group,index;};
int truncate(std::vector<Rank>& ranks,int cap,Real cutoff,Real& discarded,Real& retained){
    std::sort(ranks.begin(),ranks.end(),[](auto a,auto b){return a.value!=b.value?a.value>b.value:std::tie(a.group,a.index)<std::tie(b.group,b.index);});
    int keep=int(std::min<size_t>(cap,ranks.size()));long double tail=0,total=0;
    for(int i=0;i<int(ranks.size());++i){long double w=(long double)ranks[i].value*ranks[i].value;total+=w;if(i>=keep)tail+=w;}
    if(!(total>0))throw std::runtime_error("zero complex truncation norm");
    if(cutoff>0)while(keep>1&&tail+(long double)ranks[keep-1].value*ranks[keep-1].value<=cutoff*total){--keep;tail+=(long double)ranks[keep].value*ranks[keep].value;}
    retained=Real(total-tail);discarded=Real(tail/total);return keep;
}
Real split(ComplexState&s,int i,const Layout&lay,ArrayView<const Z>x,bool forward,const Options&o,Timing&t){
    auto begin=Clock::now();std::map<Q,SplitGroup> groups;
    for(const auto&b:lay.blocks){
        auto&g=groups[b.mid];g.blocks.push_back(&b);Key row{b.p,b.l},col{b.q,b.r};
        if(g.left.try_emplace(row,Segment{g.rows,b.m}).second)g.rows+=b.m;
        if(g.right.try_emplace(col,Segment{g.cols,b.n}).second)g.cols+=b.n;
    }
    std::vector<SplitGroup*> jobs;for(auto&[q,g]:groups)jobs.push_back(&g);
    int budget=o.svd=="serial"?1:o.svd_threads?std::min(o.threads,o.svd_threads):o.threads;
    auto factor_start=Clock::now();
    parallel_jobs(jobs.size(),budget,[&](size_t j){
        auto&g=*jobs[j];ZMat a(g.rows,g.cols);
        for(auto b:g.blocks){auto row=g.left.at({b->p,b->l}),col=g.right.at({b->q,b->r});
            for(int k=0;k<b->n;++k)std::copy_n(x.data()+b->offset+size_t(k)*b->m,b->m,a.data.data()+size_t(col.offset+k)*a.rows+row.offset);
        }
        int side=forward?g.rows:g.cols,other=forward?g.cols:g.rows,k=std::min(side,other);
        bool gram=(o.svd=="auto"&&side>=64&&side<=2*other)||o.svd=="gram"||o.svd=="gram-all";
        if(gram){
            ZMat rho(side,side);cblas_zherk(CblasColMajor,CblasLower,forward?CblasNoTrans:CblasConjTrans,side,other,1,a.data.data(),a.rows,0,rho.data.data(),rho.rows);
            auto values=evd(rho);g.factors.values.resize(k);
            for(int j=0;j<k;++j)g.factors.values[j]=std::sqrt(std::max(Real(0),values[side-1-j]));
            g.input=std::move(a);g.eigenvectors=std::move(rho);g.gram=true;
        }else g.factors=svd(std::move(a));
    });
    t.svd_factor+=elapsed(factor_start);
    std::vector<Rank> ranks;Real discarded=0,retained=0;int keep=0;
    auto select=[&]{
        ranks.clear();for(int j=0;j<int(jobs.size());++j){jobs[j]->keep=0;for(int k=0;k<int(jobs[j]->factors.values.size());++k)ranks.push_back({jobs[j]->factors.values[k],j,k});}
        keep=truncate(ranks,o.cap,o.truncation_cutoff,discarded,retained);for(int k=0;k<keep;++k)++jobs[ranks[k].group]->keep;
    };
    select();
    // The global truncation boundary is compared with the Gram matrix's
    // numerical resolution. Refactor affected blocks using direct SVD.
    while(keep<int(ranks.size())){
        Real edge=ranks[keep-1].value*ranks[keep-1].value;std::vector<SplitGroup*> retry;
        for(auto g:jobs)if(g->gram&&g->keep<int(g->factors.values.size())){
            Real leading=g->factors.values.front();if(edge<=64*std::numeric_limits<Real>::epsilon()*leading*leading)retry.push_back(g);
        }
        if(retry.empty())break;auto start=Clock::now();
        parallel_jobs(retry.size(),budget,[&](size_t j){auto&g=*retry[j];g.factors=svd(std::move(g.input));g.eigenvectors=ZMat();g.gram=false;});
        t.svd_factor+=elapsed(start);t.svd_fallback_groups+=retry.size();select();
    }
    auto back_start=Clock::now();
    parallel_jobs(jobs.size(),budget,[&](size_t j){
        auto&g=*jobs[j];int k=g.keep;
        if(!g.gram){for(int i=0;i<int(g.factors.values.size());++i){Real w=g.factors.values[i]*g.factors.values[i];if(i<k)g.retained+=w;else g.discarded+=w;}return;}
        Real input_norm=norm(g.input.data),total=input_norm*input_norm;
        if(!k){g.discarded=total;return;}
        if(forward){
            g.factors.u=ZMat(g.rows,k);g.factors.vt=ZMat(k,g.cols);
            for(int j=0;j<k;++j)std::copy_n(g.eigenvectors.data.data()+size_t(g.rows-1-j)*g.rows,g.rows,g.factors.u.data.data()+size_t(j)*g.rows);
            gemm(g.factors.u,CblasConjTrans,g.input,CblasNoTrans,g.factors.vt);
        }else{
            ZMat v(g.cols,k);for(int j=0;j<k;++j)std::copy_n(g.eigenvectors.data.data()+size_t(g.cols-1-j)*g.cols,g.cols,v.data.data()+size_t(j)*g.cols);
            g.factors.u=ZMat(g.rows,k);g.factors.vt=ZMat(k,g.cols);
            gemm(g.input,CblasNoTrans,v,CblasNoTrans,g.factors.u);
            for(int j=0;j<g.cols;++j)for(int r=0;r<k;++r)g.factors.vt(r,j)=std::conj(v(j,r));
        }
        Real n=norm(forward?g.factors.vt.data:g.factors.u.data);g.retained=n*n;
        g.discarded=std::max(Real(0),total-g.retained);
        if(g.discarded<=1e-9*total){gemm(g.factors.u,CblasNoTrans,g.factors.vt,CblasNoTrans,g.input,-1,1);Real r=norm(g.input.data);g.discarded=r*r;}
        g.input=ZMat();g.eigenvectors=ZMat();
    });
    t.svd_backtransform+=elapsed(back_start);
    retained=discarded=0;for(auto g:jobs){retained+=g->retained;discarded+=g->discarded;t.svd_gram_groups+=g->gram;}
    if(!(retained>0))throw std::runtime_error("zero complex retained norm");
    Real inv=1/std::sqrt(retained);ComplexSiteTensor left,right;BlockSpace mid;
    for(auto&[q,g]:groups)if(g.keep){
        int b=int(mid.labels.size());mid.labels.push_back(q);mid.dims.push_back(g.keep);
        for(auto [key,seg]:g.left){ZMat a(seg.dim,g.keep);
            for(int j=0;j<g.keep;++j)for(int k=0;k<seg.dim;++k)a(k,j)=g.factors.u(seg.offset+k,j)*(forward?1:inv*(g.gram?1:g.factors.values[j]));
            left.blocks.push_back({key.first,key.second,b,std::move(a)});
        }
        for(auto [key,seg]:g.right){ZMat a(g.keep,seg.dim);
            for(int j=0;j<seg.dim;++j)for(int k=0;k<g.keep;++k)a(k,j)=g.factors.vt(k,seg.offset+j)*(forward?inv*(g.gram?1:g.factors.values[k]):1);
            right.blocks.push_back({key.first,b,key.second,std::move(a)});
        }
    }
    left.index(lay.d,lay.nl,int(mid.dims.size()));right.index(lay.d,int(mid.dims.size()),lay.nr);
    s.bonds[i+1]=std::move(mid);s.sites[i]=std::move(left);s.sites[i+1]=std::move(right);
    t.svd_groups+=jobs.size();t.split+=elapsed(begin);return discarded/(retained+discarded);
}
}

ComplexLocalOp local_matrix(int i,ComplexMat matrix,bool odd,std::string name){
    Mat a(matrix.rows,matrix.cols),b(matrix.rows,matrix.cols);
    if(matrix.data.size()!=a.data.size())throw std::invalid_argument("invalid complex local matrix shape");
    for(size_t j=0;j<matrix.data.size();++j){if(!finite(matrix.data[j]))throw std::invalid_argument("nonfinite complex matrix");a.data[j]=matrix.data[j].real();b.data[j]=matrix.data[j].imag();}
    return {local_matrix(i,std::move(a),odd,std::move(name)),std::move(b)};
}
ComplexOpSum::ComplexOpSum(const OpSum&h):sites(h.sites){for(const auto&t:h.terms){std::vector<ComplexLocalOp> ops;for(auto op:t.ops)ops.emplace_back(std::move(op));terms.push_back({t.weight,std::move(ops)});}}
void ComplexOpSum::add_product(Complex w,std::vector<ComplexLocalOp> ops){
    if(!finite(w))throw std::invalid_argument("nonfinite complex Hamiltonian coefficient");
    for(auto&op:ops){if(op.real.site<0||op.real.site>=sites.count)throw std::invalid_argument("operator site out of range");if(op.real.code==Code::Registered){local_operator(sites.kind,op.real);if(op.imaginary.rows)local_operator(sites.kind,local_matrix(op.real.site,op.imaginary,op.real.odd,op.real.name));}}
    if(w!=Z{})terms.push_back({w,std::move(ops)});
}
const ComplexMat* ComplexSiteTensor::find(int p,int l,int r)const{
    if(p<0||p>=d||l<0||l>=nl||r<0||r>=nr)return nullptr;
    size_t offset=(size_t(p)*nl+l)*nr+r;if(offset>=lookup.size())return nullptr;int j=lookup[offset];return j<0||j>=int(blocks.size())?nullptr:&blocks[j].a;
}
ComplexMat* ComplexSiteTensor::find(int p,int l,int r){return const_cast<ComplexMat*>(std::as_const(*this).find(p,l,r));}
void ComplexSiteTensor::index(int physical,int left,int right){
    d=physical;nl=left;nr=right;lookup.assign(size_t(d)*nl*nr,-1);
    for(int i=0;i<int(blocks.size());++i){auto&b=blocks[i];if(b.p<0||b.p>=d||b.left<0||b.left>=nl||b.right<0||b.right>=nr)throw std::invalid_argument("invalid complex MPS block");auto& id=lookup[(size_t(b.p)*nl+b.left)*nr+b.right];if(id>=0)throw std::invalid_argument("duplicate complex MPS block");id=i;}
}

#include "complex_state.inc"
#include "complex_onesite.inc"
#include "complex_workflow.inc"
}
