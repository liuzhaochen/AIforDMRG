#include "solver.hpp"
#include "fast_plan.hpp"
#include "su2.hpp"
#include "mpo_adjoint.hpp"
#include "tridiagonal.hpp"
#include "environment_disk.hpp"
#include <mkl.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#include <unordered_map>

namespace aifordmrg {
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static constexpr size_t blas_vector_chunk=std::numeric_limits<int>::max();
static Real dot(ArrayView<const Real>a,ArrayView<const Real>b){
    if(a.size()<=blas_vector_chunk)return cblas_ddot(int(a.size()),a.data(),1,b.data(),1);
    Real sum=0;for(size_t i=0;i<a.size();i+=blas_vector_chunk)
        sum+=cblas_ddot(int(std::min(blas_vector_chunk,a.size()-i)),a.data()+i,1,b.data()+i,1);
    return sum;
}
static Real norm(ArrayView<const Real>a){
    if(a.size()<=blas_vector_chunk)return cblas_dnrm2(int(a.size()),a.data(),1);
    Real sum=0;for(size_t i=0;i<a.size();i+=blas_vector_chunk)
        sum=std::hypot(sum,cblas_dnrm2(int(std::min(blas_vector_chunk,a.size()-i)),a.data()+i,1));
    return sum;
}
static void axpy(Real a,ArrayView<const Real>x,ArrayView<Real>y){
    for(size_t i=0;i<x.size();i+=blas_vector_chunk)cblas_daxpy(int(std::min(blas_vector_chunk,x.size()-i)),a,x.data()+i,1,y.data()+i,1);
}
static void scale(Real a,ArrayView<Real>x){
    for(size_t i=0;i<x.size();i+=blas_vector_chunk)cblas_dscal(int(std::min(blas_vector_chunk,x.size()-i)),a,x.data()+i,1);
}
static void normalize(ArrayView<Real>x){
    Real n=norm(x);if(!(n>0)||!std::isfinite(n))throw std::runtime_error("invalid wavefunction norm");
    scale(1/n,x);
}
static void gemm(const Mat&a,bool at,const Mat&b,bool bt,Mat&c,Real alpha=1,Real beta=0){
    int m=at?a.cols:a.rows,k=at?a.rows:a.cols,n=bt?b.rows:b.cols;
    if(k!=(bt?b.cols:b.rows)||m!=c.rows||n!=c.cols)throw std::logic_error("GEMM shape");
    cblas_dgemm(CblasColMajor,at?CblasTrans:CblasNoTrans,bt?CblasTrans:CblasNoTrans,
        m,n,k,alpha,a.data.data(),a.rows,b.data.data(),b.rows,beta,c.data.data(),c.rows);
}
static void lapack_ok(int info,const char* name){if(info)throw std::runtime_error(std::string(name)+" failed: "+std::to_string(info));}
int BlockSpace::dimension()const{return std::accumulate(dims.begin(),dims.end(),0);}
int BlockSpace::full_dimension(Mode mode)const{
    if(!reduced_spin(mode))return dimension();
    int total=0;for(size_t i=0;i<dims.size();++i)total+=dims[i]*(labels[i].z+1);
    return total;
}
int BlockSpace::find(Q q)const{
    auto it=std::lower_bound(labels.begin(),labels.end(),q);
    return it!=labels.end()&&*it==q?int(it-labels.begin()):-1;
}
const Mat* SiteTensor::find(int p,int l,int r)const{
    if(p<0||p>=d||l<0||l>=nl||r<0||r>=nr)return nullptr;
    int i=lookup[(size_t(p)*nl+l)*nr+r];
    return i<0?nullptr:&blocks[i].a;
}
Mat* SiteTensor::find(int p,int l,int r){return const_cast<Mat*>(std::as_const(*this).find(p,l,r));}
void SiteTensor::index(int physical,int left,int right){
    d=physical;nl=left;nr=right;
    lookup.assign(size_t(d)*nl*nr,-1);
    for(int i=0;i<int(blocks.size());++i){
        auto&b=blocks[i];lookup[(size_t(b.p)*nl+b.left)*nr+b.right]=i;
    }
}
Real State::amplitude(ArrayView<const int> config)const{
    if(reduced_spin(H.sector.mode))return amplitude(config,H.sector.target.z);
    if(config.size()!=sites.size())throw std::invalid_argument("configuration length");
    std::vector<Real> v{1};Q q{};int left=0;
    for(int i=0;i<int(sites.size());++i){
        int p=config[i];if(p<0||p>=int(H.physical.size()))throw std::invalid_argument("invalid local state");
        q=q+H.physical[p];int right=bonds[i+1].find(q);
        auto a=sites[i].find(p,left,right);
        if(!a)return 0;
        std::vector<Real> next(a->cols);
        cblas_dgemv(CblasColMajor,CblasTrans,a->rows,a->cols,1,a->data.data(),a->rows,v.data(),1,0,next.data(),1);
        v=std::move(next);left=right;
    }
    return v[0];
}
Real State::amplitude(ArrayView<const int> config,int twoM)const{
    if(!reduced_spin(H.sector.mode))throw std::invalid_argument("explicit twoM requires an SU(2) state");
    if(config.size()!=sites.size()||std::abs(twoM)>H.sector.target.z||((twoM-H.sector.target.z)&1))
        throw std::invalid_argument("invalid magnetic component or configuration length");
    thread_local su2::ClebschGordan cg;
    std::vector<std::vector<Real>> v(1,std::vector<Real>{1});
    int m=0,charge=0;
    for(size_t i=0;i<sites.size();++i){
        auto p=su2::magnetic(H.sites.kind,config[i]);
        const auto& l=bonds[i];const auto& r=bonds[i+1];
        std::vector<std::vector<Real>> next(r.dims.size());
        for(size_t ri=0;ri<r.dims.size();++ri)next[ri].resize(r.dims[ri]);
        for(const auto& block:sites[i].blocks)if(block.p==p.irrep&&l.labels[block.left].n==charge){
            Real w=Real(cg(l.labels[block.left].z,m,H.physical[p.irrep].z,p.m,r.labels[block.right].z));
            if(w==0)continue;
            cblas_dgemv(CblasColMajor,CblasTrans,block.a.rows,block.a.cols,w,block.a.data.data(),
                block.a.rows,v[block.left].data(),1,1,next[block.right].data(),1);
        }
        v=std::move(next);m+=p.m;charge+=H.physical[p.irrep].n;
    }
    return m==twoM&&charge==H.sector.target.n?v[0][0]:0;
}

using Counts=std::map<Q,long double>;
static State initial_state(Compiled h,const Options&o) {
    const int L=h.sites.count,d=int(h.physical.size());
    std::vector<Counts> left(L+1);
    left[0][{}]=1;
    bool reduced=reduced_spin(h.sector.mode);
    for(int i=0;i<L;++i)for(auto[q,w]:left[i])for(auto p:h.physical){
        if(reduced)for(auto r:su2::fuse(q,p))left[i+1][r]+=w;
        else left[i+1][q+p]+=w;
    }
    State s{std::move(h),std::vector<BlockSpace>(L+1),std::vector<SiteTensor>(L)};
    s.bonds[L]={{s.H.sector.target},{1}};
    std::mt19937_64 rng(o.seed);std::normal_distribution<Real> random;
    for(int i=L-1;i>=0;--i){
        auto&right=s.bonds[i+1];auto&here=s.bonds[i];
        struct Segment{int p,r,offset;};
        struct Group{int columns=0,limit=0,keep=0;long double weight=0;std::vector<Segment> segs;};
        std::map<Q,Group> groups;
        for(int p=0;p<d;++p)for(int r=0;r<int(right.labels.size());++r){
            auto add=[&](Q q){
                if(!left[i].count(q))return;
                auto&g=groups[q];g.segs.push_back({p,r,g.columns});g.columns+=right.dims[r];
            };
            if(reduced){
                Q dual{-s.H.physical[p].n,s.H.physical[p].z};
                for(auto q:su2::fuse(right.labels[r],dual))add(q);
            }else add(right.labels[r]-s.H.physical[p]);
        }
        int total=0;
        for(auto&[q,g]:groups){g.limit=int(std::min<long double>(g.columns,left[i][q]));total+=g.limit;g.weight=left[i][q]*g.columns;}
        if(total<=o.cap)for(auto&[q,g]:groups)g.keep=g.limit;
        else for(int k=0;k<o.cap;++k){
            Group* best=nullptr;long double score=-1;
            for(auto&[q,g]:groups)if(g.keep<g.limit){
                long double val=g.weight/((long double)(g.keep+1)*(g.keep+1));
                if(val>score){score=val;best=&g;}
            }
            if(!best)break;
            ++best->keep;
        }
        for(auto&[q,g]:groups)if(g.keep){
            int l=int(here.labels.size());here.labels.push_back(q);here.dims.push_back(g.keep);
            Mat ortho(g.columns,g.keep);
            for(auto&v:ortho.data)v=random(rng);
            std::vector<Real> tau(g.keep);
            lapack_ok(LAPACKE_dgeqrf(LAPACK_COL_MAJOR,g.columns,g.keep,ortho.data.data(),g.columns,tau.data()),"geqrf");
            lapack_ok(LAPACKE_dorgqr(LAPACK_COL_MAJOR,g.columns,g.keep,g.keep,ortho.data.data(),g.columns,tau.data()),"orgqr");
            for(auto seg:g.segs){
                Mat a(g.keep,right.dims[seg.r]);
                for(int j=0;j<a.cols;++j)for(int k=0;k<a.rows;++k)a(k,j)=ortho(seg.offset+j,k);
                s.sites[i].blocks.push_back({seg.p,l,seg.r,std::move(a)});
            }
        }
        if(here.labels.empty())throw std::runtime_error("no initial feasible MPS path");
        s.sites[i].index(d,int(here.labels.size()),int(right.labels.size()));
    }
    if(s.bonds[0].dimension()!=1||s.bonds[0].labels[0]!=Q{})throw std::logic_error("invalid left boundary");
    return s;
}

struct EnvironmentAdjointCopy {const Mat* source;Mat* dest;Real scale;};
struct EnvironmentStorage {
    std::vector<EnvironmentAdjointCopy> adjoints;
    bool materialized=true;
};
struct StateView {
    const Compiled& H;
    const std::vector<BlockSpace>& bonds;
    const std::vector<SiteTensor>& sites;
    StateView(const State&s):H(s.H),bonds(s.bonds),sites(s.sites){}
    StateView(const State&s,const Compiled&h):H(h),bonds(s.bonds),sites(s.sites){}
};
struct Env {
    std::vector<std::vector<Mat>> channels;
    EnvironmentStorage storage;
    Env()=default;
    Env(int c,int sectors):channels(c,std::vector<Mat>(sectors)){}
    Env(const Env&)=delete;
    Env& operator=(const Env&)=delete;
    Env(Env&&)=default;
    Env& operator=(Env&&)=default;
    const Mat* get(int c,int ket)const{
        auto& m=channels[c][ket];return m.rows?&m:nullptr;
    }
    Mat& ensure(int c,int ket,int m,int n){
        Mat&a=channels[c][ket];
        if(!a.rows)a=Mat(m,n);
        if(a.rows!=m||a.cols!=n)throw std::logic_error("environment shape");
        return a;
    }
};
struct EnvironmentBlockRef {int channel,ket,bra;Mat* matrix;};
static std::vector<EnvironmentBlockRef> environment_blocks(Env&env,const Compiled&h,const BlockSpace&space,int cut){
    std::vector<EnvironmentBlockRef> result;
    for(int c=0;c<int(env.channels.size());++c)for(int k=0;k<int(space.labels.size());++k){
        auto& m=env.channels[c][k];if(!m.rows)continue;
        int b=space.find(space.labels[k]+h.flux[cut][c]);
        if(b>=0)result.push_back({c,k,b,&m});
    }
    return result;
}
static const std::vector<AdjointChannel>& environment_adjoint_proof(const MPOAdjoints&proofs,int cut,bool forward,const Options&o){
    static const std::vector<AdjointChannel> empty;
    const auto& p=forward?proofs.prefix:proofs.suffix;
    return o.environment=="serial"||p.empty()?empty:p[cut];
}
static Real reduced_adjoint_scale(const AdjointChannel&proof,int ket,int bra,int rank,bool forward){
    // Swapping the two MPS irreps and reversing the operator magnetic
    // index changes the CG coefficient by a phase and dimension ratio.
    // The right environment has the additional 1/(2J_bra+1) gauge.
    if(!su2::triangle(ket,rank,bra)||int(proof.scale.size())!=rank+1)return 0;
    Real factor=0;
    for(int j=0;j<=rank;++j){
        int m=2*j-rank;
        Real v=proof.scale[j]*(((ket-bra+m)/2)%2?-1:1);
        if(j==0)factor=v;
        else if(std::abs(v-factor)>64*std::numeric_limits<Real>::epsilon()*std::max(std::abs(v),std::abs(factor)))return 0;
    }
    Real ratio=Real(bra+1)/Real(ket+1);
    return factor*std::sqrt(forward?ratio:1/ratio);
}
template<class Job,class EnvType,class Matrix>
static std::vector<EnvironmentAdjointCopy> select_environment_adjoints(std::vector<Job>&jobs,EnvType&env,
        const Compiled&h,const BlockSpace&space,int cut,bool forward,const std::vector<AdjointChannel>&proof,
        const Options&o,Matrix&& matrix,Timing&timing){
    std::vector<EnvironmentAdjointCopy> copies;if(proof.empty())return copies;
    uint64_t ratio=o.cache_ratio>=0?o.cache_ratio:4;
    auto profitable=[&](const Job&job){
        const auto* m=matrix(job);
        return o.environment_adjoint!="auto"||job.cost>=16*ratio*uint64_t(m->rows)*m->cols;
    };
    if(std::none_of(jobs.begin(),jobs.end(),profitable))return copies;
    using Key=std::tuple<int,int,int>;
    auto blocks=environment_blocks(env,h,space,cut);
    std::map<Key,Mat*> matrices;
    for(auto b:blocks)matrices.emplace(Key{b.channel,b.ket,b.bra},b.matrix);
    std::unordered_map<Mat*,int> ids;
    for(int j=0;j<int(jobs.size());++j)ids.emplace(matrix(jobs[j]),j);
    std::vector<unsigned char> skip(jobs.size(),0);
    bool reduced=reduced_spin(h.sector.mode);
    for(auto b:blocks){
        const auto& p=proof[b.channel];if(p.partner<0)continue;
        Key a{b.channel,b.ket,b.bra},adjoint{p.partner,b.bra,b.ket};
        if(!(a<adjoint))continue;
        auto it=matrices.find(adjoint);if(it==matrices.end())continue;
        auto first=ids.find(b.matrix),second=ids.find(it->second);
        if(first==ids.end()||second==ids.end())continue;
        Mat* source=b.matrix;Mat* dest=it->second;
        if(source->rows!=dest->cols||source->cols!=dest->rows)continue;
        Real scale=reduced?reduced_adjoint_scale(p,space.labels[b.ket].z,space.labels[b.bra].z,h.flux[cut][b.channel].z,forward):p.scale[0];
        if(scale==0||!std::isfinite(scale))continue;
        int keep=first->second,drop=second->second;
        if(jobs[keep].cost>jobs[drop].cost){std::swap(keep,drop);std::swap(source,dest);scale=1/scale;}
        if(!std::isfinite(scale)||skip[keep]||skip[drop]||!profitable(jobs[drop]))continue;
        copies.push_back({source,dest,scale});skip[drop]=1;
        ++timing.environment_adjoint_blocks;
        timing.environment_adjoint_elements+=uint64_t(dest->rows)*dest->cols;
        timing.environment_adjoint_flops_estimate+=jobs[drop].cost;
    }
    if(!copies.empty()){
        size_t out=0;
        for(size_t j=0;j<jobs.size();++j)if(!skip[j]){
            if(out!=j)jobs[out]=std::move(jobs[j]);++out;
        }
        jobs.resize(out);
    }
    return copies;
}
static void materialize_environment_adjoints(const std::vector<EnvironmentAdjointCopy>&copies,int nt,Timing&timing){
    if(copies.empty())return;
    auto start=Clock::now();
    int threads=std::max(1,std::min(nt,int(copies.size())));
    std::vector<std::exception_ptr>errors(copies.size());
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads) if(threads>1)
    for(int j=0;j<int(copies.size());++j){
        auto copy=copies[j];const auto& a=*copy.source;auto& b=*copy.dest;
        try{
            b.data.resize(size_t(b.rows)*b.cols);
            constexpr int tile=32;
            for(int c0=0;c0<b.cols;c0+=tile)for(int r0=0;r0<b.rows;r0+=tile)
                for(int c=c0;c<std::min(c0+tile,b.cols);++c)
                    for(int r=r0;r<std::min(r0+tile,b.rows);++r)b(r,c)=copy.scale*a(c,r);
        }catch(...){errors[j]=std::current_exception();}
    }
    for(auto&e:errors)if(e)std::rethrow_exception(e);
    timing.environment_adjoint_seconds+=elapsed(start);
}
template<class EnvType>
static void finish_environment_adjoints(EnvType&env,std::vector<EnvironmentAdjointCopy> copies,int nt,const Options&o,Timing&timing){
    materialize_environment_adjoints(copies,nt,timing);
    if(o.environment_storage=="adjoint")env.storage.adjoints=std::move(copies);
}
template<class EnvType>
static void compress_environment(EnvType&env){
    if(!env.storage.materialized||env.storage.adjoints.empty())return;
    for(auto copy:env.storage.adjoints)std::vector<Real>().swap(copy.dest->data);
    env.storage.materialized=false;
}
template<class EnvType>
static void expand_environment(EnvType&env,const Options&o,Timing&timing){
    if(env.storage.materialized)return;
    auto start=Clock::now();
    materialize_environment_adjoints(env.storage.adjoints,o.environment_threads?o.environment_threads:o.threads,timing);
    env.storage.materialized=true;
    timing.environment+=elapsed(start);
}
static Env boundary(){
    Env e(1,1);e.channels[0][0]=Mat(1,1);e.channels[0][0](0,0)=1;return e;
}
static Env update_left_reference(const StateView&s,int i,const Env& prev){
    auto&h=s.H;auto&L=s.bonds[i];auto&R=s.bonds[i+1];auto&A=s.sites[i];
    Env next(int(h.flux[i+1].size()),int(R.dims.size()));
    for(auto e:h.edges[i])for(auto v:h.operators[e.op].entries)for(auto&ket:A.blocks)if(ket.p==v.in){
        const Mat* env=prev.get(e.from,ket.left);if(!env)continue;
        int bl=L.find(L.labels[ket.left]+h.flux[i][e.from]);
        int br=R.find(R.labels[ket.right]+h.flux[i+1][e.to]);
        auto bra=A.find(v.out,bl,br);if(!bra)continue;
        Mat tmp(env->rows,ket.a.cols);
        gemm(*env,false,ket.a,false,tmp);
        auto& y=next.ensure(e.to,ket.right,bra->cols,ket.a.cols);
        gemm(*bra,true,tmp,false,y,e.weight*v.value,1);
    }
    return next;
}
static Env update_right_reference(const StateView&s,int i,const Env& prev){
    auto&h=s.H;auto&L=s.bonds[i];auto&R=s.bonds[i+1];auto&A=s.sites[i];
    Env next(int(h.flux[i].size()),int(L.dims.size()));
    for(auto e:h.edges[i])for(auto v:h.operators[e.op].entries)for(auto&ket:A.blocks)if(ket.p==v.in){
        const Mat* env=prev.get(e.to,ket.right);if(!env)continue;
        int bl=L.find(L.labels[ket.left]+h.flux[i][e.from]);
        int br=R.find(R.labels[ket.right]+h.flux[i+1][e.to]);
        auto bra=A.find(v.out,bl,br);if(!bra)continue;
        Mat tmp(bra->rows,env->cols);
        gemm(*bra,false,*env,false,tmp);
        auto& y=next.ensure(e.from,ket.left,bra->rows,ket.a.rows);
        gemm(tmp,false,ket.a,true,y,e.weight*v.value,1);
    }
    return next;
}

struct SiteTransition {int from,to,in,out;Real weight;};
struct PairTransition {int from,to,p,q,po,qo;Real weight;};
struct PairLink {int term,in,out;};
struct PairCache {
    std::vector<Q> left,right;
    std::vector<PairLink> links;
    bool ready=false;
};
struct LinearChannel {
    std::vector<std::pair<int,Real>> sources;
    Q flux;
    ScalarChannel proof;
};
struct LinearPairs {
    std::vector<PairTransition> terms;
    std::vector<LinearChannel> left,right;
    std::vector<Q> left_flux,right_flux;
    std::array<PairCache,2> cache;
};

static void combine_pair_channels(LinearPairs& graph,bool left){
    auto& channels=left?graph.left:graph.right;
    auto& flux=left?graph.left_flux:graph.right_flux;
    using GroupKey=std::tuple<int,int,int,int,int,Q>;
    std::map<GroupKey,int> ids;
    struct Group {PairTransition term;std::vector<std::pair<int,Real>> pieces;};
    std::vector<Group> groups;
    for(auto t:graph.terms){
        int outer=left?t.to:t.from,inner=left?t.from:t.to;
        auto[it,added]=ids.emplace(GroupKey(outer,t.p,t.q,t.po,t.qo,channels[inner].flux),int(groups.size()));
        if(added)groups.push_back({t,{}});
        groups[it->second].pieces.push_back({inner,t.weight});
    }
    using Key=std::vector<std::pair<int,Real>>;
    std::map<Key,int> combinations;
    std::vector<PairTransition> result;
    result.reserve(groups.size());
    for(auto& g:groups){
        if(g.pieces.size()==1){result.push_back(g.term);continue;}
        std::sort(g.pieces.begin(),g.pieces.end());
        Key key;
        for(size_t j=0;j<g.pieces.size();){
            int id=g.pieces[j].first;long double weight=0;
            do{weight+=g.pieces[j++].second;}while(j<g.pieces.size()&&g.pieces[j].first==id);
            if(weight!=0)key.push_back({id,Real(weight)});
        }
        if(key.empty())continue;
        Real scale=0;
        for(auto [id,weight]:key)if(std::abs(weight)>std::abs(scale))scale=weight;
        if(!std::isfinite(scale)||scale==0){
            for(auto [id,weight]:g.pieces){
                auto t=g.term;t.weight=weight;
                (left?t.from:t.to)=id;result.push_back(t);
            }
            continue;
        }
        int id=key.front().first;
        if(key.size()>1){
            for(auto [source,weight]:key)if(weight/scale==0){scale=1;break;}
            for(auto& p:key)p.second/=scale;
            auto[it,added]=combinations.emplace(key,int(channels.size()));
            id=it->second;
            if(added){
                LinearChannel c{{},channels[key.front().first].flux,{true,0}};
                long double proof_scale=0;
                for(auto [source,weight]:key){
                    const auto& a=channels[source];
                    if(a.flux!=c.flux)throw std::logic_error("linear channel changes quantum number");
                    for(auto [original,coefficient]:a.sources)c.sources.push_back({original,weight*coefficient});
                    c.proof.identity&=a.proof.identity;
                    proof_scale+=static_cast<long double>(weight)*a.proof.scale;
                }
                c.proof.scale=Real(proof_scale);
                flux.push_back(c.flux);channels.push_back(std::move(c));
            }
        }
        auto t=g.term;t.weight=scale;(left?t.from:t.to)=id;result.push_back(t);
    }
    graph.terms=std::move(result);
}
template<class Term,class Keys>
static void merge_transitions(std::vector<Term>& terms,Keys key){
    std::map<decltype(key(std::declval<Term>())),size_t> ids;
    std::vector<Term> merged;
    std::vector<long double> weights;
    for(auto t:terms){
        auto[it,added]=ids.emplace(key(t),merged.size());
        if(added){merged.push_back(t);weights.push_back(t.weight);}
        else weights[it->second]+=t.weight;
    }
    terms.clear();
    for(size_t i=0;i<merged.size();++i)if(weights[i]!=0){
        merged[i].weight=Real(weights[i]);terms.push_back(merged[i]);
    }
}
struct MPOExecution {
    MPOAdjoints adjoints;
    std::vector<std::vector<SiteTransition>> sites;
    std::vector<std::vector<PairTransition>> pairs;
    std::vector<std::array<PairCache,2>> cache;
    std::vector<LinearPairs> linear;
    fast::PackedWorkspace packed_workspace;
    size_t site_raw=0,pair_raw=0,site_terms=0,pair_terms=0;
    size_t linear_terms=0;
    explicit MPOExecution(const Compiled& h,bool merge=false,bool compile_linear=false,bool build_pairs=true):sites(h.edges.size()),pairs(build_pairs?h.edges.size()-1:0),cache(pairs.size()){
        for(size_t i=0;i<h.edges.size();++i)
            for(auto e:h.edges[i])for(auto v:h.operators[e.op].entries)
                sites[i].push_back({e.from,e.to,v.in,v.out,e.weight*v.value});
        for(size_t i=0;i<pairs.size();++i){
            std::vector<std::vector<const Edge*>> next(h.flux[i+1].size());
            for(auto& e:h.edges[i+1])next[e.from].push_back(&e);
            for(auto a:h.edges[i])for(auto bp:next[a.to])for(auto u:h.operators[a.op].entries)
                for(auto v:h.operators[bp->op].entries)
                    pairs[i].push_back({a.from,bp->to,u.in,v.in,u.out,v.out,a.weight*bp->weight*u.value*v.value});
        }
        for(auto& v:sites){
            site_raw+=v.size();
            if(merge)merge_transitions(v,[](SiteTransition t){return std::tuple(t.from,t.to,t.in,t.out);});
            site_terms+=v.size();
        }
        for(auto& v:pairs){
            pair_raw+=v.size();
            if(merge)merge_transitions(v,[](PairTransition t){return std::tuple(t.from,t.to,t.p,t.q,t.po,t.qo);});
            pair_terms+=v.size();
        }
        if(compile_linear){
            linear.resize(pairs.size());
            for(size_t i=0;i<pairs.size();++i){
                auto& g=linear[i];g.terms=pairs[i];
                g.left_flux=h.flux[i];g.right_flux=h.flux[i+2];
                for(int c=0;c<int(g.left_flux.size());++c)
                    g.left.push_back({{{c,1}},g.left_flux[c],h.prefix_identity[i][c]});
                for(int c=0;c<int(g.right_flux.size());++c)
                    g.right.push_back({{{c,1}},g.right_flux[c],h.suffix_identity[i+2][c]});
                combine_pair_channels(g,true);combine_pair_channels(g,false);
                linear_terms+=g.terms.size();
            }
        }
    }
};

static std::vector<int> shifted_sectors(const BlockSpace& space,const std::vector<Q>& shifts){
    int n=int(space.labels.size());std::vector<int> mapped(size_t(n)*shifts.size(),-1);
    for(size_t c=0;c<shifts.size();++c){
        int j=0;
        for(int k=0;k<n;++k){
            Q wanted=space.labels[k]+shifts[c];
            while(j<n&&space.labels[j]<wanted)++j;
            if(j<n&&space.labels[j]==wanted)mapped[c*n+k]=j;
        }
    }
    return mapped;
}

static std::vector<Mat> build_linear_env(const Env& env,const std::vector<LinearChannel>& channels,int sectors,int threads){
    size_t original=env.channels.size();
    int total=int((channels.size()-original)*sectors);
    if(total==0)return {};
    std::vector<Mat> matrices(total);
    std::vector<std::exception_ptr> errors(total);
    std::atomic<int> next{0};
    #pragma omp parallel num_threads(threads) if(threads>1&&total>1)
    {
        for(int j=next.fetch_add(1,std::memory_order_relaxed);j<total;j=next.fetch_add(1,std::memory_order_relaxed)){
            auto& channel=channels[original+j/sectors];
            int sector=j%sectors;
            auto& dest=matrices[j];
            try{
                for(auto [id,coefficient]:channel.sources){
                    auto src=env.get(id,sector);if(!src)continue;
                    if(dest.rows==0){
                        dest.rows=src->rows;dest.cols=src->cols;dest.data.resize(src->data.size());
                        for(size_t k=0;k<src->data.size();++k)dest.data[k]=coefficient*src->data[k];
                    }else{
                        if(dest.rows!=src->rows||dest.cols!=src->cols)throw std::logic_error("linear environment matrix shape");
                        for(size_t k=0;k<src->data.size();++k)dest.data[k]+=coefficient*src->data[k];
                    }
                }
            }catch(...){errors[j]=std::current_exception();}
        }
    }
    for(auto& error:errors)if(error)std::rethrow_exception(error);
    return matrices;
}

static const Mat* linear_env_get(const Env& env,const std::vector<Mat>& combined,int channel,int sector,int sectors){
    if(channel<int(env.channels.size()))return env.get(channel,sector);
    auto& a=combined[size_t(channel-env.channels.size())*sectors+sector];
    return a.rows?&a:nullptr;
}

struct EnvOperation {
    const Mat *bra,*ket,*env;
    Real alpha;
    bool first_left;
    bool identity;
};
struct EnvGroup {
    const Mat* outer;
    std::vector<EnvOperation> ops;
    int rows,cols;
    bool bra_outer;
};
struct EnvJob {
    Mat* output;
    std::vector<EnvOperation> ops;
    std::vector<EnvGroup> groups;
    uint64_t cost=0,calls=0;
    std::exception_ptr error;
};

static Env update_environment(const StateView&s,int i,const Env&prev,bool forward,const Options&o,
                              const MPOExecution&execution,Timing&timing,bool canonical=true){
    if(o.environment=="serial")return forward?update_left_reference(s,i,prev):update_right_reference(s,i,prev);
    auto start=Clock::now();
    auto&h=s.H;auto&L=s.bonds[i];auto&R=s.bonds[i+1];auto&A=s.sites[i];
    auto&outspace=forward?R:L;
    auto&outflux=h.flux[forward?i+1:i];
    auto&outproof=forward?h.prefix_identity[i+1]:h.suffix_identity[i];
    auto&inproof=forward?h.prefix_identity[i]:h.suffix_identity[i+1];
    int nout=int(outspace.labels.size());
    Env next(int(outflux.size()),nout);
    bool use_identity=canonical&&(o.environment=="auto"||o.environment=="identity"||o.environment=="fused");
    std::vector<bool> identities(outflux.size());
    struct IdentityJob {Mat* dest;int dim;Real scale;};
    std::vector<IdentityJob> identity_jobs;
    if(use_identity)for(size_t c=0;c<outflux.size();++c)
        if(outproof[c].identity&&outflux[c]==Q{}){
            identities[c]=true;
            if(outproof[c].scale!=0)for(int k=0;k<nout;++k){
                auto& a=next.channels[c][k];
                identity_jobs.push_back({&a,outspace.dims[k],outproof[c].scale});
                ++timing.environment_identity_blocks;
            }
        }
    auto lm=shifted_sectors(L,h.flux[i]),rm=shifted_sectors(R,h.flux[i+1]);
    std::vector<std::vector<const TensorBlock*>> physical(h.physical.size());
    for(auto& b:A.blocks)physical[b.p].push_back(&b);
    std::vector<int> ids(outflux.size()*nout,-1);
    std::vector<EnvJob> jobs;
    for(auto t:execution.sites[i]){
        int cin=forward?t.from:t.to,cout=forward?t.to:t.from;
        if(identities[cout])continue;
        for(auto kp:physical[t.in]){
            auto&ket=*kp;
            int kin=forward?ket.left:ket.right,kout=forward?ket.right:ket.left;
            auto env=prev.get(cin,kin);if(!env)continue;
            int bl=lm[size_t(t.from)*L.dims.size()+ket.left];
            int br=rm[size_t(t.to)*R.dims.size()+ket.right];
            auto bra=A.find(t.out,bl,br);if(!bra)continue;
            int bdim=forward?bra->cols:bra->rows,kdim=forward?ket.a.cols:ket.a.rows;
            auto index=size_t(cout)*nout+kout;
            if(ids[index]<0){
                ids[index]=int(jobs.size());
                auto& dest=next.channels[cout][kout];dest.rows=bdim;dest.cols=kdim;
                jobs.push_back({&dest,{},{},0,0,{}});
            }
            auto& job=jobs[ids[index]];
            if(job.output->rows!=bdim||job.output->cols!=kdim)throw std::logic_error("environment output shape mismatch");
            bool identity=use_identity&&inproof[cin].identity&&env->rows==env->cols;
            uint64_t m=bra->rows,n=bra->cols,p=ket.a.rows,q=ket.a.cols;
            uint64_t f,g;
            if(forward){f=2*m*p*q+2*n*m*q;g=2*n*m*p+2*n*p*q;}
            else{f=2*m*n*q+2*m*q*p;g=2*n*q*p+2*m*n*p;}
            uint64_t cost=identity?(forward?2*n*m*q:2*m*n*p):std::min(f,g);
            job.cost+=cost;
            job.calls+=identity?1:2;
            job.ops.push_back({bra,&ket.a,env,t.weight*(identity?inproof[cin].scale:1),f<=g,identity});
        }
    }
    int cut=forward?i+1:i;
    auto copies=select_environment_adjoints(jobs,next,h,outspace,cut,forward,
        environment_adjoint_proof(execution.adjoints,cut,forward,o),o,[](const EnvJob&job){return job.output;},timing);
    if(o.environment=="fused"||o.environment=="auto")for(auto&job:jobs)
      if(job.ops.size()>1&&(o.environment=="fused"||job.cost>=2097152)){
        if(job.ops.size()==2&&job.ops[0].bra!=job.ops[1].bra&&job.ops[0].ket!=job.ops[1].ket)continue;
        for(bool bra_outer:{true,false}){
            std::unordered_map<const Mat*,int> ids;
            std::vector<EnvGroup> groups;
            uint64_t cost=0,calls=0;
            for(auto op:job.ops){
                auto outer=bra_outer?op.bra:op.ket;
                auto [it,inserted]=ids.emplace(outer,int(groups.size()));
                int m,n,k;
                if(forward&&bra_outer){m=op.env->rows;n=op.ket->cols;k=op.env->cols;}
                else if(forward){m=op.bra->cols;n=op.env->cols;k=op.bra->rows;}
                else if(bra_outer){m=op.env->rows;n=op.ket->rows;k=op.env->cols;}
                else{m=op.bra->rows;n=op.env->cols;k=op.bra->cols;}
                if(inserted){
                    groups.push_back({outer,{},m,n,bra_outer});
                    cost+=2ULL*job.output->rows*job.output->cols*(bra_outer?m:n);++calls;
                }
                auto& group=groups[it->second];
                if(group.rows!=m||group.cols!=n)throw std::logic_error("environment fusion shape mismatch");
                group.ops.push_back(op);
                cost+=op.identity?2ULL*m*n:2ULL*m*n*k;
                calls+=!op.identity;
            }
            if(cost<job.cost||(cost==job.cost&&calls<job.calls)){
                job.cost=cost;job.calls=calls;job.groups=std::move(groups);
            }
        }
    }
    for(auto&job:jobs){
        timing.environment_flops+=job.cost;timing.environment_gemms+=job.calls;
        if(!job.groups.empty())timing.environment_fused_groups+=job.groups.size();
    }
    std::sort(jobs.begin(),jobs.end(),[](auto& a,auto& b){return a.cost>b.cost;});
    timing.environment_plan+=elapsed(start);
    start=Clock::now();
    int nt=std::max(1,std::min(int(jobs.size()+identity_jobs.size()),o.environment_threads?o.environment_threads:o.threads));
    std::exception_ptr identity_error;
    std::atomic<int> next_job{0};
    int total=int(jobs.size()+identity_jobs.size());
    #pragma omp parallel num_threads(nt) if(nt>1)
    {
        int old=mkl_set_num_threads_local(1);
        Mat tmp;
        auto scratch=[&](int m,int n)->Mat&{
            tmp.rows=m;tmp.cols=n;
            if(tmp.data.size()<size_t(m)*n)tmp.data.resize(size_t(m)*n);
            return tmp;
        };
        for(int j=next_job.fetch_add(1,std::memory_order_relaxed);j<total;j=next_job.fetch_add(1,std::memory_order_relaxed)){
            if(j>=int(jobs.size())){
                auto task=identity_jobs[j-jobs.size()];
                try{
                    *task.dest=Mat(task.dim,task.dim);
                    for(int k=0;k<task.dim;++k)(*task.dest)(k,k)=task.scale;
                }catch(...){
                    #pragma omp critical
                    {if(!identity_error)identity_error=std::current_exception();}
                }
                continue;
            }
            auto& job=jobs[j];auto& y=*job.output;
            try{
                y.data.resize(size_t(y.rows)*y.cols,0);
                if(!job.groups.empty()){
                    for(auto& g:job.groups){
                        auto& w=scratch(g.rows,g.cols);
                        bool add=false;
                        for(auto op:g.ops){
                            auto& b=*op.bra;auto& k=*op.ket;auto& e=*op.env;
                            if(op.identity){
                                const Mat& a=g.bra_outer?k:b;
                                bool transposed=forward!=g.bra_outer;
                                for(int j=0;j<w.cols;++j)for(int i=0;i<w.rows;++i){
                                    Real value=op.alpha*(transposed?a(j,i):a(i,j));
                                    if(add)w(i,j)+=value;else w(i,j)=value;
                                }
                            }else if(forward&&g.bra_outer)gemm(e,false,k,false,w,op.alpha,add?1:0);
                            else if(forward)gemm(b,true,e,false,w,op.alpha,add?1:0);
                            else if(g.bra_outer)gemm(e,false,k,true,w,op.alpha,add?1:0);
                            else gemm(b,false,e,false,w,op.alpha,add?1:0);
                            add=true;
                        }
                        if(g.bra_outer)gemm(*g.outer,forward,w,false,y,1,1);
                        else gemm(w,false,*g.outer,!forward,y,1,1);
                    }
                    continue;
                }
                for(auto op:job.ops){
                    auto& b=*op.bra;auto& k=*op.ket;auto& e=*op.env;
                    if(forward){
                        if(op.identity)gemm(b,true,k,false,y,op.alpha,1);
                        else if(op.first_left){
                            auto& w=scratch(e.rows,k.cols);
                            gemm(e,false,k,false,w);gemm(b,true,w,false,y,op.alpha,1);
                        }else{
                            auto& w=scratch(b.cols,e.cols);
                            gemm(b,true,e,false,w);gemm(w,false,k,false,y,op.alpha,1);
                        }
                    }else{
                        if(op.identity)gemm(b,false,k,true,y,op.alpha,1);
                        else if(op.first_left){
                            auto& w=scratch(b.rows,e.cols);
                            gemm(b,false,e,false,w);gemm(w,false,k,true,y,op.alpha,1);
                        }else{
                            auto& w=scratch(e.rows,k.rows);
                            gemm(e,false,k,true,w);gemm(b,false,w,false,y,op.alpha,1);
                        }
                    }
                }
            }catch(...){job.error=std::current_exception();}
        }
        mkl_set_num_threads_local(old);
    }
    if(identity_error)std::rethrow_exception(identity_error);
    for(auto&j:jobs)if(j.error)std::rethrow_exception(j.error);
    finish_environment_adjoints(next,std::move(copies),nt,o,timing);
    timing.environment_apply+=elapsed(start);
    if(o.verify_environment){
        auto ref=forward?update_left_reference(s,i,prev):update_right_reference(s,i,prev);
        Real error=0;
        for(size_t c=0;c<next.channels.size();++c)for(size_t k=0;k<next.channels[c].size();++k){
            auto& a=next.channels[c][k];auto& b=ref.channels[c][k];
            if(a.rows&&b.rows&&(a.rows!=b.rows||a.cols!=b.cols))throw std::runtime_error("environment verification shape mismatch");
            Real scale=1,delta=0;
            for(size_t j=0;j<std::max(a.data.size(),b.data.size());++j){
                Real av=j<a.data.size()?a.data[j]:0,bv=j<b.data.size()?b.data[j]:0;
                scale=std::max(scale,std::abs(bv));delta=std::max(delta,std::abs(av-bv));
            }
            error=std::max(error,delta/scale);
        }
        timing.environment_error=std::max(timing.environment_error,error);
        if(error>2e-10||!std::isfinite(error))throw std::runtime_error("environment verification mismatch");
    }
    return next;
}

struct WaveBlock {int p,q,l,r,m,n;size_t offset;Q mid;};
static size_t append_wave_size(size_t size,int rows,int cols){
    size_t words=size_t(rows)*size_t(cols);
    if(words>std::numeric_limits<size_t>::max()/sizeof(Real)-size)throw std::length_error("local wavefunction size overflow");
    return size+words;
}
#include "onesite_fused.inc"
struct Layout {
    int d,nl,nr;
    size_t size=0;
    std::vector<WaveBlock> blocks;
    std::vector<int> lookup;
    std::vector<std::vector<int>> by_physical;
    std::map<std::tuple<int,int,int,int,Q>,int> reduced_lookup;
    Layout(const State&s,int i):d(int(s.H.physical.size())),nl(int(s.bonds[i].dims.size())),nr(int(s.bonds[i+2].dims.size())){
        auto&L=s.bonds[i];auto&R=s.bonds[i+2];
        by_physical.resize(size_t(d)*d);
        if(reduced_spin(s.H.sector.mode)){
            for(int l=0;l<nl;++l)for(int p=0;p<d;++p)for(auto mid:su2::fuse(L.labels[l],s.H.physical[p]))
                for(int q=0;q<d;++q)for(auto end:su2::fuse(mid,s.H.physical[q])){
                    int r=R.find(end);if(r<0)continue;
                    int j=int(blocks.size());
                    reduced_lookup[{p,q,l,r,mid}]=j;
                    by_physical[size_t(p)*d+q].push_back(j);
                    blocks.push_back({p,q,l,r,L.dims[l],R.dims[r],size,mid});
                    size=append_wave_size(size,L.dims[l],R.dims[r]);
                }
            if(!size)throw std::runtime_error("empty reduced local vector");
            return;
        }
        lookup.assign(size_t(d)*d*nl*nr,-1);
        for(int l=0;l<nl;++l)for(int p=0;p<d;++p)for(int q=0;q<d;++q){
            int r=R.find(L.labels[l]+s.H.physical[p]+s.H.physical[q]);
            if(r<0)continue;
            lookup[key(p,q,l,r)]=int(blocks.size());
            by_physical[size_t(p)*d+q].push_back(int(blocks.size()));
            blocks.push_back({p,q,l,r,L.dims[l],R.dims[r],size,L.labels[l]+s.H.physical[p]});
            size=append_wave_size(size,L.dims[l],R.dims[r]);
        }
        if(!size)throw std::runtime_error("empty local vector");
    }
    size_t key(int p,int q,int l,int r)const{return ((size_t(p)*d+q)*nl+l)*nr+r;}
    const WaveBlock* find(int p,int q,int l,int r)const{
        if(l<0||r<0)return nullptr;
        int k=lookup[key(p,q,l,r)];
        return k<0?nullptr:&blocks[k];
    }
    const WaveBlock* find_reduced(int p,int q,int l,int r,Q mid)const{
        auto it=reduced_lookup.find({p,q,l,r,mid});return it==reduced_lookup.end()?nullptr:&blocks[it->second];
    }
};
static std::vector<Real> join(const State&s,int i,const Layout&layout){
    std::vector<Real>x(layout.size);
    auto&M=s.bonds[i+1];
    for(auto b:layout.blocks){
        int k=M.find(b.mid);
        auto l=s.sites[i].find(b.p,b.l,k);auto r=s.sites[i+1].find(b.q,k,b.r);
        if(l&&r)cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,
            b.m,b.n,l->cols,1,l->data.data(),l->rows,r->data.data(),r->rows,0,x.data()+b.offset,b.m);
    }
    return x;
}
static std::vector<Real> join_parallel(const State&s,int i,const Layout&layout,int threads){
    if(threads==1||layout.size<4096)return join(s,i,layout);
    std::vector<Real> x(layout.size);
    struct Job {const Mat *left,*right;const WaveBlock* block;uint64_t cost;};
    std::vector<Job> jobs;
    auto&M=s.bonds[i+1];
    std::vector<int> mids(size_t(layout.d)*layout.nl);
    for(int p=0;p<layout.d;++p)for(int l=0;l<layout.nl;++l)
        mids[size_t(p)*layout.nl+l]=M.find(s.bonds[i].labels[l]+s.H.physical[p]);
    for(auto&b:layout.blocks){
        int k=reduced_spin(s.H.sector.mode)?M.find(b.mid):mids[size_t(b.p)*layout.nl+b.l];
        auto l=s.sites[i].find(b.p,b.l,k);auto r=s.sites[i+1].find(b.q,k,b.r);
        if(l&&r)jobs.push_back({l,r,&b,2ULL*b.m*b.n*l->cols});
    }
    std::sort(jobs.begin(),jobs.end(),[](auto a,auto b){return a.cost>b.cost;});
    std::atomic<int> next_job{0};
    int total=int(jobs.size());
    #pragma omp parallel num_threads(threads)
    {
        int old=mkl_set_num_threads_local(1);
        for(int i=next_job.fetch_add(1,std::memory_order_relaxed);i<total;i=next_job.fetch_add(1,std::memory_order_relaxed)){
            auto j=jobs[i];auto&b=*j.block;
            cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,b.m,b.n,j.left->cols,1,
                j.left->data.data(),j.left->rows,j.right->data.data(),j.right->rows,0,x.data()+b.offset,b.m);
        }
        mkl_set_num_threads_local(old);
    }
    return x;
}
struct FusionRotation {
    size_t first,second,size;
    std::array<Real,4> u;
};
struct Plan {
    size_t n=0;
    std::vector<Operation> ops;
    std::vector<Mat> linear_left,linear_right;
    std::vector<Real> scratch;
    std::vector<FusionRotation> rotations;
    uint64_t flops=0,gemms=0,baseline_flops=0,executed_flops=0;
    size_t max_scratch=0;
    std::string resolved_path="B";
    int kind=0;
    std::unique_ptr<fast::FastPlan> specialized;
    std::unique_ptr<FusedSitePlan> sector_plan;
    void rotate(ArrayView<Real> x,bool to_pair,int threads)const{
        if(rotations.empty())return;
        std::atomic<int> next{0};int total=int(rotations.size());
        #pragma omp parallel num_threads(threads) if(threads>1&&total>1&&n>=8192)
        {
            for(int j=next.fetch_add(1,std::memory_order_relaxed);j<total;j=next.fetch_add(1,std::memory_order_relaxed)){
                const auto& r=rotations[j];
                Real a=r.u[0],b=to_pair?r.u[1]:r.u[2],c=to_pair?r.u[2]:r.u[1],d=r.u[3];
                #pragma omp simd
                for(size_t k=0;k<r.size;++k){
                    Real p=x[r.first+k],q=x[r.second+k];
                    x[r.first+k]=a*p+b*q;x[r.second+k]=c*p+d*q;
                }
            }
        }
    }
    void append(const Mat&l,const Mat&r,size_t x,size_t y,Real alpha,ScalarChannel li_proof={},ScalarChannel ri_proof={}){
        uint64_t li=l.cols,lo=l.rows,ri=r.cols,ro=r.rows;
        uint64_t a=2*lo*li*ri+2*lo*ri*ro,b=2*li*ri*ro+2*lo*li*ro;
        bool left=a<=b;
        ops.push_back({&l,&r,x,y,alpha,left,li_proof,ri_proof});flops+=std::min(a,b);gemms+=2;
        max_scratch=std::max(max_scratch,size_t(left?lo*ri:li*ro));
    }
    void ready(const std::string&path="B",int threads=1,int cutoff=32768,int blas_threads=1,size_t tile_bytes=2097152,bool infer_identity=false,
               bool parallel_pack=false,bool trust_identity=false,int packed_gemm=0,int pack_ratio=16,fast::PackedWorkspace* workspace=nullptr,int cache_ratio=8,
               fast::DirectionCache* direction_cache=nullptr,fast::FastWorkspace* fast_workspace=nullptr,bool persistent_fixed=false){
        baseline_flops=flops;
        resolved_path=path;
        if(path=="auto"){
            int largest=0;
            for(auto&op:ops)largest=std::max({largest,op.L->rows,op.L->cols,op.R->rows,op.R->cols});
            if(largest<=12)resolved_path="micro";
            else if(threads==1&&largest<=40)resolved_path="group-right";
            else if(largest<=40)resolved_path="fused";
            else if(threads>8&&largest>=72)resolved_path="identity-lpt";
            else resolved_path="identity-fused";
        }
        if(resolved_path=="B"){scratch.resize(max_scratch);executed_flops=flops;}
        else{
            kind=resolved_path=="micro"?1:(resolved_path=="group"||resolved_path=="group-right"?2:(resolved_path.rfind("tile",0)==0?4:3));
            specialized=std::make_unique<fast::FastPlan>(ops,resolved_path,threads,cutoff,blas_threads,tile_bytes,infer_identity,parallel_pack,trust_identity,packed_gemm,pack_ratio,workspace,cache_ratio,direction_cache,fast_workspace,false,persistent_fixed);
            flops=specialized->flops;gemms=specialized->gemms;executed_flops=specialized->executed_flops;
        }
    }
    void ready_sector(const std::vector<WaveBlock>&blocks,bool forward,int threads,int ratio,bool infer,bool trust,
            fast::DirectionCache* directions=nullptr,fast::FastWorkspace* workspace=nullptr,bool replicate=false){
        baseline_flops=flops;resolved_path=replicate?"sector-fused-replica":"sector-fused";if(!forward)resolved_path+="-backward";kind=3;
        sector_plan=std::make_unique<FusedSitePlan>(ops,blocks,forward,threads,ratio,infer,trust,directions,workspace,replicate);
        if(sector_plan->layout.size!=size_t(n))throw std::logic_error("fused site size mismatch");
        flops=executed_flops=sector_plan->flops;gemms=sector_plan->gemms;
    }
    void apply(ArrayView<const Real>x,ArrayView<Real>y){
        if(sector_plan){sector_plan->apply(x,y);return;}
        if(specialized){specialized->apply(x,y);return;}
        std::fill(y.begin(),y.end(),0);
        Real*tmp=scratch.data();
        for(auto op:ops){
            const auto&l=*op.L;const auto&r=*op.R;
            const Real*in=x.data()+op.x;Real*out=y.data()+op.y;
            if(op.left_first){
                cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,l.rows,r.cols,l.cols,
                    1,l.data.data(),l.rows,in,l.cols,0,tmp,l.rows);
                cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,l.rows,r.rows,r.cols,
                    op.alpha,tmp,l.rows,r.data.data(),r.rows,1,out,l.rows);
            }else{
                cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,l.cols,r.rows,r.cols,
                    1,in,l.cols,r.data.data(),r.rows,0,tmp,l.cols);
                cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,l.rows,r.rows,l.cols,
                    op.alpha,l.data.data(),l.rows,tmp,l.cols,1,out,l.rows);
            }
        }
    }
    void apply_raw(ArrayView<const Real>x,ArrayView<Real>y){
        if(!sector_plan){apply(x,y);return;}
        auto native=sector_plan->layout.convert(x,true,sector_plan->threads);std::vector<Real> result(n);
        apply(native,result);sector_plan->layout.convert(result,y,false,sector_plan->threads);
    }
    // A reference implementation using explicit sums with the right contraction first.
    // Used for correctness checks, never the performance baseline.
    std::vector<Real> reference(ArrayView<const Real>x)const{
        std::vector<Real> y(n,0);
        for(auto op:ops){
            auto&l=*op.L;auto&r=*op.R;
            Mat tmp(l.cols,r.rows);
            for(int j=0;j<r.rows;++j)for(int k=0;k<r.cols;++k)for(int i=0;i<l.cols;++i)
                tmp(i,j)+=x[op.x+size_t(k)*l.cols+i]*r(j,k);
            for(int j=0;j<r.rows;++j)for(int k=0;k<l.cols;++k)for(int i=0;i<l.rows;++i)
                y[op.y+size_t(j)*l.rows+i]+=op.alpha*l(i,k)*tmp(k,j);
        }
        return y;
    }
};
static int blas_threads_for(const Options&o){
    if(o.blas_threads>0)return o.blas_threads;
    if(o.path=="B"||(o.path=="auto"&&o.cap>=128))return o.threads;
    return 1;
}
static Plan make_plan(const State&s,int i,const Layout&layout,const Env&le,const Env&re,const Options&o,
                      MPOExecution&execution,Timing&timing,bool forward){
    auto start=Clock::now();
    Plan plan;plan.n=layout.size;
    auto&h=s.H;auto&L=s.bonds[i];auto&R=s.bonds[i+2];
    bool use_linear=o.plan_builder=="linear"||
        (o.plan_builder=="auto"&&o.path=="auto"&&!execution.linear.empty()&&layout.size>=131072);
    if(o.plan_builder!="legacy"){
        auto* graph=use_linear?&execution.linear[i]:nullptr;
        auto& transitions=graph?graph->terms:execution.pairs[i];
        auto& left_flux=graph?graph->left_flux:h.flux[i];
        auto& right_flux=graph?graph->right_flux:h.flux[i+2];
        int nl=int(L.dims.size()),nr=int(R.dims.size());
        if(graph){
            ++timing.linear_plan_updates;
            plan.linear_left=build_linear_env(le,graph->left,nl,o.threads);
            plan.linear_right=build_linear_env(re,graph->right,nr,o.threads);
        }
        auto append=[&](const PairTransition&t,const WaveBlock&in,const WaveBlock&out){
            auto l=graph?linear_env_get(le,plan.linear_left,t.from,in.l,nl):le.get(t.from,in.l);
            auto r=graph?linear_env_get(re,plan.linear_right,t.to,in.r,nr):re.get(t.to,in.r);
            if(!l||!r)return;
            if(l->rows!=out.m||l->cols!=in.m||r->rows!=out.n||r->cols!=in.n)
                throw std::logic_error("effective Hamiltonian block shape");
            auto lp=graph?graph->left[t.from].proof:h.prefix_identity[i][t.from];
            auto rp=graph?graph->right[t.to].proof:h.suffix_identity[i+2][t.to];
            plan.append(*l,*r,in.offset,out.offset,t.weight,lp,rp);
        };
        auto links=[&](auto&& handle){
            auto lm=shifted_sectors(L,left_flux),rm=shifted_sectors(R,right_flux);
            for(int term=0;term<int(transitions.size());++term){
                auto t=transitions[term];
                for(int idx:layout.by_physical[size_t(t.p)*layout.d+t.q]){
                    auto&in=layout.blocks[idx];
                    int ol=lm[size_t(t.from)*L.dims.size()+in.l];
                    int oright=rm[size_t(t.to)*R.dims.size()+in.r];
                    auto out=layout.find(t.po,t.qo,ol,oright);
                    if(out)handle(term,idx,int(out-layout.blocks.data()));
                }
            }
        };
        if(o.plan_builder=="cached"||o.plan_builder=="merged"||o.plan_builder=="auto"||graph){
            auto& cache=graph?graph->cache[forward?0:1]:execution.cache[i][forward?0:1];
            if(cache.ready&&cache.left==L.labels&&cache.right==R.labels)++timing.plan_cache_hits;
            else{
                ++timing.plan_cache_misses;
                cache.left=L.labels;cache.right=R.labels;cache.links.clear();
                links([&](int term,int in,int out){cache.links.push_back({term,in,out});});
                cache.ready=true;
            }
            plan.ops.reserve(cache.links.size());
            for(auto a:cache.links)append(transitions[a.term],layout.blocks[a.in],layout.blocks[a.out]);
        }else links([&](int term,int in,int out){append(transitions[term],layout.blocks[in],layout.blocks[out]);});
    }else{
    std::vector<std::vector<const Edge*>> next(h.flux[i+1].size());
    for(auto&edge:h.edges[i+1])next[edge.from].push_back(&edge);
    for(auto a:h.edges[i])for(auto bp:next[a.to]){
        auto b=*bp;
        for(auto u:h.operators[a.op].entries)for(auto v:h.operators[b.op].entries)for(auto in:layout.blocks){
            if(in.p!=u.in||in.q!=v.in)continue;
            auto l=le.get(a.from,in.l);auto r=re.get(b.to,in.r);if(!l||!r)continue;
            int ol=L.find(L.labels[in.l]+h.flux[i][a.from]);
            int oright=R.find(R.labels[in.r]+h.flux[i+2][b.to]);
            auto out=layout.find(u.out,v.out,ol,oright);if(!out)continue;
            if(l->rows!=out->m||l->cols!=in.m||r->rows!=out->n||r->cols!=in.n)
                throw std::logic_error("effective Hamiltonian block shape");
            plan.append(*l,*r,in.offset,out->offset,a.weight*b.weight*u.value*v.value,
                h.prefix_identity[i][a.from],h.suffix_identity[i+2][b.to]);
        }
    }
    }
    timing.plan_enumeration+=elapsed(start);
    start=Clock::now();
    auto path=o.path;
    if(path=="auto"&&use_linear&&layout.size>=131072){
        if(layout.size>=524288&&o.threads>=8)path="identity-global-direct-input";
        else path=o.threads>8?"identity-mixed-dynamic":"identity-mixed";
    }
    timing.plan_operations+=plan.ops.size();
    int packed_gemm=o.gemm=="packed-all"?2:(o.gemm=="packed"||(o.gemm=="auto"&&layout.size>=4194304&&o.threads>=8))?1:0;
    plan.ready(path,o.threads,o.micro_cutoff,blas_threads_for(o),o.tile_bytes,false,
               o.plan_builder!="legacy",o.environment=="auto"||o.environment=="identity"||o.environment=="fused",
               packed_gemm,o.gemm_pack_ratio,&execution.packed_workspace,o.cache_ratio<0?(path.rfind("identity-global",0)==0?4:8):o.cache_ratio);
    if(plan.specialized)timing.packed_bytes+=plan.specialized->packed_bytes;
    timing.plan_pack+=elapsed(start);
    return plan;
}
#include "su2_execution.inc"
// Independent construction of the effective operator for small local tests.
// Inspect physical matrix entries and bra/ket labels directly.
static std::vector<Real> direct_apply(const State&s,int i,const Layout&layout,const Env&le,const Env&re,ArrayView<const Real>x){
    auto&h=s.H;auto&L=s.bonds[i];auto&R=s.bonds[i+2];
    std::vector<Real> y(layout.size);
    for(auto in:layout.blocks)for(auto out:layout.blocks){
        Q dl=L.labels[out.l]-L.labels[in.l],dr=R.labels[out.r]-R.labels[in.r];
        for(auto a:h.edges[i]){
            if(h.flux[i][a.from]!=dl)continue;
            Real u=a.weight*h.operators[a.op].matrix(out.p,in.p);
            if(u==0)continue;
            auto l=le.get(a.from,in.l);if(!l)continue;
            for(auto b:h.edges[i+1]){
                if(b.from!=a.to||h.flux[i+2][b.to]!=dr)continue;
                Real v=b.weight*h.operators[b.op].matrix(out.q,in.q);
                if(v==0)continue;
                auto r=re.get(b.to,in.r);if(!r)continue;
                for(int jo=0;jo<out.n;++jo)for(int io=0;io<out.m;++io){
                    Real acc=0;
                    for(int ji=0;ji<in.n;++ji)for(int ii=0;ii<in.m;++ii)
                        acc+=(*l)(io,ii)*x[in.offset+size_t(ji)*in.m+ii]*(*r)(jo,ji);
                    y[out.offset+size_t(jo)*out.m+io]+=u*v*acc;
                }
            }
        }
    }
    return y;
}

struct Eigen {
    std::vector<Real> x;
    Real energy=0,residual=std::numeric_limits<Real>::infinity();
};
// Single unpreconditioned Davidson subspace, without restarts. Store H*V
// so the Ritz residual requires no additional effective-Hamiltonian action.
template<class Apply>
static Eigen lowest_fixed(std::vector<Real> start,const Options&o,Apply&&apply,Timing&timing){
    normalize(start);
    size_t n=start.size();int width=int(std::min(n,size_t(o.fixed_krylov)));
    fast::Buffer basis,images;
    basis.resize(size_t(n)*width);images.resize(size_t(n)*width);
    std::copy(start.begin(),start.end(),basis.data());
    Mat projected(width,width);
    std::vector<Real> residual(n),coeff(width),eigenvalues(width);
    Eigen result;result.x.resize(n);
    Real previous=std::numeric_limits<Real>::infinity();
    for(int j=0;j<width;++j){
        int m=j+1;
        ArrayView<const Real> q(basis.data()+size_t(j)*n,n);
        ArrayView<Real> hq(images.data()+size_t(j)*n,n);
        apply(q,hq);
        for(int k=0;k<m;++k){
            projected(k,j)=dot({basis.data()+size_t(k)*n,size_t(n)},hq);
            projected(j,k)=projected(k,j);
        }
        Mat z(m,m);
        for(int c=0;c<m;++c)for(int r=0;r<m;++r)z(r,c)=projected(r,c);
        lapack_ok(LAPACKE_dsyev(LAPACK_COL_MAJOR,'V','U',m,z.data.data(),m,eigenvalues.data()),"dsyev");
        if(n<=blas_vector_chunk){
            cblas_dgemv(CblasColMajor,CblasNoTrans,int(n),m,1,basis.data(),int(n),z.data.data(),1,0,result.x.data(),1);
            cblas_dgemv(CblasColMajor,CblasNoTrans,int(n),m,1,images.data(),int(n),z.data.data(),1,0,residual.data(),1);
        }else{
            std::fill(result.x.begin(),result.x.end(),0);std::fill(residual.begin(),residual.end(),0);
            for(int k=0;k<m;++k){axpy(z(k,0),{basis.data()+size_t(k)*n,n},result.x);
                axpy(z(k,0),{images.data()+size_t(k)*n,n},residual);}
        }
        Real inv=1/norm(result.x);scale(inv,result.x);scale(inv,residual);
        result.energy=dot(result.x,residual);
        axpy(-result.energy,result.x,residual);
        result.residual=norm(residual);
        if(m==width||result.residual<std::max(1e-12,o.local_tol*1e-3)||
            (j>=1&&result.residual<o.local_tol&&std::abs(result.energy-previous)<o.local_tol))return result;
        previous=result.energy;
        auto t=Clock::now();
        if(n<=blas_vector_chunk){
            cblas_dgemv(CblasColMajor,CblasTrans,int(n),m,1,basis.data(),int(n),residual.data(),1,0,coeff.data(),1);
            cblas_dgemv(CblasColMajor,CblasNoTrans,int(n),m,-1,basis.data(),int(n),coeff.data(),1,1,residual.data(),1);
        }else{
            for(int k=0;k<m;++k)coeff[k]=dot({basis.data()+size_t(k)*n,n},residual);
            for(int k=0;k<m;++k)axpy(-coeff[k],{basis.data()+size_t(k)*n,n},residual);
        }
        Real next=norm(residual);
        ++timing.orthog_iterations;++timing.orthog_passes;timing.orthog_panel_bytes+=16ULL*n*m;
        timing.orthogonalization+=elapsed(t);
        if(!(next>1e-12))return result;
        scale(1/next,residual);
        std::copy(residual.begin(),residual.end(),basis.data()+size_t(m)*n);
    }
    return result;
}
template<class Apply>
static Eigen lowest(std::vector<Real> start,const Options&o,Apply&& apply,Timing&timing){
    normalize(start);
    size_t n=start.size();int width=int(std::min(n,size_t(o.krylov)));
    Eigen best;
    int count=0;
    while(count<o.max_matvec){
        std::vector<std::vector<Real>> basis;
        basis.reserve(width);
        basis.push_back(std::move(start));
        std::vector<Real> diagonal,off;
        diagonal.reserve(width);off.reserve(width);
        std::vector<Real> w(n);
        for(int j=0;j<width&&count<o.max_matvec;++j){
            apply(basis[j],w);++count;
            Real alpha=dot(basis[j],w);diagonal.push_back(alpha);
            if(j)axpy(-off[j-1],basis[j-1],w);
            axpy(-alpha,basis[j],w);
            auto ortho_start=Clock::now();
            for(int pass=0;pass<2;++pass)for(int k=0;k<=j;++k)
                axpy(-dot(basis[k],w),basis[k],w);
            timing.orthogonalization+=elapsed(ortho_start);
            ++timing.orthog_iterations;timing.orthog_passes+=2;
            timing.orthog_panel_bytes+=32ULL*n*(j+1);
            Real beta=norm(w);
            bool end=j+1==width||count>=o.max_matvec||beta<o.local_tol*0.1;
            if(end||((j+1)%4==0)){
                int m=j+1;
                auto eig=diagonal;auto e=off;e.resize(std::max(1,m-1));
                Mat z(m,m);
                lapack_ok(LAPACKE_dstev(LAPACK_COL_MAJOR,'V',m,eig.data(),e.data(),z.data.data(),m),"dstev");
                Real estimate=std::abs(beta*z(m-1,0));
                if(end||estimate<=o.local_tol){
                    Eigen r;r.x.assign(n,0);
                    for(int k=0;k<m;++k)axpy(z(k,0),basis[k],r.x);
                    normalize(r.x);
                    std::vector<Real> hx(n);apply(r.x,hx);++count;
                    r.energy=dot(r.x,hx);axpy(-r.energy,r.x,hx);r.residual=norm(hx);
                    if(best.x.empty()||r.energy<best.energy-o.local_tol||
                        (std::abs(r.energy-best.energy)<=o.local_tol&&r.residual<best.residual))best=r;
                    if(r.residual<=o.local_tol)return r;
                    if(end){start=std::move(r.x);break;}
                }
            }
            if(beta==0||!std::isfinite(beta))throw std::runtime_error("invalid Lanczos recurrence");
            off.push_back(beta);scale(1/beta,w);basis.push_back(w);
        }
        if(start.empty()){
            if(best.x.empty())throw std::runtime_error("Lanczos produced no Ritz vector");
            start=best.x;
        }
    }
    return best;
}

// Two-pass classical reorthogonalization using an explicitly contiguous
// Krylov panel. This is selectable independently from the matvec strategy.
template<class Apply>
static Eigen lowest_panel(std::vector<Real> start,const Options&o,Apply&& apply,Timing&timing,bool adaptive){
    normalize(start);
    int n=int(start.size()),width=std::min(n,o.krylov);
    fast::Buffer panel;panel.resize(size_t(n)*width);
    auto column=[&](int j){return panel.data()+size_t(j)*n;};
    std::vector<Real>w(n),coeff(width),hx(n);
    Eigen best;int count=0;
    while(count<o.max_matvec){
        std::copy(start.begin(),start.end(),column(0));start.clear();
        std::vector<Real> diagonal,off;diagonal.reserve(width);off.reserve(width);
        for(int j=0;j<width&&count<o.max_matvec;++j){
            ArrayView<const Real> q(column(j),n);
            apply(q,w);++count;
            Real alpha=dot(q,w);diagonal.push_back(alpha);
            if(j)axpy(-off[j-1],{column(j-1),size_t(n)},w);
            axpy(-alpha,q,w);
            auto ortho_start=Clock::now();
            Real before=adaptive?norm(w):0;
            Real beta=0;
            ++timing.orthog_iterations;
            for(int pass=0;pass<2;++pass){
                cblas_dgemv(CblasColMajor,CblasTrans,n,j+1,1,panel.data(),n,w.data(),1,0,coeff.data(),1);
                cblas_dgemv(CblasColMajor,CblasNoTrans,n,j+1,-1,panel.data(),n,coeff.data(),1,1,w.data(),1);
                ++timing.orthog_passes;timing.orthog_panel_bytes+=16ULL*n*(j+1);
                if(adaptive){
                    beta=norm(w);
                    // A second pass when the first projection substantially
                    // reduces the norm. Final Ritz residuals are still explicit.
                    if(pass==0&&beta>=0.7071067811865476*before)break;
                }
            }
            timing.orthogonalization+=elapsed(ortho_start);
            if(!adaptive)beta=norm(w);
            bool end=j+1==width||count>=o.max_matvec||beta<o.local_tol*0.1;
            if(end||((j+1)%4==0)){
                int m=j+1;auto eig=diagonal;auto e=off;e.resize(std::max(1,m-1));
                Mat z(m,m);
                lapack_ok(LAPACKE_dstev(LAPACK_COL_MAJOR,'V',m,eig.data(),e.data(),z.data.data(),m),"dstev");
                if(end||std::abs(beta*z(m-1,0))<=o.local_tol){
                    Eigen r;r.x.resize(n);
                    cblas_dgemv(CblasColMajor,CblasNoTrans,n,m,1,panel.data(),n,z.data.data(),1,0,r.x.data(),1);
                    normalize(r.x);apply(r.x,hx);++count;
                    r.energy=dot(r.x,hx);axpy(-r.energy,r.x,hx);r.residual=norm(hx);
                    if(best.x.empty()||r.energy<best.energy-o.local_tol||
                        (std::abs(r.energy-best.energy)<=o.local_tol&&r.residual<best.residual))best=r;
                    if(r.residual<=o.local_tol)return r;
                    if(end){start=std::move(r.x);break;}
                }
            }
            if(beta==0||!std::isfinite(beta))throw std::runtime_error("invalid Lanczos recurrence");
            off.push_back(beta);scale(1/beta,w);
            if(j+1<width)std::copy(w.begin(),w.end(),column(j+1));
        }
        if(start.empty()){
            if(best.x.empty())throw std::runtime_error("Lanczos produced no Ritz vector");
            start=best.x;
        }
    }
    return best;
}

// Row-partitioned panels are first-touched by the worker that uses the
// corresponding rows. The projection consists of local dot products,
// one short reduction, and local panel-vector updates.
static inline Real reduce4(__m256d a){
    __m128d t=_mm_add_pd(_mm256_castpd256_pd128(a),_mm256_extractf128_pd(a,1));
    return _mm_cvtsd_f64(_mm_add_sd(t,_mm_unpackhi_pd(t,t)));
}
template<int C>
static void row_dots(const Real*q,size_t ld,const Real*w,size_t n,Real*out){
    __m256d a[C],b[C];
    #pragma unroll
    for(int k=0;k<C;++k){a[k]=_mm256_setzero_pd();b[k]=_mm256_setzero_pd();}
    size_t i=0;
    for(;i+8<=n;i+=8){
        auto x=_mm256_loadu_pd(w+i),y=_mm256_loadu_pd(w+i+4);
        #pragma unroll
        for(int k=0;k<C;++k){
            a[k]=_mm256_fmadd_pd(_mm256_loadu_pd(q+size_t(k)*ld+i),x,a[k]);
            b[k]=_mm256_fmadd_pd(_mm256_loadu_pd(q+size_t(k)*ld+i+4),y,b[k]);
        }
    }
    for(;i+4<=n;i+=4){
        auto x=_mm256_loadu_pd(w+i);
        #pragma unroll
        for(int k=0;k<C;++k)a[k]=_mm256_fmadd_pd(_mm256_loadu_pd(q+size_t(k)*ld+i),x,a[k]);
    }
    #pragma unroll
    for(int k=0;k<C;++k){
        Real v=reduce4(_mm256_add_pd(a[k],b[k]));
        for(size_t j=i;j<n;++j)v+=q[size_t(k)*ld+j]*w[j];
        out[k]=v;
    }
}
static void row_dots_all(const Real*q,size_t ld,const Real*w,size_t n,int cols,Real*out){
    int k=0;
    for(;k+4<=cols;k+=4)row_dots<4>(q+size_t(k)*ld,ld,w,n,out+k);
    if(cols-k==3)row_dots<3>(q+size_t(k)*ld,ld,w,n,out+k);
    else if(cols-k==2)row_dots<2>(q+size_t(k)*ld,ld,w,n,out+k);
    else if(cols-k==1)row_dots<1>(q+size_t(k)*ld,ld,w,n,out+k);
}
template<int V,bool Subtract>
static void row_update_tile(const Real*q,size_t ld,Real*w,int cols,const Real*c){
    __m256d v[V];
    #pragma unroll
    for(int i=0;i<V;++i)v[i]=Subtract?_mm256_loadu_pd(w+4*i):_mm256_setzero_pd();
    for(int k=0;k<cols;++k){
        auto a=_mm256_set1_pd(Subtract?-c[k]:c[k]);const Real*p=q+size_t(k)*ld;
        #pragma unroll
        for(int i=0;i<V;++i)v[i]=_mm256_fmadd_pd(a,_mm256_loadu_pd(p+4*i),v[i]);
    }
    #pragma unroll
    for(int i=0;i<V;++i)_mm256_storeu_pd(w+4*i,v[i]);
}
template<bool Subtract>
static void row_update(const Real*q,size_t ld,Real*w,size_t n,int cols,const Real*c){
    size_t i=0;
    for(;i+32<=n;i+=32)row_update_tile<8,Subtract>(q+i,ld,w+i,cols,c);
    for(;i+16<=n;i+=16)row_update_tile<4,Subtract>(q+i,ld,w+i,cols,c);
    for(;i+4<=n;i+=4)row_update_tile<1,Subtract>(q+i,ld,w+i,cols,c);
    for(;i<n;++i){
        Real v=Subtract?w[i]:0;
        for(int k=0;k<cols;++k)v+=(Subtract?-c[k]:c[k])*q[size_t(k)*ld+i];
        w[i]=v;
    }
}
static Real row_project_from(const Real*q,size_t ld,const Real*source,Real*dest,size_t n,int cols,const Real*c){
    __m256d sums[4]{_mm256_setzero_pd(),_mm256_setzero_pd(),_mm256_setzero_pd(),_mm256_setzero_pd()};
    size_t i=0;
    for(;i+16<=n;i+=16){
        __m256d v[4];
        for(int p=0;p<4;++p)v[p]=_mm256_loadu_pd(source+i+4*p);
        for(int k=0;k<cols;++k){
            auto a=_mm256_set1_pd(c[k]);const Real* col=q+size_t(k)*ld+i;
            for(int p=0;p<4;++p)v[p]=_mm256_fnmadd_pd(a,_mm256_loadu_pd(col+4*p),v[p]);
        }
        for(int p=0;p<4;++p){_mm256_storeu_pd(dest+i+4*p,v[p]);sums[p]=_mm256_fmadd_pd(v[p],v[p],sums[p]);}
    }
    for(;i+4<=n;i+=4){
        auto v=_mm256_loadu_pd(source+i);
        for(int k=0;k<cols;++k)v=_mm256_fnmadd_pd(_mm256_set1_pd(c[k]),_mm256_loadu_pd(q+size_t(k)*ld+i),v);
        _mm256_storeu_pd(dest+i,v);sums[0]=_mm256_fmadd_pd(v,v,sums[0]);
    }
    Real sum=reduce4(_mm256_add_pd(_mm256_add_pd(sums[0],sums[1]),_mm256_add_pd(sums[2],sums[3])));
    for(;i<n;++i){
        Real v=source[i];for(int k=0;k<cols;++k)v-=c[k]*q[size_t(k)*ld+i];
        dest[i]=v;sum+=v*v;
    }
    return sum;
}
// The unpreconditioned Davidson residual and the newest Krylov residual
// span the same subspace. Build the latter directly and form the full Ritz
// vector and exact residual only at an exit candidate.
template<class Apply>
static Eigen lowest_fixed_projected(std::vector<Real> start,const Options&o,Apply&&apply,Timing&timing){
    normalize(start);
    size_t n=start.size(),chunks=n/8+(n%8!=0);int width=int(std::min(n,size_t(o.fixed_krylov)));
    int nt=n>=8192?int(std::max<size_t>(1,std::min(size_t(blas_threads_for(o)),chunks))):1;
    fast::Buffer basis,images;
    basis.resize(size_t(n)*width);images.resize(size_t(n)*width);
    std::vector<std::pair<size_t,size_t>> parts(nt);
    for(int t=0;t<nt;++t){
        size_t begin=std::min(n,8*(chunks*size_t(t)/nt));
        size_t end=std::min(n,8*(chunks*size_t(t+1)/nt));
        parts[t]={begin,end-begin};
    }
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1)
    for(int t=0;t<nt;++t){auto [b,k]=parts[t];std::copy_n(start.data()+b,k,basis.data()+b);}
    std::vector<Real>().swap(start);
    Mat projected(width,width);
    std::vector<Real> partial(size_t(nt)*width),coeff(width),eigenvalues(width);
    auto dots=[&](const Real*src,int m){
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1)
        for(int t=0;t<nt;++t){
            auto[b,k]=parts[t];
            row_dots_all(basis.data()+b,n,src+b,k,m,partial.data()+size_t(t)*width);
        }
        for(int j=0;j<m;++j){Real a=0;for(int t=0;t<nt;++t)a+=partial[size_t(t)*width+j];coeff[j]=a;}
    };
    auto project=[&](const Real*src,Real*dest,int m){
        Real sum=0;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1) reduction(+:sum)
        for(int t=0;t<nt;++t){
            auto[b,k]=parts[t];
            sum+=row_project_from(basis.data()+b,n,src+b,dest+b,k,m,coeff.data());
        }
        ++timing.orthog_passes;timing.orthog_panel_bytes+=16ULL*n*m;
        return std::sqrt(sum);
    };
    auto finish=[&](const Mat& z,int m){
        Eigen result;result.x.resize(n);
        fast::Buffer hx;hx.resize(n);
        Real n2=0,eh=0;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1) reduction(+:n2,eh)
        for(int t=0;t<nt;++t){
            auto[b,k]=parts[t];auto x=result.x.data()+b;auto y=hx.data()+b;
            row_update<false>(basis.data()+b,n,x,k,m,z.data.data());
            row_update<false>(images.data()+b,n,y,k,m,z.data.data());
            Real sums[1];row_dots_all(x,k,x,k,1,sums);n2+=sums[0];
            row_dots_all(x,k,y,k,1,sums);eh+=sums[0];
        }
        if(!(n2>0)||!std::isfinite(n2))throw std::runtime_error("invalid projected Ritz norm");
        result.energy=eh/n2;
        Real inv=1/std::sqrt(n2),r2=0;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1) reduction(+:r2)
        for(int t=0;t<nt;++t){
            auto[b,k]=parts[t];auto x=result.x.data()+b;auto y=hx.data()+b;
            auto e=_mm256_set1_pd(result.energy),a=_mm256_set1_pd(inv),acc=_mm256_setzero_pd();
            size_t j=0;
            for(;j+4<=k;j+=4){
                auto v=_mm256_loadu_pd(x+j);
                auto r=_mm256_mul_pd(_mm256_fnmadd_pd(e,v,_mm256_loadu_pd(y+j)),a);
                _mm256_storeu_pd(x+j,_mm256_mul_pd(v,a));acc=_mm256_fmadd_pd(r,r,acc);
            }
            Real rr=reduce4(acc);
            for(;j<k;++j){Real r=(y[j]-result.energy*x[j])*inv;rr+=r*r;x[j]*=inv;}
            r2+=rr;
        }
        result.residual=std::sqrt(r2);
        return result;
    };
    Real previous=std::numeric_limits<Real>::infinity();
    for(int j=0;j<width;++j){
        int m=j+1;Real* hq=images.data()+size_t(j)*n;
        apply({basis.data()+size_t(j)*n,size_t(n)},{hq,size_t(n)});
        auto t=Clock::now();
        dots(hq,m);
        Real projected_norm=0;
        for(int k=0;k<m;++k){projected(k,j)=projected(j,k)=coeff[k];projected_norm+=coeff[k]*coeff[k];}
        Real beta=0;
        if(m<width){
            Real* next=basis.data()+size_t(m)*n;
            ++timing.orthog_iterations;
            beta=project(hq,next,m);
            if(beta<0.7071067811865476*std::sqrt(projected_norm)){
                dots(next,m);beta=project(next,next,m);
            }
        }
        timing.orthogonalization+=elapsed(t);
        Mat z(m,m);
        for(int c=0;c<m;++c)for(int r=0;r<m;++r)z(r,c)=projected(r,c);
        lapack_ok(LAPACKE_dsyev(LAPACK_COL_MAJOR,'V','U',m,z.data.data(),m,eigenvalues.data()),"dsyev");
        Real estimate=std::abs(beta*z(m-1,0));
        bool near=estimate<std::max(1e-12,o.local_tol*1e-3)||
            (j>=1&&estimate<o.local_tol&&std::abs(eigenvalues[0]-previous)<o.local_tol);
        if(m==width||beta<=1e-12||near){
            auto r=finish(z,m);
            if(m==width||beta<=1e-12||r.residual<std::max(1e-12,o.local_tol*1e-3)||
                (j>=1&&r.residual<o.local_tol&&std::abs(r.energy-previous)<o.local_tol))return r;
        }
        previous=eigenvalues[0];
        if(!(beta>0)||!std::isfinite(beta))throw std::runtime_error("invalid projected Krylov recurrence");
        auto next=basis.data()+size_t(m)*n;
        Real inv=1/beta;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1)
        for(int t=0;t<nt;++t){auto[b,k]=parts[t];for(size_t i=0;i<k;++i)next[b+i]*=inv;}
    }
    throw std::logic_error("fixed projected solver produced no result");
}
struct RowPanel {
    struct Part {int start,n,ld;fast::Buffer q;};
    int threads,width,coeff_stride;
    bool avx;
    std::vector<Part> parts;
    std::vector<Real> partial,coeff;
    RowPanel(int n,int m,int nt,bool use_avx):threads(std::max(1,std::min(nt,n/8+(n%8!=0)))),width(m),
        coeff_stride(int(fast::pad8(m))),avx(use_avx),partial(size_t(threads)*coeff_stride),coeff(m){
        int chunks=n/8+(n%8!=0);
        for(int t=0;t<threads;++t){
            int begin=int(std::min<int64_t>(n,8*(int64_t(chunks)*t/threads)));
            int end=int(std::min<int64_t>(n,8*(int64_t(chunks)*(t+1)/threads)));
            size_t padded=fast::pad8(size_t(end-begin));
            Part part{begin,end-begin,padded<=blas_vector_chunk?int(padded):end-begin,{}};
            part.q.resize(size_t(part.ld)*width);parts.push_back(std::move(part));
        }
    }
    void project(int j,const Real*current,Real*w){
        const int cols=j+1,nt=threads;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1)
        for(int t=0;t<nt;++t){
            auto& p=parts[t];auto q=p.q.data();
            if(current)std::copy_n(current+p.start,p.n,q+size_t(j)*p.ld);
            Real* out=partial.data()+size_t(t)*coeff_stride;
            if(avx)row_dots_all(q,p.ld,w+p.start,p.n,cols,out);
            else{
                int old=mkl_set_num_threads_local(1);
                cblas_dgemv(CblasColMajor,CblasTrans,p.n,cols,1,q,p.ld,w+p.start,1,0,out,1);
                mkl_set_num_threads_local(old);
            }
        }
        for(int k=0;k<cols;++k){
            Real s=0;for(int t=0;t<nt;++t)s+=partial[size_t(t)*coeff_stride+k];
            coeff[k]=s;
        }
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1)
        for(int t=0;t<nt;++t){
            auto& p=parts[t];
            if(avx)row_update<true>(p.q.data(),p.ld,w+p.start,p.n,cols,coeff.data());
            else{
                int old=mkl_set_num_threads_local(1);
                cblas_dgemv(CblasColMajor,CblasNoTrans,p.n,cols,-1,p.q.data(),p.ld,coeff.data(),1,1,w+p.start,1);
                mkl_set_num_threads_local(old);
            }
        }
    }
    void combine(int cols,const Real*c,Real*w){
        int nt=threads;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1)
        for(int t=0;t<nt;++t){
            auto&p=parts[t];
            if(avx)row_update<false>(p.q.data(),p.ld,w+p.start,p.n,cols,c);
            else{
                int old=mkl_set_num_threads_local(1);
                cblas_dgemv(CblasColMajor,CblasNoTrans,p.n,cols,1,p.q.data(),p.ld,c,1,0,w+p.start,1);
                mkl_set_num_threads_local(old);
            }
        }
    }
};
Real verify_row_projection(int n,int width,int threads,bool avx){
    RowPanel panel(n,width,threads,avx);
    std::mt19937_64 rng(73419);std::uniform_real_distribution<Real> random(-0.5,0.5);
    std::vector<Real>q(size_t(n)*width),zero(n),w(n),wanted(n),coeff(width),comb(n),expected(n);
    for(auto&v:q)v=random(rng);
    for(int j=0;j<width;++j){
        std::fill(zero.begin(),zero.end(),0);
        panel.project(j,q.data()+size_t(j)*n,zero.data());
    }
    for(auto&v:w)v=random(rng);
    wanted=w;
    for(int j=0;j<width;++j){
        long double s=0;for(int i=0;i<n;++i)s+=(long double)q[size_t(j)*n+i]*w[i];
        coeff[j]=Real(s);
    }
    for(int i=0;i<n;++i){
        long double s=w[i];for(int j=0;j<width;++j)s-=(long double)q[size_t(j)*n+i]*coeff[j];
        wanted[i]=Real(s);
    }
    panel.project(width-1,nullptr,w.data());
    Real storage_error=0,coeff_error=0;
    for(auto&p:panel.parts)for(int j=0;j<width;++j)for(int i=0;i<p.n;++i)
        storage_error=std::max(storage_error,std::abs(p.q.data()[size_t(j)*p.ld+i]-q[size_t(j)*n+p.start+i]));
    for(int j=0;j<width;++j)coeff_error=std::max(coeff_error,std::abs(panel.coeff[j]-coeff[j]));
    for(auto&v:coeff)v=random(rng);
    for(int i=0;i<n;++i){
        long double s=0;for(int j=0;j<width;++j)s+=(long double)q[size_t(j)*n+i]*coeff[j];
        expected[i]=Real(s);
    }
    panel.combine(width,coeff.data(),comb.data());
    axpy(-1,wanted,w);axpy(-1,expected,comb);
    Real a=norm(w)/std::max(1.0,norm(wanted)),b=norm(comb)/std::max(1.0,norm(expected));
    if(!(a<2e-13&&b<2e-13))std::cerr<<"projection detail n="<<n<<" cols="<<width<<" threads="<<threads<<" avx="<<avx
        <<" stored_basis_error="<<storage_error<<" coefficient_error="<<coeff_error<<" projection_error="<<a<<" combine_error="<<b<<"\n";
    if(!std::isfinite(a)||!std::isfinite(b))return std::numeric_limits<Real>::infinity();
    return std::max(a,b);
}
template<class Apply>
static Eigen lowest_row(std::vector<Real> start,const Options&o,Apply&&apply,Timing&timing,bool avx){
    normalize(start);
    int n=int(start.size()),width=std::min(n,o.krylov);
    RowPanel panel(n,width,blas_threads_for(o),avx);
    std::vector<Real> previous(n),q,w(n),hx(n);
    Eigen best;int count=0;
    while(count<o.max_matvec){
        q=std::move(start);
        std::vector<Real> diagonal,off;diagonal.reserve(width);off.reserve(width);
        for(int j=0;j<width&&count<o.max_matvec;++j){
            apply(q,w);++count;
            Real alpha=dot(q,w);diagonal.push_back(alpha);
            if(j)axpy(-off[j-1],previous,w);
            axpy(-alpha,q,w);
            auto t=Clock::now();
            Real before=norm(w);
            panel.project(j,q.data(),w.data());++timing.orthog_iterations;++timing.orthog_passes;
            timing.orthog_panel_bytes+=16ULL*n*(j+1);
            Real beta=norm(w);
            // In small local spaces, a second pass is inexpensive and
            // provides a conservative orthogonality check near breakdown.
            if(n<8192||beta<0.7071067811865476*before){
                panel.project(j,nullptr,w.data());++timing.orthog_passes;
                timing.orthog_panel_bytes+=16ULL*n*(j+1);beta=norm(w);
            }
            timing.orthogonalization+=elapsed(t);
            bool end=j+1==width||count>=o.max_matvec||beta<o.local_tol*0.1;
            if(end||((j+1)%4==0)){
                int m=j+1;auto eig=diagonal;auto e=off;e.resize(std::max(1,m-1));
                Mat z(m,m);lapack_ok(LAPACKE_dstev(LAPACK_COL_MAJOR,'V',m,eig.data(),e.data(),z.data.data(),m),"dstev");
                if(end||std::abs(beta*z(m-1,0))<=o.local_tol){
                    Eigen r;r.x.resize(n);panel.combine(m,z.data.data(),r.x.data());normalize(r.x);
                    apply(r.x,hx);++count;r.energy=dot(r.x,hx);axpy(-r.energy,r.x,hx);r.residual=norm(hx);
                    if(best.x.empty()||r.energy<best.energy-o.local_tol||
                        (std::abs(r.energy-best.energy)<=o.local_tol&&r.residual<best.residual))best=r;
                    if(r.residual<=o.local_tol)return r;
                    if(end){start=std::move(r.x);break;}
                }
            }
            if(beta==0||!std::isfinite(beta))throw std::runtime_error("invalid Lanczos recurrence");
            off.push_back(beta);scale(1/beta,w);
            std::swap(previous,q);std::swap(q,w);
        }
        if(start.empty()){
            if(best.x.empty())throw std::runtime_error("Lanczos produced no Ritz vector");
            start=best.x;
        }
    }
    return best;
}

struct SplitResult {Real weight=0,canonical=0;};
static Real canonical_error(const SiteTensor&A,const BlockSpace&space,bool left){
    Real error=0;
    for(int k=0;k<int(space.dims.size());++k){
        Mat g(space.dims[k],space.dims[k]);
        for(auto&b:A.blocks){
            if(left&&b.right==k)gemm(b.a,true,b.a,false,g,1,1);
            if(!left&&b.left==k)gemm(b.a,false,b.a,true,g,1,1);
        }
        for(int j=0;j<g.cols;++j)for(int i=0;i<g.rows;++i)
            if(!std::isfinite(g(i,j)))return std::numeric_limits<Real>::infinity();
            else error=std::max(error,std::abs(g(i,j)-(i==j?1.0:0.0)));
    }
    return error;
}
// Model the long tail of independent decompositions. Reserve a compact
// team for each of the few large matrices, then let its cores help with
// the remaining one-thread matrices once those factorizations finish.
template<class Work>
static std::array<int,3> run_factor_jobs(const std::vector<double>& cost,const std::vector<int>& size,
        int budget,int nt,int inner,bool adaptive,bool tiered,Work&& work){
    int count=int(cost.size()),width=1,big=0,middle=0;
    std::vector<int> order(count);std::iota(order.begin(),order.end(),0);
    if(adaptive&&inner==1&&budget>=4&&count>1){
        std::sort(order.begin(),order.end(),[&](int a,int b){return cost[a]>cost[b];});
        auto assign=[&](std::vector<double>& load,int begin){
            for(int j=begin;j<count;++j)*std::min_element(load.begin(),load.end())+=cost[order[j]];
            return *std::max_element(load.begin(),load.end());
        };
        std::vector<double> base(std::min(count,budget));
        double initial=assign(base,0),best=initial;
        for(int p:{2,4,8})if(p<=budget&&budget%p==0){
            int teams=budget/p;
            double speed=p==2?1.70:p==4?2.60:3.55;
            std::vector<double> leaders(teams);
            for(int k=1;k<=count&&size[order[k-1]]>=768;++k){
                *std::min_element(leaders.begin(),leaders.end())+=cost[order[k-1]]/speed;
                std::vector<double> load;
                load.reserve(budget);
                for(double v:leaders)for(int j=0;j<p;++j)load.push_back(v);
                double predicted=assign(load,k);
                if(predicted<best){best=predicted;width=p;big=middle=k;}
                if(tiered&&p>=4){
                    std::vector<double> medium;
                    for(double v:leaders)for(int j=0;j<p/2;++j)medium.push_back(v);
                    for(int j=k+1;j<=count&&size[order[j-1]]>=384;++j){
                        *std::min_element(medium.begin(),medium.end())+=cost[order[j-1]]/1.60;
                        load.clear();
                        for(double v:medium){load.push_back(v);load.push_back(v);}
                        predicted=assign(load,j);
                        if(predicted<best){best=predicted;width=p;big=k;middle=j;}
                    }
                }
            }
        }
        if(best>0.95*initial){width=1;big=middle=0;}
    }
    if(width==1){
        #pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1) proc_bind(spread)
        for(int j=0;j<count;++j)work(order[j],inner);
    }else{
        int teams=budget/width;
        std::atomic<int> next_large{0},next_medium{big},next_small{middle};
        #pragma omp parallel num_threads(teams) proc_bind(spread)
        {
            for(int j=next_large.fetch_add(1,std::memory_order_relaxed);j<big;j=next_large.fetch_add(1,std::memory_order_relaxed))
                work(order[j],width);
            if(middle>big){
                #pragma omp parallel num_threads(width/2) proc_bind(spread)
                {
                    for(int j=next_medium.fetch_add(1,std::memory_order_relaxed);j<middle;j=next_medium.fetch_add(1,std::memory_order_relaxed))
                        work(order[j],2);
                    #pragma omp parallel num_threads(2) proc_bind(close)
                    {
                        for(int j=next_small.fetch_add(1,std::memory_order_relaxed);j<count;j=next_small.fetch_add(1,std::memory_order_relaxed))
                            work(order[j],1);
                    }
                }
            }else{
                #pragma omp parallel num_threads(width) proc_bind(close)
                {
                    for(int j=next_small.fetch_add(1,std::memory_order_relaxed);j<count;j=next_small.fetch_add(1,std::memory_order_relaxed))
                        work(order[j],1);
                }
            }
        }
    }
    return {width,big,middle-big};
}
static SplitResult split(State&s,int i,const Layout&layout,ArrayView<const Real>x,bool forward,const Options&o,
                         Timing&timing,int sweep,std::ostream*trace){
    struct Segment {int offset,dim;};
    using Key=std::pair<int,int>;
    struct Group {
        int m=0,n=0,keep=0;
        std::map<Key,Segment> rows,cols;
        std::vector<const WaveBlock*> blocks;
        Mat U,VT,a,vectors,rho;
        std::vector<Real> singular;
        std::vector<Real> diagonal,off,tau,eigenvalues;
        bool gram=false,opposite=false,dc=false,vector_fallback=false;
        int partial_kind=0,factor_threads=1;
        Real kept_weight=0,tail_weight=0;
        double factor_seconds=0;
        std::exception_ptr error;
    };
    auto layout_timer=Clock::now();
    std::map<Q,Group> groups;
    for(auto&b:layout.blocks){
        Q mid=b.mid;
        auto&g=groups[mid];g.blocks.push_back(&b);
        Key row{b.p,b.l},col{b.q,b.r};
        if(!(g.rows.find(row)!=g.rows.end())){g.rows[row]={g.m,b.m};g.m+=b.m;}
        if(!(g.cols.find(col)!=g.cols.end())){g.cols[col]={g.n,b.n};g.n+=b.n;}
    }
    struct Candidate{Real value;Group*group;int k;int order;};
    std::vector<Candidate> values;
    std::vector<Group*> jobs;
    for(auto&[q,g]:groups)jobs.push_back(&g);
    bool outer=o.svd!="serial";
    bool accurate_partial=o.svd=="auto-mrrr"||o.svd=="auto-partial"||o.svd=="auto-inverse"||o.svd=="auto-twist";
    bool accurate=o.svd=="auto"||o.svd=="auto-classic"||o.svd=="auto-dc"||o.svd=="auto-min"||o.svd=="auto-dc-min"||accurate_partial;
    bool gram_mode=accurate||o.svd=="gram"||o.svd=="gram-all"||o.svd=="gram-range"||o.svd=="gram-partial"||o.svd=="gram-mrrr";
    int partial_kind=(o.svd=="gram-mrrr"||o.svd=="auto-mrrr")?1:
        (o.svd=="gram-partial"||o.svd=="auto-partial")?2:o.svd=="auto-inverse"?3:o.svd=="auto-twist"?4:0;
    bool force_dc=o.svd=="auto-dc"||o.svd=="auto-dc-min";
    bool use_min=o.svd=="auto-min"||o.svd=="auto-dc-min";
    int budget=o.svd_threads?o.svd_threads:o.threads;
    int inner=outer?std::min(budget,o.svd_inner_threads):1;
    int nt=outer?std::min(int(jobs.size()),std::max(1,budget/inner)):1;
    int back_inner=outer?std::min(budget,o.svd_back_threads?o.svd_back_threads:inner):1;
    if((o.svd=="auto"||accurate_partial)&&!o.svd_back_threads&&inner==1&&budget>=8){
        int largest=0;for(auto g:jobs)largest=std::max(largest,forward?g->m:g->n);
        if(largest>=384&&budget>=16)back_inner=4;
        else if(largest>=768)back_inner=2;
    }
    int back_nt=outer?std::min(int(jobs.size()),std::max(1,budget/back_inner)):1;
    if(accurate&&!o.svd_threads){
        uint64_t work=0;
        for(auto g:jobs)work+=uint64_t(g->m)*g->n*std::min(g->m,g->n);
        if(work<131072&&jobs.size()<=4)nt=back_nt=1;
    }
    if(outer)std::sort(jobs.begin(),jobs.end(),[](auto a,auto b){
        return uint64_t(a->m)*a->n*std::min(a->m,a->n)>uint64_t(b->m)*b->n*std::min(b->m,b->n);
    });
    timing.svd_layout+=elapsed(layout_timer);
    auto direct_svd=[&](Group&g,Mat&a){
        int k=std::min(g.m,g.n);
        g.U=Mat(g.m,k);g.VT=Mat(k,g.n);
        lapack_ok(LAPACKE_dgesdd(LAPACK_COL_MAJOR,'S',g.m,g.n,a.data.data(),g.m,g.singular.data(),
            g.U.data.data(),g.U.rows,g.VT.data.data(),g.VT.rows),"dgesdd");
    };
    auto factor_timer=Clock::now();
    std::vector<double> factor_cost;
    std::vector<int> factor_size;
    bool adaptive=(o.svd_schedule=="adaptive"||o.svd_schedule=="tiered"||o.svd_schedule=="adaptive-both"||
        (o.svd_schedule=="auto"&&reduced_spin(s.H.sector.mode)))&&outer;
    if(adaptive)for(auto g:jobs){
        int side=forward?g->m:g->n,other=forward?g->n:g->m;
        if(use_min&&side>other)std::swap(side,other);
        factor_size.push_back(side);
        factor_cost.push_back(double(side)*side*(side+0.5*other));
    }else factor_cost.resize(jobs.size());
    auto factor_schedule=run_factor_jobs(factor_cost,factor_size,budget,nt,inner,adaptive,o.svd_schedule=="tiered",[&](int job,int factor_threads){
        auto&g=*jobs[job];
        auto t=Clock::now();g.factor_threads=factor_threads;
        int old=outer?mkl_set_num_threads_local(factor_threads):0;
        try{
            Mat a(g.m,g.n);
            for(auto b:g.blocks){
                int row=g.rows.at({b->p,b->l}).offset,col=g.cols.at({b->q,b->r}).offset;
                for(int j=0;j<b->n;++j)
                    std::copy_n(x.data()+b->offset+size_t(j)*b->m,b->m,a.data.data()+size_t(j+col)*g.m+row);
            }
            int k=std::min(g.m,g.n);
            g.singular.resize(k);
            int side=forward?g.m:g.n,other=forward?g.n:g.m;
            g.opposite=use_min&&side>other;
            if(g.opposite)std::swap(side,other);
            bool density_left=forward!=g.opposite;
            bool use_dc=force_dc||(o.svd=="auto"&&side>=64);
            g.partial_kind=partial_kind&&(!accurate_partial||side>=256)?partial_kind:0;
            // Diagonalize the density matrix on the side that must become
            // canonical. Reconstruct the other factor as a matrix product,
            // without division by small singular values.
            if(gram_mode&&(o.svd=="gram-all"||(k>=o.svd_gram_min&&side<=2*other))){
                Mat rho(side,side);
                cblas_dsyrk(CblasColMajor,CblasLower,density_left?CblasNoTrans:CblasTrans,
                    side,other,1,a.data.data(),a.rows,0,rho.data.data(),rho.rows);
                std::vector<Real> eigenvalues(side);
                int info=0,found=k;
                if(g.partial_kind||use_dc){
                    g.diagonal.resize(side);
                    g.off.resize(side);
                    g.tau.resize(std::max(1,side-1));
                    info=LAPACKE_dsytrd(LAPACK_COL_MAJOR,'L',side,rho.data.data(),side,
                        g.diagonal.data(),g.off.data(),g.tau.data());
                    if(!info&&use_dc){
                        g.vectors=Mat(side,side);
                        info=LAPACKE_dstedc(LAPACK_COL_MAJOR,'I',side,g.diagonal.data(),g.off.data(),g.vectors.data.data(),side);
                        eigenvalues=g.diagonal;
                        g.dc=info==0;
                    }else if(!info){
                        eigenvalues=g.diagonal;
                        auto e=g.off;
                        info=LAPACKE_dsterf(side,eigenvalues.data(),e.data());
                    }
                    g.rho=std::move(rho);
                    found=side;
                }else if(o.svd=="gram-range"){
                    g.vectors=Mat(side,k);
                    std::vector<int> support(2*side);
                    info=LAPACKE_dsyevr(LAPACK_COL_MAJOR,'V','I','L',side,rho.data.data(),side,
                        0,0,side-k+1,side,0,&found,eigenvalues.data(),g.vectors.data.data(),side,support.data());
                }else{
                    info=LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','L',side,rho.data.data(),side,eigenvalues.data());
                    g.vectors=std::move(rho);
                    found=side;
                }
                if(info==0&&found>=k){
                    g.gram=true;
                    for(int j=0;j<k;++j)g.singular[j]=std::sqrt(std::max(Real(0),eigenvalues[found-1-j]));
                    g.a=std::move(a);
                    if(g.partial_kind==4)g.eigenvalues=std::move(eigenvalues);
                }else g.vectors=Mat();
            }
            if(!g.gram){
                direct_svd(g,a);
            }
        }catch(...){g.error=std::current_exception();}
        if(outer)mkl_set_num_threads_local(old);
        g.factor_seconds=elapsed(t);
    });
    if(factor_schedule[0]>1){
        ++timing.svd_adaptive_updates;
        timing.svd_big_jobs+=factor_schedule[1];
        timing.svd_medium_jobs+=factor_schedule[2];
    }
    timing.svd_factor+=elapsed(factor_timer);
    for(auto&[q,g]:groups){
        if(g.error)std::rethrow_exception(g.error);
        ++timing.svd_groups;
    }
    int keep=0;
    Real retained=0,discarded=0;
    auto select=[&]{
        values.clear();discarded=0;
        int order=0;
        for(auto&[q,g]:groups){
            g.keep=0;g.kept_weight=0;g.tail_weight=0;
            for(int j=0;j<int(g.singular.size());++j)values.push_back({g.singular[j],&g,j,order});
            ++order;
        }
        std::sort(values.begin(),values.end(),[](auto a,auto b){
            if(a.value!=b.value)return a.value>b.value;
            return std::tie(a.order,a.k)<std::tie(b.order,b.k);
        });
        keep=std::min(o.cap,int(values.size()));
        if(o.truncation_cutoff>0){
            long double total=0,tail=0;
            for(auto v:values)total+=(long double)v.value*v.value;
            for(int j=keep;j<int(values.size());++j)tail+=(long double)values[j].value*values[j].value;
            long double bound=total*o.truncation_cutoff;
            while(keep>1&&tail+(long double)values[keep-1].value*values[keep-1].value<=bound){--keep;tail+=(long double)values[keep].value*values[keep].value;}
        }
        for(int k=0;k<int(values.size());++k){
            auto v=values[k];
            if(k<keep){++v.group->keep;v.group->kept_weight+=v.value*v.value;}
            else v.group->tail_weight+=v.value*v.value;
        }
    };
    select();
    // A reduced density matrix squares the singular spectrum. If the
    // truncation boundary is at its numerical resolution, use a direct
    // SVD in the affected sectors and repeat the global rank selection.
    while(accurate&&keep<int(values.size())){
        Real cutoff2=values[keep-1].value*values[keep-1].value;
        std::vector<Group*> fallback;
        for(auto g:jobs)if(g->gram&&g->keep<int(g->singular.size())){
            Real largest=g->singular.front();
            Real resolution=64*std::numeric_limits<Real>::epsilon()*largest*largest;
            if(cutoff2<=resolution)fallback.push_back(g);
        }
        if(fallback.empty())break;
        auto retry_timer=Clock::now();
        #pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1) proc_bind(spread)
        for(int j=0;j<int(fallback.size());++j){
            auto& g=*fallback[j];
            int old=mkl_set_num_threads_local(inner);
            try{
                direct_svd(g,g.a);
                g.gram=false;g.a=Mat();g.vectors=Mat();
            }catch(...){g.error=std::current_exception();}
            mkl_set_num_threads_local(old);
        }
        for(auto g:fallback)if(g->error)std::rethrow_exception(g->error);
        timing.svd_factor+=elapsed(retry_timer);
        timing.svd_fallback_groups+=fallback.size();
        select();
    }
    for(auto g:jobs)if(g->gram)++timing.svd_gram_groups;
    auto back_timer=Clock::now();
    if(gram_mode){
        bool adaptive_back=o.svd_schedule=="adaptive-both"&&!o.svd_back_threads&&outer;
        std::vector<double> back_cost(jobs.size());
        std::vector<int> back_size(jobs.size());
        if(adaptive_back)for(size_t j=0;j<jobs.size();++j){
            auto g=jobs[j];int side=(forward!=g->opposite)?g->m:g->n;
            back_size[j]=side;
            back_cost[j]=g->gram?double(g->keep)*(double(side)*side+double(g->m)*g->n):0;
        }
        auto back_schedule=run_factor_jobs(back_cost,back_size,budget,
            adaptive_back?std::min(budget,int(jobs.size())):back_nt,adaptive_back?1:back_inner,adaptive_back,false,
            [&](int job,int back_threads){
            auto&g=*jobs[job];
            if(!g.gram)return;
            int old=mkl_set_num_threads_local(back_threads);
            try{
                if(!g.keep){
                    if(accurate)g.tail_weight=dot(g.a.data,g.a.data);
                    mkl_set_num_threads_local(old);
                    return;
                }
                int k=g.keep;
                if(g.partial_kind){
                    int side=(forward!=g.opposite)?g.m:g.n,found=0;
                    g.vectors=Mat(side,k);
                    std::vector<Real> eigenvalues(side);
                    // LAPACK drivers share this workspace; inverse iteration
                    // uses an IFAIL array of length N, even for a selected range.
                    std::vector<int> support(2*side);
                    auto diagonal=g.diagonal,off=g.off;
                    int info=0;
                    if(g.partial_kind==1){
                        lapack_logical tryrac=1;
                        info=LAPACKE_dstemr(LAPACK_COL_MAJOR,'V','I',side,diagonal.data(),off.data(),
                            0,0,side-k+1,side,&found,eigenvalues.data(),g.vectors.data.data(),side,k,support.data(),&tryrac);
                    }else if(g.partial_kind==2){
                        info=LAPACKE_dstevr(LAPACK_COL_MAJOR,'V','I',side,diagonal.data(),off.data(),
                            0,0,side-k+1,side,0,&found,eigenvalues.data(),g.vectors.data.data(),side,support.data());
                    }else if(g.partial_kind==3){
                        info=LAPACKE_dstevx(LAPACK_COL_MAJOR,'V','I',side,diagonal.data(),off.data(),
                            0,0,side-k+1,side,0,&found,eigenvalues.data(),g.vectors.data.data(),side,support.data());
                    }else{
                        std::copy_n(g.eigenvalues.end()-k,k,eigenvalues.begin());found=k;
                        if(!tridiagonal::twisted_vectors(g.diagonal,g.off,{eigenvalues.data(),size_t(k)},g.vectors,back_threads))
                            info=-1;
                    }
                    bool fallback=info||found!=k;
                    if(!fallback&&accurate){
                        Mat check(k,k);
                        auto orthogonality=[&]{
                            cblas_dsyrk(CblasColMajor,CblasLower,CblasTrans,k,side,1,g.vectors.data.data(),side,0,check.data.data(),k);
                            Real error=0;
                            for(int j=0;j<k;++j)for(int l=j;l<k;++l)
                                error=std::max(error,std::abs(check(l,j)-(l==j?1.0:0.0)));
                            return error;
                        };
                        Real error=orthogonality(),residual=0,scale=0;
                        if(g.partial_kind==4&&error>=2e-11&&error<0.05&&
                           !LAPACKE_dpotrf(LAPACK_COL_MAJOR,'L',k,check.data.data(),k)){
                            cblas_dtrsm(CblasColMajor,CblasRight,CblasLower,CblasTrans,CblasNonUnit,
                                side,k,1,check.data.data(),k,g.vectors.data.data(),side);
                            error=orthogonality();
                        }
                        for(int j=0;j<k;++j){
                            scale=std::max(scale,std::abs(eigenvalues[j]));
                            for(int l=0;l<side;++l){
                                Real v=(g.diagonal[l]-eigenvalues[j])*g.vectors(l,j);
                                if(l)v+=g.off[l-1]*g.vectors(l-1,j);
                                if(l+1<side)v+=g.off[l]*g.vectors(l+1,j);
                                residual=std::max(residual,std::abs(v));
                            }
                        }
                        fallback=!(error<2e-11&&residual<=2e-11*scale);
                    }
                    if(fallback){
                        g.vector_fallback=true;
                        diagonal=g.diagonal;off=g.off;
                        g.vectors=Mat(side,side);
                        lapack_ok(LAPACKE_dstedc(LAPACK_COL_MAJOR,'I',side,diagonal.data(),off.data(),g.vectors.data.data(),side),"partial fallback dstedc");
                    }
                    lapack_ok(LAPACKE_dormtr(LAPACK_COL_MAJOR,'L','L','N',side,k,g.rho.data.data(),side,
                        g.tau.data(),g.vectors.data.data()+size_t(g.vectors.cols-k)*side,side),"dormtr");
                }
                if(g.dc){
                    int side=g.vectors.rows;
                    Real* selected=g.vectors.data.data()+size_t(side-k)*side;
                    lapack_ok(LAPACKE_dormtr(LAPACK_COL_MAJOR,'L','L','N',side,k,g.rho.data.data(),side,
                        g.tau.data(),selected,side),"dormtr-dc");
                }
                g.U=Mat(g.m,k);g.VT=Mat(k,g.n);
                if(g.opposite){
                    int side=g.vectors.rows;
                    const Real* selected=g.vectors.data.data()+size_t(g.vectors.cols-k)*side;
                    Mat right_canonical;
                    Mat& canonical=forward?g.U:right_canonical;
                    if(!forward)right_canonical=Mat(g.n,k);
                    cblas_dgemm(CblasColMajor,forward?CblasNoTrans:CblasTrans,CblasNoTrans,
                        canonical.rows,k,side,1,g.a.data.data(),g.a.rows,selected,side,0,canonical.data.data(),canonical.rows);
                    std::vector<Real> tau(k);
                    lapack_ok(LAPACKE_dgeqrf(LAPACK_COL_MAJOR,canonical.rows,k,canonical.data.data(),canonical.rows,tau.data()),"opposite-qr");
                    lapack_ok(LAPACKE_dorgqr(LAPACK_COL_MAJOR,canonical.rows,k,k,canonical.data.data(),canonical.rows,tau.data()),"opposite-orgqr");
                    if(forward){
                        gemm(g.U,true,g.a,false,g.VT);
                        g.kept_weight=dot(g.VT.data,g.VT.data);
                    }else{
                        for(int j=0;j<g.n;++j)for(int r=0;r<k;++r)g.VT(r,j)=canonical(j,r);
                        gemm(g.a,false,canonical,false,g.U);
                        g.kept_weight=dot(g.U.data,g.U.data);
                    }
                }else if(forward){
                    for(int j=0;j<k;++j)std::copy_n(g.vectors.data.data()+size_t(g.vectors.cols-1-j)*g.m,g.m,g.U.data.data()+size_t(j)*g.m);
                    gemm(g.U,true,g.a,false,g.VT);
                    g.kept_weight=dot(g.VT.data,g.VT.data);
                }else{
                    for(int j=0;j<g.n;++j)for(int r=0;r<k;++r)
                        g.VT(r,j)=g.vectors(j,g.vectors.cols-1-r);
                    gemm(g.a,false,g.VT,true,g.U);
                    g.kept_weight=dot(g.U.data,g.U.data);
                }
                if(accurate&&k<int(g.singular.size())){
                    // For a tiny discarded spectrum, measure the norm of
                    // the actual projection residual rather than subtract
                    // nearly equal norms or rely on squared eigenvalues.
                    if(g.tail_weight<=1e-9*(g.kept_weight+g.tail_weight)){
                        gemm(g.U,false,g.VT,false,g.a,-1,1);
                        g.tail_weight=dot(g.a.data,g.a.data);
                    }
                }
            }catch(...){g.error=std::current_exception();}
            mkl_set_num_threads_local(old);
        });
        if(back_schedule[0]>1)++timing.svd_adaptive_back_updates;
    }
    timing.svd_backtransform+=elapsed(back_timer);
    for(auto&[q,g]:groups){
        if(g.error)std::rethrow_exception(g.error);
        timing.svd_eigenvector_fallback_groups+=g.vector_fallback;
        retained+=g.kept_weight;
        discarded+=g.tail_weight;
        if(trace)*trace<<sweep<<','<<i<<','<<(forward?1:2)<<','<<g.m<<','<<g.n<<','<<g.keep<<','<<g.gram<<','<<g.factor_seconds<<','<<g.factor_threads<<'\n';
    }
    if(!(retained>0))throw std::runtime_error("zero norm after truncation");
    Real invnorm=1/std::sqrt(retained);
    SiteTensor left,right;
    BlockSpace mid;
    for(auto&[q,g]:groups)if(g.keep){
        int l=int(mid.labels.size());mid.labels.push_back(q);mid.dims.push_back(g.keep);
        for(auto&[key,seg]:g.rows){
            Mat a(seg.dim,g.keep);
            for(int j=0;j<g.keep;++j)for(int k=0;k<seg.dim;++k)
                a(k,j)=g.U(seg.offset+k,j)*(forward?1:(g.gram?invnorm:g.singular[j]*invnorm));
            left.blocks.push_back({key.first,key.second,l,std::move(a)});
        }
        for(auto&[key,seg]:g.cols){
            Mat a(g.keep,seg.dim);
            for(int j=0;j<seg.dim;++j)for(int k=0;k<g.keep;++k)
                a(k,j)=g.VT(k,seg.offset+j)*(forward?(g.gram?invnorm:g.singular[k]*invnorm):1);
            right.blocks.push_back({key.first,l,key.second,std::move(a)});
        }
    }
    left.index(layout.d,layout.nl,int(mid.dims.size()));
    right.index(layout.d,int(mid.dims.size()),layout.nr);
    SplitResult result{discarded/(retained+discarded),0};
    if(o.diagnostics)result.canonical=canonical_error(forward?left:right,mid,forward);
    s.bonds[i+1]=std::move(mid);s.sites[i]=std::move(left);s.sites[i+1]=std::move(right);
    return result;
}

template<class T>static void put(std::ofstream&out,const T&v){out.write(reinterpret_cast<const char*>(&v),sizeof(T));}
template<class T>static T get(std::ifstream&in){T v{};in.read(reinterpret_cast<char*>(&v),sizeof(T));if(!in)throw std::runtime_error("truncated capture");return v;}
static void put_vector(std::ofstream&out,ArrayView<const Real>x){out.write(reinterpret_cast<const char*>(x.data()),std::streamsize(x.size_bytes()));}
static void get_vector(std::ifstream&in,ArrayView<Real>x){in.read(reinterpret_cast<char*>(x.data()),std::streamsize(x.size_bytes()));if(!in)throw std::runtime_error("truncated capture");}
static uint32_t mps_version(const Compiled&h){
    switch(h.sector.mode){
        case Mode::ChargeSz:return 1;
        case Mode::SpinSz:return 2;
        case Mode::ChargeSpinSU2:return 3;
        case Mode::SpinSU2:return 4;
        case Mode::Charge:return 5;
    }
    throw std::invalid_argument("unsupported MPS symmetry");
}
// Reuse the exchange payload in restart files without changing versions 1-4.
static void write_mps(std::ofstream&out,const State&s){
    put(out,uint64_t(0x3153504d464941ULL));put(out,mps_version(s.H));
    put(out,int32_t(s.sites.size()));put(out,int32_t(s.H.sector.target.n));put(out,int32_t(s.H.sector.target.z));
    for(auto& space:s.bonds){
        put(out,int32_t(space.labels.size()));
        for(size_t j=0;j<space.labels.size();++j){
            put(out,int32_t(space.labels[j].n));put(out,int32_t(space.labels[j].z));put(out,int32_t(space.dims[j]));
        }
    }
    for(auto& site:s.sites){
        put(out,int32_t(site.blocks.size()));
        for(auto& block:site.blocks){
            put(out,int32_t(block.p));put(out,int32_t(block.left));put(out,int32_t(block.right));
            put_vector(out,block.a.data);
        }
    }
}
static void save_mps(const std::string&path,const State&s){
    const auto temp=path+".tmp";
    std::ofstream out(temp,std::ios::binary);
    if(!out)throw std::runtime_error("cannot write MPS: "+temp);
    write_mps(out,s);
    out.close();
    if(!out)throw std::runtime_error("failed MPS export: "+temp);
    std::filesystem::rename(temp,path);
}
static void save_expanded_singlet(const std::string& path,const State& s){
    if(!reduced_spin(s.H.sector.mode)||s.H.sector.target.z!=0)
        throw std::invalid_argument("expanded Abelian checkpoint requires an SU(2) singlet");
    Mode mode=s.H.sites.kind==SiteKind::Electron?Mode::ChargeSz:Mode::SpinSz;
    State expanded{Compiled{s.H.sites,{mode,s.H.sector.target},physical_charges(s.H.sites.kind,mode)},
        std::vector<BlockSpace>(s.bonds.size()),std::vector<SiteTensor>(s.sites.size())};
    struct Slice {int block,offset;};
    std::vector<std::vector<std::vector<Slice>>> slices(s.bonds.size());
    for(size_t i=0;i<s.bonds.size();++i){
        const auto& src=s.bonds[i];auto& dest=expanded.bonds[i];
        std::map<Q,int> dims;
        for(size_t j=0;j<src.labels.size();++j){
            auto q=src.labels[j];slices[i].emplace_back(q.z+1);
            for(int m=-q.z;m<=q.z;m+=2)dims[{q.n,m}]+=src.dims[j];
        }
        for(auto [q,d]:dims){dest.labels.push_back(q);dest.dims.push_back(d);}
        std::vector<int> offsets(dest.dims.size());
        for(size_t j=0;j<src.labels.size();++j){
            auto q=src.labels[j];
            for(int m=-q.z;m<=q.z;m+=2){
                int k=dest.find({q.n,m});slices[i][j][(m+q.z)/2]={k,offsets[k]};
                offsets[k]+=src.dims[j];
            }
        }
    }
    su2::ClebschGordan cg;
    for(size_t i=0;i<s.sites.size();++i){
        auto& dst=expanded.sites[i];
        std::map<std::tuple<int,int,int>,int> ids;
        for(const auto& block:s.sites[i].blocks){
            int jl=s.bonds[i].labels[block.left].z,jr=s.bonds[i+1].labels[block.right].z,jp=s.H.physical[block.p].z;
            Real gauge=std::sqrt(Real(jl+1)/(jr+1));
            const auto& table=cg.table(jl,jp,jr);
            for(int ml=-jl;ml<=jl;ml+=2)for(int mp=-jp;mp<=jp;mp+=2){
                Real w=gauge*Real(table.at(ml,mp));if(w==0)continue;
                int p=su2::magnetic_index(s.H.sites.kind,block.p,mp);
                auto l=slices[i][block.left][(ml+jl)/2],r=slices[i+1][block.right][(ml+mp+jr)/2];
                auto [it,added]=ids.emplace(std::tuple(p,l.block,r.block),int(dst.blocks.size()));
                if(added)dst.blocks.push_back({p,l.block,r.block,Mat(expanded.bonds[i].dims[l.block],expanded.bonds[i+1].dims[r.block])});
                auto& a=dst.blocks[it->second].a;
                for(int col=0;col<block.a.cols;++col)for(int row=0;row<block.a.rows;++row)
                    a(l.offset+row,r.offset+col)=w*block.a(row,col);
            }
        }
        dst.index(int(expanded.H.physical.size()),int(expanded.bonds[i].dims.size()),int(expanded.bonds[i+1].dims.size()));
    }
    save_mps(path,expanded);
}
static State read_mps(std::ifstream&in,Compiled h,int cap,int center,Real& canonical){
    bool reduced=reduced_spin(h.sector.mode);
    if(get<uint64_t>(in)!=0x3153504d464941ULL||get<uint32_t>(in)!=mps_version(h))
        throw std::runtime_error("incompatible MPS format");
    int L=get<int32_t>(in),n=get<int32_t>(in),z=get<int32_t>(in);
    if(L!=h.sites.count||Q{n,z}!=h.sector.target)throw std::runtime_error("MPS lattice or sector mismatch");
    if(center<0||center>=L)throw std::runtime_error("invalid MPS orthogonality center");
    State s{std::move(h),std::vector<BlockSpace>(L+1),std::vector<SiteTensor>(L)};
    for(auto& space:s.bonds){
        int count=get<int32_t>(in);
        if(count<1||count>cap)throw std::runtime_error("invalid MPS sector count");
        int dimension=0;
        for(int j=0;j<count;++j){
            Q label{get<int32_t>(in),get<int32_t>(in)};
            int dim=get<int32_t>(in);
            if(dim<1||dim>cap-dimension||(reduced&&label.z<0)|| (j&&!(space.labels.back()<label)))
                throw std::runtime_error("invalid MPS sector dimension or order");
            space.labels.push_back(label);space.dims.push_back(dim);dimension+=dim;
        }
    }
    if(s.bonds.front().dimension()!=1||s.bonds.front().labels.front()!=Q{}||
        s.bonds.back().dimension()!=1||s.bonds.back().labels.front()!=s.H.sector.target)
        throw std::runtime_error("invalid MPS boundary");
    int d=int(s.H.physical.size());
    for(int i=0;i<L;++i){
        auto& A=s.sites[i];auto& l=s.bonds[i];auto& r=s.bonds[i+1];
        int count=get<int32_t>(in);
        if(count<1||size_t(count)>size_t(d)*l.labels.size()*(reduced?2:1))throw std::runtime_error("invalid MPS block count");
        std::set<std::tuple<int,int,int>> used;
        for(int b=0;b<count;++b){
            int p=get<int32_t>(in),li=get<int32_t>(in),ri=get<int32_t>(in);
            if(p<0||p>=d||li<0||size_t(li)>=l.labels.size()||ri<0||size_t(ri)>=r.labels.size()||
                (reduced?!su2::fuses(l.labels[li],s.H.physical[p],r.labels[ri]):l.labels[li]+s.H.physical[p]!=r.labels[ri])||!used.emplace(p,li,ri).second)
                throw std::runtime_error("invalid MPS block label");
            Mat a(l.dims[li],r.dims[ri]);get_vector(in,a.data);
            if(!std::all_of(a.data.begin(),a.data.end(),[](Real v){return std::isfinite(v);}))
                throw std::runtime_error("nonfinite MPS coefficient");
            A.blocks.push_back({p,li,ri,std::move(a)});
        }
        A.index(d,int(l.labels.size()),int(r.labels.size()));
    }
    if(in.peek()!=EOF)throw std::runtime_error("unexpected trailing MPS data");
    Real n2=0;
    canonical=0;
    for(auto& b:s.sites[center].blocks)n2+=dot(b.a.data,b.a.data);
    for(int i=0;i<center;++i)canonical=std::max(canonical,canonical_error(s.sites[i],s.bonds[i+1],true));
    for(int i=center+1;i<L;++i)canonical=std::max(canonical,canonical_error(s.sites[i],s.bonds[i],false));
    if(!std::isfinite(n2)||std::abs(n2-1)>1e-8||canonical>1e-8)throw std::runtime_error("imported MPS is not normalized and canonical at the recorded center");
    return s;
}
static State load_mps(Compiled h,const Options&o,Real& canonical){
    std::ifstream in(o.import_mps,std::ios::binary);
    if(!in)throw std::runtime_error("cannot open MPS: "+o.import_mps);
    return read_mps(in,std::move(h),o.cap,0,canonical);
}
template<class LayoutType> static void save_capture(const std::string&path,Plan&plan,const LayoutType&layout,ArrayView<const Real>x){
    if(plan.n>blas_vector_chunk)throw std::runtime_error("capture format version 1 cannot store this local vector length");
    std::ofstream out(path,std::ios::binary);
    if(!out)throw std::runtime_error("cannot write capture: "+path);
    put(out,uint64_t(0x314d524447464941ULL));put(out,uint32_t(1));put(out,int32_t(plan.n));
    put(out,uint64_t(layout.blocks.size()));
    for(auto b:layout.blocks){
        put(out,int32_t(b.p));put(out,int32_t(b.q));put(out,int32_t(b.l));put(out,int32_t(b.r));
        put(out,int32_t(b.m));put(out,int32_t(b.n));put(out,uint64_t(b.offset));
    }
    std::map<const Mat*,int> ids;
    std::vector<const Mat*> mats;
    for(auto op:plan.ops)for(auto p:{op.L,op.R})if(!(ids.find(p)!=ids.end())){ids[p]=int(mats.size());mats.push_back(p);}
    put(out,uint64_t(mats.size()));
    for(auto m:mats){put(out,int32_t(m->rows));put(out,int32_t(m->cols));put_vector(out,m->data);}
    put(out,uint64_t(plan.ops.size()));
    for(auto op:plan.ops){put(out,int32_t(ids.at(op.L)));put(out,int32_t(ids.at(op.R)));
        put(out,uint64_t(op.x));put(out,uint64_t(op.y));put(out,op.alpha);}
    std::vector<Real> y(plan.n);plan.apply_raw(x,y);
    put_vector(out,x);put_vector(out,y);
    if(!out)throw std::runtime_error("capture write failed");
}
static Real relative_error(ArrayView<const Real>a,ArrayView<const Real>b){
    std::vector<Real>d(a.begin(),a.end());axpy(-1,b,d);Real error=norm(d),reference=norm(b);
    if(!std::isfinite(error)||!std::isfinite(reference))return std::numeric_limits<Real>::infinity();
    return error/std::max(1.0,reference);
}
ReplayResult replay(const std::filesystem::path&path,int repetitions,int threads,const std::string&execution,int cutoff,size_t tile_bytes,const std::string& gemm,int cache_ratio,bool blas_reference){
    bool replica=execution=="sector-fused-replica"||execution=="sector-fused-replica-backward";
    bool sector=replica||execution=="sector-fused"||execution=="sector-fused-backward";
    if(repetitions<1||threads<1||(!sector&&!fast::FastPlan::valid(execution))||cutoff<0||!tile_bytes||(gemm!="direct"&&gemm!="packed"&&gemm!="packed-all"))throw std::invalid_argument("invalid replay options");
    mkl_set_dynamic(0);mkl_set_num_threads(execution=="B"?threads:1);omp_set_dynamic(0);
    std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("cannot open capture");
    if(get<uint64_t>(in)!=0x314d524447464941ULL||get<uint32_t>(in)!=1)throw std::runtime_error("invalid capture format");
    Plan plan;int captured_n=get<int32_t>(in);
    if(captured_n<1)throw std::runtime_error("invalid capture vector length");
    plan.n=size_t(captured_n);
    auto blocks=get<uint64_t>(in);
    std::vector<WaveBlock> raw;raw.reserve(blocks);
    for(uint64_t j=0;j<blocks;++j){WaveBlock b{};b.p=get<int32_t>(in);b.q=get<int32_t>(in);b.l=get<int32_t>(in);b.r=get<int32_t>(in);
        b.m=get<int32_t>(in);b.n=get<int32_t>(in);b.offset=get<uint64_t>(in);raw.push_back(b);}
    auto num=get<uint64_t>(in);
    std::vector<Mat> mats;mats.reserve(num);
    for(uint64_t j=0;j<num;++j){
        int m=get<int32_t>(in),n=get<int32_t>(in);if(m<1||n<1)throw std::runtime_error("invalid capture matrix");
        mats.emplace_back(m,n);get_vector(in,mats.back().data);
    }
    auto ops=get<uint64_t>(in);
    for(uint64_t j=0;j<ops;++j){
        int a=get<int32_t>(in),b=get<int32_t>(in);auto x=get<uint64_t>(in),y=get<uint64_t>(in);Real alpha=get<Real>(in);
        auto&l=mats.at(a);auto&r=mats.at(b);
        if(x+size_t(l.cols)*r.cols>size_t(plan.n)||y+size_t(l.rows)*r.rows>size_t(plan.n))throw std::runtime_error("invalid capture offset");
        plan.append(l,r,x,y,alpha);
    }
    auto plan_time=Clock::now();
    if(sector)plan.ready_sector(raw,execution=="sector-fused"||execution=="sector-fused-replica",threads,cache_ratio,true,false,nullptr,nullptr,replica);
    else plan.ready(execution,threads,cutoff,1,tile_bytes,true,true,false,gemm=="packed-all"?2:gemm=="packed"?1:0,16,nullptr,cache_ratio);
    double plan_seconds=elapsed(plan_time);
    std::vector<Real>x(plan.n),recorded(plan.n),y(plan.n);get_vector(in,x);get_vector(in,recorded);
    Plan direct;
    if(blas_reference){direct.n=plan.n;direct.ops=plan.ops;direct.scratch.resize(plan.max_scratch);}
    auto reference=[&](ArrayView<const Real> input){
        if(!blas_reference)return plan.reference(input);
        std::vector<Real> output(plan.n);
        int prior=mkl_set_num_threads_local(threads);
        direct.apply(input,output);
        mkl_set_num_threads_local(prior);
        return output;
    };
    plan.apply_raw(x,y);
    Real recorded_error=relative_error(y,recorded);
    Real scalar_error=relative_error(y,reference(x));
    std::mt19937_64 rng(12345);std::normal_distribution<Real> random;
    for(auto&v:x)v=random(rng);
    normalize(x);plan.apply_raw(x,y);Real random_error=relative_error(y,reference(x));
    if(!(recorded_error<=2e-11&&scalar_error<=2e-11&&random_error<=2e-11))throw std::runtime_error("replay mismatch");
    if(sector)x=plan.sector_plan->layout.convert(x,true,threads);
    // Warm up the exact timed path, including any worker team.
    for(int j=0;j<3;++j)plan.apply(x,y);
    auto t=Clock::now();Real checksum=0;
    for(int j=0;j<repetitions;++j){plan.apply(x,y);checksum+=y[j%plan.n];}
    ReplayResult result{captured_n,int(ops),repetitions,std::max(recorded_error,scalar_error),random_error,checksum,elapsed(t),plan.flops};
    result.baseline_flops=plan.baseline_flops;result.executed_flops=plan.executed_flops;result.gemms=plan.gemms;
    if(plan.specialized){result.fixed_bytes=plan.specialized->fixed_bytes;result.workspace_bytes=plan.specialized->workspace_bytes;result.tiles=plan.specialized->tiles.size();
        result.identity_matrices=plan.specialized->identity_matrices;result.identity_terms=plan.specialized->identity_terms;result.replicas=plan.specialized->replicas;
        result.packed_gemms=plan.specialized->packed_calls;result.packed_bytes=plan.specialized->packed_bytes;
        result.input_combinations=plan.specialized->input_combinations.size();
        result.cached_products=plan.specialized->first.size();result.full_products=plan.specialized->full_products.size();
        auto& fp=*plan.specialized;
        result.first_tasks=fp.first_order.size();result.output_tasks=fp.tasks.size();
        result.split_output_blocks=fp.split_blocks;result.split_output_tasks=fp.split_tasks;result.partial_output_bytes=fp.partial_words*sizeof(Real);
        result.output_tile_tasks=fp.output_tile_tasks;
        result.remote_intermediate_bytes=fp.remote_intermediate_bytes;
        for(const auto& task:fp.tasks)result.max_output_cost=std::max(result.max_output_cost,task.cost);
        if(threads>1){
            fp.profile.resize(threads);
            plan.apply(x,y);
            result.zero_seconds=fp.profile_zero;
            for(const auto& v:fp.profile){
                result.pack_seconds+=v.pack/threads;result.first_seconds+=v.first/threads;
                result.first_wait_seconds+=v.first_wait/threads;result.output_seconds+=v.output/threads;
                result.output_wait_seconds+=v.output_wait/threads;
            }
        }
    }
    else if(plan.sector_plan){auto& p=*plan.sector_plan;
        result.workspace_bytes=(p.product_words+p.scratch_words*threads+p.partial_words)*sizeof(Real);
        result.identity_matrices=p.identity_matrices;result.identity_terms=p.identity_terms;result.cached_products=p.products.size();
        result.replicas=p.replicas;result.fixed_bytes=p.fixed_stride*p.replicas*sizeof(Real);
        result.first_tasks=p.product_runs.size();result.output_tasks=p.jobs.size();result.partial_output_bytes=p.partial_words*sizeof(Real);
        result.tiles=p.stripe_count;for(const auto& j:p.jobs)result.max_output_cost=std::max(result.max_output_cost,j.cost);
        if(threads>1){p.profile.resize(threads);plan.apply(x,y);for(const auto& v:p.profile){
            result.first_seconds+=v.first/threads;result.first_wait_seconds+=v.first_wait/threads;
            result.output_seconds+=v.output/threads;result.output_wait_seconds+=v.output_wait/threads;}}
    }else result.workspace_bytes=plan.scratch.size()*sizeof(Real);
    result.plan_seconds=plan_seconds;result.resolved_path=plan.resolved_path;return result;
}

static uint64_t environment_bytes(const Env& e){
    uint64_t bytes=0;
    for(const auto& channel:e.channels)for(const auto& m:channel)bytes+=m.data.capacity()*sizeof(Real);
    return bytes;
}
static uint64_t environment_bytes(const ReducedEnv& e){
    uint64_t bytes=0;
    for(const auto& channel:e.channels)for(const auto& [key,m]:channel)bytes+=m.data.capacity()*sizeof(Real);
    return bytes;
}
static void profile_plan(const Plan&plan,const Options&o,Timing&timing){
    uint64_t bytes=plan.scratch.capacity()*sizeof(Real);
    for(const auto&m:plan.linear_left)bytes+=m.data.capacity()*sizeof(Real);
    for(const auto&m:plan.linear_right)bytes+=m.data.capacity()*sizeof(Real);
    if(plan.specialized)bytes+=plan.specialized->fixed_bytes+plan.specialized->workspace_bytes;
    if(plan.sector_plan){const auto&w=*plan.sector_plan->workspace;
        bytes+=sizeof(Real)*(w.input.capacity+w.intermediate.capacity+w.scratch.capacity+w.fixed_replicas.capacity+w.partial_output.capacity);}
    timing.peak_plan_bytes=std::max(timing.peak_plan_bytes,bytes);
    if(o.fixed_krylov)timing.peak_fixed_krylov_panel_bytes=std::max(timing.peak_fixed_krylov_panel_bytes,
        uint64_t(2)*sizeof(Real)*uint64_t(plan.n)*uint64_t(std::min(plan.n,size_t(o.fixed_krylov))));
}
template<class EnvType>
static void profile_memory(const State&s,const std::vector<EnvType>&left,const std::vector<EnvType>&right,size_t elements,Timing&timing){
    uint64_t mps=0,env=0;
    for(const auto&site:s.sites)for(const auto&block:site.blocks)mps+=block.a.data.capacity()*sizeof(Real);
    for(const auto&e:left)env+=environment_bytes(e);
    for(const auto&e:right)env+=environment_bytes(e);
    timing.peak_mps_bytes=std::max(timing.peak_mps_bytes,mps);
    timing.peak_environment_bytes=std::max(timing.peak_environment_bytes,env);
    timing.peak_local_elements=std::max(timing.peak_local_elements,uint64_t(elements));
    struct rusage usage{};
    if(getrusage(RUSAGE_SELF,&usage)==0)timing.peak_rss_bytes=std::max(timing.peak_rss_bytes,uint64_t(usage.ru_maxrss)*1024);
}

#include "checkpoint.inc"
#include "onesite.inc"
#include "measurements.inc"
#include "state_api.inc"

template<class EnvType,class Execution>
static void run_dmrg_phase(Result&result,Options&o,RestartProgress&progress,CheckpointControl&checkpoint,int end,Real imported_canonical,bool initial,const Options&base){
    constexpr bool reduced=std::is_same_v<EnvType,ReducedEnv>;
    auto&s=result.state;update_restart_result(result,progress);
    if(imported_canonical>256*std::numeric_limits<Real>::epsilon()&&
       (o.environment=="auto"||o.environment=="identity"||o.environment=="fused"||o.environment=="graph"||o.environment=="reusable")){
        o.environment="parallel";
        if(o.verbose)std::cerr<<"environment=parallel (imported canonical error "<<imported_canonical<<")\n";
    }
    bool merge_pairs=o.plan_builder=="auto"||o.plan_builder=="merged"||o.plan_builder=="linear";
    int largest_cap=o.cap;
    if(!base.schedule.empty())for(int first=progress.completed,last=0;first<end;first=last)largest_cap=std::max(largest_cap,stage_options(base,first,last).cap);
    bool compile_linear=o.algorithm=="two-site"&&(o.plan_builder=="linear"||(o.plan_builder=="auto"&&o.path=="auto"&&largest_cap>=128));
    Execution execution(s.H,merge_pairs,compile_linear);
    double adjoint_proof_seconds=0;
    if(o.environment!="serial"&&o.environment_adjoint!="off"){
        auto start=Clock::now();execution.adjoints=mpo_adjoints(s.H,o.environment_adjoint!="exact");
        adjoint_proof_seconds=elapsed(start);
    }
    if(o.verbose&&merge_pairs)std::cerr<<"site_transitions="<<execution.site_terms<<"/"<<execution.site_raw
        <<" pair_transitions="<<execution.pair_terms<<"/"<<execution.pair_raw<<"\n";
    if(o.verbose&&compile_linear&&!reduced)std::cerr<<"linear_pair_transitions="<<execution.linear_terms<<"/"<<execution.pair_terms<<"\n";
    const int L=s.H.sites.count;
    if(!o.export_mps.empty()&&(o.export_sweep<0||o.export_sweep>o.sweeps))
        throw std::invalid_argument("invalid MPS export sweep");
    if(initial&&!o.export_mps.empty()&&o.export_sweep==0){
        if(progress.center!=0)throw std::invalid_argument("MPS exchange export requires a completed sweep");
        save_mps(o.export_mps,s);
    }
    std::ofstream trace;
    if(!o.svd_trace.empty()){
        trace.open(o.svd_trace,initial?std::ios::out:std::ios::app);
        if(!trace)throw std::runtime_error("cannot open SVD trace");
        if(initial)trace<<"sweep,bond,half,m,n,kept,gram,factor_seconds,factor_threads\n";
    }
    std::vector<EnvType> left(L+1),right(L+1);
    if constexpr(reduced){left[0]=ReducedEnv::boundary();right[L]=ReducedEnv::boundary();}
    else{left[0]=boundary();right[L]=boundary();}
    std::unique_ptr<disk_env::Cache<EnvType>> disk;
    if(o.disk_environments)disk=std::make_unique<disk_env::Cache<EnvType>>(left,right,o,result.disk_profile);
    Timing startup;startup.environment_adjoint_proof_seconds=adjoint_proof_seconds;
    auto initial_timer=Clock::now();
    for(int i=0;i<progress.center;++i){left[i+1]=update_environment(s,i,left[i],true,o,execution,startup);compress_environment(left[i]);if(disk){disk->publish(i+1,true);disk->trim(i+1,-1,true);}}
    for(int i=L-1;i>progress.center;--i){right[i]=update_environment(s,i,right[i+1],false,o,execution,startup);compress_environment(right[i+1]);if(disk){disk->publish(i,false);disk->trim(-1,i,false);}}
    double startup_env=elapsed(initial_timer)+adjoint_proof_seconds;
    if(initial&&!o.resume.empty())std::cerr<<"resumed_checkpoint="<<o.resume<<" completed_sweeps="<<progress.completed
        <<" next_update="<<progress.step<<" center="<<progress.center<<'\n';
    if(initial&&progress.center==0&&(!o.import_mps.empty()||!o.resume.empty()||(!o.export_mps.empty()&&o.export_sweep==0))){
        if(disk)disk->need(1,false);
        Real initial_energy;
        if constexpr(reduced){
            Timing unused;initial_energy=update_environment(s,0,right[1],false,o,execution,unused).scalar();
        }else initial_energy=update_right_reference(s,0,right[1]).channels[0][0](0,0);
        int maxdim=0,full=0;
        for(int i=1;i<L;++i){int dim=s.bonds[i].dimension();maxdim=std::max(maxdim,dim);full+=(dim==o.cap);}
        std::cerr<<std::setprecision(17)<<"initial_energy="<<initial_energy
            <<" initial_max_states="<<maxdim<<" initial_full_bonds="<<full<<"\n";
    }
    if(o.algorithm=="post-expansion"){
        run_post_expansion(result,o,execution,left,right,startup,startup_env,trace.is_open()?&trace:nullptr,progress,checkpoint,end,base,disk.get());return;
    }
    bool captured=false;
    auto& noise_rng=progress.noise_rng;auto& noise=progress.noise;
    bool first=true;
    for(int sweep=progress.completed;sweep<end&&progress.stable<o.stable_sweeps;++sweep){
        int stage_end=apply_sweep_stage(o,base,sweep);
        auto& record=progress.partial;record.index=sweep+1;
        double prior_seconds=record.timing.seconds;
        if(first){if(!progress.step)record.timing=startup;record.timing.environment+=startup_env;prior_seconds+=startup_env;first=false;}
        auto sweep_timer=Clock::now();
        auto local=[&](int i,bool forward){
            expand_environment(left[i],o,record.timing);expand_environment(right[i+2],o,record.timing);
            auto t=Clock::now();Layout layout(s,i);auto join_timer=Clock::now();
            auto x=o.plan_builder!="legacy"?join_parallel(s,i,layout,o.threads):join(s,i,layout);
            record.timing.join_seconds+=elapsed(join_timer);
            auto plan=make_plan(s,i,layout,left[i],right[i+2],o,execution,record.timing,forward);
            if(o.memory_profile)profile_plan(plan,o,record.timing);
            // Avoid an exactly invariant excited-state Krylov start, especially
            // when a product state is the initial center at a small bond cap.
            if(!sweep&&o.initial_noise>0){
                Real a=o.initial_noise/std::sqrt(Real(x.size()));
                for(auto&v:x)v+=a*noise(noise_rng);
            }
            if constexpr(reduced)plan.rotate(x,true,o.threads);
            record.timing.plan+=elapsed(t);
            if(!captured&&!o.capture.empty()&&sweep==o.capture_sweep&&forward&&i==(o.capture_bond<0?(L-2)/2:o.capture_bond)){
                if(o.verify_captured_plan){
                    std::mt19937_64 rng(712369);std::normal_distribution<Real> random;
                    std::vector<Real> probe(x.size()),y(x.size());for(auto&v:probe)v=random(rng);
                    normalize(probe);plan.apply(probe,y);
                    if constexpr(reduced)record.captured_plan_error=relative_error(y,plan.reference(probe));
                    else record.captured_plan_error=relative_error(y,direct_apply(s,i,layout,left[i],right[i+2],probe));
                    if(!(record.captured_plan_error<=2e-11))throw std::runtime_error("generated plan differs from direct effective Hamiltonian");
                }
                save_capture(o.capture,plan,layout,x);captured=true;
            }
            auto apply=[&](ArrayView<const Real>in,ArrayView<Real>out){
                auto t=Clock::now();plan.apply(in,out);record.timing.matvec+=elapsed(t);
                ++record.timing.calls;record.timing.gemms+=plan.gemms;record.timing.flops+=plan.flops;
                ++record.timing.path_calls[plan.kind];
                record.timing.baseline_flops+=plan.baseline_flops;record.timing.executed_flops+=plan.executed_flops;
                if(plan.specialized){
                    record.timing.identity_terms+=plan.specialized->identity_terms;record.timing.packed_gemms+=plan.specialized->packed_calls;
                    record.timing.input_combinations+=plan.specialized->input_combinations.size();
                    record.timing.cached_products+=plan.specialized->first.size();
                    record.timing.full_products+=plan.specialized->full_products.size();
                }
            };
            t=Clock::now();
            bool auto_rows=o.orthog=="auto"&&o.path=="auto"&&layout.size>=65536&&blas_threads_for(o)>=8;
            bool panel_compatible=layout.size<=blas_vector_chunk;
            bool rows=panel_compatible&&(o.orthog=="row"||o.orthog=="row-avx"||auto_rows);
            bool adaptive=panel_compatible&&(o.orthog=="adaptive"||(o.orthog=="auto"&&o.path=="auto"&&layout.size>=8192)||rows);
            bool panel=panel_compatible&&(o.orthog=="gemv"||adaptive);
            if(!o.fixed_krylov){
                if(panel)++record.timing.panel_updates;
                if(adaptive)++record.timing.adaptive_updates;
                if(rows)++record.timing.row_updates;
            }
            bool use_projected=o.fixed_solver=="projected"||(o.fixed_solver=="auto"&&layout.size>=8192);
            auto eig=o.fixed_krylov?(use_projected?lowest_fixed_projected(std::move(x),o,apply,record.timing):
                lowest_fixed(std::move(x),o,apply,record.timing)):
                (rows?lowest_row(std::move(x),o,apply,record.timing,o.orthog=="row-avx"||auto_rows):
                (panel?lowest_panel(std::move(x),o,apply,record.timing,adaptive):lowest(std::move(x),o,apply,record.timing)));
            if(!o.fixed_krylov&&panel&&(!(eig.residual<=o.local_tol)||!std::isfinite(eig.energy))){
                // A failed fast local eigensolve is never accepted as a
                // converged result. Keep the actual retry work in timings.
                ++record.timing.retry_updates;
                record.timing.retry_max_residual=std::max(record.timing.retry_max_residual,eig.residual);
                auto retry=lowest(eig.x,o,apply,record.timing);
                if(retry.residual<eig.residual) eig=std::move(retry);
                if(!(eig.residual<=o.local_tol)){
                    auto restart=join(s,i,layout);
                    Real a=1e-4/std::sqrt(Real(restart.size()));
                    for(auto&v:restart)v+=a*noise(noise_rng);
                    if constexpr(reduced)plan.rotate(restart,true,o.threads);
                    retry=lowest(std::move(restart),o,apply,record.timing);
                    if(retry.residual<eig.residual) eig=std::move(retry);
                }
                if(!(eig.residual<=o.local_tol*4)&&o.verbose)
                    std::cerr<<"local retry did not meet residual: bond="<<i<<" residual="<<eig.residual<<"\n";
            }
            record.timing.solve+=elapsed(t);record.local_energy=eig.energy;
            record.residual=std::max(record.residual,eig.residual);
            t=Clock::now();
            if constexpr(reduced)plan.rotate(eig.x,false,o.threads);
            auto trunc=split(s,i,layout,eig.x,forward,o,record.timing,record.index,trace.is_open()?&trace:nullptr);
            record.timing.split+=elapsed(t);
            record.discarded=std::max(record.discarded,trunc.weight);
            record.canonical_error=std::max(record.canonical_error,trunc.canonical);
            record.states=std::max(record.states,s.bonds[i+1].dimension());
            if constexpr(reduced)record.full_dimension=std::max(record.full_dimension,s.bonds[i+1].full_dimension(s.H.sector.mode));
            else record.full_dimension=record.states;
            bool measure_energy=!o.fixed_krylov||(!forward&&i==0);
            if(measure_energy||o.diagnostics){
                auto post=join(s,i,layout);
                Real n2=dot(post,post);record.norm_error=std::max(record.norm_error,std::abs(n2-1));
                if(measure_energy){
                    if constexpr(reduced)plan.rotate(post,true,o.threads);
                    std::vector<Real> hx(post.size());apply(post,hx);record.energy=dot(post,hx)/n2;
                }
            }
            t=Clock::now();
            auto& target=forward?left[i+1]:right[i+1];
            auto& retired=forward?right[i+1]:left[i+1];
            if constexpr(reduced){
                auto* recycled=o.compact_environments?&retired:&target;
                if(forward)target=update_environment(s,i,left[i],true,o,execution,record.timing,recycled);
                else target=update_environment(s,i+1,right[i+2],false,o,execution,record.timing,recycled);
            }else{
                if(forward)target=update_environment(s,i,left[i],true,o,execution,record.timing);
                else target=update_environment(s,i+1,right[i+2],false,o,execution,record.timing);
            }
            if(o.compact_environments)retired=EnvType{};
            if((forward&&i<L-2)||(!forward&&i>0)){
                compress_environment(left[i]);compress_environment(right[i+2]);
            }
            record.timing.environment+=elapsed(t);
            if(o.memory_profile)profile_memory(s,left,right,layout.size,record.timing);
        };
        const int half=L-1,updates=2*half;
        for(int step=progress.step;step<updates;++step){
            bool forward=step<half;int i=forward?step:updates-1-step;
            if(disk)disk->prepare(i,i+2,forward);
            local(i,forward);progress.step=step+1;progress.center=forward?i+1:i;
            if(disk){disk->publish(i+1,forward);if(progress.step<updates){bool next_forward=progress.step<half;int next=next_forward?progress.step:updates-1-progress.step;disk->trim(next,next+2,next_forward);}else disk->trim(0,2,true);
                if(o.memory_profile)record.timing.peak_environment_bytes=std::max(record.timing.peak_environment_bytes,disk->resident_peak());}
            if(progress.step<updates&&checkpoint.active()){
                record.timing.seconds=prior_seconds+elapsed(sweep_timer);
                if(checkpoint.event(s,record,progress,i,forward,false)){
                    if(disk)disk->flush();result.stopped=true;update_restart_result(result,progress);return;
                }
            }
        }
        for(int i=1;i<L;++i)record.full_bonds+=s.bonds[i].dimension()==o.cap;
        record.center_states=s.bonds[L/2].dimension();
        if constexpr(reduced)record.center_full_dimension=s.bonds[L/2].full_dimension(s.H.sector.mode);
        else record.center_full_dimension=record.center_states;
        if(disk)disk->flush();
        record.timing.seconds=elapsed(sweep_timer)+prior_seconds;
        result.history.push_back(record);
        if(!o.export_mps.empty()&&o.export_sweep==record.index)save_mps(o.export_mps,s);
        if(o.verbose)std::cerr<<std::setprecision(16)<<"sweep="<<record.index<<" E="<<record.energy
            <<" residual="<<record.residual<<" discard="<<record.discarded<<" cap="<<record.states<<" seconds="<<record.timing.seconds<<"\n";
        if(stage_end==o.sweeps&&std::abs(record.energy-progress.previous_energy)/L<o.energy_tol&&(o.fixed_krylov||record.residual<=o.local_tol*4))++progress.stable;else progress.stable=0;
        progress.previous_energy=record.energy;progress.previous_discard=record.discarded;
        ++progress.completed;progress.step=progress.center=0;update_restart_result(result,progress);
        result.converged=progress.stable>=o.stable_sweeps;
        if(checkpoint.event(s,record,progress,0,false,true)){result.stopped=true;return;}
        progress.partial=Sweep{};
        if(result.converged)break;
    }
    result.converged=progress.stable>=o.stable_sweeps;
    if(!o.capture.empty()&&!captured)throw std::runtime_error("requested capture location was not visited");
}

template<class EnvType,class Execution>
static Result dmrg_impl(Compiled h,const Options&base,uint64_t fingerprint,State* input=nullptr){
    Real imported_canonical=0;RestartProgress progress(base.seed);Result result;
    int end;Options active=stage_options(base,0,end);
    if(!base.resume.empty())result.state=read_restart(std::move(h),base,fingerprint,progress,imported_canonical);
    else if(input){
        result.state=std::move(*input);result.state.H=std::move(h);
        for(int i=1;i<int(result.state.sites.size());++i)imported_canonical=std::max(imported_canonical,canonical_error(result.state.sites[i],result.state.bonds[i],false));
        Real n=0;for(auto&b:result.state.sites.front().blocks)n+=dot(b.a.data,b.a.data);
        if(imported_canonical>1e-8||!std::isfinite(n)||std::abs(n-1)>1e-8)throw std::invalid_argument("initial MPS must be normalized and right canonical");
    }else result.state=base.import_mps.empty()?initial_state(std::move(h),active):load_mps(std::move(h),active,imported_canonical);
    CheckpointControl checkpoint{active,fingerprint};bool initial=true;
    do{
        active=stage_options(base,progress.completed,end);
        while(end<base.sweeps){int next_end;auto next=stage_options(base,end,next_end);if(next.algorithm!=active.algorithm)break;end=next_end;}
        if(!active.schedule.empty()&&(active.capture_sweep<progress.completed||active.capture_sweep>=end))active.capture.clear();
        try{run_dmrg_phase<EnvType,Execution>(result,active,progress,checkpoint,end,imported_canonical,initial,base);}
        catch(const disk_env::Error&){
            if(!active.checkpoint.empty()){
                int updates=2*(result.state.H.sites.count-(active.algorithm=="post-expansion"?0:1));
                if(progress.step==updates){++progress.completed;progress.step=progress.center=progress.stable=0;progress.previous_energy=progress.partial.energy;progress.previous_discard=progress.partial.discarded;progress.partial=Sweep{};}
                write_restart(active.checkpoint,result.state,active,fingerprint,progress);
            }
            throw;
        }
        initial=false;
        if(result.stopped)return result;
    }while(progress.completed<base.sweeps&&!result.converged);
    if(!base.export_mps.empty()&&base.export_sweep>progress.completed)throw std::runtime_error("requested export sweep was not reached");
    if(!base.export_expanded_mps.empty())save_expanded_singlet(base.export_expanded_mps,result.state);
    return result;
}

static Result dmrg_entry(const OpSum&model,Sector sym,const Options&requested,State* input){
    Options o=requested;
    if(!o.schedule.empty()){
        int total=0;
        for(const auto& stage:o.schedule){
            if(stage.sweeps<1||stage.sweeps>std::numeric_limits<int>::max()-total)throw std::invalid_argument("invalid schedule length");
            total+=stage.sweeps;
        }
        o.sweeps=total;
        for(int start=0,end=0;start<total;start=end){
            auto a=stage_options(o,start,end);
            if(a.cap<1||a.krylov<2||a.fixed_krylov<0||!(a.local_tol>0)||!std::isfinite(a.local_tol)||
               !std::isfinite(a.truncation_cutoff)||a.truncation_cutoff<0||a.truncation_cutoff>=1||
               !std::isfinite(a.expansion_fraction)||a.expansion_fraction<0||a.expansion_fraction>=1||
               !std::isfinite(a.expansion_alpha)||a.expansion_alpha<0||(a.algorithm!="two-site"&&a.algorithm!="post-expansion"))
                throw std::invalid_argument("invalid sweep schedule stage");
        }
    }
    if(input&&(input->H.sites.kind!=model.sites.kind||input->H.sites.count!=model.sites.count||input->sites.size()!=size_t(model.sites.count)||input->bonds.size()!=input->sites.size()+1||input->H.sector.mode!=sym.mode||input->H.sector.target!=sym.target||!o.import_mps.empty()||!o.resume.empty()))
        throw std::invalid_argument("in-memory initial state and Hamiltonian or restart options mismatch");
    if(!o.capture.empty()&&(o.capture_sweep<0||o.capture_sweep>=o.sweeps))throw std::invalid_argument("invalid capture sweep");
    if(!o.resume.empty()&&o.checkpoint.empty())o.checkpoint=o.resume;
    if(!o.resume.empty()&&!o.import_mps.empty())throw std::invalid_argument("resume and import-mps are mutually exclusive");
    if(o.checkpoint_sweeps<0||!std::isfinite(o.checkpoint_seconds)||o.checkpoint_seconds<0||
       !std::isfinite(o.time_limit_seconds)||o.time_limit_seconds<0||
       (!o.checkpoint.empty()&&(o.checkpoint==o.export_mps||o.checkpoint==o.import_mps||o.checkpoint==o.export_expanded_mps)))
        throw std::invalid_argument("invalid checkpoint options or overlapping MPS paths");
    if(o.cap<1||o.sweeps<1||o.krylov<2||o.max_matvec<2||o.fixed_krylov<0||o.threads<1||!(o.local_tol>0)||!(o.energy_tol>0)||
        !std::isfinite(o.local_tol)||!std::isfinite(o.energy_tol)||!(o.initial_noise>=0)||!std::isfinite(o.initial_noise)||o.stable_sweeps<1||
        (o.algorithm!="two-site"&&o.algorithm!="post-expansion")||
        (o.one_site_half!="auto"&&o.one_site_half!="off"&&o.one_site_half!="operators"&&o.one_site_half!="all")||
        (o.one_site_split!="auto"&&o.one_site_split!="off"&&o.one_site_split!="balanced"&&o.one_site_split!="fine"&&o.one_site_split!="tile"&&o.one_site_split!="tile-coarse")||
        (o.half_environment!="auto"&&o.half_environment!="local"&&o.half_environment!="global")||
        (o.one_site_layout!="auto"&&o.one_site_layout!="legacy"&&o.one_site_layout!="fused"&&o.one_site_layout!="fused-replica")||
        (o.expansion_qr_method!="full"&&o.expansion_qr_method!="incremental"&&o.expansion_qr_method!="direct")||
        (o.expansion_sampling!="legacy"&&o.expansion_sampling!="rank"&&o.expansion_sampling!="support")||
        (o.expansion_random!="scalar"&&o.expansion_random!="batch")||
        !std::isfinite(o.expansion_fraction)||o.expansion_fraction<0||o.expansion_fraction>=1||
        !std::isfinite(o.expansion_alpha)||o.expansion_alpha<0||!std::isfinite(o.expansion_cutoff)||o.expansion_cutoff<0||
        !std::isfinite(o.truncation_cutoff)||o.truncation_cutoff<0||o.truncation_cutoff>=1||
        (o.expansion_strength&&(!std::isfinite(*o.expansion_strength)||*o.expansion_strength<0))||
        (o.fixed_solver!="auto"&&o.fixed_solver!="davidson"&&o.fixed_solver!="projected")||
        !fast::FastPlan::valid(o.path)||(o.gemm!="auto"&&o.gemm!="direct"&&o.gemm!="packed"&&o.gemm!="packed-all")||o.gemm_pack_ratio<0||o.cache_ratio<-1||o.cache_ratio>1024||o.micro_cutoff<0||o.blas_threads<0||!o.tile_bytes||o.svd_threads<0||o.svd_inner_threads<1||o.svd_back_threads<0||o.svd_gram_min<1||
        o.environment_threads<0||(o.environment!="auto"&&o.environment!="serial"&&o.environment!="parallel"&&o.environment!="identity"&&o.environment!="fused"&&o.environment!="graph"&&o.environment!="reusable")||
        (o.environment_adjoint!="auto"&&o.environment_adjoint!="off"&&o.environment_adjoint!="exact"&&o.environment_adjoint!="roundoff")||
        (o.environment_storage!="full"&&o.environment_storage!="adjoint")||
        (o.plan_builder!="auto"&&o.plan_builder!="legacy"&&o.plan_builder!="compiled"&&o.plan_builder!="cached"&&o.plan_builder!="merged"&&o.plan_builder!="linear")||
        (o.su2_mpo!="auto"&&o.su2_mpo!="raw"&&o.su2_mpo!="proportional"&&o.su2_mpo!="rank")||
        (o.su2_fusion!="left"&&o.su2_fusion!="pair")||
        (o.svd!="auto"&&o.svd!="auto-classic"&&o.svd!="serial"&&o.svd!="parallel"&&o.svd!="gram"&&o.svd!="gram-all"&&o.svd!="gram-range"&&o.svd!="gram-partial"&&o.svd!="gram-mrrr"&&o.svd!="auto-dc"&&o.svd!="auto-min"&&o.svd!="auto-dc-min"&&o.svd!="auto-mrrr"&&o.svd!="auto-partial"&&o.svd!="auto-inverse"&&o.svd!="auto-twist"&&o.svd!="qr")||
        (o.svd_schedule!="auto"&&o.svd_schedule!="uniform"&&o.svd_schedule!="adaptive"&&o.svd_schedule!="tiered"&&o.svd_schedule!="adaptive-both")||
        (o.orthog!="auto"&&o.orthog!="mgs"&&o.orthog!="gemv"&&o.orthog!="adaptive"&&o.orthog!="row"&&o.orthog!="row-avx"))
        throw std::invalid_argument("invalid DMRG options");
    if((o.environment=="graph"||o.environment=="reusable")&&!reduced_spin(sym.mode))o.environment="fused";
    if(!o.export_expanded_mps.empty()&&(!reduced_spin(sym.mode)||sym.target.z!=0))
        throw std::invalid_argument("expanded Abelian checkpoint requires an SU(2) singlet");
    mkl_set_dynamic(0);mkl_set_num_threads(blas_threads_for(o));omp_set_dynamic(0);
    struct BlocktimeScope {
        int previous=-1;
        explicit BlocktimeScope(bool active){if(active){previous=kmp_get_blocktime();kmp_set_blocktime(0);}}
        ~BlocktimeScope(){if(previous>=0)kmp_set_blocktime(previous);}
    };
    bool has_post_expansion=o.algorithm=="post-expansion"||std::any_of(o.schedule.begin(),o.schedule.end(),[](auto&s){return s.algorithm=="post-expansion";});
    BlocktimeScope blocktime(has_post_expansion&&!std::getenv("KMP_BLOCKTIME"));
    if(o.svd_schedule=="tiered")omp_set_max_active_levels(3);
    else if(o.svd_inner_threads>1||o.svd_back_threads>1||(o.svd_schedule=="adaptive"||o.svd_schedule=="adaptive-both")||
        (o.svd_schedule=="auto"&&reduced_spin(sym.mode)&&o.threads>=4)||(o.svd.rfind("auto",0)==0&&o.threads>=8)||
        (has_post_expansion&&o.threads>=4))omp_set_max_active_levels(2);
    auto h=reduced_spin(sym.mode)?su2::compile_reduced(model,sym,o.su2_mpo):compile(model,sym);
    uint64_t fingerprint=(!o.checkpoint.empty()||!o.resume.empty())?model_fingerprint(model,sym):0;
    if(reduced_spin(sym.mode))return dmrg_impl<ReducedEnv,ReducedExecution>(std::move(h),o,fingerprint,input);
    return dmrg_impl<Env,MPOExecution>(std::move(h),o,fingerprint,input);
}
Result dmrg(const OpSum&model,Sector sym,const Options&o){return dmrg_entry(model,sym,o,nullptr);}
Result dmrg(const OpSum&model,State input,const Options&o){auto sym=input.H.sector;return dmrg_entry(model,sym,o,&input);}
}
