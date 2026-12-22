#include "su2.hpp"
#include <functional>
#include <limits>
#include <set>

namespace aifordmrg::su2 {
static long double cg_value(int a,int ma,int b,int mb,int c){
    int mc=ma+mb;
    if(!triangle(a,b,c)||std::abs(mc)>c)return 0;
    if(a==0||b==0)return 1;
    int x=(a+b-c)/2,y=(a-ma)/2,z=(b+mb)/2;
    int u=(c-b+ma)/2,v=(c-a-mb)/2;
    int lo=std::max({0,-u,-v}),hi=std::min({x,y,z});
    if(lo>hi)return 0;
    auto fact=[](int n){return std::lgammal(n+1);};
    long double pref=0.5L*(std::log((long double)c+1)+fact((c+a-b)/2)+fact((c-a+b)/2)+fact(x)
        -fact((a+b+c)/2+1)+fact((c+mc)/2)+fact((c-mc)/2)+fact(y)+fact((a+ma)/2)
        +fact((b-mb)/2)+fact(z));
    long double sum=0;
    for(int k=lo;k<=hi;++k){
        long double t=std::exp(pref-fact(k)-fact(x-k)-fact(y-k)-fact(z-k)-fact(u+k)-fact(v+k));
        sum+=(k&1)?-t:t;
    }
    return sum;
}
const CGTable& ClebschGordan::table(int a,int b,int c){
    auto key=std::array<int,3>{a,b,c};
    auto it=tables.find(key);
    if(it!=tables.end())return it->second;
    if(a<0||b<0||c<0)throw std::logic_error("negative angular momentum");
    CGTable t{a,b,c,std::vector<long double>(size_t(a+1)*(b+1))};
    if(triangle(a,b,c))for(int ma=-a;ma<=a;ma+=2)for(int mb=-b;mb<=b;mb+=2)
        t.data[size_t((ma+a)/2)*(b+1)+(mb+b)/2]=cg_value(a,ma,b,mb,c);
    return tables.emplace(key,std::move(t)).first->second;
}
Real Recoupling::operator()(int lk,int lb,int pk,int pb,int rk,int rb,int a,int op,int b){
    std::array<int,9> key{lk,lb,pk,pb,rk,rb,a,op,b};
    if(auto it=cache.find(key);it!=cache.end())return it->second;
    if(!triangle(lk,a,lb)||!triangle(pk,op,pb)||!triangle(lk,pk,rk)||
       !triangle(lb,pb,rb)||!triangle(a,op,b)||!triangle(rk,b,rb))return 0;
    const auto& left=cg.table(lk,a,lb);
    const auto& local=cg.table(pk,op,pb);
    const auto& ket=cg.table(lk,pk,rk);
    const auto& bra=cg.table(lb,pb,rb);
    const auto& mpo=cg.table(a,op,b);
    const auto& right=cg.table(rk,b,rb);
    long double sum=0,absolute=0;
    for(int ml=-lk;ml<=lk;ml+=2)for(int mp=-pk;mp<=pk;mp+=2){
        int mr=ml+mp;
        auto ck=ket.at(ml,mp);
        if(ck==0)continue;
        for(int ma=-a;ma<=a;ma+=2){
            int mo=rb-mr-ma,mb=ma+mo;
            auto term=ck*left.at(ml,ma)*local.at(mp,mo)*bra.at(ml+ma,mp+mo)*
                mpo.at(ma,mo)*right.at(mr,mb);
            sum+=term;absolute+=std::abs(term);
        }
    }
    if(std::abs(sum)<=64*std::numeric_limits<long double>::epsilon()*absolute)sum=0;
    return cache.emplace(key,Real(sum)).first->second;
}
static std::vector<ReducedOperator> operator_basis(SiteKind kind,const std::vector<Q>& phys,ClebschGordan& cg){
    int d=kind==SiteKind::Electron?4:2;
    std::vector<ReducedOperator> result;
    auto scalar=[&](std::vector<Real> weights){
        ReducedOperator t{{0,0},{},{Mat(d,d)}};
        for(int p=0;p<int(phys.size());++p)if(weights[p]!=0){
            t.reduced.push_back({p,p,weights[p]});
            for(int m=-phys[p].z;m<=phys[p].z;m+=2){
                int s=magnetic_index(kind,p,m);t.components[0](s,s)=weights[p];
            }
        }
        result.push_back(std::move(t));
    };
    scalar(std::vector<Real>(phys.size(),1));
    if(kind==SiteKind::Electron){scalar({1,-1,1});scalar({-1,0,1});}
    for(int out=0;out<int(phys.size());++out)for(int in=0;in<int(phys.size());++in){
        auto a=phys[in],b=phys[out];
        for(int k=std::abs(a.z-b.z);k<=a.z+b.z;k+=2){
            if(out==in&&k==0)continue;
            ReducedOperator t{{b.n-a.n,k},{{out,in,1}},std::vector<Mat>(k+1,Mat(d,d))};
            const auto& table=cg.table(a.z,k,b.z);
            for(int m=-a.z;m<=a.z;m+=2)for(int q=-k;q<=k;q+=2){
                auto v=table.at(m,q);if(v==0||std::abs(m+q)>b.z)continue;
                t.components[(q+k)/2](magnetic_index(kind,out,m+q),magnetic_index(kind,in,m))=Real(v);
            }
            result.push_back(std::move(t));
        }
    }
    return result;
}
struct Component {int tensor,m;long double weight;};
struct Accumulator {long double value=0,absolute=0;void add(long double x){value+=x;absolute+=std::abs(x);}};
using Step=std::pair<int,int>; // local tensor, outgoing doubled rank
struct Trie {std::map<Step,std::unique_ptr<Trie>> children;Real weight=0;};

// Compress the multiplicity space of a single MPO irrep. Each row or
// column is a vector over (adjacent channel, local irreducible tensor).
// Keep actual sparse pivot vectors and absorb dependent vectors into the
// adjacent tensor. This preserves scalar identities and avoids dense SVD
// gauges even when many copies of one irrep are linearly dependent.
static bool compress_cut(Compiled& h,int cut,bool reverse,bool full_rank){
    using LD=long double;
    using Pair=std::pair<int,int>;
    using EdgeKey=std::tuple<int,int,int>;
    int site=reverse?cut:cut-1,adjacent=reverse?cut-1:cut;
    const auto& flux=h.flux[cut];
    int count=int(flux.size());
    std::vector<std::map<Pair,LD>> columns(count);
    for(auto e:h.edges[site])
        columns[reverse?e.from:e.to][{reverse?e.to:e.from,e.op}]+=e.weight;
    std::map<Q,std::vector<int>> groups;
    for(int id=0;id<count;++id)groups[flux[id]].push_back(id);
    std::vector<Q> new_flux;
    std::vector<std::vector<std::pair<int,LD>>> transform(count);
    std::vector<int> kept(count,-1);
    constexpr LD tolerance=16*std::numeric_limits<Real>::epsilon();
    for(auto& [q,ids]:groups){
        std::map<Pair,int> rows;
        for(int id:ids)for(auto [key,w]:columns[id])if(w!=0){
            if(!rows.count(key))rows.emplace(key,int(rows.size()));
        }
        int nr=int(rows.size());
        struct Pivot {
            int id,index;
            std::vector<LD> original,residual,representation;
        };
        std::vector<Pivot> pivots;
        std::sort(ids.begin(),ids.end(),[&](int a,int b){
            return std::pair(columns[a].size(),a)<std::pair(columns[b].size(),b);
        });
        auto reconstructs=[&](const std::vector<LD>& original,const std::vector<LD>& coefficients){
            for(int j=0;j<nr;++j){
                LD value=0,absolute=std::abs(original[j]);
                for(size_t k=0;k<coefficients.size();++k){
                    LD w=coefficients[k]*pivots[k].original[j];
                    value+=w;absolute+=std::abs(w);
                }
                if(!std::isfinite(value)||!std::isfinite(absolute)||std::abs(value-original[j])>tolerance*absolute)return false;
            }
            return true;
        };
        for(int old:ids){
            std::vector<LD> original(nr);
            for(auto [key,w]:columns[old])if(w!=0)original[rows.at(key)]=w;
            if(std::all_of(original.begin(),original.end(),[](LD x){return x==0;}))continue;
            std::vector<LD> weights(pivots.size()),residual=original;
            bool dependent=false;
            if(full_rank){
                for(size_t k=0;k<pivots.size();++k){
                    const auto& p=pivots[k];LD factor=residual[p.index];
                    if(factor==0)continue;
                    for(int j=0;j<nr;++j)residual[j]-=factor*p.residual[j];
                    for(size_t j=0;j<p.representation.size();++j)weights[j]+=factor*p.representation[j];
                }
                dependent=reconstructs(original,weights);
            }else{
                for(size_t k=0;k<pivots.size();++k){
                    const auto& p=pivots[k];
                    weights[k]=original[p.index]/p.original[p.index];
                    if(reconstructs(original,weights)){dependent=true;break;}
                    weights[k]=0;
                }
            }
            if(dependent){
                for(size_t k=0;k<weights.size();++k)if(weights[k]!=0)
                    transform[old].push_back({pivots[k].id,weights[k]});
                continue;
            }
            int pivot=0;
            for(int j=1;j<nr;++j)if(std::abs(residual[j])>std::abs(residual[pivot]))pivot=j;
            LD scale=residual[pivot];
            if(scale==0||!std::isfinite(scale))return false;
            int id=int(new_flux.size());new_flux.push_back(q);
            kept[old]=id;transform[old].push_back({id,1});
            if(full_rank){
                for(auto& x:residual)x/=scale;
                for(auto& x:weights)x/=-scale;
                weights.push_back(1/scale);
                if(std::any_of(weights.begin(),weights.end(),[](LD x){return !std::isfinite(x);})||
                   std::any_of(residual.begin(),residual.end(),[](LD x){return !std::isfinite(x);}))return false;
            }
            pivots.push_back({id,pivot,std::move(original),std::move(residual),std::move(weights)});
        }
    }
    if(new_flux.empty())throw std::runtime_error("nonzero MPO compressed to the empty space");
    if(int(new_flux.size())==count)return false;
    std::vector<Edge> local;
    for(auto e:h.edges[site]){
        int id=kept[reverse?e.from:e.to];if(id<0)continue;
        (reverse?e.from:e.to)=id;local.push_back(e);
    }
    std::map<EdgeKey,LD> merged;
    for(auto e:h.edges[adjacent])for(auto [id,w]:transform[reverse?e.to:e.from]){
        (reverse?e.to:e.from)=id;
        merged[{e.from,e.to,e.op}]+=w*e.weight;
    }
    std::vector<Edge> neighbor;
    for(auto [key,w]:merged)if(w!=0){
        if(!std::isfinite(Real(w))||Real(w)==0)return false;
        auto [from,to,op]=key;neighbor.push_back({from,to,op,Real(w)});
    }
    h.flux[cut]=std::move(new_flux);
    h.edges[site]=std::move(local);h.edges[adjacent]=std::move(neighbor);
    return true;
}
static void compress_mpo(Compiled& h,bool full_rank){
    int L=h.sites.count;
    // A right-to-left pass removes dependent suffixes, followed by a
    // left-to-right pass for dependent prefixes.
    for(int i=L-1;i>0;--i)compress_cut(h,i,true,full_rank);
    for(int i=1;i<L;++i)compress_cut(h,i,false,full_rank);
}

Compiled compile_reduced(const OpSum& model,Sector sector,const std::string& compression,bool observable,int adjoint_sign){
    auto physical=physical_charges(model.sites.kind,sector.mode);
    if(sector.target.z<0)throw std::invalid_argument("SU(2) target twoS must be nonnegative");
    std::set<Q> feasible{{}};
    for(int i=0;i<model.sites.count;++i){
        std::set<Q> next;
        for(auto q:feasible)for(auto p:physical)for(auto r:fuse(q,p))next.insert(r);
        feasible=std::move(next);
    }
    if(!feasible.count(sector.target))throw std::invalid_argument("invalid U(1) x SU(2) or SU(2) target sector");
    // Reuse the ordered fermionic product/Jordan-Wigner compiler. Its
    // charge and Hermiticity checks are followed by a full SU(2) scalar test.
    Sector magnetic_sector{model.sites.kind==SiteKind::Electron?Mode::ChargeSz:Mode::SpinSz,sector.target};
    auto magnetic=observable?compile_observable(model,magnetic_sector):adjoint_sign==1?compile(model,magnetic_sector):compile_skew(model,magnetic_sector);
    Compiled h{model.sites,sector,physical};
    ClebschGordan cg;
    h.tensors=operator_basis(model.sites.kind,physical,cg);
    std::vector<std::vector<Component>> expansion(magnetic.operators.size());
    for(size_t id=0;id<magnetic.operators.size();++id){
        auto& m=magnetic.operators[id];
        for(int k=0;k<int(h.tensors.size());++k){
            const auto& t=h.tensors[k];
            if(t.rank.n!=m.delta.n||std::abs(m.delta.z)>t.rank.z||((t.rank.z-m.delta.z)&1))continue;
            const auto& a=t.components[(m.delta.z+t.rank.z)/2];
            long double overlap=0,norm=0;
            for(size_t j=0;j<a.data.size();++j){overlap+=(long double)a.data[j]*m.matrix.data[j];norm+=(long double)a.data[j]*a.data[j];}
            if(overlap!=0)expansion[id].push_back({k,m.delta.z,overlap/norm});
        }
    }
    const int L=model.sites.count;
    std::map<std::vector<Step>,Accumulator> coupled;
    std::vector<Step> path(L);
    for(const auto& term:magnetic.products){
        std::function<void(int,int,int,long double)> project=[&](int i,int rank,int m,long double w){
            if(i==L){coupled[path].add(w);return;}
            for(auto c:expansion[term.ops[i]]){
                int k=h.tensors[c.tensor].rank.z;
                for(int r=std::max(std::abs(rank-k),std::abs(m+c.m));r<=rank+k;r+=2){
                    auto v=cg(rank,m,k,c.m,r);
                    if(v==0)continue;
                    path[i]={c.tensor,r};
                    project(i+1,r,m+c.m,w*c.weight*v);
                }
            }
        };
        if(term.weight!=0)project(0,0,0,term.weight);
    }
    Trie root;
    // The coupled tensor products are an orthogonal operator basis. All
    // coefficients with non-scalar final rank must vanish, including
    // cancellations across independently supplied OpSum terms.
    for(const auto& [p,w]:coupled){
        long double tolerance=64*std::numeric_limits<Real>::epsilon()*w.absolute;
        if(std::abs(w.value)<=tolerance)continue;
        if(p.back().second!=0){if(observable)continue;throw std::invalid_argument("complete Hamiltonian violates SU(2) spin rotation symmetry");}
        Trie* t=&root;
        for(auto step:p){auto& child=t->children[step];if(!child)child=std::make_unique<Trie>();t=child.get();}
        t->weight+=Real(w.value);
    }
    h.flux.resize(L+1);h.edges.resize(L);h.flux[L].push_back({});
    using EdgeKey=std::tuple<int,int,Real>;
    using NodeKey=std::pair<Q,std::vector<EdgeKey>>;
    std::vector<std::map<NodeKey,int>> canonical(L);
    std::function<std::pair<int,Real>(const Trie&,int,Q)> finish=[&](const Trie& t,int i,Q q)->std::pair<int,Real>{
        if(i==L)return {0,t.weight};
        std::vector<EdgeKey> keys;
        for(auto& [step,child]:t.children){
            auto [op,rank]=step;
            auto [next,w]=finish(*child,i+1,{q.n+h.tensors[op].rank.n,rank});
            if(w!=0)keys.emplace_back(op,next,w);
        }
        if(keys.empty())return {0,0};
        Real scale=0;
        for(auto& [op,next,w]:keys)if(std::abs(w)>std::abs(scale))scale=w;
        for(auto& [op,next,w]:keys)w/=scale;
        NodeKey key{q,keys};
        auto& table=canonical[i];
        if(auto it=table.find(key);it!=table.end())return {it->second,scale};
        int id=int(h.flux[i].size());
        table.emplace(std::move(key),id);h.flux[i].push_back(q);
        for(auto [op,next,w]:keys)h.edges[i].push_back({id,next,op,w});
        return {id,scale};
    };
    auto [id,scale]=finish(root,0,{});
    if(scale==0){
        for(auto& f:h.flux)f={{}};
        for(auto& e:h.edges)e.clear();
        // Keep a zero scalar term so a zero Hamiltonian still has a layout.
        for(int i=0;i<L;++i)h.edges[i].push_back({0,0,0,i==0?0.0:1.0});
    }else{
        if(id!=0||h.flux[0].size()!=1)throw std::logic_error("invalid reduced MPO root");
        for(auto&e:h.edges[0])e.weight*=scale;
    }
    if(scale!=0&&compression!="raw")compress_mpo(h,compression!="proportional");
    h.prefix_identity.resize(L+1);h.suffix_identity.resize(L+1);
    for(int i=0;i<=L;++i){
        h.prefix_identity[i].assign(h.flux[i].size(),{true,0});
        h.suffix_identity[i].assign(h.flux[i].size(),{true,0});
    }
    h.prefix_identity[0][0]={true,1};h.suffix_identity[L][0]={true,1};
    for(int i=0;i<L;++i)for(auto e:h.edges[i]){
        auto a=h.prefix_identity[i][e.from];auto& b=h.prefix_identity[i+1][e.to];
        if(!a.identity||e.op!=0)b.identity=false;else if(b.identity)b.scale+=a.scale*e.weight;
    }
    for(int i=L-1;i>=0;--i)for(auto e:h.edges[i]){
        auto a=h.suffix_identity[i+1][e.to];auto& b=h.suffix_identity[i][e.from];
        if(!a.identity||e.op!=0)b.identity=false;else if(b.identity)b.scale+=a.scale*e.weight;
    }
    return h;
}

Real matrix_element(const Compiled& h,ArrayView<const int> out,ArrayView<const int> in){
    if(out.size()!=size_t(h.sites.count)||in.size()!=out.size())throw std::invalid_argument("configuration length");
    thread_local ClebschGordan cg;
    std::vector<long double> v{1};
    int m=0;
    for(int i=0;i<h.sites.count;++i){
        auto bra=magnetic(h.sites.kind,out[i]),ket=magnetic(h.sites.kind,in[i]);
        int q=bra.m-ket.m;
        std::vector<long double> next(h.flux[i+1].size());
        for(auto e:h.edges[i]){
            const auto& t=h.tensors[e.op];
            if(v[e.from]==0||std::abs(q)>t.rank.z||((q+t.rank.z)&1))continue;
            auto x=t.components[(q+t.rank.z)/2](out[i],in[i]);
            if(x!=0)next[e.to]+=v[e.from]*e.weight*x*cg(h.flux[i][e.from].z,m,t.rank.z,q,h.flux[i+1][e.to].z);
        }
        v=std::move(next);m+=q;
    }
    return Real(v[0]);
}
}
