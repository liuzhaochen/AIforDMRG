#include "model.hpp"
#include "su2.hpp"
#include <functional>
#include <limits>
#include <set>

namespace aifordmrg {
Mat identity(int d){Mat result(d,d);for(int i=0;i<d;++i)result(i,i)=1;return result;}
static Mat multiply(const Mat&a,const Mat&b){
    Mat c(a.rows,b.cols);
    for(int j=0;j<b.cols;++j)for(int k=0;k<a.cols;++k)for(int i=0;i<a.rows;++i)
        c(i,j)+=a(i,k)*b(k,j);
    return c;
}
static Mat transpose(const Mat&a){
    Mat t(a.cols,a.rows);
    for(int j=0;j<a.cols;++j)for(int i=0;i<a.rows;++i)t(j,i)=a(i,j);
    return t;
}
void OpSum::add_product(Real coefficient,std::vector<LocalOp> ops){
    if(!std::isfinite(coefficient))throw std::invalid_argument("nonfinite Hamiltonian coefficient");
    for(auto&op:ops)if(op.site<0||op.site>=sites.count)throw std::invalid_argument("operator site out of range");
    if(coefficient!=0)terms.push_back({coefficient,std::move(ops)});
}
Mat local_operator(SiteKind kind,const LocalOp& op){
    const int d=kind==SiteKind::Electron?4:2;
    if(op.code==Code::Registered){
        if(op.matrix.rows!=d||op.matrix.cols!=d||op.matrix.data.size()!=size_t(d*d))
            throw std::invalid_argument("registered local matrix has wrong shape");
        for(int i=0;i<d;++i)for(int j=0;j<d;++j){
            double x=op.matrix(i,j);
            if(!std::isfinite(x))throw std::invalid_argument("nonfinite local matrix");
            if(x!=0&&kind==SiteKind::Electron&&bool((__builtin_popcountll(unsigned(i))^__builtin_popcountll(unsigned(j)))&1)!=op.odd)
                throw std::invalid_argument("registered local operator parity mismatch");
        }
        if(kind==SiteKind::SpinHalf&&op.odd)throw std::invalid_argument("odd fermionic operator on spin sites");
        return op.matrix;
    }
    Mat a(d,d);
    if(op.code==Code::Id)return identity(d);
    if(kind==SiteKind::SpinHalf){
        if(op.code==Code::Sz){a(0,0)=0.5;a(1,1)=-0.5;}
        else if(op.code==Code::Sp)a(0,1)=1;
        else if(op.code==Code::Sm)a(1,0)=1;
        else throw std::invalid_argument("electron operator on spin site");
        return a;
    }
    if(op.code==Code::C||op.code==Code::Cdag){
        int b=1<<int(op.spin);
        for(int j=0;j<4;++j)if(!(j&b))
            a(j,j|b)=(__builtin_popcountll(unsigned(j&(b-1)))&1)?-1:1;
        return op.code==Code::C?a:transpose(a);
    }
    if(op.code==Code::Sp){a(1,2)=1;return a;}
    if(op.code==Code::Sm){a(2,1)=1;return a;}
    for(int j=0;j<4;++j){
        int u=j&1,v=(j>>1)&1;
        switch(op.code){
        case Code::N:a(j,j)=u+v;break;
        case Code::Nup:a(j,j)=u;break;
        case Code::Ndn:a(j,j)=v;break;
        case Code::Double:a(j,j)=u*v;break;
        case Code::Sz:a(j,j)=0.5*(u-v);break;
        default:throw std::invalid_argument("unknown electron operator");
        }
    }
    return a;
}
std::vector<Q> physical_charges(SiteKind kind,Mode mode){
    if(mode==Mode::ChargeSpinSU2&&kind==SiteKind::Electron)return {{0,0},{1,1},{2,0}};
    if(mode==Mode::SpinSU2&&kind==SiteKind::SpinHalf)return {{0,1}};
    if(kind==SiteKind::SpinHalf){
        if(mode!=Mode::SpinSz)throw std::invalid_argument("spin sites require SpinSz");
        return {{0,1},{0,-1}};
    }
    if(mode==Mode::ChargeSz)return {{0,0},{1,1},{1,-1},{2,0}};
    if(mode==Mode::Charge)return {{0,0},{1,0},{1,0},{2,0}};
    throw std::invalid_argument("electron sites require Charge or ChargeSz");
}
static Real normalize_matrix(Mat&a){
    Real pivot=0;
    for(auto x:a.data){
        if(!std::isfinite(x))throw std::invalid_argument("nonfinite local operator product");
        if(std::abs(x)>std::abs(pivot))pivot=x;
    }
    if(pivot!=0)for(auto&v:a.data){v/=pivot;if(v==0)v=0;}
    return pivot;
}
static int intern(Compiled&h,Mat a,Q q){
    for(int i=0;i<int(h.operators.size());++i)
        if(h.operators[i].delta==q&&h.operators[i].matrix.data==a.data)return i;
    LocalMatrix m{std::move(a),q,{}};
    for(int j=0;j<m.matrix.cols;++j)for(int i=0;i<m.matrix.rows;++i)
        if(m.matrix(i,j)!=0)m.entries.push_back({i,j,m.matrix(i,j)});
    h.operators.push_back(std::move(m));
    return int(h.operators.size())-1;
}
using Products=std::map<std::vector<int>,Real>;
static void prune(Products& p){for(auto i=p.begin();i!=p.end();)if(i->second==0)i=p.erase(i);else ++i;}

// Test whether a sum of products is zero by expanding in a basis at one
// site at a time. Only used for a nonzero symmetry/Hermiticity remainder.
// Local operator bases have dimension <=16, and equal suffixes are merged.
static bool zero_expression(const Compiled& h,const Products&p){
    if(p.empty())return true;
    if(p.size()==1)return p.begin()->second==0;
    const int L=h.sites.count;
    const int d=int(h.physical.size());
    using LD=long double;
    using P=std::map<std::vector<int>,LD>;
    P initial;for(auto&[s,w]:p)if(w!=0)initial[s]=w;
    // Recursive elimination of common local factors avoids exponential
    // expansion of long parity/identity strings.
    std::function<bool(const P&,int)> zero=[&](const P& terms,int pos){
        if(terms.empty())return true;
        if(pos==L){
            LD sum=0;for(auto&[s,w]:terms)sum+=w;
            return sum==0;
        }
        int first=terms.begin()->first[pos];
        bool common=true;
        for(auto&[s,w]:terms)if(s[pos]!=first){common=false;break;}
        if(common)return zero(terms,pos+1);
        for(int e=0;e<d*d;++e){
            P next;
            for(auto&[s,w]:terms){
                double a=h.operators[s[pos]].matrix.data[e];
                if(a!=0){
                    auto key=s;
                    key[pos]=0;
                    next[key]+=w*LD(a);
                }
            }
            for(auto i=next.begin();i!=next.end();)if(i->second==0)i=next.erase(i);else ++i;
            if(!zero(next,pos+1))return false;
        }
        return true;
    };
    return zero(initial,0);
}
struct Trie {
    std::map<int,std::unique_ptr<Trie>> children;
    Real weight=0;
};
static Compiled compile_abelian(const OpSum& model,Sector sector,bool observable,int adjoint_sign=1){
    Compiled h{model.sites,sector,physical_charges(model.sites.kind,sector.mode)};
    const int L=model.sites.count,d=int(h.physical.size());
    std::set<Q> feasible{{}};
    for(int i=0;i<L;++i){
        std::set<Q> next;
        for(auto a:feasible)for(auto b:h.physical)next.insert(a+b);
        feasible=std::move(next);
    }
    if(!(feasible.find(sector.target)!=feasible.end()))throw std::invalid_argument("invalid target sector");
    intern(h,identity(d),{});
    Products all;
    Mat parity=identity(d);
    if(d==4){parity(1,1)=-1;parity(2,2)=-1;}
    for(auto&term:model.terms){
        std::vector<Mat> factors(L,identity(d));
        for(auto&op:term.ops){
            auto a=local_operator(model.sites.kind,op);
            bool odd=op.code==Code::C||op.code==Code::Cdag||(op.code==Code::Registered&&op.odd);
            if(odd)for(int i=0;i<op.site;++i)factors[i]=multiply(factors[i],parity);
            factors[op.site]=multiply(factors[op.site],a);
        }
        std::vector<std::vector<std::pair<int,Real>>> components(L);
        bool vanish=false;
        for(int i=0;i<L;++i){
            std::map<Q,Mat> blocks;
            for(int j=0;j<d;++j)for(int k=0;k<d;++k){
                Real x=factors[i](k,j);if(x==0)continue;
                Q dq=h.physical[k]-h.physical[j];
                auto [it,inserted]=blocks.try_emplace(dq,d,d);
                it->second(k,j)=x;
            }
            if(blocks.empty()){vanish=true;break;}
            for(auto&[dq,a]:blocks){Real w=normalize_matrix(a);components[i].push_back({intern(h,std::move(a),dq),w});}
        }
        if(vanish)continue;
        std::vector<int> sequence(L);
        std::function<void(int,Real)> expand=[&](int i,Real w){
            if(i==L){all[sequence]+=w;return;}
            for(auto [id,v]:components[i]){sequence[i]=id;expand(i+1,w*v);}
        };
        expand(0,term.weight);
    }
    prune(all);
    Products forbidden,allowed;
    for(auto&[s,w]:all){
        Q dq{};
        for(int id:s)dq=dq+h.operators[id].delta;
        (dq==Q{}?allowed:forbidden)[s]+=w;
    }
    if(!observable&&!zero_expression(h,forbidden))throw std::invalid_argument("complete Hamiltonian violates requested conserved charge or spin projection");
    if(!observable){Products anti=allowed;
    for(auto&[s,w]:allowed){
        std::vector<int> t;Real scale=w;
        for(int id:s){auto a=transpose(h.operators[id].matrix);Q q=Q{}-h.operators[id].delta;scale*=normalize_matrix(a);t.push_back(intern(h,std::move(a),q));}
        anti[t]-=adjoint_sign*scale;
    }
    prune(anti);
    if(!zero_expression(h,anti))throw std::invalid_argument(adjoint_sign==1?"Hamiltonian is not real Hermitian":"imaginary Hamiltonian part is not skew symmetric");
    }
    if(allowed.empty())allowed[std::vector<int>(L,0)]=0;
    Trie root;
    for(auto&[s,w]:allowed){
        h.products.push_back({s,w});
        Trie* t=&root;
        for(int id:s){auto& child=t->children[id];if(!child)child=std::make_unique<Trie>();t=child.get();}
        t->weight+=w;
    }
    h.flux.resize(L+1);h.edges.resize(L);
    h.flux[L].push_back({});
    using EdgeKey=std::tuple<int,int,Real>;
    using NodeKey=std::pair<Q,std::vector<EdgeKey>>;
    std::vector<std::map<NodeKey,int>> canonical(L);
    std::function<std::pair<int,Real>(const Trie&,int,Q)> finish=[&](const Trie&t,int k,Q q)->std::pair<int,Real>{
        if(k==L)return {0,t.weight};
        std::vector<EdgeKey> keys;
        for(auto&[op,child]:t.children){
            auto [next,w]=finish(*child,k+1,q+h.operators[op].delta);
            if(w!=0)keys.emplace_back(op,next,w);
        }
        if(keys.empty())return {0,0};
        Real scale=0;
        for(auto&[op,next,w]:keys)if(std::abs(w)>std::abs(scale))scale=w;
        for(auto&[op,next,w]:keys)w/=scale;
        NodeKey key{q,keys};
        auto& table=canonical[k];
        if(auto it=table.find(key);it!=table.end())return {it->second,scale};
        int index=int(h.flux[k].size());
        table.emplace(std::move(key),index);h.flux[k].push_back(q);
        for(auto [op,next,w]:keys)h.edges[k].push_back({index,next,op,w});
        return {index,scale};
    };
    auto [rootid,scale]=finish(root,0,{});
    if(scale==0){
        for(auto& f:h.flux)f={{}};
        for(auto& e:h.edges)e.clear();
        for(int i=1;i<L;++i)h.edges[i].push_back({0,0,0,1});
    }else{
        if(rootid!=0||h.flux[0].size()!=1)throw std::logic_error("invalid MPO root");
        for(auto&e:h.edges[0])e.weight*=scale;
    }
    // Conservative structural proof: every path to/from the channel
    // consists solely of identity operators, with arbitrary scalar weights.
    h.prefix_identity.resize(L+1);h.suffix_identity.resize(L+1);
    for(int i=0;i<=L;++i){
        h.prefix_identity[i].assign(h.flux[i].size(),{true,0});
        h.suffix_identity[i].assign(h.flux[i].size(),{true,0});
    }
    h.prefix_identity[0][0]={true,1};h.suffix_identity[L][0]={true,1};
    for(int i=0;i<L;++i)for(auto e:h.edges[i]){
        auto a=h.prefix_identity[i][e.from];auto&b=h.prefix_identity[i+1][e.to];
        if(!a.identity||e.op!=0)b.identity=false;
        else if(b.identity)b.scale+=a.scale*e.weight;
    }
    for(int i=L-1;i>=0;--i)for(auto e:h.edges[i]){
        auto a=h.suffix_identity[i+1][e.to];auto&b=h.suffix_identity[i][e.from];
        if(!a.identity||e.op!=0)b.identity=false;
        else if(b.identity)b.scale+=a.scale*e.weight;
    }
    return h;
}
Compiled compile(const OpSum&model,Sector sector){
    return reduced_spin(sector.mode)?su2::compile_reduced(model,sector):compile_abelian(model,sector,false);
}
Compiled compile_observable(const OpSum&model,Sector sector){
    return reduced_spin(sector.mode)?su2::compile_reduced(model,sector,"auto",true):compile_abelian(model,sector,true);
}
Compiled compile_skew(const OpSum&model,Sector sector){
    return reduced_spin(sector.mode)?su2::compile_reduced(model,sector,"auto",false,-1):compile_abelian(model,sector,false,-1);
}
Real Compiled::matrix_element(ArrayView<const int> out,ArrayView<const int> in)const{
    if(reduced_spin(sector.mode))return su2::matrix_element(*this,out,in);
    if(out.size()!=size_t(sites.count)||in.size()!=out.size())throw std::invalid_argument("configuration length");
    std::vector<Real> v{1};
    for(int i=0;i<sites.count;++i){
        if(out[i]<0||in[i]<0||out[i]>=int(physical.size())||in[i]>=int(physical.size()))throw std::invalid_argument("configuration local state");
        std::vector<Real> next(flux[i+1].size());
        for(auto e:edges[i])next[e.to]+=v[e.from]*e.weight*operators[e.op].matrix(out[i],in[i]);
        v=std::move(next);
    }
    return v[0];
}
}
