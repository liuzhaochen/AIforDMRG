#pragma once
#include "su2.hpp"
#include <limits>

namespace aifordmrg {
// At one cut, partner(-m) = scale[m] * channel(m)^T.
struct AdjointChannel {
    int partner=-1;
    std::vector<Real> scale;
    Real error=0;
};
struct MPOAdjoints {
    std::vector<std::vector<AdjointChannel>> prefix,suffix;
};

namespace adjoint_detail {
struct Expression {int id=-1;long double scale=0,error=0;};
using Atom=std::pair<int,int>;
using Recipe=std::map<Atom,long double>;
using Key=std::vector<std::pair<Atom,long double>>;
using Bounds=std::array<long double,16>;
inline long double matrix_bound(const Bounds& a,int d){
    long double rows=0,cols=0;
    for(int r=0;r<d;++r){
        long double row=0,col=0;
        for(int c=0;c<d;++c){row+=a[r+d*c];col+=a[c+d*r];}
        rows=std::max(rows,row);cols=std::max(cols,col);
    }
    return std::sqrt(rows*cols);
}
struct CanonicalRecipes {
    std::map<Key,int> exact;
    std::map<std::vector<Atom>,std::vector<int>> by_support;
    std::vector<Key> keys;
    std::vector<long double> norms;
};
inline Expression canonicalize(const Recipe& recipe,const Bounds& inherited,CanonicalRecipes& ids,
        const std::vector<long double>&previous_norms,int d,bool roundoff){
    long double scale=0;
    Key key;
    for(auto [atom,w]:recipe)if(w!=0){
        if(std::abs(w)>std::abs(scale))scale=w;
        key.push_back({atom,w});
    }
    long double error=matrix_bound(inherited,d);
    if(scale==0)return {-1,0,error};
    for(auto& item:key)item.second/=scale;
    if(auto it=ids.exact.find(key);it!=ids.exact.end())return {it->second,scale,error};
    std::vector<Atom> support;
    Bounds norm{};
    for(auto [atom,w]:key){support.push_back(atom);norm[atom.second]+=std::abs(w)*previous_norms[atom.first];}
    if(roundoff){
        constexpr long double tolerance=16*std::numeric_limits<Real>::epsilon();
        auto it=ids.by_support.find(support);
        if(it!=ids.by_support.end())for(int id:it->second){
            const auto& ref=ids.keys[id];
            Bounds difference{};bool same=true;
            for(size_t j=0;j<key.size();++j){
                auto [atom,w]=key[j];long double delta=std::abs(w-ref[j].second);
                if(delta>tolerance*std::max(std::abs(w),std::abs(ref[j].second))){same=false;break;}
                difference[atom.second]+=delta*previous_norms[atom.first];
            }
            if(same)return {id,scale,error+std::abs(scale)*matrix_bound(difference,d)};
        }
    }
    int id=int(ids.keys.size());
    ids.exact.emplace(key,id);ids.keys.push_back(std::move(key));ids.norms.push_back(matrix_bound(norm,d));
    if(roundoff)ids.by_support[std::move(support)].push_back(id);
    return {id,scale,error};
}
inline std::vector<int> offsets(const std::vector<Q>& flux,bool reduced){
    std::vector<int> result(flux.size()+1);
    for(int j=0;j<int(flux.size());++j)result[j+1]=result[j]+(reduced?flux[j].z+1:1);
    return result;
}
inline std::vector<AdjointChannel> partners(const std::vector<Q>&flux,bool reduced,
        const std::vector<int>&offset,const std::vector<Expression>&normal,const std::vector<Expression>&transposed,
        const std::vector<long double>&norms){
    std::vector<AdjointChannel> result(flux.size());
    auto compare=[&](int a,int b,AdjointChannel&proof){
        if(flux[a].n!=-flux[b].n||(reduced?flux[a].z!=flux[b].z:flux[a].z!=-flux[b].z))return false;
        int n=offset[a+1]-offset[a];proof.scale.resize(n);
        for(int m=0;m<n;++m){
            auto x=transposed[offset[a]+m],y=normal[offset[b]+n-1-m];
            if(x.id<0||x.id!=y.id)return false;
            long double ratio=y.scale/x.scale;
            Real scale=Real(ratio);
            long double norm=std::abs(y.scale)*norms[y.id],error=y.error+std::abs(ratio)*x.error;
            error+=std::abs(ratio-scale)*std::abs(x.scale)*norms[x.id];
            if(!std::isfinite(scale)||scale==0||!std::isfinite(norm)||!std::isfinite(error)||
               !(error<=128*std::numeric_limits<Real>::epsilon()*norm))return false;
            proof.scale[m]=scale;proof.error=std::max(proof.error,Real(error));
        }
        proof.partner=b;
        return true;
    };
    for(int a=0;a<int(flux.size());++a){
        if(result[a].partner>=0)continue;
        for(int b=a+1;b<int(flux.size());++b){
            if(result[b].partner>=0)continue;
            AdjointChannel ab,ba;
            if(compare(a,b,ab)&&compare(b,a,ba)){
                result[a]=std::move(ab);result[b]=std::move(ba);break;
            }
        }
        if(result[a].partner<0){
            AdjointChannel self;
            if(compare(a,a,self))result[a]=std::move(self);
        }
    }
    return result;
}

// Some equivalent prefix operators have different intermediate channel
// decompositions. For a bounded number of sparse product strings, compare
// their fully expanded symbolic coefficients in a common local basis.
// The sum of coefficient differences times product operator norm bounds
// bounds the error, even if the local symbols are not orthogonal.
inline void complete_reduced_adjoints(const Compiled&h,bool forward,std::vector<std::vector<AdjointChannel>>&result){
    struct Symbol {int id=-1;long double scale=0;};
    using Words=std::map<int,long double>;
    const int L=h.sites.count,d=h.sites.kind==SiteKind::Electron?4:2;
    std::map<std::vector<long double>,int> symbol_ids;
    std::vector<long double> symbol_norms;
    auto symbol=[&](const Mat&a,bool transpose){
        std::vector<long double> key(size_t(d)*d);long double scale=0;
        for(int c=0;c<d;++c)for(int r=0;r<d;++r){
            long double w=transpose?a(c,r):a(r,c);
            key[r+d*c]=w;if(std::abs(w)>std::abs(scale))scale=w;
        }
        if(scale==0)return Symbol{};
        Bounds bound{};
        for(size_t j=0;j<key.size();++j){key[j]/=scale;bound[j]=std::abs(key[j]);}
        auto[it,fresh]=symbol_ids.emplace(std::move(key),int(symbol_ids.size()));
        if(fresh)symbol_norms.push_back(matrix_bound(bound,d));
        return Symbol{it->second,scale};
    };
    std::vector<std::vector<std::array<Symbol,2>>> symbols(h.tensors.size());
    for(size_t t=0;t<h.tensors.size();++t)for(const auto&a:h.tensors[t].components)
        symbols[t].push_back({symbol(a,false),symbol(a,true)});
    auto previous=offsets(h.flux[forward?0:L],true);
    std::vector<Words> normal(previous.back()),transposed(previous.back());
    normal[0][0]=1;transposed[0][0]=1;
    std::vector<long double> previous_norms{1};
    su2::ClebschGordan cg;
    constexpr size_t work_limit=1000000,total_limit=4000000;
    size_t total_work=0;
    for(int step=0;step<L;++step){
        int site=forward?step:L-1-step,cut=forward?site+1:site;
        auto offset=offsets(h.flux[cut],true);
        std::vector<Words> next(offset.back()),adjoints(offset.back());
        std::map<Atom,int> word_ids;
        std::vector<long double> norms;
        size_t work=0;
        auto extend=[&](const Words&src,Words&dst,Symbol local,long double weight){
            if(local.id<0)return;
            work+=src.size();total_work+=src.size();if(work>work_limit||total_work>total_limit)return;
            for(auto [word,w]:src){
                if(w==0)continue;
                auto[it,fresh]=word_ids.emplace(Atom{word,local.id},int(word_ids.size()));
                if(fresh)norms.push_back(previous_norms[word]*symbol_norms[local.id]);
                dst[it->second]+=w*weight*local.scale;
            }
        };
        for(auto e:h.edges[site]){
            int na=h.flux[site][e.from].z,nb=h.flux[site+1][e.to].z,rank=h.tensors[e.op].rank.z;
            for(int ia=0;ia<=na;++ia)for(int ib=0;ib<=nb;++ib){
                int ma=2*ia-na,mb=2*ib-nb,q=mb-ma;
                if(std::abs(q)>rank||((rank+q)&1))continue;
                long double weight=e.weight*cg(na,ma,rank,q,nb);if(weight==0)continue;
                auto local=symbols[e.op][(rank+q)/2];
                int in=forward?previous[e.from]+ia:previous[e.to]+ib;
                int out=forward?offset[e.to]+ib:offset[e.from]+ia;
                extend(normal[in],next[out],local[0],weight);
                extend(transposed[in],adjoints[out],local[1],weight);
            }
            if(work>work_limit||total_work>total_limit)return;
        }
        auto compare=[&](int a,int b,AdjointChannel&proof){
            const auto& flux=h.flux[cut];
            if(flux[a].n!=-flux[b].n||flux[a].z!=flux[b].z)return false;
            int n=flux[a].z+1;proof.scale.resize(n);
            for(int m=0;m<n;++m){
                const auto& x=adjoints[offset[a]+m];const auto& y=next[offset[b]+n-1-m];
                int pivot=-1;long double maximum=0;
                for(auto [k,v]:x)if(std::abs(v)*norms[k]>maximum){maximum=std::abs(v)*norms[k];pivot=k;}
                auto p=y.find(pivot);
                if(pivot<0||p==y.end())return false;
                Real scale=Real(p->second/x.at(pivot));if(!std::isfinite(scale)||scale==0)return false;
                long double error=0,magnitude=0;
                for(auto [k,v]:x){
                    auto it=y.find(k);long double w=it==y.end()?0:it->second;
                    error+=std::abs(w-scale*v)*norms[k];magnitude+=std::abs(w)*norms[k];
                }
                for(auto [k,v]:y)if(!x.count(k)){error+=std::abs(v)*norms[k];magnitude+=std::abs(v)*norms[k];}
                if(!std::isfinite(error)||!std::isfinite(magnitude)||!(error<=128*std::numeric_limits<Real>::epsilon()*magnitude))return false;
                proof.scale[m]=scale;proof.error=std::max(proof.error,Real(error));
            }
            proof.partner=b;
            return true;
        };
        auto& p=result[cut];
        for(int a=0;a<int(p.size());++a)if(p[a].partner<0){
            for(int b=a+1;b<int(p.size());++b)if(p[b].partner<0){
                AdjointChannel ab,ba;
                if(compare(a,b,ab)&&compare(b,a,ba)){p[a]=std::move(ab);p[b]=std::move(ba);break;}
            }
            if(p[a].partner<0){AdjointChannel self;if(compare(a,a,self))p[a]=std::move(self);}
        }
        normal=std::move(next);transposed=std::move(adjoints);
        previous=std::move(offset);previous_norms=std::move(norms);
    }
}
}

// Recursively compare proportional sparse expressions for the physical
// prefix/suffix operators and their transposes. Each local matrix is
// expanded in elementary matrix units, including magnetic CG factors.
// Equal normalized recipes prove equality without materializing a
// physical operator. Optionally accept coefficient-level roundoff with
// an accumulated spectral norm bound on the resulting operator error.
inline MPOAdjoints mpo_adjoints(const Compiled& h,bool roundoff=false){
    using namespace adjoint_detail;
    const int L=h.sites.count;
    const bool reduced=reduced_spin(h.sector.mode);
    const int d=h.sites.kind==SiteKind::Electron?4:2;
    MPOAdjoints proofs;
    proofs.prefix.resize(L+1);proofs.suffix.resize(L+1);
    su2::ClebschGordan cg;
    for(bool forward:{true,false}){
        auto& result=forward?proofs.prefix:proofs.suffix;
        int cut=forward?0:L;
        auto previous=offsets(h.flux[cut],reduced);
        std::vector<Expression> normal(previous.back(),{0,1}),transposed=normal;
        std::vector<long double> previous_norms{1};
        result[cut]=partners(h.flux[cut],reduced,previous,normal,transposed,previous_norms);
        for(int step=0;step<L;++step){
            int site=forward?step:L-1-step,next=forward?site+1:site;
            auto offset=offsets(h.flux[next],reduced);
            std::vector<Recipe> recipes(offset.back()),adjoints(offset.back());
            std::vector<Bounds> normal_errors(offset.back()),adjoint_errors(offset.back());
            for(auto e:h.edges[site]){
                int na=reduced?h.flux[site][e.from].z:0,nb=reduced?h.flux[site+1][e.to].z:0;
                int rank=reduced?h.tensors[e.op].rank.z:0;
                for(int ia=0;ia<=na;++ia)for(int ib=0;ib<=nb;++ib){
                    int ma=2*ia-na,mb=2*ib-nb,q=mb-ma;
                    if(std::abs(q)>rank||((rank+q)&1))continue;
                    long double weight=e.weight*(reduced?cg(na,ma,rank,q,nb):1.L);
                    if(weight==0)continue;
                    const Mat& local=reduced?h.tensors[e.op].components[(rank+q)/2]:h.operators[e.op].matrix;
                    int in=forward?previous[e.from]+ia:previous[e.to]+ib;
                    int out=forward?offset[e.to]+ib:offset[e.from]+ia;
                    auto a=normal[in],b=transposed[in];
                    for(int c=0;c<d;++c)for(int r=0;r<d;++r){
                        long double w=weight*local(r,c);if(w==0)continue;
                        if(a.id>=0)recipes[out][{a.id,r+d*c}]+=w*a.scale;
                        if(b.id>=0)adjoints[out][{b.id,c+d*r}]+=w*b.scale;
                        normal_errors[out][r+d*c]+=std::abs(w)*a.error;
                        adjoint_errors[out][c+d*r]+=std::abs(w)*b.error;
                    }
                }
            }
            CanonicalRecipes ids;
            normal.resize(offset.back());transposed.resize(offset.back());
            for(int j=0;j<offset.back();++j){
                normal[j]=canonicalize(recipes[j],normal_errors[j],ids,previous_norms,d,roundoff);
                transposed[j]=canonicalize(adjoints[j],adjoint_errors[j],ids,previous_norms,d,roundoff);
            }
            result[next]=partners(h.flux[next],reduced,offset,normal,transposed,ids.norms);
            previous_norms=std::move(ids.norms);
            previous=std::move(offset);
        }
        if(roundoff&&reduced&&std::any_of(result.begin(),result.end(),[](const auto& cut){
            return std::any_of(cut.begin(),cut.end(),[](const auto& p){return p.partner<0;});
        }))complete_reduced_adjoints(h,forward,result);
    }
    return proofs;
}
}
