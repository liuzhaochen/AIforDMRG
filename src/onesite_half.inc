// Directional, symmetry-resolved LW / WR blocks. The exterior bond and
// its environment stay fixed until the center has moved to its neighbor.
struct HalfSiteBlock {
    int source,target,in,out,channel,recipe=-1;
    const Mat* matrix=nullptr;
    Real weight=0;
    ScalarChannel proof;
};
struct HalfSiteGraph {
    std::vector<HalfSiteBlock> blocks;
    std::vector<Mat> matrices;
};
struct HalfSiteAtom {const Mat* matrix;Real weight;ScalarChannel proof;};
struct HalfSiteLink {int source,target,in,out,channel,exterior_channel,ket,bra;Real weight;};
struct HalfSiteCache {
    std::vector<Q> labels;
    std::vector<HalfSiteLink> links;
    fast::DirectionCache direction;
    bool ready=false;
};

template<class EnvType,class Execution>
static HalfSiteGraph build_half_site(const State&s,int i,const EnvType&env,const std::vector<OneSiteTransition>&transitions,
        const OneSiteTruncation&trn,bool forward,const Options&o,Execution&execution,Timing&timing,HalfSiteCache* cache=nullptr){
    auto start=Clock::now();
    const auto& h=s.H;const auto& ext=s.bonds[forward?i:i+1];
    constexpr bool reduced=std::is_same_v<EnvType,ReducedEnv>;
    const int in_cut=forward?i:i+1,out_cut=forward?i+1:i,ns=int(ext.labels.size()),channels=int(h.flux[out_cut].size());
    const auto& proofs=forward?h.prefix_identity[i]:h.suffix_identity[i+1];
    const bool identities=o.environment!="serial"&&o.environment!="parallel";
    using Key=std::array<int,5>;
    std::map<Key,std::vector<HalfSiteAtom>> groups;
    bool hit=cache&&cache->ready&&cache->labels==ext.labels;
    if(hit){
        ++timing.plan_cache_hits;
        for(const auto& l:cache->links)if(auto e=one_site_env(env,l.exterior_channel,l.ket,l.bra))
            groups[{l.source,l.target,l.in,l.out,l.channel}].push_back({e,l.weight,identities?proofs[l.exterior_channel]:ScalarChannel{}});
    }else{
    if(cache){++timing.plan_cache_misses;cache->labels=ext.labels;cache->links.clear();}
    auto matches=one_site_matches(ext,h.flux[in_cut],reduced);
    std::vector<std::vector<int>> targets(trn.sectors.size()*channels);
    for(int sg=0;sg<int(trn.sectors.size());++sg)for(int c=0;c<channels;++c){
        auto add=[&](Q q){auto it=trn.ids.find(q);if(it!=trn.ids.end())targets[size_t(sg)*channels+c].push_back(it->second);};
        if(reduced)for(auto q:su2::fuse(trn.sectors[sg].label,h.flux[out_cut][c]))add(q);
        else add(trn.sectors[sg].label+h.flux[out_cut][c]);
    }
    for(auto t:transitions){int cin=forward?t.from:t.to,cout=forward?t.to:t.from;
        for(int sg=0;sg<int(trn.sectors.size());++sg){const auto&g=trn.sectors[sg];
            const auto& dst=targets[size_t(sg)*channels+cout];if(dst.empty())continue;
            for(int a=0;a<int(g.segments.size());++a){auto seg=g.segments[a];if(seg.p!=t.p)continue;
                for(int bra:matches[size_t(cin)*ns+seg.external]){
                    const Mat* e=one_site_env(env,cin,seg.external,bra);if(!e&&!cache)continue;
                    for(int j:dst){const auto&b=trn.sectors[j];auto it=b.row_ids.find({t.po,bra});if(it==b.row_ids.end())continue;
                        Real w=forward?one_site_weight(h,i,t,ext.labels[seg.external],ext.labels[bra],g.label,b.label,execution):
                            one_site_weight(h,i,t,g.label,b.label,ext.labels[seg.external],ext.labels[bra],execution);
                        if(w!=0){
                            if(cache)cache->links.push_back({sg,j,a,it->second,cout,cin,seg.external,bra,w});
                            if(e)groups[{sg,j,a,it->second,cout}].push_back({e,w,identities?proofs[cin]:ScalarChannel{}});
                        }
                    }
                }
            }
        }
    }
    if(cache)cache->ready=true;
    }
    HalfSiteGraph graph;
    using RecipeKey=std::vector<std::pair<uintptr_t,Real>>;
    std::map<RecipeKey,int> recipe_ids;
    std::vector<std::vector<HalfSiteAtom>> recipes;
    graph.blocks.reserve(groups.size());
    for(auto&[key,atoms]:groups){
        timing.half_raw_terms+=atoms.size();
        std::sort(atoms.begin(),atoms.end(),[](auto a,auto b){return std::less<const Mat*>{}(a.matrix,b.matrix);});
        size_t kept=0;
        for(size_t begin=0;begin<atoms.size();){size_t end=begin;long double weight=0;
            while(end<atoms.size()&&atoms[end].matrix==atoms[begin].matrix)weight+=atoms[end++].weight;
            if(weight!=0){auto a=atoms[begin];a.weight=Real(weight);atoms[kept++]=a;}begin=end;
        }
        atoms.resize(kept);if(atoms.empty())continue;
        auto [sg,tg,in,out,channel]=key;HalfSiteBlock block{sg,tg,in,out,channel};
        if(atoms.size()==1){auto a=atoms.front();block.matrix=a.matrix;block.weight=a.weight;block.proof=a.proof;}
        else{
            auto pivot=std::max_element(atoms.begin(),atoms.end(),[](auto a,auto b){return std::abs(a.weight)<std::abs(b.weight);});
            block.weight=pivot->weight;
            for(const auto& a:atoms)if(a.weight/block.weight==0){block.weight=1;break;}
            RecipeKey recipe;recipe.reserve(atoms.size());
            block.proof={true,0};
            for(auto& a:atoms){a.weight/=block.weight;recipe.emplace_back(reinterpret_cast<uintptr_t>(a.matrix),a.weight);
                block.proof.identity&=a.proof.identity;block.proof.scale+=a.weight*a.proof.scale;}
            auto [it,added]=recipe_ids.emplace(std::move(recipe),int(recipes.size()));
            if(added)recipes.push_back(std::move(atoms));block.recipe=it->second;
        }
        graph.blocks.push_back(block);
    }
    graph.matrices.resize(recipes.size());
    std::vector<int> order(recipes.size());std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int a,int b){return recipes[a].front().matrix->data.size()*recipes[a].size()>recipes[b].front().matrix->data.size()*recipes[b].size();});
    std::atomic<int> next{0};int nt=std::max(1,std::min(o.threads,int(order.size())));
    std::vector<std::exception_ptr> errors(recipes.size());
    #pragma omp parallel num_threads(nt) if(nt>1)
    {
        for(int k=next.fetch_add(1,std::memory_order_relaxed);k<int(order.size());k=next.fetch_add(1,std::memory_order_relaxed)){
            int j=order[k];auto& dest=graph.matrices[j];const auto& parts=recipes[j];const auto& first=*parts.front().matrix;
            try{
                dest=Mat(first.rows,first.cols);
                for(size_t v=0;v<dest.data.size();++v)dest.data[v]=parts.front().weight*first.data[v];
                for(size_t a=1;a<parts.size();++a){const auto& p=parts[a];const auto& m=*p.matrix;
                    if(m.rows!=dest.rows||m.cols!=dest.cols)throw std::logic_error("directional half matrix shape");
                    for(size_t v=0;v<dest.data.size();++v)dest.data[v]+=p.weight*m.data[v];
                }
            }catch(...){errors[j]=std::current_exception();}
        }
    }
    for(auto& e:errors)if(e)std::rethrow_exception(e);
    for(auto& b:graph.blocks)if(b.recipe>=0)b.matrix=&graph.matrices[b.recipe];
    timing.half_blocks+=graph.blocks.size();timing.half_recipes+=recipes.size();
    for(const auto&m:graph.matrices)timing.half_bytes+=m.data.size()*sizeof(Real);
    timing.half_build+=elapsed(start);return graph;
}

template<class EnvType,class Execution>
static Plan make_half_site_plan(const State&s,int i,const OneSiteLayout&layout,const OneSiteTruncation&trn,
        const HalfSiteGraph&graph,const EnvType&opposite,bool forward,const Options&o,Execution&execution,Timing&timing,fast::FastWorkspace&workspace,
        fast::DirectionCache* direction=nullptr){
    auto start=Clock::now();Plan plan;plan.n=layout.size;
    const auto& proofs=forward?s.H.suffix_identity[i+1]:s.H.prefix_identity[i];
    for(auto b:graph.blocks){const auto&g=trn.sectors[b.source];const auto&h=trn.sectors[b.target];
        if(g.old<0||h.old<0)continue;
        auto in=g.segments[b.in],out=h.segments[b.out];
        auto e=one_site_env(opposite,b.channel,g.old,h.old);if(!e)continue;
        int a=layout.find(in.p,forward?in.external:g.old,forward?g.old:in.external);
        int c=layout.find(out.p,forward?out.external:h.old,forward?h.old:out.external);
        if(a<0||c<0)throw std::logic_error("directional half layout mismatch");
        if(forward)plan.append(*b.matrix,*e,layout.blocks[a].offset,layout.blocks[c].offset,b.weight,b.proof,proofs[b.channel]);
        else plan.append(*e,*b.matrix,layout.blocks[a].offset,layout.blocks[c].offset,b.weight,proofs[b.channel],b.proof);
    }
    timing.plan_enumeration+=elapsed(start);
    ready_one_site_plan(plan,layout,o,execution,timing,workspace,direction,forward);return plan;
}

static void build_half_expansion(const Compiled&h,int cut,const HalfSiteGraph&graph,OneSiteTruncation&trn){
    expansion_columns(h,cut,trn,reduced_spin(h.sector.mode));
    for(auto& g:trn.sectors)g.fused_expansion=true;
    for(auto b:graph.blocks){const auto&g=trn.sectors[b.source];if(!g.keep)continue;
        auto& dst=trn.sectors[b.target];auto it=dst.col_ids.find({b.channel,b.source});if(it==dst.col_ids.end())continue;
        dst.terms.push_back({b.out,it->second,b.source,b.in,b.matrix,b.weight*(b.proof.identity?b.proof.scale:1),b.proof.identity});
    }
}

struct HalfEnvironmentJob {
    struct Stripe {std::vector<int> groups;int row=0,rows=0;bool bra=false;};
    Mat* output=nullptr;
    int source=-1,target=-1;
    bool bra=false,identity=false;
    Real scale=0;
    uint64_t cost=0,calls=0;
    std::vector<const HalfSiteBlock*> terms;
    std::vector<std::vector<const HalfSiteBlock*>> groups;
    std::vector<unsigned char> group_bra;
    std::vector<std::vector<int>> cached;
    std::vector<Stripe> stripes;
    std::vector<int> stripe_owner;
};
struct HalfEnvironmentProduct {
    const Mat* matrix;
    const Mat* tensor;
    int offset,m,n,k;
    bool bra;
    int uses=0;
    uint64_t cost()const{return 2ULL*m*n*k;}
};
struct HalfEnvironmentWorkspace {std::vector<Mat> cached,scratch;};
static std::pair<uint64_t,uint64_t> half_environment_group_cost(const OneSiteSector&src,const OneSiteSector&dst,
        const std::vector<const HalfSiteBlock*>&group,bool bra){
    if(group.empty())return {0,0};
    auto b=group.front();auto in=src.segments[b->in],out=dst.segments[b->out];
    uint64_t cost=2ULL*src.canonical.cols*dst.canonical.cols*(bra?in.dim:out.dim),calls=1;
    if(group.size()==1&&b->proof.identity)return {cost,calls};
    for(auto p:group){auto a=src.segments[p->in],c=dst.segments[p->out];
        if(p->proof.identity)cost+=2ULL*(bra?a.dim:c.dim)*(bra?dst.canonical.cols:src.canonical.cols);
        else{cost+=2ULL*a.dim*c.dim*(bra?dst.canonical.cols:src.canonical.cols);++calls;}
    }
    return {cost,calls};
}
static void choose_half_environment(HalfEnvironmentJob&job,const OneSiteTruncation&trn){
    const auto& src=trn.sectors[job.source];const auto& dst=trn.sectors[job.target];
    for(bool bra:{false,true}){
        std::vector<std::vector<const HalfSiteBlock*>> groups(bra?src.segments.size():dst.segments.size());
        for(auto p:job.terms)groups[bra?p->in:p->out].push_back(p);
        uint64_t cost=0,calls=0;
        for(auto&group:groups){auto [f,n]=half_environment_group_cost(src,dst,group,bra);cost+=f;calls+=n;}
        if(job.groups.empty()||cost<job.cost||(cost==job.cost&&calls<job.calls)){
            job.cost=cost;job.calls=calls;job.bra=bra;job.groups=std::move(groups);
        }
    }
    job.group_bra.assign(job.groups.size(),job.bra);
}
// Select individual contraction directions together with the reusable
// inner products and outer row groups. Compare to the existing whole-job
// direction before materializing the selected schedule.
static bool choose_global_half_environment(std::vector<HalfEnvironmentJob>&jobs,const OneSiteTruncation&trn,int ratio){
    struct Product {int uses=0,node=-1;uint64_t flops=0,words=0;bool bra=false;};
    struct Choice {int outer=-1,inner=-1;uint64_t unary=0;};
    struct Decision {int job,term;std::array<Choice,2> directions;};
    std::map<std::tuple<bool,int,int>,int> outer_ids;
    std::map<std::tuple<bool,uintptr_t,int,int>,int> product_ids;
    std::vector<std::pair<bool,uint64_t>> outer_cost;
    std::vector<Product> products;
    std::vector<Decision> decisions;
    std::vector<unsigned char> baseline;
    constexpr uint64_t launch=512;
    for(int j=0;j<int(jobs.size());++j){auto&job=jobs[j];if(job.identity)continue;
        const auto& src=trn.sectors[job.source];const auto&dst=trn.sectors[job.target];
        for(int t=0;t<int(job.terms.size());++t){auto p=job.terms[t];auto in=src.segments[p->in],out=dst.segments[p->out];Decision decision{j,t,{}};
            for(int d=0;d<2;++d){bool bra=d==0;auto&choice=decision.directions[d];
                int row=bra?p->in:p->out,inner_row=bra?p->out:p->in,sector=bra?job.target:job.source;
                int m=bra?in.dim:out.dim,n=bra?dst.canonical.cols:src.canonical.cols,k=bra?out.dim:in.dim;
                auto [oi,fresh]=outer_ids.emplace(std::tuple(bra,j,row),int(outer_cost.size()));
                if(fresh)outer_cost.emplace_back(bra,2ULL*src.canonical.cols*dst.canonical.cols*m+launch);
                choice.outer=oi->second;uint64_t words=uint64_t(m)*n;
                choice.unary=p->proof.identity?2*words:2*words*k+launch;
                if(!p->proof.identity){auto[pi,added]=product_ids.emplace(std::tuple(bra,reinterpret_cast<uintptr_t>(p->matrix),sector,inner_row),int(products.size()));
                    if(added)products.push_back({0,-1,2*words*k,words,bra});choice.inner=pi->second;++products[choice.inner].uses;}
            }
            decisions.push_back(decision);baseline.push_back(job.bra?0:1);
        }
    }
    auto profitable=[&](const Product&p,int uses){return uses>1&&p.flops*uint64_t(uses-1)>uint64_t(ratio)*8*p.words*(uses+1)+2*p.words*uses;};
    auto objective=[&](const std::vector<unsigned char>& directions){
        uint64_t cost=0;std::vector<int> uses(products.size());std::vector<bool> active(outer_cost.size());
        for(size_t j=0;j<decisions.size();++j){auto choice=decisions[j].directions[directions[j]];
            if(!active[choice.outer]){cost+=outer_cost[choice.outer].second;active[choice.outer]=true;}
            if(choice.inner>=0)++uses[choice.inner];else cost+=choice.unary;}
        for(size_t j=0;j<products.size();++j){auto p=products[j];int n=uses[j];if(!n)continue;
            cost+=profitable(p,n)?p.flops+launch+uint64_t(ratio)*8*p.words*(n+1)+2*p.words*n:uint64_t(n)*(p.flops+launch);}
        return cost;
    };
    fast::ContractionCut cut(2+int(decisions.size()));
    std::vector<int> outer_nodes;outer_nodes.reserve(outer_cost.size());
    for(auto[bra,cost]:outer_cost){int node=cut.vertex();outer_nodes.push_back(node);if(bra)cut.arc(node,1,cost);else cut.arc(0,node,cost);}
    for(auto&p:products)if(profitable(p,p.uses)){p.node=cut.vertex();uint64_t cost=p.flops+launch+uint64_t(ratio)*8*p.words;
        if(p.bra)cut.arc(p.node,1,cost);else cut.arc(0,p.node,cost);}
    constexpr uint64_t infinity=1ULL<<60;
    for(size_t j=0;j<decisions.size();++j)for(int d=0;d<2;++d){auto choice=decisions[j].directions[d];int node=2+int(j),outer=outer_nodes[choice.outer];
        if(d==0)cut.arc(node,outer,infinity);else cut.arc(outer,node,infinity);uint64_t unary=choice.unary;
        if(choice.inner>=0){auto p=products[choice.inner];if(p.node>=0){unary=(2+uint64_t(ratio)*8)*p.words;
            if(d==0)cut.arc(node,p.node,infinity);else cut.arc(p.node,node,infinity);}}
        if(d==0)cut.arc(node,1,unary);else cut.arc(0,node,unary);
    }
    cut.solve();std::vector<unsigned char> selected(decisions.size());
    for(size_t j=0;j<decisions.size();++j)selected[j]=cut.level[2+j]>=0?0:1;
    if(objective(selected)>=objective(baseline))return false;
    for(auto&job:jobs)if(!job.identity){job.groups.clear();job.group_bra.clear();job.cost=job.calls=0;}
    std::vector<int> group_ids(outer_cost.size(),-1);
    for(size_t j=0;j<decisions.size();++j){auto decision=decisions[j];auto&job=jobs[decision.job];int d=selected[j];
        int& group=group_ids[decision.directions[d].outer];if(group<0){group=int(job.groups.size());job.groups.emplace_back();job.group_bra.push_back(d==0);}
        job.groups[group].push_back(job.terms[decision.term]);}
    for(auto&job:jobs)if(!job.identity)for(size_t g=0;g<job.groups.size();++g){
        auto [cost,calls]=half_environment_group_cost(trn.sectors[job.source],trn.sectors[job.target],job.groups[g],job.group_bra[g]);job.cost+=cost;job.calls+=calls;
    }
    return true;
}
static std::vector<HalfEnvironmentProduct> select_half_products(std::vector<HalfEnvironmentJob>&jobs,const OneSiteTruncation&trn,int ratio,Timing&timing){
    std::map<std::tuple<bool,uintptr_t,int,int>,int> ids;
    std::vector<HalfEnvironmentProduct> all;
    for(auto&job:jobs)if(!job.identity){const auto&src=trn.sectors[job.source];const auto&dst=trn.sectors[job.target];
        job.cached.resize(job.groups.size());
        for(size_t g=0;g<job.groups.size();++g){const auto& group=job.groups[g];auto& selected=job.cached[g];selected.assign(group.size(),-1);bool bra=job.group_bra[g];
            for(size_t j=0;j<group.size();++j){auto p=group[j];if(p->proof.identity)continue;
                int sector=bra?job.target:job.source,row=bra?p->out:p->in;
                auto[it,added]=ids.emplace(std::tuple(bra,reinterpret_cast<uintptr_t>(p->matrix),sector,row),int(all.size()));
                if(added){auto in=src.segments[p->in],out=dst.segments[p->out];const auto& inner=bra?dst.canonical:src.canonical;
                    all.push_back({p->matrix,&inner,bra?out.offset:in.offset,bra?in.dim:out.dim,inner.cols,bra?out.dim:in.dim,bra});}
                selected[j]=it->second;++all[it->second].uses;
            }
        }
    }
    std::vector<int> remap(all.size(),-1);std::vector<HalfEnvironmentProduct> selected;
    for(size_t j=0;j<all.size();++j){auto p=all[j];uint64_t words=uint64_t(p.m)*p.n;
        if(p.uses>1&&p.cost()*uint64_t(p.uses-1)>uint64_t(ratio)*8*words*(p.uses+1)+2*words*p.uses){
            remap[j]=int(selected.size());selected.push_back(p);timing.environment_flops+=p.cost();++timing.environment_gemms;}
    }
    for(auto&job:jobs)if(!job.identity)for(size_t g=0;g<job.cached.size();++g)for(auto&j:job.cached[g])if(j>=0){
        auto p=all[j];j=remap[j];if(j>=0){job.cost-=p.cost();--job.calls;if(job.groups[g].size()>1)job.cost+=2ULL*p.m*p.n;}
    }
    timing.environment_cached_products+=selected.size();return selected;
}
static void compute_half_product(const HalfEnvironmentProduct&p,Mat&v){
    v.rows=p.m;v.cols=p.n;v.data.resize(size_t(v.rows)*v.cols);
    cblas_dgemm(CblasColMajor,p.bra?CblasTrans:CblasNoTrans,CblasNoTrans,p.m,p.n,p.k,1,
        p.matrix->data.data(),p.matrix->rows,p.tensor->data.data()+p.offset,p.tensor->rows,0,v.data.data(),v.rows);
}
static void compile_half_stripes(HalfEnvironmentJob&job,const OneSiteTruncation&trn,Timing&timing){
    const auto& src=trn.sectors[job.source];const auto&dst=trn.sectors[job.target];
    if(job.groups.size()<2)return;
    for(bool bra:{false,true}){
        const auto& segments=bra?src.segments:dst.segments;
        std::vector<int> by_row(segments.size(),-1);
        for(int g=0;g<int(job.groups.size());++g)if(!job.groups[g].empty()&&bool(job.group_bra[g])==bra){
            auto p=job.groups[g].front();
            // A one-term identity or cached product already feeds the
            // outer multiply directly. Preserve that copy-free route.
            if(job.groups[g].size()==1&&(p->proof.identity||job.cached[g].front()>=0))continue;
            by_row[bra?p->in:p->out]=g;
        }
        for(int begin=0;begin<int(by_row.size());){
            if(by_row[begin]<0){++begin;continue;}
            int end=begin+1;while(end<int(by_row.size())&&by_row[end]>=0)++end;
            if(end-begin>1){
                HalfEnvironmentJob::Stripe stripe;stripe.bra=bra;stripe.row=segments[begin].offset;
                stripe.rows=segments[end-1].offset+segments[end-1].dim-stripe.row;
                stripe.groups.assign(by_row.begin()+begin,by_row.begin()+end);
                if(job.stripe_owner.empty())job.stripe_owner.assign(job.groups.size(),-1);
                int id=int(job.stripes.size());for(int g:stripe.groups)job.stripe_owner[g]=id;
                job.calls-=end-begin-1;timing.environment_stripe_gemms_saved+=end-begin-1;
                ++timing.environment_stripes;job.stripes.push_back(std::move(stripe));
            }
            begin=end;
        }
    }
}
static void half_stripe_group(const HalfEnvironmentJob&job,int g,const OneSiteSector&src,const OneSiteSector&dst,
        Real* temp,int ld,const std::vector<Mat>&cached){
    const auto& group=job.groups[g];const auto& group_cache=job.cached[g];bool bra=job.group_bra[g];
    const auto& a=src.canonical;const auto& b=dst.canonical;
    Real add=0;
    for(size_t j=0;j<group.size();++j){auto term=group[j];auto is=src.segments[term->in],os=dst.segments[term->out];
        int rows=bra?is.dim:os.dim,cols=bra?b.cols:a.cols;
        if(group_cache[j]>=0||term->proof.identity){
            const Real* x;int stride;Real w=term->weight;
            if(group_cache[j]>=0){const auto& v=cached[group_cache[j]];x=v.data.data();stride=v.rows;}
            else{const auto& inner=bra?b:a;x=inner.data.data()+(bra?os.offset:is.offset);stride=inner.rows;w*=term->proof.scale;}
            for(int c=0;c<cols;++c){const Real* p=x+size_t(c)*stride;Real* z=temp+size_t(c)*ld;
                if(add)for(int r=0;r<rows;++r)z[r]+=w*p[r];else for(int r=0;r<rows;++r)z[r]=w*p[r];}
        }else if(bra)cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,is.dim,b.cols,os.dim,term->weight,
            term->matrix->data.data(),term->matrix->rows,b.data.data()+os.offset,b.rows,add,temp,ld);
        else cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,os.dim,a.cols,is.dim,term->weight,
            term->matrix->data.data(),term->matrix->rows,a.data.data()+is.offset,a.rows,add,temp,ld);
        add=1;
    }
}
static void apply_half_environment(const HalfEnvironmentJob&job,const OneSiteTruncation&trn,Mat&tmp,const std::vector<Mat>&cached){
    auto& y=*job.output;y.data.resize(size_t(y.rows)*y.cols);
    if(job.identity){std::fill(y.data.begin(),y.data.end(),0);for(int k=0;k<y.rows;++k)y(k,k)=job.scale;return;}
    const auto& src=trn.sectors[job.source];const auto& dst=trn.sectors[job.target];
    const auto& a=src.canonical;const auto& b=dst.canonical;Real beta=0;
    for(size_t g=0;g<job.groups.size();++g){const auto& group=job.groups[g];if(group.empty())continue;
        if(!job.stripe_owner.empty()&&job.stripe_owner[g]>=0){
            const auto& stripe=job.stripes[job.stripe_owner[g]];
            if(int(g)!=stripe.groups.front())continue;
            bool bra=stripe.bra;int cols=bra?b.cols:a.cols;
            size_t words=size_t(stripe.rows)*cols;if(tmp.data.size()<words)tmp.data.resize(words);
            for(int k:stripe.groups){auto p=job.groups[k].front();int row=bra?src.segments[p->in].offset:dst.segments[p->out].offset;
                half_stripe_group(job,k,src,dst,tmp.data.data()+(row-stripe.row),stripe.rows,cached);}
            if(bra)cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,b.cols,a.cols,stripe.rows,1,
                tmp.data.data(),stripe.rows,a.data.data()+stripe.row,a.rows,beta,y.data.data(),y.rows);
            else cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,b.cols,a.cols,stripe.rows,1,
                b.data.data()+stripe.row,b.rows,tmp.data.data(),stripe.rows,beta,y.data.data(),y.rows);
            beta=1;continue;
        }
        const auto& group_cache=job.cached[g];bool bra=job.group_bra[g];
        auto p=group.front();auto in=src.segments[p->in],out=dst.segments[p->out];
        if(group.size()==1&&p->proof.identity){
            cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,b.cols,a.cols,in.dim,p->weight*p->proof.scale,
                b.data.data()+out.offset,b.rows,a.data.data()+in.offset,a.rows,beta,y.data.data(),y.rows);beta=1;continue;
        }
        if(group.size()==1&&group_cache.front()>=0){const auto&w=cached[group_cache.front()];
            if(bra)cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,b.cols,a.cols,in.dim,p->weight,
                w.data.data(),w.rows,a.data.data()+in.offset,a.rows,beta,y.data.data(),y.rows);
            else cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,b.cols,a.cols,out.dim,p->weight,
                b.data.data()+out.offset,b.rows,w.data.data(),w.rows,beta,y.data.data(),y.rows);
            beta=1;continue;
        }
        tmp.rows=bra?in.dim:out.dim;tmp.cols=bra?b.cols:a.cols;
        size_t words=size_t(tmp.rows)*tmp.cols;if(tmp.data.size()<words)tmp.data.resize(words);
        Real add=0;
        for(size_t j=0;j<group.size();++j){auto term=group[j];auto is=src.segments[term->in],os=dst.segments[term->out];
            if(group_cache[j]>=0){const auto& w=cached[group_cache[j]];Real alpha=term->weight;
                if(add)for(size_t k=0;k<words;++k)tmp.data[k]+=alpha*w.data[k];else for(size_t k=0;k<words;++k)tmp.data[k]=alpha*w.data[k];
            }else if(term->proof.identity){
                const auto& inner=bra?b:a;int offset=bra?os.offset:is.offset;Real w=term->weight*term->proof.scale;
                for(int c=0;c<tmp.cols;++c){const Real* x=inner.data.data()+size_t(c)*inner.rows+offset;Real* z=tmp.data.data()+size_t(c)*tmp.rows;
                    if(add)for(int r=0;r<tmp.rows;++r)z[r]+=w*x[r];else for(int r=0;r<tmp.rows;++r)z[r]=w*x[r];}
            }else if(bra)cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,is.dim,b.cols,os.dim,term->weight,
                term->matrix->data.data(),term->matrix->rows,b.data.data()+os.offset,b.rows,add,tmp.data.data(),tmp.rows);
            else cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,os.dim,a.cols,is.dim,term->weight,
                term->matrix->data.data(),term->matrix->rows,a.data.data()+is.offset,a.rows,add,tmp.data.data(),tmp.rows);
            add=1;
        }
        if(bra)cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,b.cols,a.cols,in.dim,1,
            tmp.data.data(),tmp.rows,a.data.data()+in.offset,a.rows,beta,y.data.data(),y.rows);
        else cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,b.cols,a.cols,out.dim,1,
            b.data.data()+out.offset,b.rows,tmp.data.data(),tmp.rows,beta,y.data.data(),y.rows);
        beta=1;
    }
}
static Real half_matrix_error(const Mat* a,const Mat* b){
    if(a&&b&&(a->rows!=b->rows||a->cols!=b->cols))throw std::runtime_error("shared environment verification shape");
    Real scale=1,error=0;size_t n=a?a->data.size():b?b->data.size():0;
    for(size_t j=0;j<n;++j){Real x=a?a->data[j]:0,y=b?b->data[j]:0;if(!std::isfinite(x)||!std::isfinite(y))return std::numeric_limits<Real>::infinity();scale=std::max(scale,std::abs(y));error=std::max(error,std::abs(x-y));}
    return error/scale;
}
template<class EnvType,class Execution>
static EnvType update_half_environment(const State&s,int i,const EnvType&previous,EnvType&recycled,const HalfSiteGraph&graph,
        const OneSiteTruncation&trn,bool forward,const Options&o,Execution&execution,Timing&timing,HalfEnvironmentWorkspace&workspace){
    auto start=Clock::now();constexpr bool reduced=std::is_same_v<EnvType,ReducedEnv>;
    int cut=forward?i+1:i;const auto&space=s.bonds[cut];const auto&proof=forward?s.H.prefix_identity[cut]:s.H.suffix_identity[cut];
    int channels=int(proof.size()),nout=int(space.dims.size());
    bool identity=o.environment!="serial"&&o.environment!="parallel";
    EnvType next;
    if constexpr(reduced)next=ReducedEnv(channels);else next=Env(channels,nout);
    std::vector<int> new_ids(trn.sectors.size(),-1);
    for(int k=0,j=0;k<int(trn.sectors.size());++k)if(trn.sectors[k].canonical.cols)new_ids[k]=j++;
    auto output=[&](int c,int k,int b)->Mat*{
        Mat* m;Mat* prior=nullptr;
        if constexpr(reduced){m=&next.channels[c][{k,b}];if(c<int(recycled.channels.size())){
            auto it=recycled.channels[c].find({k,b});if(it!=recycled.channels[c].end())prior=&it->second;}}
        else{m=&next.channels[c][k];if(c<int(recycled.channels.size())&&k<int(recycled.channels[c].size()))prior=&recycled.channels[c][k];}
        if(prior)m->data=std::move(prior->data);
        m->rows=space.dims[b];m->cols=space.dims[k];return m;
    };
    std::vector<HalfEnvironmentJob>jobs;
    if(identity)for(int c=0;c<channels;++c)if(proof[c].identity){
        if constexpr(!reduced){if(proof[c].scale==0)continue;}
        for(int k=0;k<nout;++k){auto*m=output(c,k,k);HalfEnvironmentJob job;job.output=m;job.identity=true;job.scale=proof[c].scale;
            job.cost=uint64_t(m->rows)*m->cols;jobs.push_back(std::move(job));++timing.environment_identity_blocks;}
    }
    std::map<std::tuple<int,int,int>,int> ids;
    for(const auto&term:graph.blocks){int k=new_ids[term.source],b=new_ids[term.target];if(k<0||b<0||(identity&&proof[term.channel].identity))continue;
        auto [it,added]=ids.emplace(std::tuple(term.channel,k,b),int(jobs.size()));
        if(added){HalfEnvironmentJob job;job.output=output(term.channel,k,b);job.source=term.source;job.target=term.target;jobs.push_back(std::move(job));}
        jobs[it->second].terms.push_back(&term);
    }
    for(auto& job:jobs)if(!job.identity)choose_half_environment(job,trn);
    auto copies=select_environment_adjoints(jobs,next,s.H,space,cut,forward,
        environment_adjoint_proof(execution.adjoints,cut,forward,o),o,[](const HalfEnvironmentJob&job){return job.output;},timing);
    int ratio=o.cache_ratio>=0?o.cache_ratio:4;
    bool auto_global=o.half_environment=="auto"&&reduced&&o.environment=="auto"&&o.threads>=8&&
        std::min(s.bonds[forward?i:i+1].dimension(),space.dimension())>=3072;
    if(o.half_environment=="global"||auto_global){
        ++timing.half_environment_graph_attempts;
        if(choose_global_half_environment(jobs,trn,ratio))++timing.half_environment_graph_updates;
    }
    auto products=select_half_products(jobs,trn,ratio,timing);
    if(o.environment_stripes)for(auto&job:jobs)if(!job.identity)compile_half_stripes(job,trn,timing);
    for(auto&job:jobs)if(!job.identity){timing.environment_flops+=job.cost;timing.environment_gemms+=job.calls;
        timing.environment_fused_groups+=std::count_if(job.groups.begin(),job.groups.end(),[](const auto&g){return !g.empty();});}
    std::sort(jobs.begin(),jobs.end(),[](auto& a,auto& b){return a.cost>b.cost;});
    timing.environment_plan+=elapsed(start);start=Clock::now();
    int nt=o.environment=="serial"?1:(o.environment_threads?o.environment_threads:o.threads);nt=std::max(1,std::min(nt,int(jobs.size())));
    std::atomic<int> next_job{0},next_product{0};std::vector<std::exception_ptr>errors(jobs.size()),product_errors(products.size());
    if(workspace.cached.size()<products.size())workspace.cached.resize(products.size());
    if(workspace.scratch.size()<size_t(nt))workspace.scratch.resize(nt);
    auto& cached=workspace.cached;
    std::vector<int> product_order(products.size());std::iota(product_order.begin(),product_order.end(),0);
    std::sort(product_order.begin(),product_order.end(),[&](int a,int b){return products[a].cost()>products[b].cost();});
    #pragma omp parallel num_threads(nt) if(nt>1)
    {
        int prior=mkl_set_num_threads_local(1);auto&tmp=workspace.scratch[omp_get_thread_num()];
        if(!products.empty()){
            for(int j=next_product.fetch_add(1,std::memory_order_relaxed);j<int(products.size());j=next_product.fetch_add(1,std::memory_order_relaxed)){
                int k=product_order[j];try{compute_half_product(products[k],cached[k]);}catch(...){product_errors[k]=std::current_exception();}
            }
            #pragma omp barrier
        }
        if(std::none_of(product_errors.begin(),product_errors.end(),[](const auto&e){return bool(e);}))
            for(int j=next_job.fetch_add(1,std::memory_order_relaxed);j<int(jobs.size());j=next_job.fetch_add(1,std::memory_order_relaxed)){
                try{apply_half_environment(jobs[j],trn,tmp,cached);}catch(...){errors[j]=std::current_exception();}
            }
        mkl_set_num_threads_local(prior);
    }
    for(auto&e:product_errors)if(e)std::rethrow_exception(e);
    for(auto&e:errors)if(e)std::rethrow_exception(e);
    finish_environment_adjoints(next,std::move(copies),nt,o,timing);
    timing.environment_apply+=elapsed(start);++timing.half_environment_updates;
    if(o.verify_environment){Options ref=o;ref.environment="serial";ref.verify_environment=false;Timing unused;
        auto reference=update_environment(s,i,previous,forward,ref,execution,unused);Real error=0;
        if constexpr(reduced){for(int c=0;c<channels;++c){
            for(auto&[key,m]:next.channels[c]){auto it=reference.channels[c].find(key);error=std::max(error,half_matrix_error(&m,it==reference.channels[c].end()?nullptr:&it->second));}
            for(auto&[key,m]:reference.channels[c])if(!next.channels[c].count(key))error=std::max(error,half_matrix_error(nullptr,&m));
        }}else for(int c=0;c<channels;++c)for(int k=0;k<nout;++k)error=std::max(error,half_matrix_error(next.get(c,k),reference.get(c,k)));
        timing.environment_error=std::max(timing.environment_error,error);
        if(!(error<=2e-10))throw std::runtime_error("shared half environment mismatch");
    }
    return next;
}
