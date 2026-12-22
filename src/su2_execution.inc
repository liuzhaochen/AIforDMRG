// Included in solver.cpp after the shared contraction Plan has been defined.
// Reduced environments store one matrix per (MPO irrep, ket irrep, bra
// irrep). Their magnetic dependence is analytic and never enters GEMM.
struct ReducedEnv {
    using Key=std::pair<int,int>; // ket, bra sector
    using Channel=std::map<Key,Mat>;
    std::vector<Channel> channels;
    EnvironmentStorage storage;
    explicit ReducedEnv(int n=0):channels(n){}
    ReducedEnv(const ReducedEnv&)=delete;
    ReducedEnv& operator=(const ReducedEnv&)=delete;
    ReducedEnv(ReducedEnv&&)=default;
    ReducedEnv& operator=(ReducedEnv&&)=default;
    static ReducedEnv boundary(){
        ReducedEnv e(1);e.channels[0].emplace(Key{0,0},identity(1));return e;
    }
    Real scalar()const{
        auto it=channels[0].find({0,0});return it==channels[0].end()?0:it->second(0,0);
    }
};
static std::vector<EnvironmentBlockRef> environment_blocks(ReducedEnv&env,const Compiled&,const BlockSpace&,int){
    std::vector<EnvironmentBlockRef> result;
    for(int c=0;c<int(env.channels.size());++c)for(auto& [key,m]:env.channels[c])if(m.rows)
        result.push_back({c,key.first,key.second,&m});
    return result;
}
struct ReducedPair {
    int from,mid,to,p,q,po,qo,k1,k2;
    Real weight;
};
struct ReducedLink {
    int from,to,in,out;
    Real weight;
};
struct ReducedMatrixAtom {
    int channel,ket,bra;
};
struct ReducedMatrixRecipe {
    std::vector<std::pair<int,Real>> atoms;
};
struct ReducedLinearGraph {
    std::array<std::vector<ReducedMatrixAtom>,2> atoms;
    std::array<std::vector<ReducedMatrixRecipe>,2> matrices;
    std::vector<ReducedLink> links;
    bool ready=false;
};
struct ReducedPairCache {
    std::vector<Q> left,right;
    std::vector<ReducedLink> links;
    ReducedLinearGraph linear;
    fast::DirectionCache direction_cache;
    struct Rotation {int first,second;std::array<Real,4> u;};
    std::vector<Rotation> rotations;
    bool ready=false;
};
struct ReducedEnvLink {
    int from,to,bra,ket;
    ReducedEnv::Key input,output;
    Real weight;
    bool scalar;
};
struct ReducedEnvSelection {int group,cached;bool bra;};
struct ReducedEnvGraphPlan {
    std::vector<int> dimensions;
    std::vector<ReducedEnvSelection> selections;
    int products=0;
};
struct ReducedEnvCache {
    std::vector<Q> left,right;
    std::vector<std::array<int,3>> structure;
    std::vector<ReducedEnvLink> links;
    ReducedEnvGraphPlan graph;
    bool ready=false;
};
struct ReducedEnvContribution {const Mat* b;const Mat* k;const Mat* e;Real w;bool first_left;int cached=-1;};
struct ReducedEnvGroup {const Mat* outer;std::vector<ReducedEnvContribution> terms;int rows,cols;bool bra;};
struct ReducedEnvJob {
    Mat* target;
    std::vector<ReducedEnvContribution> terms;
    uint64_t cost=0,calls=0;
    std::vector<ReducedEnvGroup> groups;
    bool identity=false;
    Real scale=0;
};
struct ReducedEnvProduct {const Mat* env;const Mat* inner;bool bra;int m,n,k;uint64_t cost;int uses=0;};
static std::array<int,3> reduced_env_shape(const ReducedEnvContribution& op,bool forward,bool bra_outer){
    if(forward&&bra_outer)return {op.b->rows,op.k->cols,op.k->rows};
    if(forward)return {op.b->cols,op.k->rows,op.b->rows};
    if(bra_outer)return {op.b->cols,op.k->rows,op.k->cols};
    return {op.b->rows,op.k->cols,op.b->cols};
}
// The two directions expose different common outer matrices and reusable
// products of the input environment with a site tensor. Optimize both.
static void choose_reduced_env_graph(const std::vector<ReducedEnvJob>& jobs,bool forward,ReducedEnvGraphPlan& plan){
    struct Choice {int outer=-1,inner=-1;uint64_t unary=0;};
    struct Decision {int job,term;std::array<Choice,2> direction;};
    using Key=std::tuple<bool,const Mat*,const Mat*>;
    std::map<Key,int> product_ids;
    std::map<std::tuple<bool,int,const Mat*>,int> outer_ids;
    std::vector<ReducedEnvProduct> products;
    std::vector<std::pair<bool,uint64_t>> outer_cost;
    std::vector<Decision> decisions;
    constexpr uint64_t ratio=4,launch=512;
    for(int j=0;j<int(jobs.size());++j)for(int t=0;t<int(jobs[j].terms.size());++t){
        const auto& job=jobs[j];const auto& op=job.terms[t];
        Decision decision{j,t,{}};
        for(int d=0;d<2;++d){
            bool bra=d==0;auto [m,n,k]=reduced_env_shape(op,forward,bra);
            auto outer=bra?op.b:op.k;auto inner=bra?op.k:op.b;
            auto& choice=decision.direction[d];
            auto [oi,fresh]=outer_ids.emplace(std::tuple(bra,j,outer),int(outer_cost.size()));
            if(fresh)outer_cost.push_back({bra,2ULL*job.target->rows*job.target->cols*(bra?m:n)+launch});
            choice.outer=oi->second;
            uint64_t words=uint64_t(m)*n;
            choice.unary=op.e?2*words*k+launch:2*words;
            if(op.e){
                auto [pi,added]=product_ids.emplace(Key(bra,op.e,inner),int(products.size()));
                if(added)products.push_back({op.e,inner,bra,m,n,k,2*words*k});
                choice.inner=pi->second;++products[choice.inner].uses;
            }
        }
        decisions.push_back(decision);
    }
    auto profitable=[&](const ReducedEnvProduct& p,int uses){
        uint64_t words=uint64_t(p.m)*p.n;
        return uses>1&&p.cost*uint64_t(uses-1)>ratio*8*words*(uses+1)+2*words*uses;
    };
    fast::ContractionCut cut(2+int(decisions.size()));
    std::vector<int> outer_nodes,product_nodes(products.size(),-1);
    for(auto [bra,cost]:outer_cost){int node=cut.vertex();outer_nodes.push_back(node);if(bra)cut.arc(node,1,cost);else cut.arc(0,node,cost);}
    for(size_t j=0;j<products.size();++j){
        auto& p=products[j];
        if(!profitable(p,p.uses))continue;
        int node=cut.vertex();product_nodes[j]=node;
        uint64_t cost=p.cost+launch+ratio*8ULL*p.m*p.n;
        if(p.bra)cut.arc(node,1,cost);else cut.arc(0,node,cost);
    }
    constexpr uint64_t infinity=1ULL<<60;
    for(int j=0;j<int(decisions.size());++j)for(int d=0;d<2;++d){
        const auto& c=decisions[j].direction[d];int node=2+j,outer=outer_nodes[c.outer];
        if(d==0)cut.arc(node,outer,infinity);else cut.arc(outer,node,infinity);
        uint64_t unary=c.unary;
        if(c.inner>=0&&product_nodes[c.inner]>=0){
            auto& p=products[c.inner];unary=(2+ratio*8)*uint64_t(p.m)*p.n;
            if(d==0)cut.arc(node,product_nodes[c.inner],infinity);else cut.arc(product_nodes[c.inner],node,infinity);
        }
        if(d==0)cut.arc(node,1,unary);else cut.arc(0,node,unary);
    }
    cut.solve();
    std::vector<int> selected(products.size()),remap(products.size(),-1);
    for(int j=0;j<int(decisions.size());++j){
        auto c=decisions[j].direction[cut.level[2+j]>=0?0:1];if(c.inner>=0)++selected[c.inner];
    }
    plan.products=0;
    for(size_t j=0;j<products.size();++j)if(profitable(products[j],selected[j]))remap[j]=plan.products++;
    std::vector<int> group_ids(outer_cost.size(),-1),group_counts(jobs.size());
    plan.selections.clear();plan.selections.reserve(decisions.size());
    for(int j=0;j<int(decisions.size());++j){
        auto& decision=decisions[j];bool bra=cut.level[2+j]>=0;
        auto c=decision.direction[bra?0:1];
        int& id=group_ids[c.outer];
        if(id<0)id=group_counts[decision.job]++;
        plan.selections.push_back({id,c.inner>=0?remap[c.inner]:-1,bra});
    }
}
static std::vector<ReducedEnvProduct> materialize_reduced_env_graph(std::vector<ReducedEnvJob>& jobs,bool forward,const ReducedEnvGraphPlan& plan){
    std::vector<ReducedEnvProduct> cached(plan.products);
    size_t index=0;
    for(auto& job:jobs){
        if(job.identity)continue;
        job.cost=0;job.calls=0;
        for(auto op:job.terms){
            auto selected=plan.selections[index++];bool bra=selected.bra;
            auto [m,n,k]=reduced_env_shape(op,forward,bra);op.cached=selected.cached;
            if(selected.group==int(job.groups.size())){
                job.groups.push_back({bra?op.b:op.k,{},m,n,bra});
                job.cost+=2ULL*job.target->rows*job.target->cols*(bra?m:n);++job.calls;
            }
            job.groups[selected.group].terms.push_back(op);
            if(op.cached>=0){
                auto& p=cached[op.cached];
                if(!p.env)p={op.e,bra?op.k:op.b,bra,m,n,k,2ULL*m*n*k,0};
                job.cost+=2ULL*m*n;
            }else if(!op.e)job.cost+=2ULL*m*n;
            else{job.cost+=2ULL*m*n*k;++job.calls;}
        }
    }
    return cached;
}

struct ReducedExecution {
    MPOAdjoints adjoints;
    su2::Recoupling recoupling;
    su2::ClebschGordan fusion_cg;
    std::map<std::array<int,4>,std::array<Real,4>> fusion_cache;
    std::vector<std::vector<ReducedPair>> pairs;
    std::vector<std::array<ReducedPairCache,2>> cache;
    fast::PackedWorkspace packed_workspace;
    fast::FastWorkspace fast_workspace;
    std::vector<std::array<ReducedEnvCache,2>> environment_cache;
    std::vector<Mat> environment_workspace,environment_products;
    size_t site_raw=0,site_terms=0,pair_raw=0,pair_terms=0,linear_terms=0;
    explicit ReducedExecution(const Compiled& h,bool,bool,bool build_pairs=true):pairs(build_pairs?h.edges.size()-1:0),cache(pairs.size()),environment_cache(h.edges.size()){
        for(const auto& edges:h.edges)for(auto e:edges)site_raw+=h.tensors[e.op].reduced.size();
        site_terms=site_raw;
        for(int i=0;i<int(pairs.size());++i){
            std::vector<std::vector<Edge>> after(h.flux[i+1].size());
            for(auto e:h.edges[i+1])after[e.from].push_back(e);
            auto& out=pairs[i];
            for(auto a:h.edges[i])for(auto b:after[a.to])for(auto u:h.tensors[a.op].reduced)for(auto v:h.tensors[b.op].reduced)
                out.push_back({a.from,a.to,b.to,u.in,v.in,u.out,v.out,h.tensors[a.op].rank.z,h.tensors[b.op].rank.z,a.weight*b.weight*u.value*v.value});
            pair_raw+=out.size();
            merge_transitions(out,[](auto t){return std::tuple(t.from,t.mid,t.to,t.p,t.q,t.po,t.qo,t.k1,t.k2);});
            pair_terms+=out.size();
        }
    }
};

static ReducedEnv update_environment(const StateView& s,int i,const ReducedEnv& prev,bool forward,
                                     const Options& o,ReducedExecution& execution,Timing& timing,ReducedEnv* recycled=nullptr,bool canonical=true){
    auto start=Clock::now();
    const auto& h=s.H;const auto& a=s.sites[i];
    const auto& l=s.bonds[i];const auto& r=s.bonds[i+1];
    const auto& input=forward?l:r;const auto& output=forward?r:l;
    int position=forward?i+1:i;
    ReducedEnv next(int(h.flux[position].size()));
    int ns=int(input.dims.size()),d=int(h.physical.size());
    std::vector<std::vector<const TensorBlock*>> blocks(size_t(ns)*d);
    for(const auto& b:a.blocks)blocks[size_t(b.p)*ns+(forward?b.left:b.right)].push_back(&b);
    using Group=ReducedEnvGroup;
    using Job=ReducedEnvJob;
    std::map<Mat*,size_t> ids;
    std::vector<Job> jobs;
    bool graph=o.environment=="graph"||(o.environment=="auto"&&o.threads>=8&&std::min(input.dimension(),output.dimension())>=3072);
    bool reusable=graph||o.environment=="reusable"||(o.environment=="auto"&&o.threads>=4&&std::max(input.dimension(),output.dimension())>=256);
    bool identity=canonical&&(o.environment=="auto"||o.environment=="identity"||o.environment=="fused"||reusable);
    auto reuse_matrix=[&](Mat& m,int channel,ReducedEnv::Key key,int rows,int cols){
        if(reusable&&recycled&&channel<int(recycled->channels.size())){
            auto it=recycled->channels[channel].find(key);
            if(it!=recycled->channels[channel].end())m.data=std::move(it->second.data);
        }
        m.rows=rows;m.cols=cols;
    };
    const auto& proof=forward?h.prefix_identity[position]:h.suffix_identity[position];
    if(identity)for(int c=0;c<int(proof.size());++c)if(proof[c].identity){
        for(int k=0;k<int(output.dims.size());++k){
            auto& m=next.channels[c][{k,k}];
            if(reusable){
                reuse_matrix(m,c,{k,k},output.dims[k],output.dims[k]);
                Job job{&m,{}};job.identity=true;job.scale=proof[c].scale;
                job.cost=uint64_t(m.rows)*m.cols;jobs.push_back(std::move(job));
            }else{
                m=Mat(output.dims[k],output.dims[k]);
                for(int j=0;j<m.rows;++j)m(j,j)=proof[c].scale;
            }
            ++timing.environment_identity_blocks;
        }
    }
    const auto& input_proof=forward?h.prefix_identity[i]:h.suffix_identity[i+1];
    auto emit=[&](const ReducedEnvLink& link,const Mat& env){
        auto& bra=a.blocks[link.bra];auto& ket=a.blocks[link.ket];
        auto [it,added]=next.channels[link.to].try_emplace(link.output);
        auto& dest=it->second;
        if(added){
            if(reusable)reuse_matrix(dest,link.to,link.output,output.dims[link.output.second],output.dims[link.output.first]);
            else dest=Mat(output.dims[link.output.second],output.dims[link.output.first]);
        }
        auto [id,fresh]=ids.emplace(&dest,jobs.size());
        if(fresh)jobs.push_back({&dest,{}});
        uint64_t il=env.rows,ir=env.cols,ol=dest.rows,orr=dest.cols;
        uint64_t left=2*il*ir*ol+2*ol*ir*orr,right=2*il*ir*orr+2*il*ol*orr;
        auto& job=jobs[id->second];
        if(link.scalar){
            job.terms.push_back({&bra.a,&ket.a,nullptr,link.weight,true});
            ++job.calls;job.cost+=2*il*ol*orr;
        }else{
            job.terms.push_back({&bra.a,&ket.a,&env,link.weight,left<=right});
            job.calls+=2;job.cost+=std::min(left,right);
        }
    };
    auto& cache=execution.environment_cache[i][forward?0:1];
    std::vector<std::array<int,3>> signature;
    bool hit=false;
    if(reusable){
        signature.reserve(a.blocks.size()+1024);
        for(const auto& b:a.blocks)signature.push_back({b.p,b.left,b.right});
        signature.push_back({-1,-1,-1});
        for(int c=0;c<int(prev.channels.size());++c)for(const auto& [key,env]:prev.channels[c])signature.push_back({c,key.first,key.second});
        hit=cache.ready&&cache.left==l.labels&&cache.right==r.labels&&cache.structure==signature;
    }
    if(hit){
        ++timing.environment_cache_hits;
        for(const auto& link:cache.links)emit(link,prev.channels[link.from].at(link.input));
    }else{
        if(reusable){cache.links.clear();cache.graph=ReducedEnvGraphPlan();cache.left=l.labels;cache.right=r.labels;cache.structure=std::move(signature);cache.ready=true;}
        for(auto e:h.edges[i]){
            const auto& t=h.tensors[e.op];
            int from=forward?e.from:e.to,to=forward?e.to:e.from;
            if(identity&&proof[to].identity)continue;
            int ka=h.flux[i][e.from].z,kb=h.flux[i+1][e.to].z;
            for(const auto& [key,env]:prev.channels[from])for(auto v:t.reduced){
                int ik=key.first,ib=key.second;
                for(auto ket:blocks[size_t(v.in)*ns+ik])for(auto bra:blocks[size_t(v.out)*ns+ib]){
                    int ok=forward?ket->right:ket->left,ob=forward?bra->right:bra->left;
                    if(!su2::fuses(output.labels[ok],h.flux[position][to],output.labels[ob]))continue;
                    Real w=e.weight*v.value*execution.recoupling(l.labels[ket->left].z,l.labels[bra->left].z,
                        h.physical[ket->p].z,h.physical[bra->p].z,r.labels[ket->right].z,r.labels[bra->right].z,
                        ka,t.rank.z,kb);
                    if(w==0)continue;
                    bool scalar=identity&&input_proof[from].identity;
                    ReducedEnvLink link{from,to,int(bra-a.blocks.data()),int(ket-a.blocks.data()),key,{ok,ob},scalar?w*input_proof[from].scale:w,scalar};
                    emit(link,env);if(reusable)cache.links.push_back(link);
                }
            }
        }
    }
    auto copies=select_environment_adjoints(jobs,next,h,output,position,forward,
        environment_adjoint_proof(execution.adjoints,position,forward,o),o,[](const Job&job){return job.target;},timing);
    std::vector<ReducedEnvProduct> products;
    if(graph){
        std::vector<int> dims=l.dims;dims.insert(dims.end(),r.dims.begin(),r.dims.end());
        if(!hit||cache.graph.dimensions!=dims){
            choose_reduced_env_graph(jobs,forward,cache.graph);cache.graph.dimensions=std::move(dims);
            ++timing.environment_graph_updates;
        }else ++timing.environment_graph_cache_hits;
        products=materialize_reduced_env_graph(jobs,forward,cache.graph);
        timing.environment_cached_products+=products.size();
        for(auto p:products){timing.environment_flops+=p.cost;++timing.environment_gemms;}
    }else if(o.environment=="fused"||o.environment=="auto"||reusable)for(auto& job:jobs)
      if(job.terms.size()>1&&(o.environment=="fused"||job.cost>=2097152)){
        for(bool bra_outer:{true,false}){
            std::unordered_map<const Mat*,int> ids;
            std::vector<Group> groups;
            uint64_t cost=0,calls=0;
            for(auto op:job.terms){
                auto outer=bra_outer?op.b:op.k;
                auto [it,added]=ids.emplace(outer,int(groups.size()));
                auto [m,n,k]=reduced_env_shape(op,forward,bra_outer);
                if(added){
                    groups.push_back({outer,{},m,n,bra_outer});
                    cost+=2ULL*job.target->rows*job.target->cols*(bra_outer?m:n);++calls;
                }
                auto& g=groups[it->second];
                if(g.rows!=m||g.cols!=n)throw std::logic_error("reduced environment group shape");
                g.terms.push_back(op);cost+=2ULL*m*n*(op.e?k:1);calls+=bool(op.e);
            }
            if(cost<job.cost||(cost==job.cost&&calls<job.calls)){
                job.cost=cost;job.calls=calls;job.groups=std::move(groups);
            }
        }
    }
    for(auto&job:jobs){
        if(!job.identity)timing.environment_flops+=job.cost;
        timing.environment_gemms+=job.calls;
        timing.environment_fused_groups+=job.groups.size();
    }
    std::sort(jobs.begin(),jobs.end(),[](auto& a,auto& b){return a.cost>b.cost;});
    timing.environment_plan+=elapsed(start);
    start=Clock::now();
    int nt=o.environment=="serial"?1:(o.environment_threads?o.environment_threads:o.threads);
    nt=std::max(1,std::min(nt,int(jobs.size())));
    std::atomic<int> next_job{0},next_product{0};
    int total=int(jobs.size());
    if(reusable&&int(execution.environment_workspace.size())<nt)execution.environment_workspace.resize(nt);
    auto& cached=execution.environment_products;
    if(cached.size()<products.size())cached.resize(products.size());
    #pragma omp parallel num_threads(nt) if(nt>1)
    {
        int prior=mkl_set_num_threads_local(1);
        Mat local_tmp;
        auto& tmp=reusable?execution.environment_workspace[omp_get_thread_num()]:local_tmp;
        if(!products.empty()){
            for(int j=next_product.fetch_add(1,std::memory_order_relaxed);j<int(products.size());j=next_product.fetch_add(1,std::memory_order_relaxed)){
                auto p=products[j];auto& w=cached[j];w.rows=p.m;w.cols=p.n;
                if(w.data.size()<size_t(p.m)*p.n)w.data.resize(size_t(p.m)*p.n);
                if(forward&&p.bra)gemm(*p.env,false,*p.inner,false,w);
                else if(forward)gemm(*p.inner,true,*p.env,false,w);
                else if(p.bra)gemm(*p.env,false,*p.inner,true,w);
                else gemm(*p.inner,false,*p.env,false,w);
            }
            #pragma omp barrier
        }
        auto work=[&](int m,int n)->Mat&{
            tmp.rows=m;tmp.cols=n;if(tmp.data.size()<size_t(m)*n)tmp.data.resize(size_t(m)*n);return tmp;
        };
        for(int j=next_job.fetch_add(1,std::memory_order_relaxed);j<total;j=next_job.fetch_add(1,std::memory_order_relaxed)){
            auto& job=jobs[j];auto& y=*job.target;
            if(reusable)y.data.resize(size_t(y.rows)*y.cols);
            if(job.identity){std::fill(y.data.begin(),y.data.end(),0);for(int k=0;k<y.rows;++k)y(k,k)=job.scale;continue;}
            Real beta=reusable?0:1;
            if(!job.groups.empty()){
                for(auto& g:job.groups){
                    if(g.terms.size()==1&&g.terms[0].cached>=0){
                        const auto& op=g.terms[0];const auto& w=cached[op.cached];
                        if(g.bra)gemm(*g.outer,forward,w,false,y,op.w,beta);
                        else gemm(w,false,*g.outer,!forward,y,op.w,beta);
                        beta=1;continue;
                    }
                    auto& w=work(g.rows,g.cols);bool add=false;
                    for(auto op:g.terms){
                        const auto& b=*op.b;const auto& k=*op.k;
                        if(op.cached>=0){
                            const auto& from=cached[op.cached];
                            size_t words=size_t(w.rows)*w.cols;
                            if(add){
                                #pragma omp simd
                                for(size_t k=0;k<words;++k)w.data[k]+=op.w*from.data[k];
                            }else{
                                #pragma omp simd
                                for(size_t k=0;k<words;++k)w.data[k]=op.w*from.data[k];
                            }
                        }else if(!op.e){
                            const Mat& a=g.bra?k:b;bool transpose=forward!=g.bra;
                            for(int col=0;col<w.cols;++col)for(int row=0;row<w.rows;++row){
                                Real v=op.w*(transpose?a(col,row):a(row,col));
                                if(add)w(row,col)+=v;else w(row,col)=v;
                            }
                        }else if(forward&&g.bra)gemm(*op.e,false,k,false,w,op.w,add?1:0);
                        else if(forward)gemm(b,true,*op.e,false,w,op.w,add?1:0);
                        else if(g.bra)gemm(*op.e,false,k,true,w,op.w,add?1:0);
                        else gemm(b,false,*op.e,false,w,op.w,add?1:0);
                        add=true;
                    }
                    if(g.bra)gemm(*g.outer,forward,w,false,y,1,beta);
                    else gemm(w,false,*g.outer,!forward,y,1,beta);
                    beta=1;
                }
                continue;
            }
            for(auto op:job.terms){
                const auto& b=*op.b;const auto& k=*op.k;
                if(!op.e){gemm(b,forward,k,!forward,y,op.w,beta);beta=1;continue;}
                const auto& e=*op.e;
                if(forward){
                    if(op.first_left){
                        auto& w=work(b.cols,e.cols);gemm(b,true,e,false,w);gemm(w,false,k,false,y,op.w,beta);
                    }else{
                        auto& w=work(e.rows,k.cols);gemm(e,false,k,false,w);gemm(b,true,w,false,y,op.w,beta);
                    }
                }else{
                    if(op.first_left){
                        auto& w=work(b.rows,e.cols);gemm(b,false,e,false,w);gemm(w,false,k,true,y,op.w,beta);
                    }else{
                        auto& w=work(e.rows,k.rows);gemm(e,false,k,true,w);gemm(b,false,w,false,y,op.w,beta);
                    }
                }
                beta=1;
            }
        }
        mkl_set_num_threads_local(prior);
    }
    finish_environment_adjoints(next,std::move(copies),nt,o,timing);
    timing.environment_apply+=elapsed(start);
    if(o.verify_environment){
        Options reference=o;reference.environment="serial";reference.verify_environment=false;
        Timing unused;
        // A separate serial traversal also detects parallel races in the
        // numerical transfer. Spin structure is checked by expanded ED tests.
        if(nt>1||identity){
            auto ref=update_environment(s,i,prev,forward,reference,execution,unused);
            Real error=0;
            for(size_t c=0;c<next.channels.size();++c)for(auto& [key,m]:next.channels[c]){
                auto it=ref.channels[c].find(key);
                for(size_t k=0;k<m.data.size();++k){
                    Real v=it==ref.channels[c].end()?0:it->second.data[k];
                    error=std::max(error,std::abs(m.data[k]-v)/std::max(1.0,std::abs(v)));
                }
            }
            for(size_t c=0;c<ref.channels.size();++c)for(auto& [key,m]:ref.channels[c])
                if(!next.channels[c].count(key))for(auto v:m.data)error=std::max(error,std::abs(v));
            timing.environment_error=std::max(timing.environment_error,error);
            if(!(error<=2e-10))throw std::runtime_error("reduced environment verification mismatch at site "+std::to_string(i)+
                (forward?" left: ":" right: ")+std::to_string(error));
        }
    }
    return next;
}

static std::vector<std::vector<int>> reduced_sector_links(const BlockSpace& space,const std::vector<Q>& flux){
    int n=int(space.dims.size());
    std::vector<std::vector<int>> result(size_t(n)*flux.size());
    for(int f=0;f<int(flux.size());++f)for(int k=0;k<n;++k)
        for(auto q:su2::fuse(space.labels[k],flux[f])){
            int b=space.find(q);if(b>=0)result[size_t(f)*n+k].push_back(b);
        }
    return result;
}
static void build_reduced_links(const State& s,int i,const Layout& layout,ReducedExecution& execution,
                                std::vector<ReducedLink>& links){
    const auto& h=s.H;const auto& l=s.bonds[i];const auto& r=s.bonds[i+2];
    auto ls=reduced_sector_links(l,h.flux[i]),rs=reduced_sector_links(r,h.flux[i+2]);
    using Key=std::array<int,4>;
    std::map<Key,long double> combined;
    for(auto t:execution.pairs[i]){
        int ka=h.flux[i][t.from].z,kb=h.flux[i+1][t.mid].z,kc=h.flux[i+2][t.to].z;
        for(int j:layout.by_physical[size_t(t.p)*layout.d+t.q]){
            const auto& in=layout.blocks[j];
            for(int bl:ls[size_t(t.from)*layout.nl+in.l]){
                for(auto mid:su2::fuse(l.labels[bl],h.physical[t.po])){
                    if(!su2::fuses(in.mid,h.flux[i+1][t.mid],mid))continue;
                    Real a=execution.recoupling(l.labels[in.l].z,l.labels[bl].z,h.physical[t.p].z,h.physical[t.po].z,
                        in.mid.z,mid.z,ka,t.k1,kb);
                    if(a==0)continue;
                    for(int br:rs[size_t(t.to)*layout.nr+in.r]){
                        const auto* out=layout.find_reduced(t.po,t.qo,bl,br,mid);
                        if(!out)continue;
                        Real b=execution.recoupling(in.mid.z,mid.z,h.physical[t.q].z,h.physical[t.qo].z,
                            r.labels[in.r].z,r.labels[br].z,kb,t.k2,kc);
                        if(b!=0)combined[{t.from,t.to,j,int(out-layout.blocks.data())}]+=(long double)t.weight*a*b;
                    }
                }
            }
        }
    }
    links.clear();links.reserve(combined.size());
    for(auto [key,w]:combined)if(w!=0){
        auto [a,b,j,k]=key;links.push_back({a,b,j,k,Real(w)});
    }
}
static std::array<Real,4> pair_rotation(ReducedExecution& execution,int jl,int jr,int j0,int j1){
    std::array<int,4> key{jl,jr,j0,j1};
    if(auto it=execution.fusion_cache.find(key);it!=execution.fusion_cache.end())return it->second;
    auto& cg=execution.fusion_cg;
    std::array<Real,4> u{};
    // Both physical irreps must be spin-1/2 for a two-dimensional
    // recoupling. Project the two orthonormal fusion trees at M=J_r.
    for(int row=0;row<2;++row)for(int col=0;col<2;++col){
        int jp=2*row,jm=col?j1:j0;
        const auto& a=cg.table(jl,1,jm);
        const auto& b=cg.table(jm,1,jr);
        const auto& c=cg.table(1,1,jp);
        const auto& d=cg.table(jl,jp,jr);
        long double value=0;
        for(int mp:{-1,1})for(int mq:{-1,1}){
            int ml=jr-mp-mq;
            value+=a.at(ml,mp)*b.at(ml+mp,mq)*c.at(mp,mq)*d.at(ml,mp+mq);
        }
        u[2*row+col]=Real(value);
    }
    Real error=std::max({std::abs(u[0]*u[0]+u[1]*u[1]-1),std::abs(u[2]*u[2]+u[3]*u[3]-1),
                         std::abs(u[0]*u[2]+u[1]*u[3])});
    if(error>2e-13)throw std::runtime_error("nonorthogonal two-site SU(2) recoupling");
    return execution.fusion_cache.emplace(key,u).first->second;
}
static void recouple_pair_links(const State& s,int i,const Layout& layout,ReducedExecution& execution,ReducedPairCache& cache){
    std::map<std::tuple<int,int,int,int>,std::vector<int>> groups;
    for(int j=0;j<int(layout.blocks.size());++j){
        auto b=layout.blocks[j];
        if(s.H.physical[b.p].z==1&&s.H.physical[b.q].z==1)groups[{b.p,b.q,b.l,b.r}].push_back(j);
    }
    cache.rotations.clear();
    struct Image {int block;Real coefficient;};
    std::vector<std::vector<Image>> image(layout.blocks.size());
    for(size_t j=0;j<layout.blocks.size();++j)image[j].push_back({int(j),1});
    for(auto& [key,ids]:groups)if(ids.size()==2){
        int a=ids[0],b=ids[1];const auto& x=layout.blocks[a];const auto& y=layout.blocks[b];
        if(x.m!=y.m||x.n!=y.n)throw std::logic_error("SU(2) fusion block shape mismatch");
        auto u=pair_rotation(execution,s.bonds[i].labels[x.l].z,s.bonds[i+2].labels[x.r].z,x.mid.z,y.mid.z);
        cache.rotations.push_back({a,b,u});
        image[a]={{a,u[0]},{b,u[2]}};image[b]={{a,u[1]},{b,u[3]}};
    }
    if(cache.rotations.empty())return;
    struct Weight {long double value=0,absolute=0;};
    std::map<std::array<int,4>,Weight> combined;
    for(auto t:cache.links)for(auto in:image[t.in])for(auto out:image[t.out]){
        long double v=(long double)t.weight*in.coefficient*out.coefficient;
        auto& w=combined[{t.from,t.to,in.block,out.block}];w.value+=v;w.absolute+=std::abs(v);
    }
    cache.links.clear();cache.links.reserve(combined.size());
    for(auto [key,w]:combined)if(std::abs(w.value)>16*std::numeric_limits<Real>::epsilon()*w.absolute){
        auto [a,b,j,k]=key;cache.links.push_back({a,b,j,k,Real(w.value)});
    }
}
static ReducedLinearGraph build_reduced_linear(const Layout& layout,const std::vector<ReducedLink>& links){
    ReducedLinearGraph graph;
    std::array<std::map<std::tuple<int,int,int>,int>,2> index;
    auto matrix=[&](int side,int channel,int ket,int bra){
        auto& atoms=graph.atoms[side];auto& recipes=graph.matrices[side];
        auto [it,added]=index[side].emplace(std::tuple(channel,ket,bra),int(atoms.size()));
        if(added){atoms.push_back({channel,ket,bra});recipes.push_back({{{it->second,1}}});}
        return it->second;
    };
    graph.links.reserve(links.size());
    for(auto t:links){
        const auto& in=layout.blocks[t.in];const auto& out=layout.blocks[t.out];
        t.from=matrix(0,t.from,in.l,out.l);t.to=matrix(1,t.to,in.r,out.r);
        graph.links.push_back(t);
    }
    for(int side:{0,1}){
        auto& recipes=graph.matrices[side];
        using Key=std::vector<std::pair<int,Real>>;
        std::map<Key,int> ids;
        for(int i=0;i<int(recipes.size());++i)ids.emplace(recipes[i].atoms,i);
        std::map<std::tuple<int,int,int>,std::vector<ReducedLink>> buckets;
        for(auto t:graph.links)buckets[{side?t.from:t.to,t.in,t.out}].push_back(t);
        std::vector<ReducedLink> out;
        out.reserve(graph.links.size());
        for(auto& [key,terms]:buckets){
            if(terms.size()==1){out.push_back(terms[0]);continue;}
            std::map<int,long double> combined;
            for(auto t:terms)for(auto [atom,w]:recipes[side?t.to:t.from].atoms)
                combined[atom]+=(long double)t.weight*w;
            Key parts;
            Real scale=0;
            for(auto [atom,w]:combined)if(w!=0){
                parts.push_back({atom,Real(w)});
                if(std::abs(w)>std::abs(scale))scale=Real(w);
            }
            if(parts.empty())continue;
            if(scale==0||!std::isfinite(scale)){
                out.insert(out.end(),terms.begin(),terms.end());continue;
            }
            for(auto [id,w]:parts)if(w/scale==0){scale=1;break;}
            for(auto& [id,w]:parts)w/=scale;
            auto [it,added]=ids.emplace(parts,int(recipes.size()));
            if(added)recipes.push_back({std::move(parts)});
            auto t=terms[0];(side?t.to:t.from)=it->second;t.weight=scale;
            out.push_back(t);
        }
        graph.links=std::move(out);
    }
    graph.ready=true;
    return graph;
}
struct ReducedOperand {const Mat* matrix=nullptr;ScalarChannel proof;};
static std::vector<ReducedOperand> resolve_reduced_matrices(const ReducedLinearGraph& graph,int side,
                const ReducedEnv& env,const std::vector<ScalarChannel>& identities,std::vector<Mat>& storage,int threads){
    const auto& atoms=graph.atoms[side];const auto& recipes=graph.matrices[side];
    std::vector<ReducedOperand> result(recipes.size());
    for(size_t i=0;i<atoms.size();++i){
        auto a=atoms[i];const auto& c=env.channels[a.channel];auto it=c.find({a.ket,a.bra});
        if(it!=c.end())result[i]={&it->second,identities[a.channel]};
    }
    storage.resize(recipes.size()-atoms.size());
    std::vector<std::exception_ptr> errors(storage.size());
    std::atomic<int> next{int(atoms.size())};int end=int(recipes.size());
    #pragma omp parallel num_threads(threads) if(threads>1&&storage.size()>1)
    {
        for(int i=next.fetch_add(1,std::memory_order_relaxed);i<end;i=next.fetch_add(1,std::memory_order_relaxed)){
            try{
            auto& target=storage[size_t(i)-atoms.size()];
            ScalarChannel proof{true,0};long double scale=0;
            bool first=true;
            for(auto [id,w]:recipes[i].atoms){
                const auto& operand=result[id];if(!operand.matrix)continue;
                const auto& matrix=*operand.matrix;
                if(first){target=Mat(matrix.rows,matrix.cols);first=false;}
                else if(target.rows!=matrix.rows||target.cols!=matrix.cols)throw std::logic_error("reduced linear matrix shape");
                proof.identity&=operand.proof.identity;
                scale+=(long double)w*operand.proof.scale;
                for(size_t j=0;j<matrix.data.size();++j)target.data[j]+=w*matrix.data[j];
            }
            proof.scale=Real(scale);
            if(!first)result[i]={&target,proof};
            }catch(...){errors[size_t(i)-atoms.size()]=std::current_exception();}
        }
    }
    for(auto& error:errors)if(error)std::rethrow_exception(error);
    return result;
}
static Plan make_plan(const State& s,int i,const Layout& layout,const ReducedEnv& le,const ReducedEnv& re,
                      const Options& o,ReducedExecution& execution,Timing& timing,bool forward){
    auto start=Clock::now();
    Plan plan;plan.n=layout.size;
    const auto& h=s.H;const auto& l=s.bonds[i];const auto& r=s.bonds[i+2];
    auto& cache=execution.cache[i][forward?0:1];
    bool reuse=o.plan_builder=="auto"||o.plan_builder=="cached"||o.plan_builder=="merged"||o.plan_builder=="linear";
    if(reuse&&cache.ready&&cache.left==l.labels&&cache.right==r.labels)++timing.plan_cache_hits;
    else{
        ++timing.plan_cache_misses;
        build_reduced_links(s,i,layout,execution,cache.links);
        if(o.su2_fusion=="pair")recouple_pair_links(s,i,layout,execution,cache);
        cache.left=l.labels;cache.right=r.labels;cache.ready=true;cache.linear=ReducedLinearGraph();cache.direction_cache=fast::DirectionCache();
    }
    for(auto r:cache.rotations){
        const auto& a=layout.blocks[r.first];const auto& b=layout.blocks[r.second];
        plan.rotations.push_back({a.offset,b.offset,size_t(a.m)*a.n,r.u});
    }
    bool use_linear=o.plan_builder=="linear"||
        (o.plan_builder=="auto"&&o.path=="auto"&&layout.size>=262144);
    if(use_linear&&!cache.linear.ready)cache.linear=build_reduced_linear(layout,cache.links);
    if(use_linear){
        ++timing.linear_plan_updates;
        auto& graph=cache.linear;
        auto lm=resolve_reduced_matrices(graph,0,le,h.prefix_identity[i],plan.linear_left,o.threads);
        auto rm=resolve_reduced_matrices(graph,1,re,h.suffix_identity[i+2],plan.linear_right,o.threads);
        plan.ops.reserve(graph.links.size());
        for(auto link:graph.links){
            auto a=lm[link.from],b=rm[link.to];if(!a.matrix||!b.matrix)continue;
            const auto& in=layout.blocks[link.in];const auto& out=layout.blocks[link.out];
            plan.append(*a.matrix,*b.matrix,in.offset,out.offset,link.weight,a.proof,b.proof);
        }
    }else{
    plan.ops.reserve(cache.links.size());
    for(auto link:cache.links){
        const auto& in=layout.blocks[link.in];const auto& out=layout.blocks[link.out];
        auto& lc=le.channels[link.from];auto& rc=re.channels[link.to];
        auto lm=lc.find({in.l,out.l}),rm=rc.find({in.r,out.r});
        if(lm==lc.end()||rm==rc.end())continue;
        plan.append(lm->second,rm->second,in.offset,out.offset,link.weight,h.prefix_identity[i][link.from],h.suffix_identity[i+2][link.to]);
    }
    }
    timing.plan_enumeration+=elapsed(start);start=Clock::now();
    auto path=o.path;
    if(path=="auto"&&layout.size>=131072){
        if(layout.size>=4194304&&o.threads>=8)path="identity-global-reuse";
        else if(layout.size>=524288&&o.threads>=8)path="identity-mixed-input-cache-copyless";
        else if(o.threads>8)path="identity-mixed-input";
        else path="identity-mixed";
    }
    int packed_gemm=o.gemm=="packed-all"?2:(o.gemm=="packed"||(o.gemm=="auto"&&layout.size>=8388608&&o.threads>=8))?1:0;
    timing.plan_operations+=plan.ops.size();
    int cache_ratio=o.cache_ratio>=0?o.cache_ratio:(path.rfind("identity-global",0)==0?4:8);
    plan.ready(path,o.threads,o.micro_cutoff,blas_threads_for(o),o.tile_bytes,false,true,
        o.environment=="auto"||o.environment=="identity"||o.environment=="fused"||o.environment=="graph"||o.environment=="reusable",
        packed_gemm,o.gemm_pack_ratio,&execution.packed_workspace,cache_ratio,reuse?&cache.direction_cache:nullptr,(path=="identity-global-reuse"||path=="identity-mixed-input-cache-copyless")?&execution.fast_workspace:nullptr);
    if(plan.specialized&&plan.specialized->direction_cache_hit)++timing.direction_cache_hits;
    if(plan.specialized)timing.packed_bytes+=plan.specialized->packed_bytes;
    timing.plan_pack+=elapsed(start);
    return plan;
}
