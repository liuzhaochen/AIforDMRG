// Native directional center layout: contiguous physical/exterior rows at a
// fixed outgoing bond sector. No padding is present in the Krylov vector.
struct FusedSiteLayout {
    struct Block {size_t original;int sector,row,m,n,p,l,r;};
    struct Sector {int bond,rows=0,cols=0;size_t offset=0;};
    bool forward;
    size_t size=0;
    std::vector<Block> blocks;
    std::vector<Sector> sectors;
    std::map<size_t,int> ids;
    FusedSiteLayout(const std::vector<WaveBlock>&raw,bool f):forward(f){
        std::map<int,std::vector<const WaveBlock*>> groups;
        std::vector<std::pair<size_t,size_t>> ranges;ranges.reserve(raw.size());
        for(const auto& b:raw){
            if(b.m<=0||b.n<=0||b.offset>size_t(std::numeric_limits<int>::max())||
                size_t(b.m)*b.n>size_t(std::numeric_limits<int>::max())-b.offset)throw std::logic_error("invalid fused center block");
            ranges.emplace_back(b.offset,b.offset+size_t(b.m)*b.n);groups[forward?b.r:b.l].push_back(&b);
        }
        std::sort(ranges.begin(),ranges.end());size_t end=0;
        for(auto [begin,last]:ranges){if(begin!=end)throw std::logic_error("fused center blocks must partition the vector");end=last;}
        for(auto&[bond,rows]:groups){
            std::sort(rows.begin(),rows.end(),[&](auto a,auto b){
                return forward?std::tie(a->p,a->l,a->q)<std::tie(b->p,b->l,b->q):
                    std::tie(a->p,a->r,a->q)<std::tie(b->p,b->r,b->q);});
            int sector=int(sectors.size());sectors.push_back({bond,0,forward?rows.front()->n:rows.front()->m,size});
            auto& s=sectors.back();
            for(auto b:rows){int m=forward?b->m:b->n,n=forward?b->n:b->m;
                if(n!=s.cols)throw std::logic_error("fused center sector dimension");
                ids.emplace(b->offset,int(blocks.size()));blocks.push_back({b->offset,sector,s.rows,m,n,b->p,b->l,b->r});s.rows+=m;}
            size+=size_t(s.rows)*s.cols;
        }
    }
    const Real* address(ArrayView<const Real>x,int block)const{auto b=blocks[block];return x.data()+sectors[b.sector].offset+b.row;}
    void convert(ArrayView<const Real>x,ArrayView<Real>y,bool to_fused,int threads)const{
        if(x.size()!=size||y.size()!=size)throw std::logic_error("fused center vector size");
        std::atomic<int> next{0};
        #pragma omp parallel num_threads(threads) if(threads>1&&size>=131072)
        {
        for(int k=next.fetch_add(1,std::memory_order_relaxed);k<int(blocks.size());k=next.fetch_add(1,std::memory_order_relaxed)){
            const auto& b=blocks[k];const auto& s=sectors[b.sector];
            size_t base=s.offset+b.row;
            if(forward){
                for(int c=0;c<b.n;++c){size_t raw=b.original+size_t(c)*b.m,fused=base+size_t(c)*s.rows;
                    if(to_fused)std::copy_n(x.data()+raw,b.m,y.data()+fused);else std::copy_n(x.data()+fused,b.m,y.data()+raw);}
            }else{
                for(int cb=0;cb<b.n;cb+=32)for(int rb=0;rb<b.m;rb+=32)
                    for(int c=cb;c<std::min(cb+32,b.n);++c)for(int r=rb;r<std::min(rb+32,b.m);++r){
                        size_t raw=b.original+size_t(r)*b.n+c,fused=base+size_t(c)*s.rows+r;
                        if(to_fused)y[fused]=x[raw];else y[raw]=x[fused];}
            }
        }
        }
    }
    std::vector<Real> convert(ArrayView<const Real>x,bool to_fused,int threads)const{
        std::vector<Real> y(size);convert(x,y,to_fused,threads);return y;
    }
    std::vector<Real> values(const SiteTensor&site,int threads)const{
        std::vector<Real> y(size);
        std::atomic<int> next{0};
        #pragma omp parallel num_threads(threads) if(threads>1&&size>=131072)
        {
        for(int k=next.fetch_add(1,std::memory_order_relaxed);k<int(blocks.size());k=next.fetch_add(1,std::memory_order_relaxed)){
            const auto& b=blocks[k];const auto& s=sectors[b.sector];
            const auto* raw=site.find(b.p,b.l,b.r);if(!raw)continue;
            Real* dest=y.data()+s.offset+b.row;
            if(forward){for(int c=0;c<b.n;++c)std::copy_n(raw->data.data()+size_t(c)*b.m,b.m,dest+size_t(c)*s.rows);}
            else for(int cb=0;cb<b.n;cb+=32)for(int rb=0;rb<b.m;rb+=32)
                for(int c=cb;c<std::min(cb+32,b.n);++c)for(int r=rb;r<std::min(rb+32,b.m);++r)
                    dest[size_t(c)*s.rows+r]=raw->data[size_t(r)*b.n+c];
        }
        }
        return y;
    }
};

struct FusedSitePlan {
    using Block=FusedSiteLayout::Block;
    struct Term {int in,out,cached;const Mat* l;const Mat* r;ScalarChannel li,ri;Real weight;bool left;size_t lo=0,ro=0;};
    struct Product {int term=-1,m=0,n=0,ld=0;size_t offset=0;};
    struct ProductRun {int term,m,n;size_t offset;bool left;uint64_t cost;};
    struct Group {int out,outer;bool left;std::vector<int> terms;uint64_t cost;};
    struct Region {int sector,row,rows;};
    struct Stripe {int region,row,rows;bool left;std::vector<int> groups;uint64_t cost=0;};
    struct Job {int region;std::vector<int> stripes;uint64_t cost=0;size_t partial=size_t(-1);};
    FusedSiteLayout layout;
    int threads;
    std::vector<Term> terms;
    std::vector<Product> products;
    std::vector<ProductRun> product_runs;
    std::vector<Group> groups;
    std::vector<Region> regions;
    std::vector<int> block_region;
    std::vector<Stripe> stripes;
    std::vector<Job> jobs;
    std::vector<std::vector<size_t>> partials;
    fast::FastWorkspace owned_workspace;
    fast::FastWorkspace* workspace;
    size_t product_words=0,scratch_words=8,partial_words=0;
    uint64_t flops=0,gemms=0,stripe_count=0,gemms_saved=0,identity_terms=0,identity_matrices=0;
    size_t fixed_stride=0;
    int replicas=1;
    std::vector<int> thread_replica;
    bool direction_cache_hit=false;
    std::vector<fast::FastPlan::PhaseTimes> profile;

    FusedSitePlan(const std::vector<Operation>&ops,const std::vector<WaveBlock>&raw,bool forward,int nt,int ratio,
            bool infer,bool trust,fast::DirectionCache* directions,fast::FastWorkspace* reuse,bool replicate):
        layout(raw,forward),threads(nt),workspace(reuse?reuse:&owned_workspace){
        // Reuse the global arithmetic/communication optimizer without its
        // old contiguous-block buffers, transposed fixed matrices or pack.
        fast::FastPlan graph(ops,"identity-global-reuse",nt,0,1,2097152,infer,true,trust,0,16,nullptr,ratio,directions,nullptr,true);
        direction_cache_hit=graph.direction_cache_hit;identity_terms=graph.identity_terms;identity_matrices=graph.identity_matrices;
        terms.reserve(ops.size());products.resize(graph.first.size());
        if(graph.terms.size()!=ops.size())throw std::logic_error("fused site graph term count");
        for(size_t j=0;j<ops.size();++j){const auto& op=ops[j];const auto& t=graph.terms[j];
            const auto& l=graph.matrices[t.l];const auto& r=graph.matrices[t.r];ScalarChannel li{l.identity,l.scale},ri{r.identity,r.scale};
            int in=layout.ids.at(op.x),out=layout.ids.at(op.y);
            terms.push_back({in,out,t.cached,forward?op.L:op.R,forward?op.R:op.L,forward?li:ri,forward?ri:li,op.alpha,forward?t.left:!t.left});
            if(t.cached>=0&&products[t.cached].term<0){const auto& a=layout.blocks[in];const auto& b=layout.blocks[out];bool left=terms.back().left;
                products[t.cached]={int(j),left?b.m:a.m,left?a.n:b.n,0,0};}
        }
        compile_products();
        groups.reserve(graph.groups.size());
        for(const auto& g:graph.groups){
            Group group{layout.ids.at(graph.blocks[g.out].original),g.outer,forward?g.left:!g.left,{},g.cost};
            for(auto z:g.terms)group.terms.push_back(z.first);
            groups.push_back(std::move(group));
        }
        compile_regions();compile_stripes();compile_jobs();
        if(replicate)prepare_replicas(graph);
        workspace->intermediate.ensure(product_words);workspace->scratch.ensure(scratch_words*threads);
        workspace->partial_output.ensure(partial_words);
    }
    void prepare_replicas(fast::FastPlan& graph){
        graph.setup_replicas(0,false);replicas=graph.replicas;if(replicas<2)return;
        thread_replica=graph.thread_replica;
        std::map<const Mat*,size_t> offsets;std::vector<std::pair<const Mat*,size_t>> packing;
        size_t used=0;
        auto assign=[&](const Mat* m){auto [it,fresh]=offsets.emplace(m,used);
            if(fresh){packing.emplace_back(m,used);used=fast::pad8(used+m->data.size());}return it->second;};
        for(auto& t:terms){if(!t.li.identity)t.lo=assign(t.l);if(!t.ri.identity)t.ro=assign(t.r);}
        fixed_stride=std::max<size_t>(8,used);
        if(workspace->replicas==replicas)fixed_stride=std::max(fixed_stride,workspace->fixed_stride);
        workspace->fixed_replicas.ensure(fixed_stride*replicas);workspace->fixed_stride=fixed_stride;workspace->replicas=replicas;
        std::sort(packing.begin(),packing.end(),[](auto a,auto b){return a.first->data.size()>b.first->data.size();});
        #pragma omp parallel num_threads(threads)
        {
            int thread=omp_get_thread_num();
            if(omp_get_num_threads()==graph.active_threads){
                int r=thread_replica[thread],rank=graph.thread_rank[thread],n=graph.replica_threads[r];
                Real* dest=workspace->fixed_replicas.data()+size_t(r)*fixed_stride;
                for(int j=rank;j<int(packing.size());j+=n){auto [m,offset]=packing[j];std::copy(m->data.begin(),m->data.end(),dest+offset);}
            }else{
                for(int r=thread;r<replicas;r+=omp_get_num_threads()){Real* dest=workspace->fixed_replicas.data()+size_t(r)*fixed_stride;
                    for(auto [m,offset]:packing)std::copy(m->data.begin(),m->data.end(),dest+offset);}
            }
        }
    }
    static const Real* fixed(const Mat* m,size_t offset,const Real* base){return base?base+offset:m->data.data();}
    void compile_products(){
        std::map<std::pair<const Mat*,int>,std::vector<int>> right_products;
        auto run=[&](const std::vector<int>&ids,size_t begin,size_t end){
            auto& p=products[ids[begin]];const auto& t=terms[p.term];
            const auto& in=layout.blocks[t.in];int rows=0;
            for(size_t j=begin;j<end;++j)rows+=products[ids[j]].m;
            size_t base=product_words;int row=0;
            for(size_t j=begin;j<end;++j){auto& v=products[ids[j]];v.ld=rows;v.offset=base+row;row+=v.m;}
            uint64_t cost=2ULL*rows*p.n*(t.left?in.m:in.n);
            product_runs.push_back({p.term,rows,p.n,base,t.left,cost});flops+=cost;++gemms;
            product_words=fast::pad8(base+size_t(rows)*p.n);
            if(end-begin>1){++stripe_count;gemms_saved+=end-begin-1;}
        };
        for(int j=0;j<int(products.size());++j){const auto& t=terms[products[j].term];
            if(t.left){std::vector<int> one{j};run(one,0,1);}
            else right_products[{t.r,layout.blocks[t.in].sector}].push_back(j);}
        for(auto& [key,ids]:right_products){
            auto row=[&](int j){return layout.blocks[terms[products[j].term].in].row;};
            std::sort(ids.begin(),ids.end(),[&](int a,int b){return row(a)<row(b);});
            for(size_t begin=0;begin<ids.size();){size_t end=begin+1;
                while(end<ids.size()&&row(ids[end])==row(ids[end-1])+products[ids[end-1]].m)++end;
                run(ids,begin,end);begin=end;}
        }
        std::sort(product_runs.begin(),product_runs.end(),[](auto a,auto b){return a.cost>b.cost;});
    }
    void compile_regions(){
        std::vector<uint64_t> costs(layout.blocks.size());uint64_t total=0;
        for(const auto& g:groups){costs[g.out]+=g.cost;total+=g.cost;}
        uint64_t target=std::max<uint64_t>(1,total/(threads*2));
        block_region.resize(layout.blocks.size());
        uint64_t active=0;
        for(int j=0;j<int(layout.blocks.size());++j){const auto& b=layout.blocks[j];
            if(regions.empty()||regions.back().sector!=b.sector||
                    (active&&active+costs[j]>target&&active>=target/4)){
                regions.push_back({b.sector,b.row,0});active=0;
            }
            regions.back().rows+=b.m;active+=costs[j];block_region[j]=int(regions.size())-1;
        }
    }
    void compile_stripes(){
        std::map<std::pair<int,int>,std::vector<int>> compatible;
        auto emit=[&](std::vector<int> ids){
            const auto& g=groups[ids.front()];const auto& out=layout.blocks[g.out];
            const auto& first=terms[g.terms.front()];bool outer_identity=g.left?first.ri.identity:first.li.identity;
            Stripe stripe{block_region[g.out],out.row,0,g.left,std::move(ids)};
            for(int id:stripe.groups)stripe.rows+=layout.blocks[groups[id].out].m;
            int inner_cols=g.left?first.r->cols:out.n,inner_rows=g.left?stripe.rows:first.l->cols;
            if(!outer_identity)scratch_words=std::max(scratch_words,fast::pad8(size_t(inner_rows)*inner_cols));
            bool direct=stripe.groups.size()==1&&g.terms.size()==1&&!outer_identity&&
                (first.cached>=0||(g.left?first.li.identity:first.ri.identity));
            for(int id:stripe.groups)for(int ti:groups[id].terms){const auto& t=terms[ti];const auto& a=layout.blocks[t.in];const auto& b=layout.blocks[t.out];
                int m=t.left?b.m:a.m,n=t.left?a.n:b.n,k=t.left?a.m:a.n;
                if(t.cached>=0||(t.left?t.li.identity:t.ri.identity)){if(!direct)stripe.cost+=2ULL*m*n;}
                else{stripe.cost+=2ULL*m*n*k;++gemms;}}
            if(!outer_identity){stripe.cost+=2ULL*stripe.rows*out.n*(g.left?first.r->cols:first.l->cols);++gemms;}
            if(stripe.groups.size()>1){++stripe_count;gemms_saved+=stripe.groups.size()-1;}
            flops+=stripe.cost;stripes.push_back(std::move(stripe));
        };
        for(int j=0;j<int(groups.size());++j){const auto&g=groups[j];const auto& t=terms[g.terms.front()];
            bool direct=g.terms.size()==1&&(t.cached>=0||t.li.identity);
            if(g.left&&!t.ri.identity&&!direct)compatible[{block_region[g.out],g.outer}].push_back(j);
            else emit({j});}
        for(auto&[key,ids]:compatible){
            auto block=[&](int j){return layout.blocks[groups[j].out];};
            std::sort(ids.begin(),ids.end(),[&](int a,int b){return block(a).row<block(b).row;});
            for(size_t begin=0;begin<ids.size();){size_t end=begin+1;
                while(end<ids.size()&&block(ids[end]).row==block(ids[end-1]).row+block(ids[end-1]).m)++end;
                emit(std::vector<int>(ids.begin()+begin,ids.begin()+end));begin=end;}
        }
    }
    void compile_jobs(){
        std::vector<std::vector<int>> by_region(regions.size());partials.resize(regions.size());
        uint64_t total=0;for(int j=0;j<int(stripes.size());++j){by_region[stripes[j].region].push_back(j);total+=stripes[j].cost;}
        uint64_t target=std::max<uint64_t>(1,total/(2*threads));
        for(int s=0;s<int(by_region.size());++s){auto& ids=by_region[s];const auto& region=regions[s];const auto& block=layout.sectors[region.sector];size_t words=size_t(region.rows)*block.cols;
            uint64_t cost=0;for(int j:ids)cost+=stripes[j].cost;
            int parts=cost>=64ULL*words?int(std::min<uint64_t>({uint64_t(threads),uint64_t(ids.size()),(cost+target-1)/target})):1;
            parts=std::max(1,parts);std::vector<Job> pieces(parts);for(auto& p:pieces)p.region=s;
            std::sort(ids.begin(),ids.end(),[&](int a,int b){return stripes[a].cost>stripes[b].cost;});
            for(int j:ids){auto it=std::min_element(pieces.begin(),pieces.end(),[](auto&a,auto&b){return a.cost<b.cost;});it->stripes.push_back(j);it->cost+=stripes[j].cost;}
            for(int p=0;p<parts;++p){auto& job=pieces[p];if(p){job.partial=partial_words;partials[s].push_back(partial_words);
                    partial_words=fast::pad8(partial_words+words);flops+=words;}
                jobs.push_back(std::move(job));}
        }
        std::sort(jobs.begin(),jobs.end(),[](auto&a,auto&b){return a.cost>b.cost;});
    }
    static void sum_rows(int m,int n,const Real* x,int ldx,Real* y,int ldy,Real alpha,bool add){
        const __m256d weight=_mm256_set1_pd(alpha);
        for(int c=0;c<n;++c){const Real* a=x+size_t(c)*ldx;Real* b=y+size_t(c)*ldy;
            int j=0;
            if(add){
                for(;j+4<=m;j+=4)_mm256_storeu_pd(b+j,_mm256_fmadd_pd(weight,_mm256_loadu_pd(a+j),_mm256_loadu_pd(b+j)));
                for(;j<m;++j)b[j]+=alpha*a[j];
            }else{
                for(;j+4<=m;j+=4)_mm256_storeu_pd(b+j,_mm256_mul_pd(weight,_mm256_loadu_pd(a+j)));
                for(;j<m;++j)b[j]=alpha*a[j];
            }}
    }
    void first(const ProductRun&p,ArrayView<const Real>x,const Real* base){
        const auto&t=terms[p.term];const auto& b=layout.blocks[t.in];const Real* v=layout.address(x,t.in);
        int ld=layout.sectors[b.sector].rows;Real* dest=workspace->intermediate.data()+p.offset;
        if(p.left)cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,p.m,p.n,b.m,1,fixed(t.l,t.lo,base),t.l->rows,v,ld,0,dest,p.m);
        else cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,p.m,p.n,b.n,1,v,ld,fixed(t.r,t.ro,base),t.r->rows,0,dest,p.m);
    }
    void inner(const Group&g,ArrayView<const Real>x,Real* dest,int ld,bool add,Real factor,const Real* base){
        const auto& out=layout.blocks[g.out];
        for(int j:g.terms){const auto&t=terms[j];const auto& in=layout.blocks[t.in];const Real* v=layout.address(x,t.in);
            int ldx=layout.sectors[in.sector].rows;Real alpha=t.weight*factor;
            const auto id=g.left?t.li:t.ri;int m=g.left?out.m:in.m,n=g.left?in.n:out.n;
            if(t.cached>=0){const auto&p=products[t.cached];sum_rows(m,n,workspace->intermediate.data()+p.offset,p.ld,dest,ld,alpha,add);}
            else if(id.identity)sum_rows(m,n,v,ldx,dest,ld,alpha*id.scale,add);
            else if(g.left)cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,n,in.m,alpha,fixed(t.l,t.lo,base),t.l->rows,v,ldx,add?1:0,dest,ld);
            else cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,m,n,in.n,alpha,v,ldx,fixed(t.r,t.ro,base),t.r->rows,add?1:0,dest,ld);
            add=true;
        }
    }
    void output(const Stripe&stripe,ArrayView<const Real>x,Real*y,int ldy,Real*tmp,const Real* base){
        const auto& g=groups[stripe.groups.front()];const auto& t=terms[g.terms.front()];const auto& out=layout.blocks[g.out];
        const auto& region=regions[stripe.region];auto id=g.left?t.ri:t.li;
        if(id.identity){inner(g,x,y+(out.row-region.row),ldy,true,id.scale,base);return;}
        int ld=g.left?stripe.rows:t.l->cols;const Real* v=tmp;Real alpha=1;
        if(stripe.groups.size()==1&&g.terms.size()==1&&(t.cached>=0||(g.left?t.li.identity:t.ri.identity))){
            alpha=t.weight;
            if(t.cached>=0){const auto&p=products[t.cached];v=workspace->intermediate.data()+p.offset;ld=p.ld;}
            else{v=layout.address(x,t.in);ld=layout.sectors[layout.blocks[t.in].sector].rows;alpha*=g.left?t.li.scale:t.ri.scale;}
        }else for(int j:stripe.groups){const auto& group=groups[j];inner(group,x,tmp+(layout.blocks[group.out].row-stripe.row),ld,false,1,base);}
        if(g.left)cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,stripe.rows,out.n,t.r->cols,alpha,v,ld,fixed(t.r,t.ro,base),t.r->rows,1,y+(stripe.row-region.row),ldy);
        else cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,out.m,out.n,t.l->cols,alpha,fixed(t.l,t.lo,base),t.l->rows,v,ld,1,y+(out.row-region.row),ldy);
    }
    void apply(ArrayView<const Real>x,ArrayView<Real>y){
        std::atomic<int> next_product{0},next_job{0},next_reduction{0};
        #pragma omp parallel num_threads(threads) if(threads>1)
        {
            int thread=omp_get_thread_num(),previous=mkl_set_num_threads_local(1);Real* tmp=workspace->scratch.data()+scratch_words*thread;
            const Real* base=replicas>1?workspace->fixed_replicas.data()+size_t(thread_replica[thread])*fixed_stride:nullptr;
            auto start=Clock::now();
            for(int p=next_product.fetch_add(1,std::memory_order_relaxed);p<int(product_runs.size());p=next_product.fetch_add(1,std::memory_order_relaxed))first(product_runs[p],x,base);
            if(!profile.empty()){profile[thread].first=elapsed(start);start=Clock::now();}
            #pragma omp barrier
            if(!profile.empty()){profile[thread].first_wait=elapsed(start);start=Clock::now();}
            for(int j=next_job.fetch_add(1,std::memory_order_relaxed);j<int(jobs.size());j=next_job.fetch_add(1,std::memory_order_relaxed)){
                const auto& job=jobs[j];const auto& r=regions[job.region];const auto& s=layout.sectors[r.sector];
                bool direct=job.partial==size_t(-1);Real* dest=direct?y.data()+s.offset+r.row:workspace->partial_output.data()+job.partial;
                int ld=direct?s.rows:r.rows;
                for(int c=0;c<s.cols;++c)std::fill_n(dest+size_t(c)*ld,r.rows,0);
                for(int k:job.stripes)output(stripes[k],x,dest,ld,tmp,base);
            }
            if(!profile.empty()){profile[thread].output=elapsed(start);start=Clock::now();}
            #pragma omp barrier
            if(!profile.empty())profile[thread].output_wait=elapsed(start);
            for(int j=next_reduction.fetch_add(1,std::memory_order_relaxed);j<int(partials.size());j=next_reduction.fetch_add(1,std::memory_order_relaxed)){
                const auto& r=regions[j];const auto& s=layout.sectors[r.sector];Real* dest=y.data()+s.offset+r.row;
                for(size_t offset:partials[j])sum_rows(r.rows,s.cols,workspace->partial_output.data()+offset,r.rows,dest,s.rows,1,true);}
            mkl_set_num_threads_local(previous);
        }
    }
};
