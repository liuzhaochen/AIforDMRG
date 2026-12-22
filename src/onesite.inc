// Single-site DMRG with weighted randomized post-expansion. Included after
// the shared two-site solver, factorizations, and checkpoint routines.
struct OneSiteLayout {
    int d,nl,nr;
    size_t size=0;
    std::vector<WaveBlock> blocks;
    std::vector<int> lookup;
    std::vector<std::vector<int>> by_physical;
    OneSiteLayout(const State&s,int i):d(int(s.H.physical.size())),nl(int(s.bonds[i].dims.size())),nr(int(s.bonds[i+1].dims.size())),
        lookup(size_t(d)*nl*nr,-1),by_physical(d){
        const auto& l=s.bonds[i];const auto& r=s.bonds[i+1];bool reduced=reduced_spin(s.H.sector.mode);
        for(int p=0;p<d;++p)for(int a=0;a<nl;++a){
            auto add=[&](Q q){
                int b=r.find(q);if(b<0)return;
                int j=int(blocks.size());lookup[(size_t(p)*nl+a)*nr+b]=j;by_physical[p].push_back(j);
                blocks.push_back({p,-1,a,b,l.dims[a],r.dims[b],size,q});size=append_wave_size(size,l.dims[a],r.dims[b]);
            };
            if(reduced)for(auto q:su2::fuse(l.labels[a],s.H.physical[p]))add(q);
            else add(l.labels[a]+s.H.physical[p]);
        }
        if(!size)throw std::runtime_error("empty one-site vector");
    }
    int find(int p,int l,int r)const{return lookup[(size_t(p)*nl+l)*nr+r];}
    std::vector<Real> values(const SiteTensor& a)const{
        std::vector<Real>x(size);
        for(const auto& b:blocks)if(auto v=a.find(b.p,b.l,b.r))std::copy(v->data.begin(),v->data.end(),x.begin()+b.offset);
        return x;
    }
    SiteTensor tensor(ArrayView<const Real>x)const{
        SiteTensor a;
        for(const auto& b:blocks){Mat m(b.m,b.n);std::copy_n(x.data()+b.offset,m.data.size(),m.data.data());a.blocks.push_back({b.p,b.l,b.r,std::move(m)});}
        a.index(d,nl,nr);return a;
    }
};
struct OneSiteTransition {int from,to,p,po,rank;Real weight;};
static std::vector<OneSiteTransition> one_site_transitions(const Compiled& h,int i){
    std::vector<OneSiteTransition> result;
    for(auto e:h.edges[i]){
        if(reduced_spin(h.sector.mode)){
            const auto& op=h.tensors[e.op];
            for(auto v:op.reduced)result.push_back({e.from,e.to,v.in,v.out,op.rank.z,e.weight*v.value});
        }else for(auto v:h.operators[e.op].entries)result.push_back({e.from,e.to,v.in,v.out,0,e.weight*v.value});
    }
    merge_transitions(result,[](auto t){return std::tuple(t.from,t.to,t.p,t.po,t.rank);});return result;
}
static bool one_site_allowed(bool reduced,Q l,Q p,Q r){return reduced?su2::fuses(l,p,r):l+p==r;}
static std::vector<std::vector<int>> one_site_matches(const BlockSpace& space,const std::vector<Q>& shifts,bool reduced){
    if(reduced)return reduced_sector_links(space,shifts);
    auto simple=shifted_sectors(space,shifts);std::vector<std::vector<int>> result(simple.size());
    for(size_t j=0;j<simple.size();++j)if(simple[j]>=0)result[j].push_back(simple[j]);return result;
}
static const Mat* one_site_env(const Env& e,int c,int ket,int){return e.get(c,ket);}
static const Mat* one_site_env(const ReducedEnv& e,int c,int ket,int bra){
    auto it=e.channels[c].find({ket,bra});return it==e.channels[c].end()?nullptr:&it->second;
}
template<class Execution>
static Real one_site_weight(const Compiled& h,int i,const OneSiteTransition& t,Q lk,Q lb,Q rk,Q rb,Execution& execution){
    if constexpr(std::is_same_v<Execution,ReducedExecution>)
        return t.weight*execution.recoupling(lk.z,lb.z,h.physical[t.p].z,h.physical[t.po].z,rk.z,rb.z,
            h.flux[i][t.from].z,t.rank,h.flux[i+1][t.to].z);
    else return t.weight;
}
template<class Execution>
static void ready_one_site_plan(Plan&plan,const OneSiteLayout&layout,const Options&o,Execution&execution,Timing&timing,fast::FastWorkspace&workspace,
        fast::DirectionCache* direction=nullptr,bool forward=true){
    auto timer=Clock::now();auto path=o.path;
    bool concentrated=false;
    if(o.one_site_layout=="auto"&&path=="auto"&&o.one_site_split=="auto"&&o.threads>=8&&layout.size>=8192){
        // A block's two-sided dense multiply scales as mn(m+n).
        // A single output far above the average worker's work budget
        // benefits from splitting the sector into independent regions.
        double total=0,largest=0;
        for(const auto& b:layout.blocks){double work=double(b.m)*b.n*(double(b.m)+b.n);total+=work;largest=std::max(largest,work);}
        concentrated=largest*o.threads>2.5*total;
    }
    bool fuse=o.one_site_layout=="fused"||o.one_site_layout=="fused-replica"||(concentrated&&layout.size<524288);
    if(fuse){
        int ratio=o.cache_ratio>=0?o.cache_ratio:4;bool identity=o.environment!="serial"&&o.environment!="parallel";
        timing.plan_operations+=plan.ops.size();plan.ready_sector(layout.blocks,forward,o.threads,ratio,false,identity,direction,&workspace,o.one_site_layout=="fused-replica");
        const auto& p=*plan.sector_plan;if(p.direction_cache_hit)++timing.direction_cache_hits;
        ++timing.sector_updates;timing.sector_stripes+=p.stripe_count;timing.sector_stripe_gemms_saved+=p.gemms_saved;
        timing.plan_pack+=elapsed(timer);return;
    }
    if(path=="auto"&&layout.size>=131072){
        if(layout.size>=524288&&o.threads>=8){
            bool balanced=o.one_site_split=="balanced"||(o.one_site_split=="auto"&&(std::is_same_v<Execution,ReducedExecution>||concentrated));
            path=o.one_site_split=="tile-coarse"?"identity-global-output-tile-coarse":o.one_site_split=="tile"?"identity-global-output-tile":o.one_site_split=="fine"?"identity-global-split-fine":balanced?"identity-global-split":"identity-global-reuse";
        }
        else path=o.threads>8?"identity-mixed-dynamic":"identity-mixed";
    }
    int packing=o.gemm=="packed-all"?2:(o.gemm=="packed"||(o.gemm=="auto"&&layout.size>=8388608&&o.threads>=8))?1:0;
    bool identity=o.environment!="serial"&&o.environment!="parallel";
    int ratio=o.cache_ratio>=0?o.cache_ratio:(path.rfind("identity-global",0)==0?4:8);
    timing.plan_operations+=plan.ops.size();
    plan.ready(path,o.threads,o.micro_cutoff,blas_threads_for(o),o.tile_bytes,false,true,identity,packing,o.gemm_pack_ratio,
        &execution.packed_workspace,ratio,direction,(path=="identity-global-reuse"||path=="identity-global-split"||path=="identity-global-split-fine"||path=="identity-global-output-tile"||path=="identity-global-output-tile-coarse")?&workspace:nullptr,o.one_site_cache);
    if(plan.specialized&&plan.specialized->direction_cache_hit)++timing.direction_cache_hits;
    if(plan.specialized){timing.packed_bytes+=plan.specialized->packed_bytes;
        timing.split_output_blocks+=plan.specialized->split_blocks;timing.split_output_tasks+=plan.specialized->split_tasks;
        timing.output_tile_tasks+=plan.specialized->output_tile_tasks;}
    timing.plan_pack+=elapsed(timer);
}
template<class EnvType,class Execution>
static Plan make_one_site_plan(const State& s,int i,const OneSiteLayout& layout,const EnvType& le,const EnvType& re,
        const std::vector<OneSiteTransition>& transitions,const Options& o,Execution& execution,Timing& timing,
        fast::FastWorkspace& workspace,fast::DirectionCache* direction=nullptr,bool forward=true){
    auto timer=Clock::now();Plan plan;plan.n=layout.size;
    const auto& h=s.H;const auto& l=s.bonds[i];const auto& r=s.bonds[i+1];
    constexpr bool reduced=std::is_same_v<EnvType,ReducedEnv>;
    auto ls=one_site_matches(l,h.flux[i],reduced),rs=one_site_matches(r,h.flux[i+1],reduced);
    std::map<std::array<int,4>,long double> terms;
    for(auto t:transitions)for(int j:layout.by_physical[t.p]){
        const auto& b=layout.blocks[j];
        for(int a:ls[size_t(t.from)*layout.nl+b.l]){
            if(!one_site_env(le,t.from,b.l,a))continue;
            for(int c:rs[size_t(t.to)*layout.nr+b.r]){
                int k=layout.find(t.po,a,c);if(k<0||!one_site_env(re,t.to,b.r,c))continue;
                Real w=one_site_weight(h,i,t,l.labels[b.l],l.labels[a],r.labels[b.r],r.labels[c],execution);
                if(w!=0)terms[{t.from,t.to,j,k}]+=w;
            }
        }
    }
    for(auto [key,w]:terms)if(w!=0){
        auto [from,to,j,k]=key;const auto& a=layout.blocks[j];const auto& b=layout.blocks[k];
        plan.append(*one_site_env(le,from,a.l,b.l),*one_site_env(re,to,a.r,b.r),a.offset,b.offset,Real(w),
            h.prefix_identity[i][from],h.suffix_identity[i+1][to]);
    }
    timing.plan_enumeration+=elapsed(timer);
    ready_one_site_plan(plan,layout,o,execution,timing,workspace,direction,forward);return plan;
}

// Both directions use the same (physical, exterior bond) rows, and the
// outgoing bond as columns. On the backward pass these are transposed
// numerical site tensors in our Euclidean reduced gauge.
struct OneSiteSegment {int p,external,offset,dim;};
struct ExpansionColumn {int channel,source,offset,dim,original_offset;};
struct ExpansionTerm {int row,column,source,row_in;const Mat* environment;Real weight;bool identity;};
struct OneSiteSector {
    Q label;
    int old=-1,old_dim=0,rows=0,keep=0,add=0,columns=0,sample=0,original_columns=0,sample_capacity=0;
    std::vector<OneSiteSegment> segments;
    std::map<std::pair<int,int>,int> row_ids,col_ids;
    std::vector<ExpansionColumn> column_segments;
    std::vector<ExpansionTerm> terms;
    Mat input,basis,weighted,vt,sketch_basis,small_vt,expanded,canonical,transfer;
    Mat gram_reflectors,gram_vectors,retained_transfer;
    std::vector<Real> gram_tau;
    bool gram=false,gram_right=false,gram_corrected=false,qr_svd=false;
    Real retained_weight=0,discarded_weight=0;
    std::vector<Real> singular,expansion_singular;
    double factor_seconds=0,sketch_seconds=0,adjoint_seconds=0,expansion_factor_seconds=0,qr_seconds=0,random_seconds=0;
    uint64_t random_values=0;
    bool incremental_qr=false,qr_fallback=false,sketch_certified=false,direct_qr=false,expansion_unweighted=false;
    Real expansion_strength=0;
    bool fused_expansion=false;
    uint64_t sketch_flops=0,sketch_gemms=0,adjoint_flops=0,adjoint_gemms=0;
    Real error=0;
    std::exception_ptr failure;
};
struct OneSiteTruncation {
    std::vector<OneSiteSector> sectors;
    std::map<Q,int> ids;
    int kept=0,incoming=0;
    Real discarded=0;
};
static OneSiteTruncation one_site_structure(const State&s,int i,const OneSiteLayout&layout,bool forward){
    OneSiteTruncation trn;
    const auto& exterior=s.bonds[forward?i:i+1];const auto& outgoing=s.bonds[forward?i+1:i];
    bool reduced=reduced_spin(s.H.sector.mode);
    std::map<Q,std::vector<std::pair<int,int>>> row_groups;
    for(int p=0;p<layout.d;++p)for(int a=0;a<int(exterior.labels.size());++a){
        auto physical=s.H.physical[p];if(!forward){physical.n=-physical.n;if(!reduced)physical.z=-physical.z;}
        if(reduced)for(auto q:su2::fuse(exterior.labels[a],physical))row_groups[q].push_back({p,a});
        else row_groups[exterior.labels[a]+physical].push_back({p,a});
    }
    for(auto&[q,rs]:row_groups){
        int id=int(trn.sectors.size());trn.ids.emplace(q,id);trn.sectors.emplace_back();auto&g=trn.sectors.back();g.label=q;
        for(auto [p,a]:rs){int dim=exterior.dims[a];g.row_ids[{p,a}]=int(g.segments.size());g.segments.push_back({p,a,g.rows,dim});g.rows+=dim;}
        g.old=outgoing.find(q);if(g.old>=0)g.old_dim=outgoing.dims[g.old];
    }
    trn.incoming=outgoing.dimension();
    return trn;
}
static void one_site_values(const State&s,int i,const OneSiteLayout&layout,ArrayView<const Real>x,bool forward,OneSiteTruncation&trn){
    const auto& outgoing=s.bonds[forward?i+1:i];
    for(auto& g:trn.sectors)if(g.old_dim)g.input=Mat(g.rows,g.old_dim);
    for(const auto& b:layout.blocks){
        const auto q=outgoing.labels[forward?b.r:b.l];auto&g=trn.sectors[trn.ids.at(q)];
        const auto seg=g.segments[g.row_ids.at({b.p,forward?b.l:b.r})];const Real* a=x.data()+b.offset;
        if(forward)for(int col=0;col<b.n;++col)std::copy_n(a+size_t(col)*b.m,b.m,g.input.data.data()+size_t(col)*g.rows+seg.offset);
        else for(int col=0;col<b.m;++col)for(int row=0;row<b.n;++row)g.input(seg.offset+row,col)=a[size_t(row)*b.m+col];
    }
}
static void one_site_fused_values(const State&s,int i,const FusedSiteLayout&layout,ArrayView<const Real>x,bool forward,OneSiteTruncation&trn){
    const auto& outgoing=s.bonds[forward?i+1:i];
    for(const auto& block:layout.sectors){auto& g=trn.sectors[trn.ids.at(outgoing.labels[block.bond])];
        if(g.rows!=block.rows||g.old_dim!=block.cols)throw std::logic_error("fused center factorization layout");
        g.input.rows=block.rows;g.input.cols=block.cols;
        g.input.data.assign(x.data()+block.offset,x.data()+block.offset+size_t(block.rows)*block.cols);
    }
}
struct OneRankEntry {Real value;int sector,index;};
static std::vector<OneRankEntry> one_site_rank(const std::vector<OneSiteSector>& groups,bool expansion){
    std::vector<OneRankEntry> entries;
    for(int g=0;g<int(groups.size());++g){
        const auto& v=expansion?groups[g].expansion_singular:groups[g].singular;
        for(int j=0;j<int(v.size());++j){if(!(v[j]>=0)||!std::isfinite(v[j]))throw std::runtime_error("invalid one-site singular spectrum");entries.push_back({v[j],g,j});}
    }
    std::sort(entries.begin(),entries.end(),[](auto a,auto b){return a.value!=b.value?a.value>b.value:std::tie(a.sector,a.index)<std::tie(b.sector,b.index);});
    return entries;
}
static void one_site_direct_svd(OneSiteSector&g){
    int k=std::min(g.rows,g.old_dim);g.basis=Mat(g.rows,k);g.vt=Mat(k,g.old_dim);g.singular.resize(k);
    lapack_ok(LAPACKE_dgesdd(LAPACK_COL_MAJOR,'S',g.rows,g.old_dim,g.input.data.data(),g.rows,g.singular.data(),
        g.basis.data.data(),g.rows,g.vt.data.data(),g.vt.rows),"one-site dgesdd");
    g.input=Mat();g.gram_reflectors=Mat();g.gram_vectors=Mat();g.gram_tau.clear();g.retained_transfer=Mat();g.gram=false;g.gram_corrected=false;g.qr_svd=false;
    g.retained_weight=g.discarded_weight=0;
}
static void one_site_qr_svd(OneSiteSector&g){
    int n=g.old_dim;g.gram_tau.resize(n);
    lapack_ok(LAPACKE_dgeqrf(LAPACK_COL_MAJOR,g.rows,n,g.input.data.data(),g.rows,g.gram_tau.data()),"one-site QR SVD factor");
    Mat r(n,n);for(int c=0;c<n;++c)for(int j=0;j<=c;++j)r(j,c)=g.input(j,c);
    g.basis=Mat(n,n);g.vt=Mat(n,n);g.singular.resize(n);
    lapack_ok(LAPACKE_dgesdd(LAPACK_COL_MAJOR,'S',n,n,r.data.data(),n,g.singular.data(),g.basis.data.data(),n,g.vt.data.data(),n),"one-site triangular SVD");
    g.qr_svd=true;
}
static void one_site_qr_backtransform(OneSiteSector&g){
    Mat a(g.rows,g.keep);int n=g.old_dim;
    if(g.keep){for(int c=0;c<g.keep;++c)std::copy_n(g.basis.data.data()+size_t(c)*n,n,a.data.data()+size_t(c)*g.rows);
        lapack_ok(LAPACKE_dormqr(LAPACK_COL_MAJOR,'L','N',g.rows,g.keep,n,g.input.data.data(),g.rows,g.gram_tau.data(),a.data.data(),g.rows),"one-site QR SVD backtransform");}
    g.basis=std::move(a);g.input=Mat();g.gram_tau.clear();
}
static bool one_site_gram_factor(OneSiteSector&g){
    int k=std::min(g.rows,g.old_dim),outer=std::max(g.rows,g.old_dim);g.gram_right=g.rows>=g.old_dim;
    g.gram_reflectors=Mat(k,k);g.gram_vectors=Mat(k,k);g.gram_tau.resize(std::max(1,k-1));
    std::vector<Real> diag(k),off(k);
    cblas_dsyrk(CblasColMajor,CblasLower,g.gram_right?CblasTrans:CblasNoTrans,k,outer,1,
        g.input.data.data(),g.input.rows,0,g.gram_reflectors.data.data(),k);
    int info=LAPACKE_dsytrd(LAPACK_COL_MAJOR,'L',k,g.gram_reflectors.data.data(),k,diag.data(),off.data(),g.gram_tau.data());
    if(!info)info=LAPACKE_dstedc(LAPACK_COL_MAJOR,'I',k,diag.data(),off.data(),g.gram_vectors.data.data(),k);
    if(info||!std::all_of(diag.begin(),diag.end(),[](Real v){return std::isfinite(v);})||diag.front()<-128*std::numeric_limits<Real>::epsilon()*std::max(Real(0),diag.back()))return false;
    g.singular.resize(k);for(int j=0;j<k;++j)g.singular[j]=std::sqrt(std::max(Real(0),diag[k-1-j]));
    g.gram=true;return true;
}
static bool one_site_gram_backtransform(OneSiteSector&g){
    int k=g.keep,side=g.gram_vectors.rows;
    g.basis=Mat(g.rows,k);g.weighted=Mat(g.rows,k);g.vt=Mat(k,g.old_dim);
    g.retained_transfer=Mat();g.gram_corrected=false;
    if(!k){g.retained_weight=0;return true;}
    Mat vectors(side,k);
    for(int j=0;j<k;++j)std::copy_n(g.gram_vectors.data.data()+size_t(side-1-j)*side,side,vectors.data.data()+size_t(j)*side);
    if(LAPACKE_dormtr(LAPACK_COL_MAJOR,'L','L','N',side,k,g.gram_reflectors.data.data(),side,
        g.gram_tau.data(),vectors.data.data(),side))return false;
    Mat check(k,k);
    if(g.gram_right){
        gemm(g.input,false,vectors,false,g.weighted);
        g.retained_weight=dot(g.weighted.data,g.weighted.data);
        for(int j=0;j<k;++j){Real inv=1/g.singular[j];
            for(int r=0;r<g.rows;++r)g.basis(r,j)=g.weighted(r,j)*inv;
            for(int c=0;c<g.old_dim;++c)g.vt(j,c)=vectors(c,j);}
        cblas_dsyrk(CblasColMajor,CblasLower,CblasTrans,k,g.rows,1,g.basis.data.data(),g.rows,0,check.data.data(),k);
    }else{
        g.basis=std::move(vectors);gemm(g.basis,true,g.input,false,g.vt);
        g.retained_weight=dot(g.vt.data,g.vt.data);
        for(int j=0;j<k;++j){Real sigma=g.singular[j],inv=1/sigma;
            for(int r=0;r<g.rows;++r)g.weighted(r,j)=g.basis(r,j)*sigma;
            for(int c=0;c<g.old_dim;++c)g.vt(j,c)*=inv;}
        cblas_dsyrk(CblasColMajor,CblasLower,CblasNoTrans,k,g.old_dim,1,g.vt.data.data(),k,0,check.data.data(),k);
    }
    auto orthogonal_error=[&](){Real error=0;
        for(int j=0;j<k;++j)for(int r=j;r<k;++r){Real v=check(r,j);if(!std::isfinite(v))return std::numeric_limits<Real>::infinity();error=std::max(error,std::abs(v-(r==j?1.0:0.0)));}
        return error;};
    Real error=orthogonal_error();
    // Keep the emitted canonical gauge within the checkpoint importer’s
    // identity-channel tolerance as well as the local numerical tests.
    Real tolerance=g.gram_right?128*std::numeric_limits<Real>::epsilon():2e-11;
    if(g.gram_right&&error>tolerance&&error<0.05){
        // The small Gram matrix of A V / sigma is close to identity.
        // Cholesky QR restores its orthogonal gauge, and the triangular
        // factor is absorbed into the retained transfer to the neighbor.
        if(LAPACKE_dpotrf(LAPACK_COL_MAJOR,'L',k,check.data.data(),k))return false;
        cblas_dtrsm(CblasColMajor,CblasRight,CblasLower,CblasTrans,CblasNonUnit,g.rows,k,1,
            check.data.data(),k,g.basis.data.data(),g.rows);
        g.retained_transfer=Mat(k,g.old_dim);
        for(int c=0;c<g.old_dim;++c)for(int r=0;r<k;++r)g.retained_transfer(r,c)=g.singular[r]*g.vt(r,c);
        cblas_dtrmm(CblasColMajor,CblasLeft,CblasLower,CblasTrans,CblasNonUnit,k,g.old_dim,1,
            check.data.data(),k,g.retained_transfer.data.data(),k);
        cblas_dsyrk(CblasColMajor,CblasLower,CblasTrans,k,g.rows,1,g.basis.data.data(),g.rows,0,check.data.data(),k);
        error=orthogonal_error();g.gram_corrected=true;
    }
    return error<=tolerance&&std::isfinite(g.retained_weight);
}
static void one_site_svd(OneSiteTruncation& trn,int cap,const Options& o,Timing& timing,bool reduced){
    auto timer=Clock::now();std::vector<int> jobs;std::vector<double> cost;std::vector<int> sizes;
    bool outer=o.svd!="serial";int budget=o.svd_threads?o.svd_threads:o.threads;
    int inner=outer?std::min(budget,o.svd_inner_threads):1;
    bool auto_gram=o.svd=="auto"&&trn.incoming>=2048&&o.threads>=4;
    bool gram=auto_gram||o.svd=="gram"||o.svd=="gram-all"||o.svd=="auto-dc"||o.svd=="auto-dc-min";
    bool qr=o.svd=="qr";
    auto use_gram=[&](const OneSiteSector&g){return gram&&(!auto_gram||g.rows>=2*g.old_dim)&&
        (o.svd=="gram-all"||std::min(g.rows,g.old_dim)>=std::max(64,o.svd_gram_min));};
    for(int j=0;j<int(trn.sectors.size());++j){auto&g=trn.sectors[j];if(!g.old_dim)continue;jobs.push_back(j);sizes.push_back(std::max(g.rows,g.old_dim));cost.push_back(double(g.rows)*g.old_dim*std::min(g.rows,g.old_dim));}
    int nt=outer?std::max(1,std::min(int(jobs.size()),budget/inner)):1;
    bool adaptive=outer&&(o.svd_schedule=="adaptive"||o.svd_schedule=="tiered"||o.svd_schedule=="adaptive-both"||(o.svd_schedule=="auto"&&reduced));
    auto schedule=run_factor_jobs(cost,sizes,budget,nt,inner,adaptive,o.svd_schedule=="tiered",[&](int j,int threads){
        auto&g=trn.sectors[jobs[j]];auto start=Clock::now();int prior=outer?mkl_set_num_threads_local(threads):0;
        try{
            if(qr&&g.rows>=2*g.old_dim&&g.old_dim>=o.svd_gram_min)one_site_qr_svd(g);
            else if(!use_gram(g)||!one_site_gram_factor(g))one_site_direct_svd(g);
        }catch(...){g.failure=std::current_exception();}
        if(outer)mkl_set_num_threads_local(prior);g.factor_seconds=elapsed(start);
    });
    timing.svd_factor+=elapsed(timer);timing.svd_groups+=jobs.size();
    if(schedule[0]>1){++timing.svd_adaptive_updates;timing.svd_big_jobs+=schedule[1];timing.svd_medium_jobs+=schedule[2];}
    for(auto&g:trn.sectors)if(g.failure)std::rethrow_exception(g.failure);
    auto select=[&](){
        auto values=one_site_rank(trn.sectors,false);
        if(values.empty()||!(values.front().value>0))throw std::runtime_error("empty one-site SVD spectrum");
        long double total=0,tail=0;for(auto v:values)total+=(long double)v.value*v.value;
        int keep=std::min(cap,int(values.size()));
        for(int k=keep;k<int(values.size());++k)tail+=(long double)values[k].value*values[k].value;
        if(o.expansion_cutoff>0||o.truncation_cutoff>0){long double bound=total*std::max(o.truncation_cutoff,o.expansion_cutoff*o.expansion_cutoff);
            while(keep>1&&tail+(long double)values[keep-1].value*values[keep-1].value<=bound){--keep;tail+=(long double)values[keep].value*values[keep].value;}}
        trn.kept=keep;trn.discarded=Real(tail/total);
        for(auto&g:trn.sectors)g.keep=0;
        for(int j=0;j<keep;++j)++trn.sectors[values[j].sector].keep;
        return values[keep-1].value;
    };
    Real boundary=select();
    if(gram){
        auto fallback=[&](const std::vector<int>&retry){auto start=Clock::now();
            #pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
            for(int j=0;j<int(retry.size());++j){auto&g=trn.sectors[retry[j]];int prior=mkl_set_num_threads_local(inner);
                try{one_site_direct_svd(g);}catch(...){g.failure=std::current_exception();}mkl_set_num_threads_local(prior);}
            for(int j:retry)if(trn.sectors[j].failure)std::rethrow_exception(trn.sectors[j].failure);
            timing.svd_factor+=elapsed(start);timing.svd_fallback_groups+=retry.size();boundary=select();
        };
        for(;;){
            std::vector<int> retry;
            for(int j:jobs){auto&g=trn.sectors[j];if(!g.gram)continue;
                Real resolution=128*std::numeric_limits<Real>::epsilon()*g.singular.front()*g.singular.front();
                if((g.keep&&g.singular[g.keep-1]*g.singular[g.keep-1]<=resolution)||
                   (g.keep<int(g.singular.size())&&boundary*boundary<=resolution))retry.push_back(j);
            }
            if(!retry.empty()){fallback(retry);continue;}
            std::vector<unsigned char> failed(jobs.size());auto start=Clock::now();
            std::vector<double> back_cost;std::vector<int> back_sizes;
            for(int j:jobs){const auto&g=trn.sectors[j];back_cost.push_back(g.gram?double(g.rows+g.old_dim)*g.keep*g.keep:0);back_sizes.push_back(std::max(g.rows,g.old_dim));}
            run_factor_jobs(back_cost,back_sizes,budget,nt,inner,adaptive,false,[&](int j,int threads){auto&g=trn.sectors[jobs[j]];if(!g.gram)return;
                int prior=mkl_set_num_threads_local(threads);try{failed[j]=!one_site_gram_backtransform(g);}catch(...){g.failure=std::current_exception();}mkl_set_num_threads_local(prior);
            });
            timing.svd_backtransform+=elapsed(start);
            for(int j=0;j<int(jobs.size());++j){if(trn.sectors[jobs[j]].failure)std::rethrow_exception(trn.sectors[jobs[j]].failure);if(failed[j])retry.push_back(jobs[j]);}
            if(retry.empty())break;
            timing.svd_eigenvector_fallback_groups+=retry.size();fallback(retry);
        }
        for(int j:jobs)if(trn.sectors[j].gram){++timing.svd_gram_groups;timing.svd_gram_corrected_groups+=trn.sectors[j].gram_corrected;}
    }
    if(qr){auto start=Clock::now();std::vector<double> back_cost;std::vector<int> back_sizes;
        for(int j:jobs){const auto&g=trn.sectors[j];back_cost.push_back(g.qr_svd?double(g.rows)*g.old_dim*g.keep:0);back_sizes.push_back(g.rows);}
        run_factor_jobs(back_cost,back_sizes,budget,nt,inner,adaptive,false,[&](int j,int threads){auto&g=trn.sectors[jobs[j]];if(!g.qr_svd)return;
            int prior=mkl_set_num_threads_local(threads);try{one_site_qr_backtransform(g);}catch(...){g.failure=std::current_exception();}mkl_set_num_threads_local(prior);
        });
        for(int j:jobs){auto&g=trn.sectors[j];if(g.failure)std::rethrow_exception(g.failure);timing.svd_qr_groups+=g.qr_svd;}
        timing.svd_backtransform+=elapsed(start);
    }
    timer=Clock::now();
    #pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
    for(int j=0;j<int(jobs.size());++j){auto&g=trn.sectors[jobs[j]];int k=g.keep;
        if(g.gram){int prior=mkl_set_num_threads_local(1);Real total=dot(g.input.data,g.input.data);
            if(k<int(g.singular.size())){
                g.discarded_weight=std::max(Real(0),total-g.retained_weight);
                if(k&&g.discarded_weight<=1e-9*total){gemm(g.weighted,false,g.vt,false,g.input,-1,1);g.discarded_weight=dot(g.input.data,g.input.data);}
            }
            g.input=Mat();g.gram_reflectors=Mat();g.gram_vectors=Mat();g.gram_tau.clear();mkl_set_num_threads_local(prior);continue;
        }
        for(int c=0;c<int(g.singular.size());++c){Real w=g.singular[c]*g.singular[c];if(c<k)g.retained_weight+=w;else g.discarded_weight+=w;}
        Mat weighted(g.rows,k),vt(k,g.old_dim);
        for(int col=0;col<k;++col)for(int row=0;row<g.rows;++row)weighted(row,col)=g.basis(row,col)*g.singular[col];
        for(int col=0;col<g.old_dim;++col)if(k)std::copy_n(g.vt.data.data()+size_t(col)*g.vt.rows,k,vt.data.data()+size_t(col)*k);
        g.basis.cols=k;g.basis.data.resize(size_t(g.rows)*k);g.vt=std::move(vt);g.weighted=std::move(weighted);
    }
    timing.svd_backtransform+=elapsed(timer);
    if(gram){long double kept=0,lost=0;for(auto&g:trn.sectors){kept+=g.retained_weight;lost+=g.discarded_weight;}
        if(!(kept>0))throw std::runtime_error("invalid norm after one-site Gram truncation");trn.discarded=Real(lost/(kept+lost));}
}

static std::vector<std::vector<std::pair<int,int>>> expansion_columns(const Compiled&h,int out_cut,OneSiteTruncation&trn,bool reduced){
    // Allocate all allowed output sectors of the kept bond times MPO aux.
    std::vector<std::vector<std::pair<int,int>>> column_targets(size_t(trn.sectors.size())*h.flux[out_cut].size());
    int channels=int(h.flux[out_cut].size());
    for(int sg=0;sg<int(trn.sectors.size());++sg){const auto&g=trn.sectors[sg];if(!g.keep)continue;
        for(int c=0;c<channels;++c){
            auto add=[&](Q q){auto it=trn.ids.find(q);if(it==trn.ids.end())return;
                int j=it->second;auto&b=trn.sectors[j];int k=int(b.column_segments.size());
                b.col_ids[{c,sg}]=k;b.column_segments.push_back({c,sg,b.columns,g.keep,b.columns});b.columns+=g.keep;
                column_targets[size_t(sg)*channels+c].push_back({j,k});};
            if(reduced)for(auto q:su2::fuse(g.label,h.flux[out_cut][c]))add(q);
            else add(g.label+h.flux[out_cut][c]);
        }
    }
    return column_targets;
}
template<class EnvType,class Execution>
static void build_expansion_graph(const State&s,int i,const EnvType&env,const std::vector<OneSiteTransition>&transitions,
        OneSiteTruncation&trn,bool forward,const Options&o,Execution&execution){
    const auto& h=s.H;const auto& ext=s.bonds[forward?i:i+1];
    constexpr bool reduced=std::is_same_v<EnvType,ReducedEnv>;
    int in_cut=forward?i:i+1,out_cut=forward?i+1:i;
    auto matches=one_site_matches(ext,h.flux[in_cut],reduced);int ns=int(ext.labels.size());
    const auto& proofs=forward?h.prefix_identity[i]:h.suffix_identity[i+1];
    bool identities=o.environment!="serial"&&o.environment!="parallel";
    auto column_targets=expansion_columns(h,out_cut,trn,reduced);int channels=int(h.flux[out_cut].size());
    for(auto t:transitions){int c_in=forward?t.from:t.to,c_out=forward?t.to:t.from;
        for(int sg=0;sg<int(trn.sectors.size());++sg){auto&g=trn.sectors[sg];if(!g.keep)continue;
            const auto& targets=column_targets[size_t(sg)*channels+c_out];if(targets.empty())continue;
            for(int a=0;a<int(g.segments.size());++a){const auto&seg=g.segments[a];if(seg.p!=t.p)continue;
                for(int bra:matches[size_t(c_in)*ns+seg.external]){
                    const Mat* E=one_site_env(env,c_in,seg.external,bra);if(!E)continue;
                    for(auto [j,k]:targets){auto& b=trn.sectors[j];auto it=b.row_ids.find({t.po,bra});if(it==b.row_ids.end())continue;
                        Real w=forward?one_site_weight(h,i,t,ext.labels[seg.external],ext.labels[bra],g.label,b.label,execution):
                            one_site_weight(h,i,t,g.label,b.label,ext.labels[seg.external],ext.labels[bra],execution);
                        if(w==0)continue;bool scalar=identities&&proofs[c_in].identity;
                        if(scalar)w*=proofs[c_in].scale;
                        b.terms.push_back({it->second,k,sg,a,E,w,scalar});
                    }
                }
            }
        }
    }
}
static void expansion_project(Mat& y,const Mat& u){
    if(!u.cols||!y.cols)return;Mat c(u.cols,y.cols);
    for(int pass=0;pass<2;++pass){gemm(u,true,y,false,c);gemm(u,false,c,false,y,-1,1);}
}
static Mat one_site_qr(Mat a,Mat* r=nullptr){
    int k=std::min(a.rows,a.cols);if(!k){if(r)*r=Mat(0,a.cols);return Mat(a.rows,0);}
    std::vector<Real> tau(k);
    lapack_ok(LAPACKE_dgeqrf(LAPACK_COL_MAJOR,a.rows,a.cols,a.data.data(),a.rows,tau.data()),"post-expansion geqrf");
    if(r){*r=Mat(k,a.cols);for(int j=0;j<a.cols;++j)for(int i=0;i<std::min(k,j+1);++i)(*r)(i,j)=a(i,j);}
    a.cols=k;a.data.resize(size_t(a.rows)*k);
    lapack_ok(LAPACKE_dorgqr(LAPACK_COL_MAJOR,a.rows,k,k,a.data.data(),a.rows,tau.data()),"post-expansion orgqr");return a;
}
static Mat expansion_sketch(const OneSiteTruncation&trn,OneSiteSector&g,const Mat&omega){
    Mat y(g.rows,omega.cols);std::vector<int> order(g.terms.size());std::iota(order.begin(),order.end(),0);
    auto key=[&](int j){auto&t=g.terms[j];return std::tuple(t.source,t.row_in,t.column);};
    std::sort(order.begin(),order.end(),[&](int a,int b){return key(a)<key(b);});
    for(size_t start=0;start<order.size();){
        const auto& first=g.terms[order[start]];const auto& src=trn.sectors[first.source];
        auto in=src.segments[first.row_in];auto col=g.column_segments[first.column];
        Mat tmp(in.dim,omega.cols);
        cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,in.dim,omega.cols,src.keep,1,
            src.weighted.data.data()+in.offset,src.rows,omega.data.data()+col.offset,omega.rows,0,tmp.data.data(),tmp.rows);
        g.sketch_flops+=2ULL*in.dim*omega.cols*src.keep;++g.sketch_gemms;
        size_t end=start;do{
            const auto&t=g.terms[order[end++]];auto row=g.segments[t.row];
            if(t.identity){for(int j=0;j<omega.cols;++j)cblas_daxpy(row.dim,t.weight,tmp.data.data()+size_t(j)*tmp.rows,1,y.data.data()+size_t(j)*y.rows+row.offset,1);}
            else{cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,row.dim,omega.cols,in.dim,t.weight,
                t.environment->data.data(),t.environment->rows,tmp.data.data(),tmp.rows,1,y.data.data()+row.offset,y.rows);
                g.sketch_flops+=2ULL*row.dim*omega.cols*in.dim;++g.sketch_gemms;}
        }while(end<order.size()&&key(order[end])==key(order[start]));start=end;
    }
    return y;
}
static Mat expansion_adjoint(const OneSiteTruncation&trn,OneSiteSector&g,const Mat&q){
    Mat result(g.columns,q.cols);std::vector<int> order(g.terms.size());std::iota(order.begin(),order.end(),0);
    auto key=[&](int j){auto&t=g.terms[j];return std::tuple(t.row,reinterpret_cast<uintptr_t>(t.environment),t.identity);};
    std::sort(order.begin(),order.end(),[&](int a,int b){return key(a)<key(b);});
    for(size_t start=0;start<order.size();){
        const auto& first=g.terms[order[start]];auto row=g.segments[first.row];auto in=trn.sectors[first.source].segments[first.row_in];
        Mat tmp;const Real* data=q.data.data()+row.offset;int ld=q.rows;
        if(!first.identity){tmp=Mat(in.dim,q.cols);cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,in.dim,q.cols,row.dim,1,
            first.environment->data.data(),first.environment->rows,data,q.rows,0,tmp.data.data(),tmp.rows);data=tmp.data.data();ld=tmp.rows;
            g.adjoint_flops+=2ULL*in.dim*q.cols*row.dim;++g.adjoint_gemms;}
        size_t end=start;do{
            const auto&t=g.terms[order[end++]];const auto&src=trn.sectors[t.source];auto seg=src.segments[t.row_in];auto col=g.column_segments[t.column];
            cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,src.keep,q.cols,seg.dim,t.weight,
                src.weighted.data.data()+seg.offset,src.rows,data,ld,1,result.data.data()+col.offset,result.rows);
            g.adjoint_flops+=2ULL*src.keep*q.cols*seg.dim;++g.adjoint_gemms;
        }while(end<order.size()&&key(order[end])==key(order[start]));start=end;
    }
    return result;
}
#include "onesite_expansion_kernels.inc"

static Mat explicit_expansion(const OneSiteTruncation&trn,const OneSiteSector&g){
    Mat m(g.rows,g.columns);
    for(auto t:g.terms){const auto&src=trn.sectors[t.source];auto in=src.segments[t.row_in];auto row=g.segments[t.row];auto col=g.column_segments[t.column];
        Real* out=m.data.data()+size_t(col.offset)*m.rows+row.offset;const Real* c=src.weighted.data.data()+in.offset;
        if(t.identity){for(int j=0;j<src.keep;++j)cblas_daxpy(row.dim,t.weight,c+size_t(j)*src.rows,1,out+size_t(j)*m.rows,1);}
        else cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,row.dim,src.keep,in.dim,t.weight,
            t.environment->data.data(),t.environment->rows,c,src.rows,1,out,m.rows);
    }
    return m;
}
// A channel that maps the retained sector to a scalar multiple of itself
// is annihilated by the projector onto its orthogonal complement.
static void compact_expansion_support(OneSiteTruncation&trn,int sector,const Options&o,Timing&timing){
    auto&g=trn.sectors[sector];
    std::vector<std::vector<int>> terms(g.column_segments.size());
    for(int j=0;j<int(g.terms.size());++j)if(g.terms[j].weight!=0)terms[g.terms[j].column].push_back(j);
    std::vector<int> remap(terms.size(),-1);
    std::vector<ExpansionColumn> kept;
    int columns=0;
    for(int c=0;c<int(terms.size());++c){
        auto col=g.column_segments[c];
        bool remove=terms[c].empty();
        if(!remove&&col.source==sector&&terms[c].size()==g.segments.size()){
            std::vector<unsigned char> seen(g.segments.size());
            Real weight=g.terms[terms[c].front()].weight;
            remove=true;
            for(int j:terms[c]){
                const auto&t=g.terms[j];
                if(!t.identity||t.source!=sector||t.row!=t.row_in||t.weight!=weight||seen[t.row]){remove=false;break;}
                seen[t.row]=1;
            }
        }
        if(remove){timing.expansion_projected_columns+=col.dim;continue;}
        remap[c]=int(kept.size());col.offset=columns;columns+=col.dim;kept.push_back(col);
    }
    if(columns==g.columns)return;
    if(o.verify_expansion){
        Mat ref=explicit_expansion(trn,g),removed(g.rows,g.columns-columns);
        int next=0;
        for(int c=0;c<int(remap.size());++c)if(remap[c]<0){
            auto col=g.column_segments[c];
            std::copy_n(ref.data.data()+size_t(col.offset)*g.rows,size_t(col.dim)*g.rows,removed.data.data()+size_t(next)*g.rows);
            next+=col.dim;
        }
        expansion_project(removed,g.basis);
        Real error=norm(removed.data)/std::max(Real(1),norm(ref.data));
        if(!(error<=2e-10))throw std::runtime_error("removed RSVD channel is not in the retained span");
        timing.expansion_error=std::max(timing.expansion_error,error);
    }
    std::vector<ExpansionTerm> active;active.reserve(g.terms.size());
    for(auto t:g.terms)if(remap[t.column]>=0){t.column=remap[t.column];active.push_back(t);}
    g.terms=std::move(active);g.column_segments=std::move(kept);g.columns=columns;
    g.col_ids.clear();
    for(int c=0;c<int(g.column_segments.size());++c){auto col=g.column_segments[c];g.col_ids[{col.channel,col.source}]=c;}
}
static std::vector<int> expansion_jobs(OneSiteTruncation&trn,int target,const Options&o,Timing&timing){
    uint64_t columns=0;for(auto&g:trn.sectors)columns+=g.columns;
    std::vector<int> jobs;if(!columns||target<=0)return jobs;
    int samples=0,capacity=0;
    bool bounded=o.expansion_sampling!="legacy";
    for(int j=0;j<int(trn.sectors.size());++j){auto&g=trn.sectors[j];if(!g.columns||!g.rows)continue;
        g.original_columns=g.columns;
        int nominal=int(std::max<uint64_t>(2,(uint64_t(g.columns)*target+columns-1)/columns));
        timing.expansion_samples_nominal+=nominal;timing.expansion_columns_nominal+=g.columns;
        if(o.expansion_sampling=="support")compact_expansion_support(trn,j,o,timing);
        g.sample_capacity=bounded?(g.terms.empty()?0:std::min(g.rows-g.keep,g.columns)):nominal;
        g.sample=std::min(nominal,g.sample_capacity);
        timing.expansion_rank_limited_groups+=g.sample<nominal;
        timing.expansion_empty_groups+=g.sample_capacity==0;
        samples+=g.sample;capacity+=g.sample_capacity;jobs.push_back(j);
    }
    // Reassign clipped samples if the feasible complement can still
    // provide the requested expansion dimension.
    int deficit=std::min(target,capacity)-samples;
    while(deficit>0){
        uint64_t eligible=0;
        for(int j:jobs){const auto&g=trn.sectors[j];if(g.sample<g.sample_capacity)eligible+=g.original_columns;}
        int requested=deficit;
        for(int j:jobs){
            auto&g=trn.sectors[j];if(g.sample==g.sample_capacity)continue;
            int extra=std::min({deficit,g.sample_capacity-g.sample,int((uint64_t(requested)*g.original_columns+eligible-1)/eligible)});
            g.sample+=extra;deficit-=extra;if(!deficit)break;
        }
    }
    for(int j:jobs){auto&g=trn.sectors[j];timing.expansion_samples_used+=g.sample;if(g.sample)timing.expansion_columns_used+=g.columns;}
    return jobs;
}
static Mat expansion_gaussian(OneSiteSector&g,uint64_t seed,const Options&o){
    Mat omega(g.columns,g.sample);
    if(o.expansion_random=="batch"){
        // Each sector has its own deterministic stream; the distribution
        // remains independent standard normal after channel compaction.
        VSLStreamStatePtr stream=nullptr;
        unsigned int seeds[]={static_cast<unsigned int>(seed),static_cast<unsigned int>(seed>>32)};
        int info=vslNewStreamEx(&stream,VSL_BRNG_SFMT19937,2,seeds);
        if(info)throw std::runtime_error("RSVD Gaussian stream creation failed: "+std::to_string(info));
        for(size_t offset=0;offset<omega.data.size()&&!info;){
            int n=int(std::min<size_t>(omega.data.size()-offset,1UL<<30));
            info=vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2,stream,n,omega.data.data()+offset,0,1);
            offset+=n;
        }
        int cleanup=vslDeleteStream(&stream);
        if(info||cleanup)throw std::runtime_error("RSVD Gaussian generation failed");
        g.random_values=omega.data.size();
        return omega;
    }
    std::mt19937_64 local(seed);std::normal_distribution<Real> random;
    if(g.columns==g.original_columns){for(auto&v:omega.data)v=random(local);}
    else for(int c=0;c<g.sample;++c){
        int old=0;
        for(auto col:g.column_segments){
            while(old<col.original_offset){random(local);++old;}
            for(int r=0;r<col.dim;++r){omega(col.offset+r,c)=random(local);++old;}
        }
        while(old<g.original_columns){random(local);++old;}
    }
    g.random_values=uint64_t(g.original_columns)*g.sample;
    return omega;
}
static void randomized_expansion(OneSiteTruncation&trn,int target,Real strength,const Options&o,std::mt19937_64&rng,Timing&timing){
    auto start=Clock::now();auto nominal_jobs=expansion_jobs(trn,target,o,timing);std::vector<int> jobs;
    std::vector<uint64_t> seeds;std::vector<double> work;std::vector<int> sizes;
    for(int j:nominal_jobs){auto&g=trn.sectors[j];auto seed=rng();if(!g.sample)continue;
        jobs.push_back(j);seeds.push_back(seed);sizes.push_back(std::max(g.rows,g.columns));
        double cost=double(g.rows+g.columns)*g.sample*g.sample;
        for(auto&t:g.terms){const auto&src=trn.sectors[t.source];cost+=double(g.sample)*(src.keep*src.segments[t.row_in].dim+double(g.segments[t.row].dim)*src.segments[t.row_in].dim);}
        work.push_back(cost);}
    if(jobs.empty()){timing.expansion_seconds+=elapsed(start);++timing.expansion_skipped;return;}
    int budget=o.svd_threads?o.svd_threads:o.threads,nt=std::min(int(jobs.size()),budget);
    run_factor_jobs(work,sizes,budget,nt,1,true,false,[&](int j,int threads){
        auto&g=trn.sectors[jobs[j]];int prior=mkl_set_num_threads_local(threads);
        try{
            auto timer=Clock::now();
            Mat omega=expansion_gaussian(g,seeds[j],o);g.random_seconds=elapsed(timer);
            Mat y=g.fused_expansion?half_expansion_sketch(trn,g,omega):expansion_sketch(trn,g,omega);Mat ref;
            if(o.verify_expansion){ref=explicit_expansion(trn,g);Mat z(g.rows,g.sample);gemm(ref,false,omega,false,z);
                g.error=std::max(g.error,relative_error(y.data,z.data));}
            expansion_project(y,g.basis);g.sketch_seconds=elapsed(timer);timer=Clock::now();
            g.sketch_basis=one_site_qr(std::move(y));
            if(o.expansion_qr_method=="direct"){
                g.sketch_certified=true;
                if(g.keep){
                    Mat overlap(g.keep,g.sketch_basis.cols);gemm(g.basis,true,g.sketch_basis,false,overlap);
                    g.sketch_certified=norm(overlap.data)<=128*std::numeric_limits<Real>::epsilon();
                }
            }
            Mat projected;
            if(!g.sketch_certified){projected=g.sketch_basis;expansion_project(projected,g.basis);}
            const Mat&q=g.sketch_certified?g.sketch_basis:projected;
            Mat b=g.fused_expansion?half_expansion_adjoint(trn,g,q):expansion_adjoint(trn,g,q);
            if(o.verify_expansion){Mat z(g.columns,q.cols);gemm(ref,true,q,false,z);g.error=std::max(g.error,relative_error(b.data,z.data));}
            g.adjoint_seconds=elapsed(timer);timer=Clock::now();
            // Only the triangular R factor is needed; do not generate the
            // tall left Q of B^T. Its right singular vectors are those of R.
            int k=std::min(b.rows,b.cols);std::vector<Real> tau(k);
            lapack_ok(LAPACKE_dgeqrf(LAPACK_COL_MAJOR,b.rows,b.cols,b.data.data(),b.rows,tau.data()),"expansion local geqrf");
            Mat r(k,b.cols);for(int c=0;c<b.cols;++c)for(int a=0;a<std::min(k,c+1);++a)r(a,c)=b(a,c);
            Mat u(k,k);g.small_vt=Mat(k,b.cols);g.expansion_singular.resize(k);
            lapack_ok(LAPACKE_dgesdd(LAPACK_COL_MAJOR,'S',k,b.cols,r.data.data(),k,g.expansion_singular.data(),u.data.data(),k,
                g.small_vt.data.data(),k),"expansion small SVD");
            g.expansion_factor_seconds=elapsed(timer);
        }catch(...){g.failure=std::current_exception();}
        mkl_set_num_threads_local(prior);
    });
    for(auto&g:trn.sectors){if(g.failure)std::rethrow_exception(g.failure);timing.expansion_error=std::max(timing.expansion_error,g.error);
        timing.expansion_sketch+=g.sketch_seconds;timing.expansion_adjoint+=g.adjoint_seconds;timing.expansion_factor+=g.expansion_factor_seconds;
        timing.expansion_sketch_flops+=g.sketch_flops;timing.expansion_sketch_gemms+=g.sketch_gemms;
        timing.expansion_adjoint_flops+=g.adjoint_flops;timing.expansion_adjoint_gemms+=g.adjoint_gemms;
        timing.expansion_random_seconds+=g.random_seconds;timing.expansion_random_values+=g.random_values;
        timing.expansion_sketch_certified+=g.sketch_certified;}
    if(o.verify_expansion&&timing.expansion_error>2e-10)throw std::runtime_error("implicit RSVD product mismatch");
    auto values=one_site_rank(trn.sectors,true);int added=std::min(target,int(values.size()));
    for(int j=0;j<added;++j)++trn.sectors[values[j].sector].add;
    #pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
    for(int j=0;j<int(jobs.size());++j){auto&g=trn.sectors[jobs[j]];if(!g.add)continue;int prior=mkl_set_num_threads_local(1);
        try{
            Real largest=g.expansion_singular.front(),smallest=g.expansion_singular[g.add-1];
            g.expansion_unweighted=g.sketch_certified&&g.keep+g.add<=g.rows&&
                smallest>64*std::numeric_limits<Real>::epsilon()*g.rows*largest&&
                smallest*strength>0&&std::isfinite(largest*strength);
            g.expansion_strength=strength;
            Mat v(g.sketch_basis.cols,g.add);for(int b=0;b<g.add;++b)for(int a=0;a<v.rows;++a)
                v(a,b)=g.small_vt(b,a)*(g.expansion_unweighted?1:g.expansion_singular[b]*strength);
            g.expanded=Mat(g.rows,g.add);gemm(g.sketch_basis,false,v,false,g.expanded);
        }catch(...){g.failure=std::current_exception();}mkl_set_num_threads_local(prior);
    }
    for(auto&g:trn.sectors)if(g.failure)std::rethrow_exception(g.failure);
    timing.expansion_seconds+=elapsed(start);++timing.expansion_updates;
}

static bool incremental_expansion_qr(OneSiteSector&g){
    if(!g.keep||g.keep+g.add>g.rows)return false;
    Mat z=g.expanded;
    Real largest=0;
    for(auto v:z.data)largest=std::max(largest,std::abs(v));
    if(!(largest>0)||!std::isfinite(largest))return false;
    expansion_project(z,g.basis);
    Mat r;
    Mat q=one_site_qr(std::move(z),&r);
    Real threshold=64*std::numeric_limits<Real>::epsilon()*g.rows*largest;
    for(int k=0;k<g.add;++k)if(!(std::abs(r(k,k))>threshold))return false;
    Mat overlap(g.keep,g.add);
    gemm(g.basis,true,q,false,overlap);
    if(!(norm(overlap.data)<2e-11))return false;
    g.canonical=Mat(g.rows,g.keep+g.add);
    std::copy(g.basis.data.begin(),g.basis.data.end(),g.canonical.data.begin());
    std::copy(q.data.begin(),q.data.end(),g.canonical.data.begin()+size_t(g.rows)*g.keep);
    return true;
}
static bool direct_expansion_append(OneSiteSector&g){
    if(!g.expansion_unweighted)return false;
    // Q and the selected right singular vectors of the small factor
    // are isometries. Check their product before using it as a new basis.
    constexpr Real tolerance=128*std::numeric_limits<Real>::epsilon();
    Mat check(g.add,g.add);
    cblas_dsyrk(CblasColMajor,CblasLower,CblasTrans,g.add,g.rows,1,g.expanded.data.data(),g.rows,0,check.data.data(),g.add);
    bool valid=true;
    for(int c=0;c<g.add;++c)for(int r=c;r<g.add;++r)
        if(!(std::abs(check(r,c)-(c==r?1.0:0.0))<=tolerance))valid=false;
    if(g.keep){
        Mat overlap(g.keep,g.add);gemm(g.basis,true,g.expanded,false,overlap);
        valid=valid&&norm(overlap.data)<=tolerance;
    }
    if(valid){
        g.canonical=Mat(g.rows,g.keep+g.add);
        std::copy(g.basis.data.begin(),g.basis.data.end(),g.canonical.data.begin());
        std::copy(g.expanded.data.begin(),g.expanded.data.end(),g.canonical.data.begin()+size_t(g.rows)*g.keep);
        return true;
    }
    for(int c=0;c<g.add;++c)cblas_dscal(g.rows,g.expansion_singular[c]*g.expansion_strength,g.expanded.data.data()+size_t(c)*g.rows,1);
    return false;
}
static int one_site_shift(State&s,int i,OneSiteTruncation&trn,bool forward,const Options&o,Timing&timing,Real&canonical,Real&norm_error){
    auto start=Clock::now();std::vector<int> jobs;std::vector<double> work;std::vector<int> sizes;
    for(int j=0;j<int(trn.sectors.size());++j){auto&g=trn.sectors[j];if(g.keep||g.add){jobs.push_back(j);sizes.push_back(g.rows);work.push_back(double(g.rows)*(g.keep+g.add)*(g.keep+g.add));}}
    int budget=o.svd_threads?o.svd_threads:o.threads,nt=std::max(1,std::min(int(jobs.size()),budget));
    run_factor_jobs(work,sizes,budget,nt,1,true,false,[&](int j,int threads){
        auto&g=trn.sectors[jobs[j]];int prior=mkl_set_num_threads_local(threads);auto timer=Clock::now();
        auto transfer_retained=[&]{g.transfer=Mat(g.canonical.cols,g.old_dim);
            if(g.gram_corrected){for(int c=0;c<g.old_dim;++c)std::copy_n(g.retained_transfer.data.data()+size_t(c)*g.keep,g.keep,g.transfer.data.data()+size_t(c)*g.transfer.rows);}
            else for(int c=0;c<g.old_dim;++c)for(int b=0;b<g.keep;++b)g.transfer(b,c)=g.singular[b]*g.vt(b,c);};
        try{
            if(!g.add){g.canonical=std::move(g.basis);transfer_retained();
            }else if((g.direct_qr=direct_expansion_append(g))){
                transfer_retained();
            }else if(o.expansion_qr_method!="full"&&(g.incremental_qr=incremental_expansion_qr(g))){
                transfer_retained();
            }else{
                g.qr_fallback=o.expansion_qr_method!="full";
                Mat joined(g.rows,g.keep+g.add);std::copy(g.weighted.data.begin(),g.weighted.data.end(),joined.data.begin());
                std::copy(g.expanded.data.begin(),g.expanded.data.end(),joined.data.begin()+size_t(g.rows)*g.keep);
                Mat r;g.canonical=one_site_qr(std::move(joined),&r);g.transfer=Mat(g.canonical.cols,g.old_dim);
                if(g.keep){
                    // The first retained columns of R multiply the previous
                    // neighbor. Its added rows are exactly zero (upper triangular).
                    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,g.keep,g.old_dim,g.keep,1,r.data.data(),r.rows,
                        g.vt.data.data(),g.vt.rows,0,g.transfer.data.data(),g.transfer.rows);
                }
            }
            if(o.verify_expansion&&g.keep){Mat before(g.rows,g.old_dim),after(g.rows,g.old_dim);gemm(g.weighted,false,g.vt,false,before);
                gemm(g.canonical,false,g.transfer,false,after);g.error=std::max(g.error,relative_error(after.data,before.data));}
        }catch(...){g.failure=std::current_exception();}g.qr_seconds=elapsed(timer);mkl_set_num_threads_local(prior);
    });
    for(auto&g:trn.sectors){if(g.failure)std::rethrow_exception(g.failure);timing.expansion_error=std::max(timing.expansion_error,g.error);
        timing.expansion_incremental_groups+=g.incremental_qr;timing.expansion_qr_fallback_groups+=g.qr_fallback;
        timing.expansion_direct_groups+=g.direct_qr;}
    if(o.verify_expansion&&timing.expansion_error>2e-10)throw std::runtime_error("post-expansion state preservation mismatch");
    int other=forward?i+1:i-1,bond=forward?i+1:i;
    const auto& outside=s.bonds[forward?i+2:i-1];const auto& old_neighbor=s.sites[other];
    int d=int(s.H.physical.size());bool reduced=reduced_spin(s.H.sector.mode);
    BlockSpace mid;SiteTensor site,neighbor;std::vector<int> new_ids(trn.sectors.size(),-1);
    int added=0;
    for(int j:jobs){auto&g=trn.sectors[j];int b=int(mid.labels.size());new_ids[j]=b;mid.labels.push_back(g.label);mid.dims.push_back(g.canonical.cols);added+=g.canonical.cols-g.keep;
        for(auto seg:g.segments){Mat a(forward?seg.dim:g.canonical.cols,forward?g.canonical.cols:seg.dim);
            for(int c=0;c<g.canonical.cols;++c)for(int r=0;r<seg.dim;++r){Real v=g.canonical(seg.offset+r,c);if(forward)a(r,c)=v;else a(c,r)=v;}
            site.blocks.push_back({seg.p,forward?seg.external:b,forward?b:seg.external,std::move(a)});}
    }
    struct NeighborJob {const Mat* old;const Mat* transfer;int output,keep;};std::vector<NeighborJob> n_jobs;
    for(int j:jobs){auto&g=trn.sectors[j];int b=new_ids[j],dim=g.canonical.cols;
        for(int p=0;p<d;++p)for(int k=0;k<int(outside.labels.size());++k){
            if(!one_site_allowed(reduced,forward?g.label:outside.labels[k],s.H.physical[p],forward?outside.labels[k]:g.label))continue;
            const Mat* a=g.old>=0?old_neighbor.find(p,forward?g.old:k,forward?k:g.old):nullptr;
            int output=int(neighbor.blocks.size());neighbor.blocks.push_back({p,forward?b:k,forward?k:b,Mat(forward?dim:outside.dims[k],forward?outside.dims[k]:dim)});
            if(a&&g.keep){
                n_jobs.push_back({a,&g.transfer,output,g.keep});
                timing.expansion_transfer_flops_saved+=2ULL*(dim-g.keep)*outside.dims[k]*g.old_dim;
            }
        }
    }
    std::sort(n_jobs.begin(),n_jobs.end(),[&](auto a,auto b){auto cost=[&](auto z){const auto&m=neighbor.blocks[z.output].a;return uint64_t(forward?m.cols:m.rows)*z.keep*z.transfer->cols;};return cost(a)>cost(b);});
    #pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
    for(int j=0;j<int(n_jobs.size());++j){
        const auto& w=n_jobs[j];auto& dest=neighbor.blocks[w.output].a;
        int old=mkl_set_num_threads_local(1);
        // The transfer's appended rows are exactly zero in all QR modes.
        // Leave the corresponding destination entries zero.
        if(forward)cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,w.keep,dest.cols,w.transfer->cols,1,
            w.transfer->data.data(),w.transfer->rows,w.old->data.data(),w.old->rows,0,dest.data.data(),dest.rows);
        else cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,dest.rows,w.keep,w.transfer->cols,1,
            w.old->data.data(),w.old->rows,w.transfer->data.data(),w.transfer->rows,0,dest.data.data(),dest.rows);
        mkl_set_num_threads_local(old);
    }
    int old_threads=mkl_set_num_threads_local(1);
    Real n2=0;
    for(const auto& block:neighbor.blocks)n2+=dot(block.a.data,block.a.data);
    mkl_set_num_threads_local(old_threads);
    if(!(n2>0)||!std::isfinite(n2))throw std::runtime_error("zero norm after post-expansion shift");Real inv=1/std::sqrt(n2);
    old_threads=mkl_set_num_threads_local(1);
    for(auto& block:neighbor.blocks)scale(inv,block.a.data);
    if(o.diagnostics){Real norm2=0;for(const auto&b:neighbor.blocks)norm2+=dot(b.a.data,b.a.data);norm_error=std::max(norm_error,std::abs(norm2-1));}
    mkl_set_num_threads_local(old_threads);
    if(o.diagnostics)canonical=std::max(canonical,canonical_error(site,mid,forward));
    site.index(d,forward?int(s.bonds[i].labels.size()):int(mid.labels.size()),forward?int(mid.labels.size()):int(s.bonds[i+1].labels.size()));
    neighbor.index(d,forward?int(mid.labels.size()):int(outside.labels.size()),forward?int(outside.labels.size()):int(mid.labels.size()));
    s.bonds[bond]=std::move(mid);s.sites[i]=std::move(site);s.sites[other]=std::move(neighbor);
    timing.expansion_qr+=elapsed(start);timing.expansion_added+=added;return added;
}

#include "onesite_half.inc"

template<class EnvType,class Execution>
static void run_post_expansion(Result&result,Options&o,Execution&execution,std::vector<EnvType>&left,std::vector<EnvType>&right,
        const Timing&startup,double startup_env,std::ostream*trace,RestartProgress&progress,CheckpointControl&checkpoint,int end,const Options&base,disk_env::Cache<EnvType>* disk){
    State& s=result.state;const int L=int(s.sites.size());constexpr bool reduced=std::is_same_v<EnvType,ReducedEnv>;
    std::vector<std::vector<OneSiteTransition>> site_terms(L);
    for(int i=0;i<L;++i)site_terms[i]=one_site_transitions(s.H,i);
    auto& rng=progress.rng;auto& noise_rng=progress.noise_rng;auto& noise=progress.noise;
    bool captured=false;
    fast::FastWorkspace workspace;
    HalfEnvironmentWorkspace half_environment_workspace;
    std::vector<std::array<HalfSiteCache,2>> site_cache(L);
    bool first=true;
    for(int sweep=progress.completed;sweep<end&&progress.stable<o.stable_sweeps;++sweep){
        int stage_end=apply_sweep_stage(o,base,sweep);
        auto& record=progress.partial;record.index=sweep+1;
        double prior_seconds=record.timing.seconds;
        if(first){if(!progress.step)record.timing=startup;record.timing.environment+=startup_env;prior_seconds+=startup_env;first=false;}
        auto sweep_timer=Clock::now();auto& timing=record.timing;
        int largest_bond=0;for(const auto& bond:s.bonds)largest_bond=std::max(largest_bond,bond.dimension());
        int half_threshold=s.H.sites.kind==SiteKind::SpinHalf?(reduced?512:1024):(reduced?2048:4096);
        bool auto_half=o.one_site_half=="auto"&&o.path=="auto"&&o.environment=="auto"&&o.threads>=8&&largest_bond>=half_threshold;
        int extra=o.expansion_strength.value_or(o.expansion_alpha)==0?0:std::min(o.cap-1,int(std::ceil(o.expansion_fraction*o.cap)));
        int keep_cap=o.cap-extra;
        auto local=[&](int i,bool forward){
            expand_environment(left[i],o,timing);expand_environment(right[i+1],o,timing);
            auto t=Clock::now();OneSiteLayout layout(s,i);
            bool endpoint=forward?i==L-1:i==0;
            bool half=auto_half||o.one_site_half=="operators"||o.one_site_half=="all";
            bool half_environment=auto_half||o.one_site_half=="all";
            auto* cache=o.one_site_cache?&site_cache[i][forward?0:1]:nullptr;
            OneSiteTruncation trn;
            HalfSiteGraph half_graph;
            if(half||!endpoint)trn=one_site_structure(s,i,layout,forward);
            if(half)half_graph=build_half_site(s,i,forward?left[i]:right[i+1],site_terms[i],trn,forward,o,execution,timing,cache);
            auto plan=half?make_half_site_plan(s,i,layout,trn,half_graph,forward?right[i+1]:left[i],forward,o,execution,timing,workspace,cache?&cache->direction:nullptr):
                make_one_site_plan(s,i,layout,left[i],right[i+1],site_terms[i],o,execution,timing,workspace,cache?&cache->direction:nullptr,forward);
            if(o.memory_profile)profile_plan(plan,o,timing);
            bool capture_here=!captured&&!o.capture.empty()&&sweep==o.capture_sweep&&forward&&i==(o.capture_bond<0?(L-1)/2:o.capture_bond);
            bool native=plan.sector_plan&&!capture_here&&(sweep||o.initial_noise==0);
            auto x=native?plan.sector_plan->layout.values(s.sites[i],o.threads):layout.values(s.sites[i]);
            if(half&&o.verify_expansion){
                Options reference=o;reference.path="B";reference.one_site_layout="legacy";Timing unused;fast::FastWorkspace unused_workspace;
                auto raw=make_one_site_plan(s,i,layout,left[i],right[i+1],site_terms[i],reference,execution,unused,unused_workspace);
                std::vector<Real> probe(layout.size),y(layout.size),z(layout.size);std::mt19937_64 check_rng(12345+i);std::normal_distribution<Real> random;
                for(auto&v:probe)v=random(check_rng);normalize(probe);plan.apply_raw(probe,y);raw.apply(probe,z);
                timing.half_plan_error=std::max(timing.half_plan_error,relative_error(y,z));
                if(!(timing.half_plan_error<=2e-11)){
                    Plan direct;direct.n=plan.n;direct.ops=plan.ops;direct.scratch.resize(plan.max_scratch);
                    std::vector<Real> h(layout.size);direct.apply(probe,h);
                    std::ostringstream error;error<<std::setprecision(17)<<"shared half effective Hamiltonian mismatch at sweep "<<sweep+1
                        <<" site "<<i<<" forward "<<forward<<" size "<<layout.size<<" total "<<timing.half_plan_error
                        <<" execution "<<relative_error(y,h)<<" half graph "<<relative_error(h,z);
                    throw std::runtime_error(error.str());
                }
            }
            if(!sweep&&o.initial_noise>0){Real a=o.initial_noise/std::sqrt(Real(x.size()));for(auto&v:x)v+=a*noise(noise_rng);}
            timing.plan+=elapsed(t);
            if(capture_here){
                if(o.verify_captured_plan){auto probe=x;normalize(probe);std::vector<Real> y(probe.size());plan.apply_raw(probe,y);
                    record.captured_plan_error=relative_error(y,plan.reference(probe));if(!(record.captured_plan_error<=2e-11))throw std::runtime_error("one-site capture mismatch");}
                save_capture(o.capture,plan,layout,x);captured=true;
            }
            if(plan.sector_plan&&!native){auto start=Clock::now();x=plan.sector_plan->layout.convert(x,true,o.threads);timing.plan+=elapsed(start);}
            auto apply=[&](ArrayView<const Real>in,ArrayView<Real>out){
                auto start=Clock::now();plan.apply(in,out);timing.matvec+=elapsed(start);++timing.calls;
                timing.gemms+=plan.gemms;timing.flops+=plan.flops;timing.baseline_flops+=plan.baseline_flops;timing.executed_flops+=plan.executed_flops;
                ++timing.path_calls[plan.kind];
                if(plan.specialized){timing.identity_terms+=plan.specialized->identity_terms;timing.packed_gemms+=plan.specialized->packed_calls;
                    timing.input_combinations+=plan.specialized->input_combinations.size();timing.cached_products+=plan.specialized->first.size();timing.full_products+=plan.specialized->full_products.size();}
                else if(plan.sector_plan){timing.identity_terms+=plan.sector_plan->identity_terms;timing.cached_products+=plan.sector_plan->products.size();}
            };
            t=Clock::now();bool projected=o.fixed_solver=="projected"||(o.fixed_solver=="auto"&&layout.size>=8192);
            bool rows=layout.size<=blas_vector_chunk&&layout.size>=65536&&o.threads>=8&&o.orthog!="mgs"&&o.orthog!="gemv";
            auto eig=o.fixed_krylov?(projected?lowest_fixed_projected(std::move(x),o,apply,timing):lowest_fixed(std::move(x),o,apply,timing)):
                (rows?lowest_row(std::move(x),o,apply,timing,true):lowest(std::move(x),o,apply,timing));
            if(!o.fixed_krylov&&!(eig.residual<=o.local_tol)&&rows){auto retry=lowest(eig.x,o,apply,timing);if(retry.residual<eig.residual)eig=std::move(retry);++timing.retry_updates;}
            timing.solve+=elapsed(t);record.local_energy=eig.energy;record.residual=std::max(record.residual,eig.residual);
            if(endpoint){
                normalize(eig.x);s.sites[i]=plan.sector_plan?layout.tensor(plan.sector_plan->layout.convert(eig.x,false,o.threads)):layout.tensor(eig.x);
                if(!forward){std::vector<Real> hx(eig.x.size());apply(eig.x,hx);record.energy=dot(eig.x,hx)/dot(eig.x,eig.x);}
                if(o.memory_profile)profile_memory(s,left,right,layout.size,timing);
                return;
            }
            t=Clock::now();auto lt=Clock::now();
            if(plan.sector_plan)one_site_fused_values(s,i,plan.sector_plan->layout,eig.x,forward,trn);
            else one_site_values(s,i,layout,eig.x,forward,trn);
            timing.svd_layout+=elapsed(lt);
            one_site_svd(trn,keep_cap,o,timing,reduced);record.discarded=std::max(record.discarded,trn.discarded);
            if(trace)for(auto&g:trn.sectors)if(g.old_dim)*trace<<record.index<<','<<i<<','<<(forward?1:2)<<','<<g.rows<<','<<g.old_dim<<','<<g.keep<<','<<g.gram<<','<<g.factor_seconds<<",1\n";
            int target=std::min({extra,trn.kept,o.cap-trn.kept});
            Real strength=extra==0?0:o.expansion_strength.value_or(sweep==0?o.expansion_alpha:(progress.previous_discard>0?progress.previous_discard:(trn.incoming<o.cap?o.expansion_alpha:0)));
            if(target>0&&strength>0){
                auto et=Clock::now();
                if(half){
                    if(o.verify_expansion){
                        auto ref=trn;build_expansion_graph(s,i,forward?left[i]:right[i+1],site_terms[i],ref,forward,o,execution);
                        build_half_expansion(s.H,forward?i+1:i,half_graph,trn);
                        for(int g=0;g<int(trn.sectors.size());++g){const auto& a=trn.sectors[g];const auto& b=ref.sectors[g];
                            if(a.columns!=b.columns)throw std::logic_error("shared half expansion columns");
                            if(a.columns){auto am=explicit_expansion(trn,a),bm=explicit_expansion(ref,b);
                                timing.expansion_error=std::max(timing.expansion_error,relative_error(am.data,bm.data));}}
                        if(!(timing.expansion_error<=2e-10))throw std::runtime_error("shared half expansion graph mismatch");
                    }else build_half_expansion(s.H,forward?i+1:i,half_graph,trn);
                }else build_expansion_graph(s,i,forward?left[i]:right[i+1],site_terms[i],trn,forward,o,execution);
                timing.expansion_plan+=elapsed(et);randomized_expansion(trn,target,strength,o,rng,timing);
            }else ++timing.expansion_skipped;
            one_site_shift(s,i,trn,forward,o,timing,record.canonical_error,record.norm_error);timing.split+=elapsed(t);
            int bond=forward?i+1:i;
            record.states=std::max(record.states,s.bonds[bond].dimension());
            record.full_dimension=std::max(record.full_dimension,s.bonds[bond].full_dimension(s.H.sector.mode));
            t=Clock::now();
            auto& env_target=forward?left[i+1]:right[i];
            auto& retired=forward?right[i+1]:left[i];
            auto& recycled=o.compact_environments?retired:env_target;
            if(half_environment){
                if(forward)env_target=update_half_environment(s,i,left[i],recycled,half_graph,trn,true,o,execution,timing,half_environment_workspace);
                else env_target=update_half_environment(s,i,right[i+1],recycled,half_graph,trn,false,o,execution,timing,half_environment_workspace);
            }else if constexpr(reduced){
                if(forward)env_target=update_environment(s,i,left[i],true,o,execution,timing,&recycled);
                else env_target=update_environment(s,i,right[i+1],false,o,execution,timing,&recycled);
            }else{
                if(forward)env_target=update_environment(s,i,left[i],true,o,execution,timing);
                else env_target=update_environment(s,i,right[i+1],false,o,execution,timing);
            }
            if(o.compact_environments)retired=EnvType{};
            compress_environment(left[i]);compress_environment(right[i+1]);
            timing.environment+=elapsed(t);
            if(o.memory_profile)profile_memory(s,left,right,layout.size,timing);
        };
        const int updates=2*L;
        for(int step=progress.step;step<updates;++step){
            bool forward=step<L;int i=forward?step:updates-1-step;
            if(disk)disk->prepare(i,i+1,forward);
            local(i,forward);progress.step=step+1;progress.center=std::clamp(i+(forward?1:-1),0,L-1);
            if(disk){if(forward?i<L-1:i>0)disk->publish(forward?i+1:i,forward);
                if(progress.step<updates){bool next_forward=progress.step<L;int next=next_forward?progress.step:updates-1-progress.step;disk->trim(next,next+1,next_forward);}else disk->trim(0,1,true);
                if(o.memory_profile)timing.peak_environment_bytes=std::max(timing.peak_environment_bytes,disk->resident_peak());}
            if(progress.step<updates&&checkpoint.active()){
                timing.seconds=prior_seconds+elapsed(sweep_timer);
                if(checkpoint.event(s,record,progress,i,forward,false)){
                    if(disk)disk->flush();result.stopped=true;update_restart_result(result,progress);return;
                }
            }
        }
        for(int i=1;i<L;++i){record.full_bonds+=s.bonds[i].dimension()==o.cap;record.states=std::max(record.states,s.bonds[i].dimension());
            record.full_dimension=std::max(record.full_dimension,s.bonds[i].full_dimension(s.H.sector.mode));}
        record.center_states=s.bonds[L/2].dimension();record.center_full_dimension=s.bonds[L/2].full_dimension(s.H.sector.mode);
        if(disk)disk->flush();
        timing.seconds=elapsed(sweep_timer)+prior_seconds;
        result.history.push_back(record);
        if(!o.export_mps.empty()&&o.export_sweep==record.index)save_mps(o.export_mps,s);
        if(o.verbose)std::cerr<<std::setprecision(16)<<"post-expansion sweep="<<record.index<<" E="<<record.energy<<" residual="<<record.residual
            <<" discard="<<record.discarded<<" cap="<<record.states<<" added="<<timing.expansion_added<<" seconds="<<timing.seconds<<'\n';
        if(stage_end==o.sweeps&&std::abs(record.energy-progress.previous_energy)/L<o.energy_tol&&(o.fixed_krylov||record.residual<=o.local_tol*4))++progress.stable;else progress.stable=0;
        progress.previous_energy=record.energy;progress.previous_discard=record.discarded;
        ++progress.completed;progress.step=progress.center=0;update_restart_result(result,progress);
        result.converged=progress.stable>=o.stable_sweeps;
        if(checkpoint.event(s,record,progress,0,false,true)){result.stopped=true;return;}
        progress.partial=Sweep{};
        if(result.converged)break;
    }
    result.converged=progress.stable>=o.stable_sweeps;
    if(!o.capture.empty()&&!captured)throw std::runtime_error("requested one-site capture location not visited");
}
