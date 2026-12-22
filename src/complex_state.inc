// Complex MPS construction, canonical validation, observables and exchange.
namespace {
void check_state(const ComplexState&s){
    const int L=s.lattice.count;
    if(L<2||s.sites.size()!=size_t(L)||s.bonds.size()!=size_t(L+1))throw std::invalid_argument("invalid complex MPS size");
    auto phys=physical_charges(s.lattice.kind,s.symmetry.mode);bool reduced=reduced_spin(s.symmetry.mode);
    if(s.bonds.front().labels!=std::vector<Q>{{}}||s.bonds.front().dims!=std::vector<int>{1}||
       s.bonds.back().labels!=std::vector<Q>{s.symmetry.target}||s.bonds.back().dims!=std::vector<int>{1})throw std::invalid_argument("invalid complex MPS boundary");
    for(auto& space:s.bonds){if(space.labels.size()!=space.dims.size()||space.labels.empty()||!std::is_sorted(space.labels.begin(),space.labels.end())||std::adjacent_find(space.labels.begin(),space.labels.end())!=space.labels.end())throw std::invalid_argument("invalid complex MPS sectors");for(int d:space.dims)if(d<1)throw std::invalid_argument("invalid complex MPS dimension");}
    for(int i=0;i<L;++i){const auto& a=s.sites[i];const auto& l=s.bonds[i];const auto& r=s.bonds[i+1];
        if(a.d!=int(phys.size())||a.nl!=int(l.dims.size())||a.nr!=int(r.dims.size())||a.lookup.size()!=size_t(a.d)*a.nl*a.nr)throw std::invalid_argument("invalid complex MPS block layout");
        for(const auto& b:a.blocks){if(b.p<0||b.p>=a.d||b.left<0||b.left>=a.nl||b.right<0||b.right>=a.nr||
            b.a.rows!=l.dims[b.left]||b.a.cols!=r.dims[b.right]||b.a.data.size()!=size_t(b.a.rows)*b.a.cols||!allowed(reduced,l.labels[b.left],phys[b.p],r.labels[b.right])||a.find(b.p,b.left,b.right)!=&b.a)throw std::invalid_argument("invalid complex MPS block shape");}
    }
}
Real center_norm(const ComplexState&s,int center){long double sum=0;for(auto&b:s.sites[center].blocks){Real n=norm(b.a.data);sum+=(long double)n*n;}return Real(sum);}
Real canonical_error(const ComplexSiteTensor&a,const BlockSpace&space,bool left){
    std::vector<ZMat> gram;for(int d:space.dims)gram.emplace_back(d,d);
    for(auto& b:a.blocks){auto& g=gram[left?b.right:b.left];if(left)gemm(b.a,CblasConjTrans,b.a,CblasNoTrans,g,1,1);else gemm(b.a,CblasNoTrans,b.a,CblasConjTrans,g,1,1);}
    Real error=0;for(auto& g:gram)for(int j=0;j<g.cols;++j)for(int i=0;i<g.rows;++i){if(!finite(g(i,j)))return std::numeric_limits<Real>::infinity();error=std::max(error,std::abs(g(i,j)-Z(i==j)));}return error;
}
Real check_canonical(const ComplexState&s,int center){
    check_state(s);if(center<0||center>=s.lattice.count)throw std::invalid_argument("invalid complex MPS center");
    Real error=std::abs(center_norm(s,center)-1);for(int i=0;i<s.lattice.count;++i)if(i!=center)error=std::max(error,canonical_error(s.sites[i],s.bonds[i<center?i+1:i],i<center));
    if(!std::isfinite(error)||error>1e-8)throw std::invalid_argument("complex MPS must be normalized and canonical at specified center");
    return error;
}
std::vector<ZMat> density_transfer(const ComplexState&bra,const ComplexState&ket,const std::vector<ZMat>&env,int i,bool forward,int threads){
    int c=forward?i:i+1,d=forward?i+1:i;
    const auto& in=ket.bonds[c];const auto& out=ket.bonds[d];const auto& bs=bra.bonds[d];
    std::vector<ZMat> next(out.dims.size());std::vector<std::vector<const ZBlock*>> groups(next.size());
    for(auto&b:ket.sites[i].blocks)groups[forward?b.right:b.left].push_back(&b);
    parallel_jobs(groups.size(),threads,[&](size_t k){int b=bs.find(out.labels[k]);if(b<0)return;auto& m=next[k];m=ZMat(bs.dims[b],out.dims[k]);
        for(auto block:groups[k]){int ki=forward?block->left:block->right;const auto& e=env[ki];if(!e.rows)continue;
            int bi=bra.bonds[c].find(in.labels[ki]);if(bi<0)continue;auto a=bra.sites[i].find(block->p,forward?bi:b,forward?b:bi);if(!a)continue;
            ZMat tmp(e.rows,forward?block->a.cols:block->a.rows);gemm(e,CblasNoTrans,block->a,forward?CblasNoTrans:CblasTrans,tmp);
            if(forward)gemm(*a,CblasConjTrans,tmp,CblasNoTrans,m,1,1);else{auto z=conjugate(*a);gemm(z,CblasNoTrans,tmp,CblasNoTrans,m,1,1);}
        }
    });return next;
}
Real state_norm(const ComplexState&s,const MeasurementOptions&o){
    if(o.threads<1||o.center<-1||o.center>=s.lattice.count)throw std::invalid_argument("invalid complex measurement options");
    Real n=o.center>=0?center_norm(s,o.center):real_value(overlap(s,s,o.threads),"complex norm");
    if(!(n>0)||!std::isfinite(n))throw std::runtime_error("invalid complex MPS norm");return n;
}
int file_mode(Mode mode){switch(mode){case Mode::ChargeSz:return 1;case Mode::SpinSz:return 2;case Mode::ChargeSpinSU2:return 3;case Mode::SpinSU2:return 4;case Mode::Charge:return 5;}throw std::logic_error("unknown complex state mode");}
Mode read_mode(int n){switch(n){case 1:return Mode::ChargeSz;case 2:return Mode::SpinSz;case 3:return Mode::ChargeSpinSU2;case 4:return Mode::SpinSU2;case 5:return Mode::Charge;}throw std::runtime_error("invalid complex MPS mode");}
constexpr uint64_t state_magic=0x3153504d464941ULL;
template<class T> void put(std::ostream&out,const T&v){out.write(reinterpret_cast<const char*>(&v),sizeof(v));if(!out)throw std::runtime_error("complex state write failed");}
template<class T> T get(std::istream&in){T v{};in.read(reinterpret_cast<char*>(&v),sizeof(v));if(!in)throw std::runtime_error("truncated complex state");return v;}
void write_state(std::ostream&out,const ComplexState&s){
    static_assert(sizeof(Z)==2*sizeof(double));
    put(out,state_magic);put(out,uint32_t(5+file_mode(s.symmetry.mode)));put(out,int32_t(s.lattice.count));put(out,int32_t(s.symmetry.target.n));put(out,int32_t(s.symmetry.target.z));
    for(const auto& space:s.bonds){put(out,int32_t(space.labels.size()));for(size_t j=0;j<space.labels.size();++j){put(out,int32_t(space.labels[j].n));put(out,int32_t(space.labels[j].z));put(out,int32_t(space.dims[j]));}}
    for(const auto&a:s.sites){put(out,int32_t(a.blocks.size()));for(const auto&b:a.blocks){put(out,int32_t(b.p));put(out,int32_t(b.left));put(out,int32_t(b.right));out.write(reinterpret_cast<const char*>(b.a.data.data()),std::streamsize(b.a.data.size()*sizeof(Z)));if(!out)throw std::runtime_error("complex tensor write failed");}}
}
ComplexState read_state(std::istream&in){
    if(get<uint64_t>(in)!=state_magic)throw std::runtime_error("invalid complex MPS magic");
    auto version=get<uint32_t>(in);if(version<6||version>10)throw std::runtime_error("unsupported complex MPS version");
    Mode mode=read_mode(int(version)-5);SiteKind kind=(mode==Mode::SpinSz||mode==Mode::SpinSU2)?SiteKind::SpinHalf:SiteKind::Electron;
    int L=get<int32_t>(in),n=get<int32_t>(in),z=get<int32_t>(in);if(L<2||L>1000000)throw std::runtime_error("invalid complex MPS length");
    ComplexState s{{kind,L},{mode,{n,z}},std::vector<BlockSpace>(L+1),std::vector<ComplexSiteTensor>(L)};
    int d=int(physical_charges(kind,mode).size());
    for(auto& space:s.bonds){int count=get<int32_t>(in);if(count<1||count>1000000)throw std::runtime_error("invalid complex MPS sector count");
        for(int j=0;j<count;++j){int a=get<int32_t>(in),b=get<int32_t>(in),dim=get<int32_t>(in);if(dim<1)throw std::runtime_error("invalid complex MPS dimension");space.labels.push_back({a,b});space.dims.push_back(dim);}}
    for(int i=0;i<L;++i){auto& a=s.sites[i];int count=get<int32_t>(in);const auto& l=s.bonds[i];const auto& r=s.bonds[i+1];if(count<0||uint64_t(count)>uint64_t(d)*l.dims.size()*r.dims.size())throw std::runtime_error("invalid complex MPS block count");
        for(int j=0;j<count;++j){int p=get<int32_t>(in),b=get<int32_t>(in),c=get<int32_t>(in);if(p<0||p>=d||b<0||b>=int(l.dims.size())||c<0||c>=int(r.dims.size()))throw std::runtime_error("invalid complex MPS block index");
            ZMat m(l.dims[b],r.dims[c]);in.read(reinterpret_cast<char*>(m.data.data()),std::streamsize(m.data.size()*sizeof(Z)));if(!in)throw std::runtime_error("truncated complex tensor");
            a.blocks.push_back({p,b,c,std::move(m)});}
        a.index(d,int(l.dims.size()),int(r.dims.size()));
    }
    check_state(s);return s;
}
template<class Write> void atomic_write(const std::filesystem::path&path,Write write){
    auto temp=path.string()+".tmp."+std::to_string(getpid());
    try{std::ofstream out(temp,std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("cannot write complex state: "+temp);write(out);out.close();if(!out)throw std::runtime_error("complex state close failed");int fd=open(temp.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("cannot sync complex state");int rc=fsync(fd);close(fd);if(rc)throw std::runtime_error("complex state sync failed");std::filesystem::rename(temp,path);}
    catch(...){std::error_code ec;std::filesystem::remove(temp,ec);throw;}
}
}
ComplexState to_complex(const State& real){
    ComplexState s{real.H.sites,real.H.sector,real.bonds,std::vector<ComplexSiteTensor>(real.sites.size())};
    for(size_t i=0;i<s.sites.size();++i){auto& a=s.sites[i];for(const auto& b:real.sites[i].blocks){ZMat m(b.a.rows,b.a.cols);std::copy(b.a.data.begin(),b.a.data.end(),m.data.begin());a.blocks.push_back({b.p,b.left,b.right,std::move(m)});}a.index(real.sites[i].d,real.sites[i].nl,real.sites[i].nr);}
    return s;
}
ComplexState random_complex_mps(Sites sites,Sector sym,int cap,uint64_t seed){
    // Reuse the established feasible-sector allocation, then generate
    // independent complex Gaussian orthonormal blocks in that structure.
    BlasThreads budget(1);auto s=to_complex(random_mps(sites,sym,cap,seed));std::mt19937_64 rng(seed);std::normal_distribution<Real> gaussian(0,1/std::sqrt(2.0));
    for(auto& a:s.sites){std::vector<std::vector<ZBlock*>> by(a.nl);for(auto& b:a.blocks)by[b.left].push_back(&b);
        for(auto& blocks:by){int columns=0;for(auto b:blocks)columns+=b->a.cols;int rank=blocks.front()->a.rows;ZMat q(columns,rank);for(auto&v:q.data)v={gaussian(rng),gaussian(rng)};q=orthogonal_columns(std::move(q));int offset=0;
            for(auto b:blocks){for(int j=0;j<b->a.cols;++j)for(int k=0;k<rank;++k)b->a(k,j)=std::conj(q(offset+j,k));offset+=b->a.cols;}}
    }return s;
}
ComplexState product_complex_mps(Sites s,Sector sym,ArrayView<const int> p,ArrayView<const int> path){return to_complex(product_mps(s,sym,p,path));}
Complex ComplexState::amplitude(ArrayView<const int> config)const{
    if(reduced_spin(symmetry.mode))return amplitude(config,symmetry.target.z);
    if(config.size()!=sites.size())throw std::invalid_argument("configuration length");
    auto physical=physical_charges(lattice.kind,symmetry.mode);std::vector<Z> v{1};Q q{};int left=0;
    for(size_t i=0;i<sites.size();++i){int p=config[i];if(p<0||p>=int(physical.size()))throw std::invalid_argument("invalid local state");q=q+physical[p];int right=bonds[i+1].find(q);auto a=sites[i].find(p,left,right);if(!a)return 0;
        std::vector<Z> next(a->cols);Z one=1,zero=0;cblas_zgemv(CblasColMajor,CblasTrans,a->rows,a->cols,&one,a->data.data(),a->rows,v.data(),1,&zero,next.data(),1);v=std::move(next);left=right;}
    return v.front();
}
Complex ComplexState::amplitude(ArrayView<const int> config,int twoM)const{
    if(!reduced_spin(symmetry.mode)||config.size()!=sites.size()||std::abs(twoM)>symmetry.target.z||((twoM-symmetry.target.z)&1))throw std::invalid_argument("invalid magnetic component or configuration length");
    auto physical=physical_charges(lattice.kind,symmetry.mode);su2::ClebschGordan cg;std::vector<std::vector<Z>> v(1,std::vector<Z>{1});int m=0,charge=0;
    for(size_t i=0;i<sites.size();++i){auto p=su2::magnetic(lattice.kind,config[i]);const auto& l=bonds[i];const auto& r=bonds[i+1];std::vector<std::vector<Z>> next(r.dims.size());
        for(size_t k=0;k<r.dims.size();++k)next[k].resize(r.dims[k]);for(auto& b:sites[i].blocks)if(b.p==p.irrep&&l.labels[b.left].n==charge){Real w=Real(cg(l.labels[b.left].z,m,physical[p.irrep].z,p.m,r.labels[b.right].z));if(w==0)continue;Z alpha=w,beta=1;cblas_zgemv(CblasColMajor,CblasTrans,b.a.rows,b.a.cols,&alpha,b.a.data.data(),b.a.rows,v[b.left].data(),1,&beta,next[b.right].data(),1);}
        v=std::move(next);m+=p.m;charge+=physical[p.irrep].n;
    }return m==twoM&&charge==symmetry.target.n?v[0][0]:Z{};
}
Complex overlap(const ComplexState&bra,const ComplexState&ket,int threads){
    if(threads<1||bra.sites.empty()||ket.sites.empty()||bra.lattice.kind!=ket.lattice.kind||bra.lattice.count!=ket.lattice.count||bra.symmetry.mode!=ket.symmetry.mode)throw std::invalid_argument("incompatible complex overlap states");
    if(bra.symmetry.target!=ket.symmetry.target)return 0;
    std::vector<ZMat> e{eye(1)};for(int i=0;i<ket.lattice.count;++i)e=density_transfer(bra,ket,e,i,true,threads);return e[0].rows?e[0](0,0):Z{};
}
void normalize_mps(ComplexState&s,const MeasurementOptions&o){Real n=state_norm(s,o);for(auto& b:s.sites[std::max(0,o.center)].blocks)scale(1/std::sqrt(n),b.a.data);}
std::vector<Complex> expectations(const ComplexState&s,const std::vector<ComplexOpSum>&ops,const MeasurementOptions&o){
    check_state(s);if(o.threads<1||o.center<-1||o.center>=s.lattice.count)throw std::invalid_argument("invalid complex measurement options");
    if(ops.empty()){if(o.profile)*o.profile={};return {};}
    auto begin=Clock::now();MeasurementProfile profile;const int L=s.lattice.count;
    struct Task {MPO h;int first,last;size_t index;};
    std::vector<Task> tasks;tasks.reserve(ops.size());
    auto scalar=[](const auto& proof){return std::all_of(proof.begin(),proof.end(),[](auto p){return p.identity;});};
    for(size_t j=0;j<ops.size();++j){
        const auto& op=ops[j];if(op.sites.kind!=s.lattice.kind||op.sites.count!=L)throw std::invalid_argument("observable lattice mismatch");
        auto h=make_mpo(op,s.symmetry,true);int first=0,last=L;
        while(first<L&&scalar(h.prefix[first+1]))++first;
        if(o.center>=0)while(last>std::max(first,o.center+1)&&scalar(h.suffix[last-1]))--last;
        tasks.push_back({std::move(h),first,last,j});
    }
    std::stable_sort(tasks.begin(),tasks.end(),[](const auto&a,const auto&b){return a.first<b.first;});
    using Signature=std::vector<uint64_t>;
    auto append_flux=[](Signature& key,const std::vector<Q>& f){key.push_back(f.size());for(auto q:f){key.push_back(uint64_t(q.n));key.push_back(uint64_t(q.z));}};
    auto append_value=[](Signature& key,Z v){for(Real x:{v.real(),v.imag()}){uint64_t bits;std::memcpy(&bits,&x,sizeof(bits));key.push_back(bits);}};
    auto initial_signature=[&](const Task& t){Signature key;append_flux(key,t.h.flux[t.first]);for(auto p:t.h.prefix[t.first])append_value(key,p.scale);return key;};
    auto transfer_signature=[&](const MPO& h,int i){Signature key;append_flux(key,h.flux[i]);append_flux(key,h.flux[i+1]);key.push_back(h.terms[i].size());
        for(auto t:h.terms[i]){for(int v:{t.from,t.to,t.p,t.po,t.rank})key.push_back(uint64_t(v));append_value(key,t.weight);}return key;};
    std::vector<Z> result(tasks.size());std::vector<ZMat> density{eye(1)};int cut=0;su2::Recoupling cg;
    auto set_identity=[&](int i){density.clear();for(int d:s.bonds[i].dims)density.push_back(eye(d));cut=i;};
    auto advance=[&](int next){if(next==cut)return;if(o.center>=0&&next<=o.center){set_identity(next);return;}
        if(o.center>=0&&cut<o.center)set_identity(o.center);
        while(cut<next){density=density_transfer(s,s,density,cut,true,o.threads);++cut;++profile.density_transfers;}};
    auto initial_env=[&](const Task& t){Env e(int(t.h.flux[cut].size()));for(int c=0;c<int(e.channels.size());++c){Z w=t.h.prefix[cut][c].scale;if(w==Z{})continue;for(int k=0;k<int(density.size());++k){auto m=density[k];scale(w,m.data);e.channels[c].emplace(Key{k,k},std::move(m));}}return e;};
    auto finish=[&](const Task&t,const Env&e){Z value=0;for(int c=0;c<int(e.channels.size());++c){Z w=t.h.suffix[t.last][c].scale;if(w==Z{})continue;for(auto&[key,m]:e.channels[c])if(key.first==key.second)for(int j=0;j<m.rows;++j)value+=w*m(j,j);}result[t.index]=value;};
    auto step=[&](size_t j,int i,const Env&e){++profile.operator_transfers;return transfer(s,tasks[j].h,i,e,true,o.threads,cg,false);};
    std::function<void(Env,std::vector<size_t>,int)> walk;
    walk=[&](Env e,std::vector<size_t> ids,int i){for(;;++i){
        size_t remain=0;for(auto id:ids){if(tasks[id].last==i)finish(tasks[id],e);else ids[remain++]=id;}ids.resize(remain);if(ids.empty())return;
        if(ids.size()==1){e=step(ids.front(),i,e);continue;}
        std::map<Signature,std::vector<size_t>> groups;for(auto id:ids)groups[transfer_signature(tasks[id].h,i)].push_back(id);
        std::vector<std::vector<size_t>> branches;for(auto&[key,g]:groups)branches.push_back(std::move(g));
        auto depth=[&](const auto&g){int last=i;for(auto id:g)last=std::max(last,tasks[id].last);return last;};
        std::sort(branches.begin(),branches.end(),[&](const auto&a,const auto&b){return depth(a)<depth(b);});
        for(size_t j=0;j+1<branches.size();++j){auto& g=branches[j];profile.shared_transfers+=g.size()-1;auto n=step(g.front(),i,e);walk(std::move(n),std::move(g),i+1);}
        ids=std::move(branches.back());profile.shared_transfers+=ids.size()-1;e=step(ids.front(),i,e);
    }};
    for(size_t first=0;first<tasks.size();){advance(tasks[first].first);size_t last=first;std::map<Signature,std::vector<size_t>> groups;
        while(last<tasks.size()&&tasks[last].first==cut){auto key=initial_signature(tasks[last]);if(!o.share_prefix)key.push_back(last);groups[std::move(key)].push_back(last);++last;}
        for(auto&[key,ids]:groups){auto e=initial_env(tasks[ids.front()]);walk(std::move(e),std::move(ids),cut);}first=last;
    }
    Real n;if(o.center<0){advance(L);n=real_value(density[0](0,0),"complex norm");}else n=center_norm(s,o.center);
    if(!(n>0)||!std::isfinite(n))throw std::runtime_error("invalid complex MPS norm");scale(1/n,result);
    for(auto v:result)if(!finite(v))throw std::runtime_error("nonfinite complex expectation");profile.seconds=elapsed(begin);if(o.profile)*o.profile=profile;return result;
}
Complex expectation(const ComplexState&s,const ComplexOpSum&op,const MeasurementOptions&o){return expectations(s,{op},o).front();}
Real variance(const ComplexState&s,const ComplexOpSum&op,const MeasurementOptions&o){
    make_mpo(op,s.symmetry);Real mean=real_value(expectation(s,op,o),"complex energy");auto shifted=op;shifted.add(-mean,Id(0));ComplexOpSum squared(op.sites);
    for(auto& a:shifted.terms)for(auto& b:shifted.terms){auto factors=a.ops;factors.insert(factors.end(),b.ops.begin(),b.ops.end());squared.add_product(a.weight*b.weight,std::move(factors));}
    Real value=real_value(expectation(s,squared,o),"complex variance");if(value<-256*std::numeric_limits<Real>::epsilon()*std::max(Real(1),mean*mean))throw std::runtime_error("negative complex variance");return std::max(Real(0),value);
}
std::vector<SchmidtValue> schmidt_spectrum(const ComplexState&s,int cut,const MeasurementOptions&o){
    if(o.threads<1||cut<1||cut>=s.lattice.count||o.center<-1||o.center>=s.lattice.count)throw std::invalid_argument("invalid complex Schmidt options");
    BlasThreads budget(o.threads);bool li=o.center>=cut,ri=o.center>=0&&o.center<cut;std::vector<ZMat> left{eye(1)},right{eye(1)};
    if(!li)for(int i=0;i<cut;++i)left=density_transfer(s,s,left,i,true,o.threads);
    if(!ri)for(int i=s.lattice.count-1;i>=cut;--i)right=density_transfer(s,s,right,i,false,o.threads);
    std::vector<SchmidtValue> result;long double total=0;
    for(int k=0;k<int(s.bonds[cut].dims.size());++k){int d=s.bonds[cut].dims[k];ZMat rho;
        if(li)rho=std::move(right[k]);else if(ri)rho=std::move(left[k]);else{
            auto v=std::move(left[k]);auto eigen=evd(v);for(int j=0;j<d;++j){if(eigen[j]<-1e-10*std::max(Real(1),eigen.back()))throw std::runtime_error("nonpositive complex left density");scale(std::sqrt(std::max(Real(0),eigen[j])),{v.data.data()+size_t(j)*d,size_t(d)});}
            // Right density is stored with bra as the row. Its transpose
            // is B B^dagger for the physical left-right bipartition.
            ZMat tmp(d,d);rho=ZMat(d,d);gemm(right[k],CblasTrans,v,CblasNoTrans,tmp);gemm(v,CblasConjTrans,tmp,CblasNoTrans,rho);
        }
        auto values=evd(rho,false);Q q=s.bonds[cut].labels[k];int degeneracy=reduced_spin(s.symmetry.mode)?q.z+1:1;
        for(auto v:values){if(!std::isfinite(v)||v<-1e-10*std::max(Real(1),values.back()))throw std::runtime_error("invalid complex Schmidt weight");Real p=std::max(Real(0),v);total+=p;result.push_back({q,p,degeneracy});}}
    if(!(total>0))throw std::runtime_error("empty complex Schmidt spectrum");for(auto&v:result)v.probability/=Real(total);std::sort(result.begin(),result.end(),[](auto a,auto b){return a.probability>b.probability;});return result;
}
Real entanglement_entropy(const ComplexState&s,int cut,const MeasurementOptions&o){Real e=0;for(auto v:schmidt_spectrum(s,cut,o))if(v.probability>0)e-=v.probability*std::log(v.probability/v.degeneracy);return e;}
void save_state(const std::filesystem::path&path,const ComplexState&s){BlasThreads budget(1);check_canonical(s,0);atomic_write(path,[&](auto&out){write_state(out,s);});}
ComplexState load_complex_state(const std::filesystem::path&path){
    std::ifstream in(path,std::ios::binary);if(!in||get<uint64_t>(in)!=state_magic)throw std::runtime_error("invalid MPS file");auto version=get<uint32_t>(in);if(version>=1&&version<=5)return to_complex(load_state(path));in.seekg(0);auto s=read_state(in);BlasThreads budget(1);check_canonical(s,0);return s;
}
