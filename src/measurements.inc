// Matrix elements in the native block basis, with at most two transfer cuts
// and the current observable MPO resident at a time.
static void check_measurement(const State&s,const MeasurementOptions&o){
    if(o.threads<1||o.center<-1||o.center>=int(s.sites.size())||s.sites.empty())
        throw std::invalid_argument("invalid measurement options");
}
struct MeasurementThreads {
    int previous;
    explicit MeasurementThreads(int threads):previous(mkl_set_num_threads_local(threads)){}
    ~MeasurementThreads(){mkl_set_num_threads_local(previous);}
};
static std::vector<Mat> identity_density(const BlockSpace&space){
    std::vector<Mat> density;density.reserve(space.dims.size());
    for(int dim:space.dims)density.push_back(identity(dim));
    return density;
}
// Scalar transfer of two different MPS. In the reduced representation the
// scalar Clebsch-Gordan contraction is one, with the same gauge as DMRG.
static std::vector<Mat> transfer_overlap(const State&bra,const State&ket,const std::vector<Mat>&in,int i,bool forward,int threads){
    int c=forward?i:i+1,d=forward?i+1:i;
    const auto& ks=ket.bonds[d];const auto& bs=bra.bonds[d];
    std::vector<Mat> out(ks.dims.size());
    std::vector<std::vector<const TensorBlock*>> groups(ks.dims.size());
    for(const auto& block:ket.sites[i].blocks)groups[forward?block.right:block.left].push_back(&block);
    int nt=std::max(1,std::min(threads,int(groups.size())));
    std::vector<std::exception_ptr> errors(groups.size());
    #pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
    for(int k=0;k<int(groups.size());++k)try{
        MeasurementThreads budget(std::max(1,threads/nt));
        int b=bs.find(ks.labels[k]);if(b<0)continue;
        auto& m=out[k];m=Mat(bs.dims[b],ks.dims[k]);
        for(auto block:groups[k]){
            int ki=forward?block->left:block->right;
            const auto& env=in[ki];if(!env.rows)continue;
            int bi=bra.bonds[c].find(ket.bonds[c].labels[ki]);if(bi<0)continue;
            auto a=bra.sites[i].find(block->p,forward?bi:b,forward?b:bi);if(!a)continue;
            Mat tmp(env.rows,forward?block->a.cols:block->a.rows);
            gemm(env,false,block->a,!forward,tmp);
            gemm(*a,forward,tmp,false,m,1,1);
        }
    }catch(...){errors[k]=std::current_exception();}
    for(const auto&e:errors)if(e)std::rethrow_exception(e);
    return out;
}
Real overlap(const State&bra,const State&ket,int threads){
    if(threads<1||ket.sites.empty()||bra.H.sites.kind!=ket.H.sites.kind||bra.sites.size()!=ket.sites.size()||bra.H.sector.mode!=ket.H.sector.mode)
        throw std::invalid_argument("incompatible overlap states or thread count");
    if(bra.H.sector.target!=ket.H.sector.target)return 0;
    std::vector<Mat> env{identity(1)};
    for(int i=0;i<int(ket.sites.size());++i)env=transfer_overlap(bra,ket,env,i,true,threads);
    return env.front().rows?env.front()(0,0):0;
}
static Real state_norm_squared(const State&s,const MeasurementOptions&o){
    Real n=0;
    if(o.center>=0){for(const auto&b:s.sites[o.center].blocks)n+=dot(b.a.data,b.a.data);}
    else n=overlap(s,s,o.threads);
    if(!(n>0)||!std::isfinite(n))throw std::runtime_error("invalid MPS norm in measurement");
    return n;
}
static bool scalar_cut(const std::vector<ScalarChannel>& proof){
    return std::all_of(proof.begin(),proof.end(),[](auto p){return p.identity;});
}
static Real matrix_trace(const Mat&m){
    Real result=0;for(int i=0;i<m.rows;++i)result+=m(i,i);return result;
}
struct ObservableTask {Compiled h;int first,last;size_t index;};
using TransferSignature=std::vector<uint64_t>;
static uint64_t real_bits(Real v){uint64_t bits;std::memcpy(&bits,&v,sizeof(bits));return bits;}
static void append_flux(TransferSignature&key,const std::vector<Q>&flux){
    key.push_back(flux.size());for(auto q:flux){key.push_back(uint64_t(q.n));key.push_back(uint64_t(q.z));}
}
static TransferSignature initial_signature(const ObservableTask&t){
    TransferSignature key;append_flux(key,t.h.flux[t.first]);
    for(auto p:t.h.prefix_identity[t.first])key.push_back(real_bits(p.scale));return key;
}
// Channel indices are local to each compiled MPO. Equality of the actual
// ordered fluxes, local matrices and transitions certifies a shared transfer.
static TransferSignature transfer_signature(const Compiled&h,int i){
    TransferSignature key;append_flux(key,h.flux[i]);append_flux(key,h.flux[i+1]);
    std::vector<TransferSignature> edges;edges.reserve(h.edges[i].size());
    for(auto e:h.edges[i]){
        TransferSignature edge{uint64_t(e.from),uint64_t(e.to),real_bits(e.weight)};
        if(reduced_spin(h.sector.mode))edge.push_back(e.op);
        else{
            const auto&op=h.operators[e.op];edge.push_back(uint64_t(op.delta.n));edge.push_back(uint64_t(op.delta.z));
            for(auto v:op.entries){edge.push_back(v.out);edge.push_back(v.in);edge.push_back(real_bits(v.value));}
        }
        edges.push_back(std::move(edge));
    }
    std::sort(edges.begin(),edges.end());
    for(const auto&edge:edges){key.push_back(edge.size());key.insert(key.end(),edge.begin(),edge.end());}return key;
}
template<class EnvType,class Execution>
static std::vector<Real> contract_observables(const State&s,const std::vector<ObservableTask>&tasks,const MeasurementOptions&o){
    constexpr bool reduced=std::is_same_v<EnvType,ReducedEnv>;
    auto started=Clock::now();MeasurementProfile profile;
    Options opt;opt.threads=o.threads;opt.environment_storage="full";
    Timing timing;std::vector<Real> result(tasks.size());
    std::vector<Mat> density{identity(1)};int cut=0;
    auto advance=[&](int next){
        if(next==cut)return;
        if(o.center>=0&&next<=o.center){density=identity_density(s.bonds[next]);cut=next;return;}
        if(o.center>=0&&cut<o.center){cut=o.center;density=identity_density(s.bonds[cut]);}
        while(cut<next){density=transfer_overlap(s,s,density,cut,true,o.threads);++cut;++profile.density_transfers;}
    };
    auto initial_env=[&](const ObservableTask&task){
        const auto&h=task.h;EnvType env;
        if constexpr(reduced)env=ReducedEnv(int(h.flux[cut].size()));
        else env=Env(int(h.flux[cut].size()),int(density.size()));
        for(int c=0;c<int(h.flux[cut].size());++c){
            Real weight=h.prefix_identity[cut][c].scale;if(weight==0)continue;
            for(int k=0;k<int(density.size());++k){
                Mat m=density[k];if(weight!=1)scale(weight,m.data);
                if constexpr(reduced)env.channels[c].emplace(ReducedEnv::Key{k,k},std::move(m));
                else env.channels[c][k]=std::move(m);
            }
        }
        return env;
    };
    auto finish=[&](const ObservableTask&task,const EnvType&env){
        Real value=0;
        for(int c=0;c<int(env.channels.size());++c){
            Real weight=task.h.suffix_identity[task.last][c].scale;if(weight==0)continue;
            if constexpr(reduced){for(const auto& [key,m]:env.channels[c])if(key.first==key.second)value+=weight*matrix_trace(m);}
            else for(const auto& m:env.channels[c])if(m.rows)value+=weight*matrix_trace(m);
        }
        if(!std::isfinite(value))throw std::runtime_error("nonfinite observable contraction");
        result[task.index]=value;
    };
    std::vector<std::unique_ptr<Execution>> execution(tasks.size());
    std::vector<Mat> workspace,products;
    auto step=[&](size_t j,int i,const EnvType&env){
        const auto&h=tasks[j].h;auto&exec=execution[j];
        if(!exec){exec=std::make_unique<Execution>(h,true,false,false);exec->adjoints=mpo_adjoints(h,true);}
        StateView view(s,h);++profile.operator_transfers;
        if constexpr(reduced){
            exec->environment_workspace.swap(workspace);exec->environment_products.swap(products);
            auto next=update_environment(view,i,env,true,opt,*exec,timing,nullptr,false);
            exec->environment_workspace.swap(workspace);exec->environment_products.swap(products);return next;
        }else return update_environment(view,i,env,true,opt,*exec,timing,false);
    };
    std::function<void(EnvType,std::vector<size_t>,int)> walk;
    walk=[&](EnvType env,std::vector<size_t> ids,int i){
        for(;;++i){
            size_t remaining=0;for(auto id:ids){
                if(tasks[id].last==i){finish(tasks[id],env);execution[id].reset();}
                else ids[remaining++]=id;
            }
            ids.resize(remaining);if(ids.empty())return;
            if(ids.size()==1){env=step(ids.front(),i,env);continue;}
            std::map<TransferSignature,std::vector<size_t>> groups;
            for(auto id:ids)groups[transfer_signature(tasks[id].h,i)].push_back(id);
            std::vector<std::vector<size_t>> branches;branches.reserve(groups.size());
            for(auto&[key,group]:groups)branches.push_back(std::move(group));
            auto depth=[&](const auto&group){int last=i;for(auto id:group)last=std::max(last,tasks[id].last);return last;};
            // Process short branches first, then release the parent and
            // continue the longest path in place to limit live environments.
            std::sort(branches.begin(),branches.end(),[&](auto&a,auto&b){return depth(a)<depth(b);});
            for(size_t j=0;j+1<branches.size();++j){auto&group=branches[j];profile.shared_transfers+=group.size()-1;
                auto next=step(group.front(),i,env);walk(std::move(next),std::move(group),i+1);}
            ids=std::move(branches.back());profile.shared_transfers+=ids.size()-1;env=step(ids.front(),i,env);
        }
    };
    for(size_t first=0;first<tasks.size();){
        int begin=tasks[first].first;advance(begin);size_t last=first;
        std::map<TransferSignature,std::vector<size_t>> groups;
        while(last<tasks.size()&&tasks[last].first==begin){
            auto key=initial_signature(tasks[last]);if(!o.share_prefix)key.push_back(last);
            groups[std::move(key)].push_back(last);++last;
        }
        for(auto&[key,ids]:groups){auto env=initial_env(tasks[ids.front()]);walk(std::move(env),std::move(ids),begin);}
        first=last;
    }
    Real n;
    if(o.center<0){advance(int(s.sites.size()));n=matrix_trace(density.front());}
    else n=state_norm_squared(s,o);
    if(!(n>0)||!std::isfinite(n))throw std::runtime_error("invalid MPS norm in measurement");
    scale(1/n,result);profile.seconds=elapsed(started);if(o.profile)*o.profile=profile;return result;
}
std::vector<Real> expectations(const State&s,const std::vector<OpSum>&observables,const MeasurementOptions&o){
    auto started=Clock::now();check_measurement(s,o);if(observables.empty()){if(o.profile)*o.profile={};return {};}
    MeasurementThreads budget(o.threads);
    int L=int(s.sites.size());std::vector<ObservableTask> tasks;tasks.reserve(observables.size());
    for(size_t j=0;j<observables.size();++j){
        const auto& op=observables[j];
        if(op.sites.kind!=s.H.sites.kind||op.sites.count!=L)throw std::invalid_argument("observable lattice mismatch");
        auto h=compile_observable(op,s.H.sector);int first=0,last=L;
        while(first<L&&scalar_cut(h.prefix_identity[first+1]))++first;
        if(o.center>=0)while(last>std::max(first,o.center+1)&&scalar_cut(h.suffix_identity[last-1]))--last;
        tasks.push_back({std::move(h),first,last,j});
    }
    std::stable_sort(tasks.begin(),tasks.end(),[](auto&a,auto&b){return a.first<b.first;});
    auto result=reduced_spin(s.H.sector.mode)?contract_observables<ReducedEnv,ReducedExecution>(s,tasks,o):contract_observables<Env,MPOExecution>(s,tasks,o);
    if(o.profile)o.profile->seconds=elapsed(started);return result;
}
Real expectation(const State&s,const OpSum&op,const MeasurementOptions&o){return expectations(s,{op},o).front();}
Real variance(const State&s,const OpSum&op,const MeasurementOptions&o){
    // For a Hermitian Hamiltonian, contract the exact squared, shifted MPO.
    // The compiler merges equal products and preserves the fermionic order.
    compile(op,s.H.sector);
    Real mean=expectation(s,op,o);
    OpSum shifted=op;shifted.add(-mean,Id(0));OpSum squared(op.sites);
    for(const auto&a:shifted.terms)for(const auto&b:shifted.terms){
        auto factors=a.ops;factors.insert(factors.end(),b.ops.begin(),b.ops.end());
        squared.add_product(a.weight*b.weight,std::move(factors));
    }
    Real v=expectation(s,squared,o);
    Real tolerance=256*std::numeric_limits<Real>::epsilon()*std::max(Real(1),mean*mean);
    if(v<-tolerance)throw std::runtime_error("negative energy variance outside roundoff tolerance");
    return std::max(Real(0),v);
}
std::vector<SchmidtValue> schmidt_spectrum(const State&s,int cut,const MeasurementOptions&o){
    check_measurement(s,o);int L=int(s.sites.size());
    if(cut<1||cut>=L)throw std::invalid_argument("Schmidt cut must be an internal bond");
    MeasurementThreads budget(o.threads);
    bool li=o.center>=cut,ri=o.center>=0&&o.center<cut;
    std::vector<Mat> left{identity(1)},right{identity(1)};
    if(!li)for(int i=0;i<cut;++i)left=transfer_overlap(s,s,left,i,true,o.threads);
    if(!ri)for(int i=L-1;i>=cut;--i)right=transfer_overlap(s,s,right,i,false,o.threads);
    std::vector<SchmidtValue> result;long double total=0;
    for(int k=0;k<int(s.bonds[cut].dims.size());++k){
        int d=s.bonds[cut].dims[k];std::vector<Real> values(d);Mat rho;
        if(li)rho=std::move(right[k]);else if(ri)rho=std::move(left[k]);
        else{
            Mat& v=left[k];lapack_ok(LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','L',d,v.data.data(),d,values.data()),"Schmidt left density");
            for(int j=0;j<d;++j){if(values[j]<-1e-10*std::max(Real(1),values.back()))throw std::runtime_error("nonpositive density matrix");
                scale(std::sqrt(std::max(Real(0),values[j])),{v.data.data()+size_t(j)*d,size_t(d)});}
            Mat tmp(d,d);rho=Mat(d,d);gemm(right[k],false,v,false,tmp);gemm(v,true,tmp,false,rho);
        }
        lapack_ok(LAPACKE_dsyevd(LAPACK_COL_MAJOR,'N','L',d,rho.data.data(),d,values.data()),"Schmidt weights");
        Q q=s.bonds[cut].labels[k];int degeneracy=reduced_spin(s.H.sector.mode)?q.z+1:1;
        for(auto v:values){
            if(!std::isfinite(v)||v<-1e-10*std::max(Real(1),values.back()))throw std::runtime_error("invalid Schmidt weight");
            Real p=std::max(Real(0),v);total+=p;result.push_back({q,p,degeneracy});
        }
    }
    if(!(total>0))throw std::runtime_error("empty Schmidt spectrum");
    for(auto&v:result)v.probability/=Real(total);
    std::sort(result.begin(),result.end(),[](auto a,auto b){return a.probability>b.probability;});
    return result;
}
Real entanglement_entropy(const State&s,int cut,const MeasurementOptions&o){
    Real entropy=0;for(auto v:schmidt_spectrum(s,cut,o))if(v.probability>0)entropy-=v.probability*std::log(v.probability/v.degeneracy);
    return entropy;
}
