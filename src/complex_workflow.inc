namespace {
struct Progress {
    int completed=0,step=0,center=0,stable=0;
    Real previous=std::numeric_limits<Real>::quiet_NaN(),discarded=0;
    Sweep record;
    std::mt19937_64 rng;
    explicit Progress(uint64_t seed):rng(seed){}
};
Options stage(const ComplexOptions&base,int completed,int&end){
    Options o=base;end=base.sweeps;if(base.schedule.empty())return o;
    int until=0;for(size_t j=0;j<base.schedule.size();++j){const auto& s=base.schedule[j];until+=s.sweeps;if(completed>=until&&j+1<base.schedule.size())continue;end=until;
        if(s.cap)o.cap=*s.cap;if(s.fixed_krylov)o.fixed_krylov=*s.fixed_krylov;if(s.krylov)o.krylov=*s.krylov;if(s.local_tol)o.local_tol=*s.local_tol;if(s.cutoff)o.truncation_cutoff=*s.cutoff;
        if(s.expansion_fraction)o.expansion_fraction=*s.expansion_fraction;if(s.expansion_alpha){o.expansion_alpha=*s.expansion_alpha;o.expansion_strength=*s.expansion_alpha;}if(!s.algorithm.empty())o.algorithm=s.algorithm;break;}
    return o;
}
void validate_options(const Options&o){
    auto nonnegative=[](Real x){return x>=0&&std::isfinite(x);};
    if(o.cap<1||o.sweeps<1||o.threads<1||o.krylov<2||o.fixed_krylov<0||o.max_matvec<2||o.stable_sweeps<1||!(o.local_tol>0)||!std::isfinite(o.local_tol)||!(o.energy_tol>0)||!std::isfinite(o.energy_tol)||!nonnegative(o.initial_noise)||!nonnegative(o.truncation_cutoff)||o.truncation_cutoff>=1||!nonnegative(o.expansion_fraction)||o.expansion_fraction>=1||!nonnegative(o.expansion_alpha)||!nonnegative(o.expansion_cutoff)||!nonnegative(o.checkpoint_seconds)||!nonnegative(o.time_limit_seconds)||o.checkpoint_sweeps<0||(o.expansion_strength&&!nonnegative(*o.expansion_strength))||(o.algorithm!="two-site"&&o.algorithm!="post-expansion"))throw std::invalid_argument("invalid complex DMRG options");
    if(o.observer)throw std::invalid_argument("use ComplexOptions::complex_observer with complex MPS");
    if(o.path!="auto"&&o.path!="B")throw std::invalid_argument("complex contraction path must be auto or B");
    if(o.environment!="auto"&&o.environment!="serial"&&o.environment!="parallel")throw std::invalid_argument("unsupported complex environment strategy");
    if(o.svd!="auto"&&o.svd!="serial"&&o.svd!="parallel"&&o.svd!="gram"&&o.svd!="gram-all")throw std::invalid_argument("unsupported complex SVD strategy");
    if(o.algorithm=="post-expansion"&&(o.svd=="gram"||o.svd=="gram-all"))throw std::invalid_argument("complex post-expansion uses direct SVD");
    if(!o.capture.empty()||!o.export_expanded_mps.empty()||!o.svd_trace.empty())throw std::invalid_argument("complex capture, expanded export and SVD trace are not available");
    if(o.time_limit_seconds>0&&o.checkpoint.empty()&&o.resume.empty())throw std::invalid_argument("complex time limit requires a checkpoint path");
}
uint64_t fingerprint(const ComplexOpSum& h,Sector s){uint64_t hash=14695981039346656037ULL;auto add=[&](auto v){auto bytes=reinterpret_cast<const unsigned char*>(&v);for(size_t i=0;i<sizeof(v);++i){hash^=bytes[i];hash*=1099511628211ULL;}};
    add(int(h.sites.kind));add(h.sites.count);add(int(s.mode));add(s.target.n);add(s.target.z);add(uint64_t(h.terms.size()));
    for(auto&t:h.terms){add(t.weight.real());add(t.weight.imag());add(uint64_t(t.ops.size()));for(auto&c:t.ops){auto& a=c.real;add(a.site);add(int(a.code));add(int(a.spin));add(a.odd);add(a.matrix.rows);add(a.matrix.cols);for(auto x:a.matrix.data)add(x);add(c.imaginary.rows);add(c.imaginary.cols);for(auto x:c.imaginary.data)add(x);}}
    return hash;
}
uint64_t controls(const Options&o){uint64_t hash=14695981039346656037ULL;auto add=[&](auto v){auto bytes=reinterpret_cast<const unsigned char*>(&v);for(size_t i=0;i<sizeof(v);++i){hash^=bytes[i];hash*=1099511628211ULL;}};
    add(o.cap);add(o.fixed_krylov);add(o.krylov);add(o.local_tol);add(o.max_matvec);add(o.truncation_cutoff);add(o.initial_noise);add(o.expansion_fraction);add(o.expansion_alpha);add(o.expansion_strength.value_or(-1));add(o.expansion_cutoff);for(char c:o.algorithm)add(c);return hash;
}
constexpr uint64_t restart_magic=0x5a3154524d444649ULL;
void save_progress(const std::filesystem::path&path,const ComplexState&s,const Progress&p,uint64_t hash,const Options&o){
    if(path.empty())return;atomic_write(path,[&](auto&out){put(out,restart_magic);put(out,uint32_t(1));put(out,uint32_t(sizeof(Sweep)));put(out,hash);put(out,controls(o));put(out,p.completed);put(out,p.step);put(out,p.center);put(out,p.stable);put(out,p.previous);put(out,p.discarded);put(out,p.record);
        std::ostringstream stream;stream<<p.rng;auto text=stream.str();put(out,uint64_t(text.size()));out.write(text.data(),std::streamsize(text.size()));write_state(out,s);});
}
ComplexState read_progress(const ComplexOpSum&model,Sector sym,const ComplexOptions&base,Progress&p){
    std::ifstream in(base.resume,std::ios::binary);if(!in||get<uint64_t>(in)!=restart_magic||get<uint32_t>(in)!=1||get<uint32_t>(in)!=sizeof(Sweep))throw std::runtime_error("invalid complex restart version");
    if(get<uint64_t>(in)!=fingerprint(model,sym))throw std::runtime_error("complex restart Hamiltonian mismatch");auto saved=get<uint64_t>(in);
    p.completed=get<int>(in);p.step=get<int>(in);p.center=get<int>(in);p.stable=get<int>(in);p.previous=get<Real>(in);p.discarded=get<Real>(in);p.record=get<Sweep>(in);
    int end;auto o=stage(base,p.completed,end);bool one=o.algorithm=="post-expansion";int L=model.sites.count,half=L-(one?0:1);int expected=p.step<=half?std::min(p.step,L-1):2*half-(one?1:0)-p.step;
    if(p.completed<0||p.completed>base.sweeps||p.step<0||p.step>=2*half||p.stable<0||p.center!=expected||(p.step&&saved!=controls(o)))throw std::runtime_error("complex restart sweep or controls mismatch");
    auto n=get<uint64_t>(in);if(n>65536)throw std::runtime_error("invalid complex restart RNG");std::string text(n,'\0');in.read(text.data(),std::streamsize(n));std::istringstream stream(text);if(!in||!(stream>>p.rng))throw std::runtime_error("invalid complex restart RNG");
    auto s=read_state(in);if(s.lattice.kind!=model.sites.kind||s.lattice.count!=L||s.symmetry.mode!=sym.mode||s.symmetry.target!=sym.target)throw std::runtime_error("complex restart state mismatch");check_canonical(s,p.center);if(!p.step&&p.completed<base.sweeps)p.stable=0;return s;
}
void memory_profile(const ComplexState&s,const std::vector<Env>&l,const std::vector<Env>&r,size_t local,Timing&t,int k){
    uint64_t env=0,mps=0;for(const auto&e:l)env+=e.bytes();for(const auto&e:r)env+=e.bytes();for(const auto&a:s.sites)for(const auto&b:a.blocks)mps+=b.a.data.capacity()*sizeof(Z);
    t.peak_mps_bytes=std::max(t.peak_mps_bytes,mps);t.peak_environment_bytes=std::max(t.peak_environment_bytes,env);t.peak_local_elements=std::max(t.peak_local_elements,uint64_t(local));t.peak_fixed_krylov_panel_bytes=std::max(t.peak_fixed_krylov_panel_bytes,uint64_t(local)*sizeof(Z)*2*std::min<size_t>(local,k));
    struct rusage usage{};if(getrusage(RUSAGE_SELF,&usage)==0)t.peak_rss_bytes=std::max(t.peak_rss_bytes,uint64_t(usage.ru_maxrss)*1024);
}
void report_state(const ComplexState&s,Sweep&rec){rec.full_bonds=rec.states=rec.full_dimension=0;for(int i=1;i<s.lattice.count;++i){int d=s.bonds[i].dimension();rec.states=std::max(rec.states,d);rec.full_dimension=std::max(rec.full_dimension,s.bonds[i].full_dimension(s.symmetry.mode));}
    rec.center_states=s.bonds[s.lattice.count/2].dimension();rec.center_full_dimension=s.bonds[s.lattice.count/2].full_dimension(s.symmetry.mode);}
ComplexResult run(const ComplexOpSum&model,Sector sym,const ComplexOptions&requested,ComplexState* input){
    ComplexOptions base=requested;if(!base.schedule.empty()){base.sweeps=0;for(const auto&g:base.schedule){if(g.sweeps<1||g.sweeps>std::numeric_limits<int>::max()-base.sweeps)throw std::invalid_argument("invalid complex sweep schedule");base.sweeps+=g.sweeps;}}
    int end;for(int i=0;i<base.sweeps;i=end){auto o=stage(base,i,end);validate_options(o);}
    if(base.sweeps<1)throw std::invalid_argument("invalid complex sweep count");
    if(!base.export_mps.empty()&&(base.export_sweep<0||base.export_sweep>base.sweeps||base.export_mps==base.checkpoint||base.export_mps==base.resume))throw std::invalid_argument("invalid complex MPS export");
    if(input&&(!base.resume.empty()||!base.import_mps.empty()))throw std::invalid_argument("conflicting complex MPS inputs");if(!base.resume.empty()&&!base.import_mps.empty())throw std::invalid_argument("conflicting complex resume and import");
    auto program_start=Clock::now(),last_checkpoint=program_start;BlasThreads blas(base.threads);const auto h=make_mpo(model,sym);Progress p(base.seed);auto first=stage(base,0,end);
    ComplexState s;if(!base.resume.empty())s=read_progress(model,sym,base,p);else if(input)s=std::move(*input);else if(!base.import_mps.empty())s=load_complex_state(base.import_mps);else s=random_complex_mps(model.sites,sym,first.cap,base.seed);
    if(s.lattice.kind!=model.sites.kind||s.lattice.count!=model.sites.count||s.symmetry.mode!=sym.mode||s.symmetry.target!=sym.target)throw std::invalid_argument("complex MPS model or sector mismatch");
    const Real input_error=check_canonical(s,p.center);
    const bool identities=base.path!="B"&&base.environment=="auto"&&input_error<=256*std::numeric_limits<Real>::epsilon();
    const int env_threads=base.environment=="serial"?1:base.environment_threads>0?std::min(base.threads,base.environment_threads):base.threads;
    ComplexResult result;const int L=s.lattice.count;std::string checkpoint=base.checkpoint.empty()?base.resume:base.checkpoint;uint64_t hash=fingerprint(model,sym);
    std::vector<Env> left(L+1),right(L+1);left[0]=Env::boundary();right[L]=Env::boundary();su2::Recoupling cg;Timing startup;
    std::unique_ptr<disk_env::Cache<Env>> disk;
    try{
    auto init_start=Clock::now();
    if(base.disk_environments)disk=std::make_unique<disk_env::Cache<Env>>(left,right,base,result.disk_profile);
    for(int i=0;i<p.center;++i){left[i+1]=transfer(s,h,i,left[i],true,env_threads,cg,identities,&startup);if(disk){disk->publish(i+1,true);disk->trim(i+1,-1,true);}}
    for(int i=L-1;i>p.center;--i){right[i]=transfer(s,h,i,right[i+1],false,env_threads,cg,identities,&startup);if(disk){disk->publish(i,false);disk->trim(-1,i,false);}}
    if(disk)startup.environment=elapsed(init_start);
    if(!base.export_mps.empty()&&base.export_sweep==0&&p.completed==0&&p.step==0)save_state(base.export_mps,s);
    std::normal_distribution<Real> noise(0,1/std::sqrt(2.0));bool startup_pending=true;
    for(;p.completed<base.sweeps;){
        auto o=stage(base,p.completed,end);bool one=o.algorithm=="post-expansion";int half=L-(one?0:1),updates=2*half;auto& rec=p.record;rec.index=p.completed+1;
        if(startup_pending){rec.timing.environment+=startup.environment;rec.timing.seconds+=startup.environment;rec.timing.environment_gemms+=startup.environment_gemms;rec.timing.environment_flops+=startup.environment_flops;startup_pending=false;}
        auto sweep_start=Clock::now();Real prior=rec.timing.seconds;bool stop=false;
        while(p.step<updates){
            bool forward=p.step<half;int i=forward?p.step:2*half-1-p.step;int count=one?1:2;
            if(disk)disk->prepare(i,i+count,forward);
            {auto begin=Clock::now();Layout layout(s,h,i,count);auto x=join(s,i,layout,o.threads);
            if(p.completed==0&&o.initial_noise>0){Real a=o.initial_noise/std::sqrt(Real(x.size()));for(auto&v:x)v+=a*Z(noise(p.rng),noise(p.rng));}
            Plan plan(s,h,i,layout,left[i],right[i+count],cg,o.threads,identities,o.path!="B");rec.timing.plan+=elapsed(begin);for(auto&v:plan.outputs)rec.timing.plan_operations+=v.size();
            if(o.memory_profile)memory_profile(s,left,right,layout.size,rec.timing,o.fixed_krylov?o.fixed_krylov:o.krylov);
            auto eig=solve(std::move(x),plan,o,rec.timing);rec.local_energy=eig.energy;rec.residual=std::max(rec.residual,eig.residual);
            if(one){bool endpoint=forward?i==L-1:i==0;
                if(endpoint){normalize(eig.vector);ComplexSiteTensor a;for(auto b:layout.blocks){ZMat m(b.m,b.n);std::copy_n(eig.vector.data()+b.offset,m.data.size(),m.data.data());a.blocks.push_back({b.p,b.l,b.r,std::move(m)});}a.index(layout.d,layout.nl,layout.nr);s.sites[i]=std::move(a);p.center=i;
                    if(!forward){std::vector<Z> y(layout.size);plan.apply(eig.vector,y);rec.energy=real_value(dot(eig.vector,y),"complex final energy");++rec.timing.calls;rec.timing.gemms+=plan.gemms;rec.timing.flops+=plan.flops;rec.timing.executed_flops+=plan.flops;rec.timing.baseline_flops+=plan.flops;}}
                else{
                    Real strength=o.expansion_strength.value_or(o.expansion_alpha)==0?0:o.expansion_strength.value_or(p.completed==0?o.expansion_alpha:(p.discarded>0?p.discarded:o.expansion_alpha));
                    rec.discarded=std::max(rec.discarded,shift_center(s,h,i,layout,eig.vector,forward,forward?left[i]:right[i+1],o,cg,p.rng,strength,rec.timing));p.center=forward?i+1:i-1;
                    if(forward){left[i+1]=transfer(s,h,i,left[i],true,env_threads,cg,identities,&rec.timing);if(o.compact_environments)right[i+1]=Env();}
                    else{right[i]=transfer(s,h,i,right[i+1],false,env_threads,cg,identities,&rec.timing);if(o.compact_environments)left[i]=Env();}
                    if(o.diagnostics)rec.canonical_error=std::max(rec.canonical_error,canonical_error(s.sites[i],s.bonds[forward?i+1:i],forward));
                }
            }else{
                rec.discarded=std::max(rec.discarded,split(s,i,layout,eig.vector,forward,o,rec.timing));p.center=forward?i+1:i;
                if(!forward&&i==0){auto post=join(s,i,layout,o.threads);std::vector<Z> y(layout.size);auto t=Clock::now();plan.apply(post,y);rec.timing.matvec+=elapsed(t);rec.energy=real_value(dot(post,y)/dot(post,post),"complex final energy");++rec.timing.calls;rec.timing.gemms+=plan.gemms;rec.timing.flops+=plan.flops;rec.timing.executed_flops+=plan.flops;rec.timing.baseline_flops+=plan.flops;}
                if(forward){left[i+1]=transfer(s,h,i,left[i],true,env_threads,cg,identities,&rec.timing);if(o.compact_environments)right[i+1]=Env();}
                else{right[i+1]=transfer(s,h,i+1,right[i+2],false,env_threads,cg,identities,&rec.timing);if(o.compact_environments)left[i+1]=Env();}
                if(o.diagnostics)rec.canonical_error=std::max(rec.canonical_error,canonical_error(s.sites[forward?i:i+1],s.bonds[i+1],forward));
            }
            rec.norm_error=std::max(rec.norm_error,std::abs(center_norm(s,p.center)-1));
            if(o.memory_profile){memory_profile(s,left,right,layout.size,rec.timing,o.fixed_krylov?o.fixed_krylov:o.krylov);rec.timing.peak_plan_bytes=std::max(rec.timing.peak_plan_bytes,plan.workspace_bytes());}
            }
            ++p.step;
            if(disk){if(!one||(forward?i<L-1:i>0))disk->publish(one?(forward?i+1:i):i+1,forward);
                if(p.step<updates){bool next_forward=p.step<half;int next=next_forward?p.step:updates-1-p.step;disk->trim(next,next+count,next_forward);}else disk->trim(0,count,true);
                if(o.memory_profile)rec.timing.peak_environment_bytes=std::max(rec.timing.peak_environment_bytes,disk->resident_peak());}
            rec.timing.seconds=prior+elapsed(sweep_start);
            ObserverDecision decision;if(base.complex_observer&&p.step<updates)decision=base.complex_observer({s,rec,i,p.center,forward,false});
            bool timeout=o.time_limit_seconds>0&&elapsed(program_start)>=o.time_limit_seconds;
            if(p.step<updates){if(!checkpoint.empty()&&(decision.checkpoint||decision.stop||timeout||(o.checkpoint_seconds>0&&elapsed(last_checkpoint)>=o.checkpoint_seconds))){save_progress(checkpoint,s,p,hash,o);last_checkpoint=Clock::now();}
                if(decision.stop||timeout){stop=true;break;}}
        }
        if(stop){if(disk)disk->flush();result.stopped=true;break;}
        report_state(s,rec);for(int i=1;i<L;++i)if(s.bonds[i].dimension()==o.cap)++rec.full_bonds;
        if(!std::isfinite(rec.energy))throw std::runtime_error("nonfinite complex sweep energy");
        if(disk){disk->flush();rec.timing.seconds=prior+elapsed(sweep_start);}
        if(end==base.sweeps&&std::abs(rec.energy-p.previous)/L<o.energy_tol&&(o.fixed_krylov||rec.residual<=o.local_tol*4))++p.stable;else p.stable=0;
        p.previous=rec.energy;p.discarded=rec.discarded;++p.completed;p.step=0;p.center=0;result.history.push_back(rec);result.converged=p.stable>=o.stable_sweeps;
        if(o.verbose)std::cerr<<std::setprecision(16)<<"complex "<<o.algorithm<<" sweep="<<p.completed<<" E="<<rec.energy<<" cap="<<rec.states<<" discard="<<rec.discarded<<" seconds="<<rec.timing.seconds<<'\n';
        if(!base.export_mps.empty()&&base.export_sweep==p.completed)save_state(base.export_mps,s);
        ObserverDecision decision;if(base.complex_observer)decision=base.complex_observer({s,rec,0,0,false,true});
        bool timeout=o.time_limit_seconds>0&&elapsed(program_start)>=o.time_limit_seconds;p.record=Sweep{};
        if(!checkpoint.empty()&&(decision.checkpoint||decision.stop||timeout||result.converged||p.completed==base.sweeps||(o.checkpoint_sweeps>0&&p.completed%o.checkpoint_sweeps==0))){save_progress(checkpoint,s,p,hash,o);last_checkpoint=Clock::now();}
        if(decision.stop||timeout){result.stopped=true;break;}if(result.converged)break;
    }
    }catch(const disk_env::Error&){
        if(!checkpoint.empty()){
            auto o=stage(base,p.completed,end);int updates=2*(L-(o.algorithm=="post-expansion"?0:1));
            if(p.step==updates){++p.completed;p.step=p.center=p.stable=0;p.previous=p.record.energy;p.discarded=p.record.discarded;p.record=Sweep{};}
            save_progress(checkpoint,s,p,hash,o);
        }
        throw;
    }
    result.state=std::move(s);result.completed_sweeps=p.completed;result.center=p.center;result.last_completed_energy=p.previous;return result;
}
}
ComplexResult dmrg(const ComplexOpSum& h,Sector sym,const ComplexOptions&o){return run(h,sym,o,nullptr);}
ComplexResult dmrg(const ComplexOpSum& h,ComplexState s,const ComplexOptions&o){auto sym=s.symmetry;return run(h,sym,o,&s);}
