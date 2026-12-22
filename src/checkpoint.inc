// Restart records are distinct from the MPS interchange format. The MPS is
// stored in its current gauge; projected operators are rebuilt on demand.
struct RestartProgress {
    int completed=0, step=0, center=0, stable=0;
    Real previous_energy=std::numeric_limits<Real>::infinity(),previous_discard=0;
    Sweep partial{};
    std::mt19937_64 rng,noise_rng;
    std::normal_distribution<Real> noise;
    explicit RestartProgress(uint64_t seed):rng(seed^0xb43b941aef47ULL),noise_rng(seed^0x9e3779b97f4a7c15ULL){}
};

static Options stage_options(const Options&base,int completed,int&end){
    Options o=base;end=base.sweeps;
    if(base.schedule.empty())return o;
    int until=0;
    for(size_t j=0;j<base.schedule.size();++j){
        const auto&stage=base.schedule[j];until+=stage.sweeps;
        if(completed>=until&&j+1<base.schedule.size())continue;
        end=until;
        if(stage.cap)o.cap=*stage.cap;
        if(stage.krylov)o.krylov=*stage.krylov;
        if(stage.fixed_krylov)o.fixed_krylov=*stage.fixed_krylov;
        if(stage.cutoff)o.truncation_cutoff=*stage.cutoff;
        if(stage.local_tol)o.local_tol=*stage.local_tol;
        if(stage.expansion_fraction)o.expansion_fraction=*stage.expansion_fraction;
        if(stage.expansion_alpha){o.expansion_alpha=*stage.expansion_alpha;o.expansion_strength=*stage.expansion_alpha;}
        if(!stage.algorithm.empty())o.algorithm=stage.algorithm;
        break;
    }
    return o;
}
static int apply_sweep_stage(Options&active,const Options&base,int sweep){
    if(base.schedule.empty())return base.sweeps;
    int end;auto o=stage_options(base,sweep,end);
    active.cap=o.cap;active.krylov=o.krylov;active.fixed_krylov=o.fixed_krylov;
    active.truncation_cutoff=o.truncation_cutoff;active.local_tol=o.local_tol;
    active.expansion_fraction=o.expansion_fraction;active.expansion_alpha=o.expansion_alpha;active.expansion_strength=o.expansion_strength;
    return end;
}

static uint64_t model_fingerprint(const OpSum&model,Sector sym){
    uint64_t hash=14695981039346656037ULL;
    auto add=[&](auto value){
        const auto* p=reinterpret_cast<const unsigned char*>(&value);
        for(size_t i=0;i<sizeof(value);++i){hash^=p[i];hash*=1099511628211ULL;}
    };
    add(int(model.sites.kind));add(model.sites.count);add(int(sym.mode));add(sym.target.n);add(sym.target.z);
    add(uint64_t(model.terms.size()));
    for(const auto& term:model.terms){
        add(term.weight);add(uint64_t(term.ops.size()));
        for(const auto& op:term.ops){
            add(op.site);add(int(op.code));add(int(op.spin));add(uint8_t(op.odd));
            add(op.matrix.rows);add(op.matrix.cols);
            for(Real v:op.matrix.data)add(v);
        }
    }
    return hash;
}
static void write_random(std::ofstream&out,const RestartProgress&p){
    std::ostringstream stream;
    stream<<p.rng<<' '<<p.noise_rng<<' '<<p.noise;
    auto text=stream.str();put(out,uint64_t(text.size()));out.write(text.data(),std::streamsize(text.size()));
}
static void read_random(std::ifstream&in,RestartProgress&p){
    auto size=get<uint64_t>(in);
    if(size>65536)throw std::runtime_error("invalid checkpoint random state");
    std::string text(size,'\0');in.read(text.data(),std::streamsize(size));
    std::istringstream stream(text);
    if(!in||!(stream>>p.rng>>p.noise_rng>>p.noise))throw std::runtime_error("invalid checkpoint random state");
}
static constexpr uint64_t restart_magic=0x3154524d44464941ULL;
static uint32_t restart_algorithm(const Options&o){return o.algorithm=="post-expansion"?1:0;}
static uint64_t scheduled_controls(const Options&o){
    if(o.schedule.empty())return 0;
    uint64_t hash=14695981039346656037ULL;
    auto add=[&](auto v){auto p=reinterpret_cast<const unsigned char*>(&v);for(size_t i=0;i<sizeof(v);++i){hash^=p[i];hash*=1099511628211ULL;}};
    add(restart_algorithm(o));add(o.cap);add(o.krylov);add(o.fixed_krylov);add(o.max_matvec);add(o.local_tol);
    add(o.truncation_cutoff);add(o.expansion_fraction);add(o.expansion_alpha);add(o.expansion_cutoff);add(o.expansion_strength.value_or(-1));
    add(o.initial_noise);for(char c:o.fixed_solver)add(c);
    return hash;
}
static int restart_center(int sites,int step,bool one_site){
    int half=one_site?sites:sites-1;
    if(step==0)return 0;
    if(step<=half)return std::min(step,sites-1);
    return std::max(0,one_site?2*sites-1-step:2*(sites-1)-step);
}
static void write_restart(const std::string&path,const State&s,const Options&o,uint64_t fingerprint,const RestartProgress&p){
    static_assert(std::is_trivially_copyable_v<Sweep>);
    const auto temp=path+".tmp."+std::to_string(getpid());
    try{
        std::ofstream out(temp,std::ios::binary);
        if(!out)throw std::runtime_error("cannot write restart checkpoint: "+temp);
        int maxdim=0;for(auto& b:s.bonds)maxdim=std::max(maxdim,b.dimension());
        uint32_t version=o.schedule.empty()&&maxdim<=o.cap?1:2;
        put(out,restart_magic);put(out,version);put(out,uint32_t(sizeof(Sweep)));
        put(out,fingerprint);put(out,restart_algorithm(o));put(out,int32_t(o.cap));
        if(version==2){put(out,int32_t(maxdim));put(out,scheduled_controls(o));}
        put(out,int32_t(p.completed));put(out,int32_t(p.step));put(out,int32_t(p.center));put(out,int32_t(p.stable));
        put(out,p.previous_energy);put(out,p.previous_discard);put(out,p.partial);
        write_random(out,p);write_mps(out,s);
        out.close();if(!out)throw std::runtime_error("failed restart checkpoint write: "+temp);
        int fd=open(temp.c_str(),O_RDONLY);
        if(fd<0)throw std::runtime_error("cannot open restart checkpoint for sync");
        int sync_status=fsync(fd);close(fd);
        if(sync_status!=0)throw std::runtime_error("cannot sync restart checkpoint");
        std::filesystem::rename(temp,path);
    }catch(...){std::error_code error;std::filesystem::remove(temp,error);throw;}
}
static State read_restart(Compiled h,const Options&o,uint64_t fingerprint,RestartProgress&p,Real&canonical){
    std::ifstream in(o.resume,std::ios::binary);
    if(!in)throw std::runtime_error("cannot open restart checkpoint: "+o.resume);
    if(get<uint64_t>(in)!=restart_magic)throw std::runtime_error("unsupported restart checkpoint version");
    uint32_t version=get<uint32_t>(in);
    if((version!=1&&version!=2)||get<uint32_t>(in)!=sizeof(Sweep))
        throw std::runtime_error("unsupported restart checkpoint version");
    if(get<uint64_t>(in)!=fingerprint)throw std::runtime_error("restart Hamiltonian or symmetry mismatch");
    auto saved_algorithm=get<uint32_t>(in);
    int saved_cap=get<int32_t>(in);
    int saved_dimension=version==2?get<int32_t>(in):saved_cap;
    uint64_t controls=version==2?get<uint64_t>(in):0;
    p.completed=get<int32_t>(in);p.step=get<int32_t>(in);p.center=get<int32_t>(in);p.stable=get<int32_t>(in);
    p.previous_energy=get<Real>(in);p.previous_discard=get<Real>(in);p.partial=get<Sweep>(in);
    int end;auto active=stage_options(o,p.completed,end);
    if(saved_cap<1||saved_dimension<1||saved_algorithm>1||(p.step&&(saved_algorithm!=restart_algorithm(active)||(controls&&controls!=scheduled_controls(active)))))throw std::runtime_error("restart sweep controls mismatch");
    int sites=h.sites.count;bool one_site=active.algorithm=="post-expansion";
    int updates=2*(one_site?sites:sites-1);
    if(p.completed<0||p.completed>o.sweeps||p.step<0||p.step>=updates||p.stable<0||
       (p.step&&p.completed>=o.sweeps)||p.center!=restart_center(sites,p.step,one_site)||
       (p.step&&(saved_cap!=active.cap||p.partial.index!=p.completed+1))||
       (p.completed&&!std::isfinite(p.previous_energy))||!std::isfinite(p.previous_discard)||p.previous_discard<0)
        throw std::runtime_error("invalid restart progress or changed cap within sweep");
    if(!p.step){
        p.partial=Sweep{};int boundary=0;bool new_stage=false;
        for(const auto&stage:o.schedule){boundary+=stage.sweeps;if(boundary==p.completed&&boundary<o.sweeps)new_stage=true;}
        if(saved_cap!=active.cap||saved_algorithm!=restart_algorithm(active)||end<o.sweeps||new_stage||
           (controls&&controls!=scheduled_controls(active)))p.stable=0;
    }
    read_random(in,p);
    return read_mps(in,std::move(h),std::max(saved_dimension,active.cap),p.center,canonical);
}

struct CheckpointControl {
    const Options& options;
    uint64_t fingerprint;
    Clock::time_point started=Clock::now(),last_save=started;
    bool active()const{return !options.checkpoint.empty()||options.observer||options.time_limit_seconds>0;}
    bool event(const State&s,const Sweep&record,const RestartProgress&p,int site,bool forward,bool complete){
        if(!active())return false;
        ObserverDecision decision;
        if(options.observer)decision=options.observer({s,record,site,p.center,forward,complete});
        bool stop=decision.stop||(options.time_limit_seconds>0&&elapsed(started)>=options.time_limit_seconds);
        bool periodic=options.checkpoint_seconds>0&&elapsed(last_save)>=options.checkpoint_seconds;
        bool sweep_save=complete&&options.checkpoint_sweeps>0&&p.completed%options.checkpoint_sweeps==0;
        bool finished=complete&&(p.completed>=options.sweeps||p.stable>=options.stable_sweeps);
        if(decision.checkpoint&&options.checkpoint.empty())throw std::invalid_argument("observer checkpoint requested without checkpoint path");
        if(!options.checkpoint.empty()&&(decision.checkpoint||stop||periodic||sweep_save||finished)){
            write_restart(options.checkpoint,s,options,fingerprint,p);
            last_save=Clock::now();
            if(options.verbose)std::cerr<<"checkpoint="<<options.checkpoint<<" completed_sweeps="<<p.completed
                <<" next_update="<<p.step<<" center="<<p.center<<'\n'<<std::flush;
        }
        return stop&&!finished;
    }
};

static void update_restart_result(Result&result,const RestartProgress&p){
    result.completed_sweeps=p.completed;result.center=p.center;
    if(p.completed)result.last_completed_energy=p.previous_energy;
}
