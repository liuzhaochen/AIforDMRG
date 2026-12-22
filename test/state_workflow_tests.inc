static void check_state_workflow(int threads,const std::filesystem::path&dir){
    const int L=6;std::vector<Real> u(L,5),mu(L,0);auto H=hubbard(L,cylinder_bonds(L,1,false),u,mu);
    Real error=0;
    for(auto sym:{sector(ChargeSz{6,0}),sector(Charge{6}),sector(ChargeSpinSU2{6,0})}){
        bool reduced=reduced_spin(sym.mode);std::vector<int> config(L,1);if(!reduced)for(int i=1;i<L;i+=2)config[i]=2;
        auto start=product_mps(H.sites,sym,config);require(std::abs(overlap(start,start,threads)-1)<1e-13,"product MPS norm");
        auto random=random_mps(H.sites,sym,4,123);require(std::abs(overlap(random,random,threads)-1)<1e-13,"random MPS norm");
        for(auto&b:random.sites[0].blocks)for(auto&v:b.a.data)v*=2;
        normalize_mps(random,{threads,0});require(std::abs(overlap(random,random,threads)-1)<1e-13,"MPS normalization");
        Options o;o.threads=threads;o.stable_sweeps=10;o.initial_noise=0;
        o.schedule={{1,4,{},3,0,{}, {}, {},"two-site"},{2,8,{},5,0,{},.125,.02,"post-expansion"},{1,3,{},3,0,{}, {}, {},"two-site"}};
        auto reference=dmrg(H,start,o);require(reference.completed_sweeps==4&&reference.history.size()==4,"scheduled sweep count");
        for(int j=0;j<4;++j){int cap=j==0?4:j==3?3:8;require(reference.history[j].index==j+1&&reference.history[j].states<=cap,"scheduled cap and numbering");
            if(j==1||j==2)require(reference.history[j].timing.expansion_updates>0,"scheduled one-site algorithm");}
        auto name=std::to_string(int(sym.mode));auto file=dir/("state-api-"+name+".mps");save_state(file,reference.state);auto loaded=load_state(file);
        error=std::max(error,std::abs(overlap(loaded,reference.state,threads)-1));
        auto changed=H;changed.add(.1,n(0));Options warm;warm.cap=8;warm.sweeps=1;warm.fixed_krylov=5;warm.threads=threads;
        auto reused=dmrg(changed,std::move(loaded),warm);require(reused.completed_sweeps==1,"warm state reuse");
        o.checkpoint=(dir/("schedule-"+name+".restart")).string();o.observer=[](const ObserverEvent&e){return ObserverDecision{false,e.sweep_complete&&e.sweep.index==1};};
        auto stopped=dmrg(H,start,o);require(stopped.stopped&&stopped.completed_sweeps==1,"schedule boundary stop");
        o.resume=o.checkpoint;o.observer=[&](const ObserverEvent&e){if(e.sweep.index==2&&!e.sweep_complete&&e.site==2&&e.forward){
                auto a=expectation(e.state,H,{threads,e.center}),b=expectation(e.state,H,{threads,-1});
                error=std::max(error,std::abs(a-b));return ObserverDecision{false,true};}return ObserverDecision{};};
        auto middle=dmrg(H,sym,o);require(middle.stopped&&middle.completed_sweeps==1&&middle.center>0,"schedule mid-sweep stop");
        auto invalid=o;invalid.schedule[1].fixed_krylov=3;bool rejected=false;try{dmrg(H,sym,invalid);}catch(const std::runtime_error&){rejected=true;}
        require(rejected,"changed scheduled Krylov controls accepted mid-sweep");
        o.observer=[](const ObserverEvent&e){return ObserverDecision{false,e.sweep.index==4&&!e.sweep_complete&&e.site==0&&e.forward};};
        auto decreasing=dmrg(H,sym,o);require(decreasing.stopped&&decreasing.completed_sweeps==3,"resume with decreasing cap");
        o.observer={};auto resumed=dmrg(H,sym,o);require(resumed.completed_sweeps==4&&!resumed.stopped,"scheduled restart completion");
        error=std::max({error,std::abs(resumed.energy()-reference.energy()),std::abs(std::abs(overlap(resumed.state,reference.state,threads))-1)});
        require(resumed.history.back().timing.calls==reference.history.back().timing.calls,"scheduled resume work amount");
    }
    for(auto sym:{sector(SpinSz{0}),sector(SpinSU2{0})}){
        std::vector<int> p=reduced_spin(sym.mode)?std::vector<int>(4):std::vector<int>{0,1,0,1};
        auto s=product_mps(spin_half_sites(4),sym,p);auto file=dir/("state-api-spin-"+std::to_string(int(sym.mode))+".mps");
        save_state(file,s);auto loaded=load_state(file);error=std::max(error,std::abs(overlap(s,loaded,threads)-1));
    }
    {
        OpSum H(spin_half_sites(2));H.add(1,Sz(0),Sz(1));H.add(.5,Sp(0),Sm(1));H.add(.5,Sm(0),Sp(1));
        Options o;o.cap=2;o.sweeps=1;o.threads=threads;o.truncation_cutoff=.51;
        auto result=dmrg(H,SpinSz{0},o);require(result.state.bonds[1].dimension()==1&&std::abs(result.history.back().discarded-.5)<1e-10,"discarded-weight cutoff");
        Options restart;restart.threads=threads;restart.stable_sweeps=1;restart.initial_noise=0;
        restart.schedule={{4,2,{},3}};restart.checkpoint=(dir/"converged-stage.restart").string();
        auto converged=dmrg(H,SpinSz{0},restart);require(converged.converged,"early convergence in final stage");
        restart.schedule={{converged.completed_sweeps,2,{},3},{1,2,{},5}};restart.resume=restart.checkpoint;
        auto continued=dmrg(H,SpinSz{0},restart);require(continued.completed_sweeps==converged.completed_sweeps+1,"continuation after converged stage");
    }
    {
        Options o;o.threads=threads;o.cap=8;o.sweeps=3;o.fixed_krylov=5;o.stable_sweeps=10;
        auto reference=dmrg(H,ChargeSpinSU2{6,0},o);
        o.schedule={{1},{1},{1}};auto staged=dmrg(H,ChargeSpinSU2{6,0},o);
        error=std::max(error,std::abs(reference.energy()-staged.energy()));
        require(reference.history.size()==staged.history.size()&&reference.history.back().timing.calls==staged.history.back().timing.calls,"same-algorithm schedule continuity");
    }
    require(error<2e-9,"native state/schedule workflow reference mismatch: "+std::to_string(error));
    std::cout<<"{\"test\":\"state_and_schedule_workflow\",\"max_error\":"<<error<<"}\n";
}
