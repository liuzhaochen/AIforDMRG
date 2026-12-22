static Mat electron_raise(const independent_ed::ED& e,int N,int z){
    independent_ed::ED upper(e.L,N,z+2);
    Mat s(int(upper.states.size()),int(e.states.size()));
    for(int j=0;j<int(e.states.size());++j)for(int i=0;i<e.L;++i){
        auto b=e.states[j];Real sign=1;
        if(independent_ed::ED::apply(b,sign,{2*i+1,false})&&independent_ed::ED::apply(b,sign,{2*i,true}))
            s(upper.index.at(b),j)+=sign;
    }
    return s;
}
static std::pair<Real,std::vector<Real>> highest_weight_ground(const Mat& h,const Mat& raise){
    int n=h.rows;
    Mat gram(n,n);
    if(raise.rows)cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,n,n,raise.rows,1,
        raise.data.data(),raise.rows,raise.data.data(),raise.rows,0,gram.data.data(),n);
    std::vector<Real> spectrum(n);
    require(LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','U',n,gram.data.data(),n,spectrum.data())==0,"ED total spin");
    int k=int(std::count_if(spectrum.begin(),spectrum.end(),[](Real x){return std::abs(x)<1e-9;}));
    require(k>0,"empty ED highest-weight space");
    Mat tmp(n,k),projected(k,k);
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,n,k,n,1,h.data.data(),n,gram.data.data(),n,0,tmp.data.data(),n);
    cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,k,k,n,1,gram.data.data(),n,tmp.data.data(),n,0,projected.data.data(),k);
    std::vector<Real> e(k),x(n);
    require(LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','U',k,projected.data.data(),k,e.data())==0,"spin-resolved ED");
    cblas_dgemv(CblasColMajor,CblasNoTrans,n,k,1,gram.data.data(),n,projected.data.data(),1,0,x.data(),1);
    return {e[0],std::move(x)};
}
static Real raised_norm2(const Mat& raise,const std::vector<Real>& x){
    Real total=0;
    for(int i=0;i<raise.rows;++i){
        Real v=0;for(int j=0;j<raise.cols;++j)v+=raise(i,j)*x[j];
        total+=v*v;
    }
    return total;
}
static void check_su2_electron(const std::string& name,const OpSum& h,independent_ed::ED& e,int N,int twoS,const Options& options){
    auto raise=electron_raise(e,N,twoS);
    auto exact=highest_weight_ground(e.H,raise);
    auto r=dmrg(h,ChargeSpinSU2{N,twoS},options);
    auto x=amplitudes(r.state,e);
    Real spin=0.25*twoS*(twoS+2),n=scalar_dot(x,x),s2=spin+raised_norm2(raise,x)/n,
        error=std::abs(r.energy()-exact.first),matrix=max_matrix_error(r.state.H,e),actual=expectation(e.H,x)/n;
    Real canon=0,residual=0;
    for(auto& sw:r.history){
        canon=std::max(canon,sw.canonical_error);residual=std::max(residual,sw.residual);
        require(sw.states<=options.cap&&sw.norm_error<1e-10,name+" reduced cap or norm");
        require(sw.full_dimension>=sw.states,name+" full bond dimension");
    }
    Real obs=observable_error(e,x,exact.second),low_norm=0,low_energy=0;
    if(twoS!=0){
        independent_ed::ED low(e.L,N,-twoS);
        // H is spin scalar; reverse projection has the same spectrum.
        // Recreate its independent matrix from the highest component via
        // occupation spin reversal, including the double-occupancy phase.
        for(int i=0;i<e.H.rows;++i)for(int j=0;j<e.H.rows;++j){
            auto swap=[&](uint64_t b){return ((b&0x5555555555555555ULL)<<1)|((b&0xaaaaaaaaaaaaaaaaULL)>>1);};
            auto phase=[&](uint64_t b){int count=0;for(int k=0;k<e.L;++k)count+=independent_ed::ED::dbl(b,k);return count&1?-1:1;};
            low.H(low.index.at(swap(e.states[i])),low.index.at(swap(e.states[j])))=phase(e.states[i])*phase(e.states[j])*e.H(i,j);
        }
        std::vector<Real> y(low.H.rows);
        for(int j=0;j<low.H.rows;++j)y[j]=r.state.amplitude(low.config(j),-twoS);
        low_norm=scalar_dot(y,y);low_energy=expectation(low.H,y)/low_norm;
        require(std::abs(low_norm-1)<1e-10&&std::abs(low_energy-r.energy())<1e-10,name+" lower magnetic component");
    }
    std::cout<<"{\"test\":\""<<name<<"\",\"ed\":"<<exact.first<<",\"dmrg\":"<<r.energy()
        <<",\"energy_error\":"<<error<<",\"matrix_error\":"<<matrix<<",\"observable_error\":"<<obs
        <<",\"norm\":"<<n<<",\"actual_energy\":"<<actual<<",\"S2\":"<<s2<<",\"expected_S2\":"<<spin
        <<",\"lower_norm\":"<<low_norm<<",\"lower_energy\":"<<low_energy<<",\"canonical_error\":"<<canon
        <<",\"max_local_residual\":"<<residual<<",\"multiplets\":"<<r.history.back().center_states
        <<",\"full_dimension\":"<<r.history.back().center_full_dimension<<",\"converged\":"<<(r.converged?"true":"false")<<"}\n"<<std::flush;
    require(error<1e-10&&matrix<2e-11&&std::abs(n-1)<1e-10&&std::abs(s2-spin)<1e-10&&
        std::abs(actual-r.energy())<1e-10&&canon<1e-10&&residual<2e-10&&obs<1e-7&&r.converged,name+" SU(2) mismatch");
}
static void check_su2(const Options& input,const std::filesystem::path& dir){
    Options o=input;o.cap=128;o.sweeps=9;o.fixed_krylov=0;o.local_tol=2e-12;
    auto electron=[&](std::string name,int length,int width,bool periodic,int N,int twoS,bool extended){
        int L=length*width;auto bonds=cylinder_bonds(length,width,periodic);
        std::vector<Real> u(L,8),mu(L,0);
        if(extended){
            for(size_t j=0;j<bonds.size();++j){bonds[j].t=0.75+0.07*j;bonds[j].V=0.23+0.03*j;}
            for(int j=0;j<L;++j){u[j]=6.2+0.11*j;mu[j]=-0.08*j;}
        }
        auto h=hubbard(L,bonds,u,mu);
        independent_ed::ED e(L,N,twoS);e.hubbard(bonds,u,mu);
        if(extended&&L>=4){
            for(auto spin:{Up,Down}){
                h.add(0.13,cdag(0,spin),c(L-1,spin),n(1));
                h.add(0.13,n(1),cdag(L-1,spin),c(0,spin));
                e.add(0.13,{{int(spin),true},{2*(L-1)+int(spin),false}},1);
                e.add(0.13,{{2*(L-1)+int(spin),true},{int(spin),false}},1);
            }
            Mat density(4,4);density(1,1)=density(2,2)=1;density(3,3)=2;
            h.add(0.19,local_matrix(2,density,false,"registered_density"));
            for(int j=0;j<e.H.rows;++j)e.H(j,j)+=0.19*independent_ed::ED::occ(e.states[j],2);
            int last=L-1;
            h.add(0.07,cdag(0,Up),cdag(0,Down),c(last,Down),c(last,Up));
            h.add(0.07,cdag(last,Up),cdag(last,Down),c(0,Down),c(0,Up));
            e.add(0.07,{{0,true},{1,true},{2*last+1,false},{2*last,false}});
            e.add(0.07,{{2*last,true},{2*last+1,true},{1,false},{0,false}});
        }
        check_su2_electron(name,h,e,N,twoS,o);
    };
    electron("su2_dimer_singlet",2,1,false,2,0,false);
    electron("su2_dimer_triplet",2,1,false,2,2,false);
    electron("su2_chain6_singlet",6,1,false,6,0,false);
    electron("su2_chain6_triplet",6,1,false,6,2,false);
    electron("su2_rectangle",2,3,false,6,0,false);
    electron("su2_doped_odd",6,1,false,5,1,false);
    electron("su2_periodic_extended",2,3,true,6,0,true);
    electron("su2_heldout_extended",2,3,false,4,0,true);
    // Compare the full spin-half model, including a product of two spin
    // scalar exchanges, independently in the binary occupation basis.
    for(int twoS:{0,2,1}){
        int L=twoS==1?5:6;
        OpSum h(spin_half_sites(L));
        auto add=[&](int a,int b,Real w){
            h.add(w,Sz(a),Sz(b));h.add(0.5*w,Sp(a),Sm(b));h.add(0.5*w,Sm(a),Sp(b));
        };
        for(int i=0;i<L-1;++i)add(i,i+1,1+0.03*i);
        for(int i=0;i<L-2;++i)add(i,i+2,0.41);
        std::array<std::pair<Real,std::vector<LocalOp>>,3> a{{
            {1,{Sz(0),Sz(1)}},{0.5,{Sp(0),Sm(1)}},{0.5,{Sm(0),Sp(1)}}}};
        std::array<std::pair<Real,std::vector<LocalOp>>,3> b{{
            {1,{Sz(2),Sz(4)}},{0.5,{Sp(2),Sm(4)}},{0.5,{Sm(2),Sp(4)}}}};
        for(auto&[w,x]:a)for(auto&[v,y]:b){auto ops=x;ops.insert(ops.end(),y.begin(),y.end());h.add_product(0.23*w*v,ops);}
        auto basis=[&](int z){
            std::vector<unsigned> res;
            for(unsigned x=0;x<(1u<<L);++x)if(L-2*__builtin_popcount(x)==z)res.push_back(x);
            return res;
        };
        auto states=basis(twoS),upper=basis(twoS+2);
        std::map<unsigned,int> index,upindex;
        for(int j=0;j<int(states.size());++j)index[states[j]]=j;
        for(int j=0;j<int(upper.size());++j)upindex[upper[j]]=j;
        Mat m(int(states.size()),int(states.size())),raise(int(upper.size()),int(states.size()));
        auto exchange=[](unsigned x,int a,int b){
            bool same=((x>>a)&1)==((x>>b)&1);
            std::vector<std::pair<unsigned,Real>> r{{x,same?0.25:-0.25}};
            if(!same)r.emplace_back(x^(1u<<a)^(1u<<b),0.5);
            return r;
        };
        std::vector<std::vector<int>> configs;
        for(int j=0;j<int(states.size());++j){
            unsigned x=states[j];std::vector<int> cfg(L);
            for(int i=0;i<L;++i){
                cfg[i]=(x>>i)&1;
                if(cfg[i])raise(upindex.at(x^(1u<<i)),j)=1;
            }
            configs.push_back(cfg);
            for(int i=0;i<L-1;++i)for(auto[y,w]:exchange(x,i,i+1))m(index.at(y),j)+=(1+0.03*i)*w;
            for(int i=0;i<L-2;++i)for(auto[y,w]:exchange(x,i,i+2))m(index.at(y),j)+=0.41*w;
            for(auto[y,w]:exchange(x,0,1))for(auto[z,v]:exchange(y,2,4))m(index.at(z),j)+=0.23*w*v;
        }
        auto exact=highest_weight_ground(m,raise);
        auto r=dmrg(h,SpinSU2{twoS},o);
        std::vector<Real> x;for(auto& cfg:configs)x.push_back(r.state.amplitude(cfg));
        Real norm=scalar_dot(x,x),s2=twoS*(twoS+2)*0.25+raised_norm2(raise,x)/norm;
        Real err=std::abs(r.energy()-exact.first),materr=0;
        for(int j=0;j<m.cols;++j)for(int i=0;i<m.rows;++i)
            materr=std::max(materr,std::abs(m(i,j)-r.state.H.matrix_element(configs[i],configs[j])));
        std::cout<<"{\"test\":\"su2_spin_j1j2_four_spin\",\"twoS\":"<<twoS<<",\"energy_error\":"<<err
            <<",\"matrix_error\":"<<materr<<",\"S2\":"<<s2<<",\"norm\":"<<norm<<",\"energy\":"<<r.energy()<<"}\n"<<std::flush;
        require(err<1e-10&&materr<2e-12&&std::abs(norm-1)<1e-10&&
            std::abs(s2-twoS*(twoS+2)*0.25)<1e-10&&std::abs(expectation(m,x)/norm-r.energy())<1e-10&&r.converged,"spin SU(2) J1J2/four-spin");
    }
    {
        std::vector<Bond> bonds{{0,1,1,0}};std::vector<Real> u(2,8),mu(2,0);
        auto h=hubbard(2,bonds,u,mu);
        independent_ed::ED e(2,2,0);e.hubbard(bonds,u,mu);
        auto g=e.ground();
        Real weight=0;
        for(int j=0;j<e.H.rows;++j)if(independent_ed::ED::occ(e.states[j],0)==1)weight+=g.second[j]*g.second[j];
        auto opt=o;opt.cap=1;opt.export_mps=(dir/"su2-truncated.mps").string();opt.export_sweep=1;
        auto r=dmrg(h,ChargeSpinSU2{2,0},opt);
        auto x=amplitudes(r.state,e);
        auto& b=r.state.bonds[1];
        Real error=std::abs(r.history.back().discarded-(1-weight));
        require(b.dimension()==1&&b.full_dimension(Mode::ChargeSpinSU2)==2&&b.labels[0]==Q{1,1},"complete spin doublet retained");
        require(error<1e-10&&std::abs(expectation(e.H,x)/scalar_dot(x,x)-r.energy())<1e-10,"SU(2) discarded weight");
        opt.import_mps=opt.export_mps;opt.export_mps.clear();opt.initial_noise=0;
        auto imported=dmrg(h,ChargeSpinSU2{2,0},opt);
        require(std::abs(imported.energy()-r.energy())<1e-10,"SU(2) checkpoint");
        std::cout<<"{\"test\":\"su2_whole_multiplet_truncation_checkpoint\",\"expected_discarded\":"<<1-weight
            <<",\"discarded\":"<<r.history.back().discarded<<",\"error\":"<<error<<",\"multiplets\":1,\"full_dimension\":2}\n";
    }
    {
        auto bonds=cylinder_bonds(4,1,false);std::vector<Real> u(4,8),mu(4,0);
        auto h=hubbard(4,bonds,u,mu);
        auto opt=o;opt.export_expanded_mps=(dir/"su2-expanded.mps").string();
        auto reduced=dmrg(h,ChargeSpinSU2{4,0},opt);
        opt.export_expanded_mps.clear();opt.import_mps=(dir/"su2-expanded.mps").string();
        opt.initial_noise=0;opt.fixed_krylov=5;opt.sweeps=1;
        auto expanded=dmrg(h,ChargeSz{4,0},opt);
        independent_ed::ED e(4,4,0);e.hubbard(bonds,u,mu);
        Real error=std::abs(reduced.energy()-expanded.energy());
        auto a=amplitudes(reduced.state,e),b=amplitudes(expanded.state,e);
        require(error<1e-10&&std::abs(std::abs(scalar_dot(a,b))-1)<1e-10,"expanded singlet checkpoint");
        std::cout<<"{\"test\":\"su2_expanded_abelian_checkpoint\",\"energy_error\":"<<error
            <<",\"overlap\":"<<std::abs(scalar_dot(a,b))<<"}\n";
    }
    {
        OpSum h(spin_half_sites(4));
        for(int i=0;i<3;++i){h.add(-1.0,Sz(i),Sz(i+1));h.add(-0.5,Sp(i),Sm(i+1));h.add(-0.5,Sm(i),Sp(i+1));}
        auto fixed=dmrg(h,SpinSz{0},o);
        Real minimum=std::numeric_limits<Real>::infinity(),singlet=0;
        for(int j:{0,2,4}){
            auto r=dmrg(h,SpinSU2{j},o);minimum=std::min(minimum,r.energy());
            if(j==0)singlet=r.energy();
        }
        require(std::abs(fixed.energy()-minimum)<1e-10&&std::abs(minimum+0.75)<1e-10&&singlet>minimum+0.1,"fixed Sz need not select the singlet");
        std::cout<<"{\"test\":\"su2_fixed_sz_minimum_over_spin\",\"fixed_sz\":"<<fixed.energy()
            <<",\"minimum\":"<<minimum<<",\"singlet\":"<<singlet<<"}\n";
    }
    {
        auto rejected=[](const OpSum& h,Sector sym){
            try{compile(h,sym);}catch(const std::invalid_argument&){return true;}return false;
        };
        OpSum spin(spin_half_sites(4));spin.add(1.0,Sz(0));spin.add(-0.2,Sz(2));
        require(rejected(spin,sector(SpinSU2{0})),"SU(2) accepted longitudinal field");
        OpSum electron(electron_sites(2));electron.add(1.0,nup(0));electron.add(0.5,ndn(0));
        require(rejected(electron,sector(ChargeSpinSU2{2,0})),"SU(2) accepted spin-asymmetric density");
        require(rejected(electron,sector(ChargeSpinSU2{1,0})),"invalid target parity");
        std::cout<<"{\"test\":\"su2_rejected_nonscalar_and_invalid_targets\",\"passed\":true}\n";
    }
}
