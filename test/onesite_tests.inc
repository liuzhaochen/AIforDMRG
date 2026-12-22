static void check_post_expansion(const Options& input){
    Options o=input;o.algorithm="post-expansion";o.su2_fusion="left";o.cap=64;o.sweeps=14;
    o.fixed_krylov=0;o.initial_noise=0;o.verify_expansion=true;o.verify_environment=true;o.diagnostics=true;
    o.one_site_half="all";
    o.half_environment="global";
    o.expansion_alpha=0.02;o.expansion_fraction=0.1;o.expansion_cutoff=1e-12;
    int L=4;auto bonds=cylinder_bonds(L,1,false);bonds.push_back({0,3,0.6,0.0});
    std::vector<Real> u(L,5.0),mu(L,0);auto h=hubbard(L,bonds,u,mu);
    independent_ed::ED e(L,4,0);e.hubbard(bonds,u,mu);
    check_case("post_expansion_charge_sz",h,e,sector(ChargeSz{4,0}),o);
    independent_ed::ED all(L,4,0,false);all.hubbard(bonds,u,mu);
    check_case("post_expansion_charge",h,all,sector(Charge{4}),o);
    check_su2_electron("post_expansion_su2_singlet",h,e,4,0,o);
    independent_ed::ED odd(L,3,1);odd.hubbard(bonds,u,mu);
    check_su2_electron("post_expansion_su2_doublet",h,odd,3,1,o);
    check_spin(o,"post_expansion_spin_u1");
    {
        OpSum spin(spin_half_sites(4));
        for(int i=0;i<3;++i){spin.add(1.0,Sz(i),Sz(i+1));spin.add(0.5,Sp(i),Sm(i+1));spin.add(0.5,Sm(i),Sp(i+1));}
        auto r=dmrg(spin,SpinSU2{0},o);Real exact=-(3+2*std::sqrt(3.0))/4;
        Real n2=0;
        for(int b=0;b<16;++b){std::vector<int>x(4);for(int i=0;i<4;++i)x[i]=(b>>i)&1;Real v=r.state.amplitude(x);n2+=v*v;}
        require(std::abs(r.energy()-exact)<1e-10&&std::abs(n2-1)<1e-10,"post-expansion spin SU2 ED");
        std::cout<<"{\"test\":\"post_expansion_spin_su2\",\"energy\":"<<r.energy()<<",\"ed\":"<<exact<<",\"norm\":"<<n2<<"}\n";
    }
    for(auto sym:{sector(ChargeSz{4,0}),sector(ChargeSpinSU2{4,0})}){
        auto opt=o;opt.cap=6;opt.sweeps=4;opt.fixed_krylov=5;opt.stable_sweeps=5;
        opt.expansion_sampling="legacy";opt.expansion_qr_method="incremental";opt.expansion_random="scalar";
        auto r=dmrg(h,sym,opt);auto a=amplitudes(r.state,e);double n2=scalar_dot(a,a),actual=expectation(e.H,a)/n2;
        uint64_t added=0,updates=0,incremental=0,fallback=0;Real error=0;
        for(auto& sw:r.history){
            added+=sw.timing.expansion_added;updates+=sw.timing.expansion_updates;error=std::max(error,sw.timing.expansion_error);
            incremental+=sw.timing.expansion_incremental_groups;fallback+=sw.timing.expansion_qr_fallback_groups;
            require(sw.states<=opt.cap&&sw.norm_error<1e-10&&sw.canonical_error<1e-10&&sw.timing.calls<=uint64_t(2*L*opt.fixed_krylov+1),"post-expansion cap, norm, canonicality or matvec budget");
            require(sw.timing.half_environment_updates==uint64_t(2*(L-1))&&sw.timing.half_plan_error<2e-11,"shared one-site half contractions");
        }
        require(added>0&&updates>0&&error<2e-10,"post-expansion actual new directions");
        require(std::abs(actual-r.energy())<1e-10&&std::abs(n2-1)<1e-10,"post-expansion truncated physical energy");
        std::cout<<"{\"test\":\"post_expansion_truncated_state\",\"reduced\":"<<reduced_spin(sym.mode)<<",\"added\":"<<added<<",\"updates\":"<<updates<<",\"incremental_groups\":"<<incremental<<",\"qr_fallback_groups\":"<<fallback<<",\"expansion_error\":"<<error<<",\"actual_energy\":"<<actual<<",\"energy\":"<<r.energy()<<"}\n";
        opt.expansion_qr_method="full";auto reference=dmrg(h,sym,opt);auto b=amplitudes(reference.state,e);
        Real bnorm=scalar_dot(b,b);
        require(std::abs(bnorm-1)<1e-10&&std::abs(expectation(e.H,b)/bnorm-reference.energy())<1e-10,"full post-expansion QR physical energy");
        for(auto&sw:reference.history)require(sw.canonical_error<1e-10&&sw.norm_error<1e-10&&sw.timing.expansion_error<2e-10&&sw.timing.expansion_incremental_groups==0,"full post-expansion QR state checks");
        opt.expansion_qr_method="incremental";opt.svd="gram-all";auto gram=dmrg(h,sym,opt);auto c=amplitudes(gram.state,e);
        Real cnorm=scalar_dot(c,c);uint64_t gram_groups=0;
        require(std::abs(cnorm-1)<1e-10&&std::abs(expectation(e.H,c)/cnorm-gram.energy())<1e-10,"one-site Gram physical energy");
        for(auto&sw:gram.history){gram_groups+=sw.timing.svd_gram_groups;
            require(sw.canonical_error<1e-10&&sw.norm_error<1e-10&&sw.timing.expansion_error<2e-10,"one-site Gram state checks");}
        require(gram_groups>0,"one-site Gram factorization coverage");
        std::cout<<"{\"test\":\"post_expansion_gram\",\"reduced\":"<<reduced_spin(sym.mode)<<",\"groups\":"<<gram_groups<<",\"energy\":"<<gram.energy()<<"}\n";
        opt.svd="qr";opt.svd_gram_min=1;auto qr=dmrg(h,sym,opt);auto d=amplitudes(qr.state,e);Real dnorm=scalar_dot(d,d);uint64_t qr_groups=0;
        require(std::abs(dnorm-1)<1e-10&&std::abs(expectation(e.H,d)/dnorm-qr.energy())<1e-10,"one-site QR-SVD physical energy");
        for(auto&sw:qr.history){qr_groups+=sw.timing.svd_qr_groups;
            require(sw.canonical_error<1e-10&&sw.norm_error<1e-10&&sw.timing.expansion_error<2e-10,"one-site QR-SVD state checks");}
        require(qr_groups>0,"one-site QR-SVD factorization coverage");
        std::cout<<"{\"test\":\"post_expansion_qr_svd\",\"reduced\":"<<reduced_spin(sym.mode)<<",\"groups\":"<<qr_groups<<",\"energy\":"<<qr.energy()<<"}\n";
        opt.svd="auto";
        for(auto sampling:{"rank","support"}){
            opt.expansion_sampling=sampling;opt.expansion_qr_method="direct";opt.expansion_random=std::string(sampling)=="support"?"batch":"scalar";
            auto optimized=dmrg(h,sym,opt);auto f=amplitudes(optimized.state,e);
            Real fnorm=scalar_dot(f,f);uint64_t direct=0,limited=0,nominal=0,used=0,removed=0,adjoints=0;
            require(std::abs(fnorm-1)<1e-10&&std::abs(expectation(e.H,f)/fnorm-optimized.energy())<1e-10,"bounded RSVD physical energy");
            for(auto&sw:optimized.history){const auto&t=sw.timing;
                direct+=t.expansion_direct_groups;limited+=t.expansion_rank_limited_groups;
                nominal+=t.expansion_samples_nominal;used+=t.expansion_samples_used;removed+=t.expansion_projected_columns;
                adjoints+=t.environment_adjoint_blocks;
                require(sw.states<=opt.cap&&sw.canonical_error<1e-10&&sw.norm_error<1e-10&&t.expansion_error<2e-10,"bounded RSVD canonicality and cap");
            }
            require(direct>0&&limited>0&&used<=nominal,"bounded RSVD and direct append coverage");
            if(opt.environment_adjoint=="roundoff")require(adjoints>0,"environment adjoint reuse coverage");
            std::cout<<"{\"test\":\"post_expansion_bounded_rsvd\",\"sampling\":\""<<sampling<<"\",\"reduced\":"<<reduced_spin(sym.mode)
                <<",\"direct_groups\":"<<direct<<",\"nominal\":"<<nominal<<",\"used\":"<<used<<",\"removed_columns\":"<<removed
                <<",\"environment_adjoint_blocks\":"<<adjoints<<",\"energy\":"<<optimized.energy()<<"}\n";
        }
        opt.expansion_alpha=0;auto pure=dmrg(h,sym,opt);
        for(auto&sw:pure.history)require(sw.timing.expansion_updates==0&&sw.timing.expansion_added==0,"disabled RSVD expansion");
    }
}
