static void check_measurements(int threads){
    const int L=4;std::vector<Real> u(L,5),mu(L,0);auto bonds=cylinder_bonds(L,1,false);auto H=hubbard(L,bonds,u,mu);
    Real error=0;
    auto compare=[&](Real a,Real b){require(std::isfinite(a)&&std::isfinite(b),"nonfinite measurement");error=std::max(error,std::abs(a-b));};
    for(auto sym:{sector(ChargeSz{4,0}),sector(Charge{4}),sector(ChargeSpinSU2{4,0}),sector(ChargeSpinSU2{3,1})}){
        Options o;o.cap=3;o.sweeps=1;o.fixed_krylov=5;o.threads=threads;
        auto r=dmrg(H,sym,o);const auto&s=r.state;
        std::vector<OpSum> ops(6,OpSum(H.sites));
        ops[0].add(1,n(2));ops[1].add(1,n(0),n(3));ops[2].add(1,cdag(3,Up),c(0,Up));
        ops[3].add(1,Sz(1));ops[4].add(1,cdag(0,Up),cdag(0,Down),c(3,Down),c(3,Up));ops[5].add(1,c(1,Down));
        ops.push_back(ops[2]);MeasurementProfile profile;
        auto values=expectations(s,ops,{threads,0,true,&profile});auto generic=expectations(s,ops,{threads,-1,false});
        require(profile.shared_transfers>0,"observable prefix transfer sharing");compare(values.back(),values[2]);compare(generic.back(),generic[2]);
        int jmax=reduced_spin(sym.mode)?sym.target.z:0;
        std::vector<Real> exact(6);Real mean=0,var=0;
        Mat rho(16,16);
        for(int m=-jmax;m<=jmax;m+=2){
            int z=reduced_spin(sym.mode)?m:sym.target.z;
            independent_ed::ED ed(L,sym.target.n,z,sym.mode!=Mode::Charge);ed.hubbard(bonds,u,mu);
            std::vector<Real> x(ed.states.size());
            for(int j=0;j<int(x.size());++j)x[j]=reduced_spin(sym.mode)?s.amplitude(ed.config(j),m):s.amplitude(ed.config(j));
            Real norm=scalar_dot(x,x),factor=1/(norm*(jmax+1));
            compare(norm,1);
            for(int j=0;j<int(x.size());++j){auto b=ed.states[j];Real w=x[j]*x[j]*factor;
                exact[0]+=w*independent_ed::ED::occ(b,2);exact[1]+=w*independent_ed::ED::occ(b,0)*independent_ed::ED::occ(b,3);
                exact[3]+=w*independent_ed::ED::sz(b,1);
                for(int k=0;k<int(x.size());++k)if((ed.states[k]>>4)==(b>>4))rho(int(b&15),int(ed.states[k]&15))+=x[j]*x[k]*factor;
            }
            independent_ed::ED hop(L,sym.target.n,z,sym.mode!=Mode::Charge);hop.add(1,{{6,true},{0,false}});
            independent_ed::ED pair(L,sym.target.n,z,sym.mode!=Mode::Charge);pair.add(1,{{0,true},{1,true},{7,false},{6,false}});
            exact[2]+=expectation(hop.H,x)*factor;exact[4]+=expectation(pair.H,x)*factor;
            auto e=expectation(ed.H,x)/norm;mean+=e/(jmax+1);
            for(int j=0;j<int(x.size());++j){Real y=-e*x[j];for(int k=0;k<int(x.size());++k)y+=ed.H(j,k)*x[k];var+=y*y*factor;}
        }
        for(int j=0;j<int(exact.size());++j){compare(values[j],exact[j]);compare(generic[j],exact[j]);}
        compare(expectation(s,H,{threads,0}),mean);compare(overlap(s,s,threads),1);
        compare(variance(s,H,{threads,0}),var);
        std::vector<Real> p(rho.rows);require(LAPACKE_dsyevd(LAPACK_COL_MAJOR,'N','L',rho.rows,rho.data.data(),rho.rows,p.data())==0,"ED density eigenvalues");
        Real entropy=0;for(auto v:p)if(v>1e-14)entropy-=v*std::log(v);
        compare(entanglement_entropy(s,2,{threads,0}),entropy);compare(entanglement_entropy(s,2,{threads,-1}),entropy);
    }
    for(auto sym:{sector(SpinSz{0}),sector(SpinSU2{0}),sector(SpinSU2{2})}){
        OpSum H(spin_half_sites(4));for(int i=0;i<3;++i){H.add(1,Sz(i),Sz(i+1));H.add(.5,Sp(i),Sm(i+1));H.add(.5,Sm(i),Sp(i+1));}
        Options o;o.cap=4;o.sweeps=1;o.fixed_krylov=5;o.threads=threads;auto r=dmrg(H,sym,o);
        OpSum zz(H.sites);zz.add(1,Sz(0),Sz(3));Real ref=0;int twoS=reduced_spin(sym.mode)?sym.target.z:0;
        for(int m=-twoS;m<=twoS;m+=2)for(int b=0;b<16;++b){std::vector<int> config(4);for(int i=0;i<4;++i)config[i]=(b>>i)&1;
            Real a=reduced_spin(sym.mode)?r.state.amplitude(config,m):r.state.amplitude(config);ref+=a*a*(config[0]==config[3]?.25:-.25)/(twoS+1);}
        compare(expectation(r.state,zz,{threads,0}),ref);compare(expectation(r.state,H,{threads,-1}),r.energy());
    }
    require(error<2e-10,"native measurement differs from independent basis reference: "+std::to_string(error));
    std::cout<<"{\"test\":\"native_measurement\",\"max_error\":"<<error<<"}\n";
}
