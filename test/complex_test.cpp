#include "aifordmrg.hpp"
#include <complex>
#define MKL_Complex16 std::complex<double>
#include <mkl.h>
#include <filesystem>
#include <iomanip>
#include <iostream>

using namespace aifordmrg;
using Z=Complex;
namespace {
void require(bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);}
std::vector<int> electron_basis(int L,int N,int twoSz,bool all=false){std::vector<int>b;for(int u=0;u<(1<<(2*L));++u){int n=__builtin_popcount(unsigned(u)),up=__builtin_popcount(unsigned(u)&0x55555555u);if(n==N&&(all||2*up-N==twoSz))b.push_back(u);}return b;}
int apply_fermion(int& state,int site,bool create){int bit=1<<site;if(bool(state&bit)==create)return 0;int sign=__builtin_popcount(unsigned(state&(bit-1)))%2?-1:1;state^=bit;return sign;}
ComplexMat electron_matrix(const std::vector<int>& basis,int L,Real U,Real phi){
    ComplexMat a(int(basis.size()),int(basis.size()));Z t=std::polar(1.0,phi/L);
    for(int col=0;col<int(basis.size());++col){int state=basis[col];for(int i=0;i<L;++i){if((state>>(2*i)&3)==3)a(col,col)+=U;int j=(i+1)%L;
        for(int spin=0;spin<2;++spin)for(int direction=0;direction<2;++direction){int dest=direction?j:i,src=direction?i:j,next=state;int w=apply_fermion(next,2*src+spin,false);if(w)w*=apply_fermion(next,2*dest+spin,true);if(!w)continue;
            auto it=std::lower_bound(basis.begin(),basis.end(),next);require(it!=basis.end()&&*it==next,"ED fermion outside sector");a(int(it-basis.begin()),col)-=Real(w)*(direction?std::conj(t):t);}}
    }return a;
}
ComplexOpSum electron_model(int L,Real U,Real phi){ComplexOpSum h(electron_sites(L));Z t=std::polar(1.0,phi/L);for(int i=0;i<L;++i){int j=(i+1)%L;for(auto spin:{Up,Down}){h.add(-t,cdag(i,spin),c(j,spin));h.add(-std::conj(t),cdag(j,spin),c(i,spin));}h.add(U,nup(i),ndn(i));}return h;}
Real ed(ComplexMat a){std::vector<Real> values(a.rows);require(LAPACKE_zheevd(LAPACK_COL_MAJOR,'N','L',a.rows,a.data.data(),a.rows,values.data())==0,"complex ED failed");return values.front();}
std::vector<Z> amplitudes(const ComplexState&s,const std::vector<int>&basis){std::vector<Z> v;std::vector<int> p(s.lattice.count);for(int x:basis){for(int i=0;i<s.lattice.count;++i)p[i]=(x>>(2*i))&3;v.push_back(s.amplitude(p));}return v;}
Z dense_expectation(const ComplexMat&a,const std::vector<Z>&v){Z value=0;for(int j=0;j<a.cols;++j)for(int i=0;i<a.rows;++i)value+=std::conj(v[i])*a(i,j)*v[j];return value;}
ComplexMat spin_matrix(int axis){ComplexMat a(2,2);if(axis==0)a(0,1)=a(1,0)=0.5;else if(axis==1){a(0,1)=Z(0,-0.5);a(1,0)=Z(0,0.5);}else{a(0,0)=0.5;a(1,1)=-0.5;}return a;}
constexpr int perms[6][4]={{0,1,2,1},{1,2,0,1},{2,0,1,1},{0,2,1,-1},{2,1,0,-1},{1,0,2,-1}};
ComplexOpSum chirality_model(Real chi,int L=4){ComplexOpSum h(spin_half_sites(L));for(int i=0;i<L-1;++i){h.add(1,Sz(i),Sz(i+1));h.add(.5,Sp(i),Sm(i+1));h.add(.5,Sm(i),Sp(i+1));}for(auto& p:perms)h.add(chi*p[3],local_matrix(0,spin_matrix(p[0])),local_matrix(1,spin_matrix(p[1])),local_matrix(2,spin_matrix(p[2])));return h;}
ComplexMat chirality_ed(Real chi,int L=4,int twoSz=0){std::vector<int> b;for(int x=0;x<(1<<L);++x)if(L-2*__builtin_popcount(unsigned(x))==twoSz)b.push_back(x);ComplexMat h(int(b.size()),int(b.size()));
    for(int i=0;i<int(b.size());++i)for(int j=0;j<int(b.size());++j){for(int k=0;k<L-1;++k)for(int axis=0;axis<3;++axis){if((b[i]&~(3<<k))!=(b[j]&~(3<<k)))continue;auto m=spin_matrix(axis);h(i,j)+=m((b[i]>>k)&1,(b[j]>>k)&1)*m((b[i]>>(k+1))&1,(b[j]>>(k+1))&1);}
        if((b[i]>>3)!=(b[j]>>3))continue;for(auto& p:perms){Z z=chi*p[3];for(int k=0;k<3;++k)z*=spin_matrix(p[k])((b[i]>>k)&1,(b[j]>>k)&1);h(i,j)+=z;}}
    return h;
}
}
int main(int argc,char**argv){try{
    std::filesystem::path dir=argc>1?argv[1]:"runs/complex-test";std::filesystem::create_directories(dir);int threads=argc>2?std::stoi(argv[2]):1;mkl_set_num_threads(threads);
    ComplexOptions o;o.cap=64;o.sweeps=12;o.krylov=16;o.max_matvec=180;o.local_tol=1e-11;o.energy_tol=1e-11;o.threads=threads;o.initial_noise=0;
    auto h=electron_model(4,4,.72);auto b=electron_basis(4,4,0);auto matrix=electron_matrix(b,4,4,.72);Real ref=ed(matrix);Real ref_charge=ed(electron_matrix(electron_basis(4,4,0,true),4,4,.72));
    std::cout<<std::setprecision(16)<<"ED Hubbard "<<ref<<"\n";
    for(auto sym:{sector(ChargeSz{4,0}),sector(Charge{4}),sector(ChargeSpinSU2{4,0})}){
        auto r=dmrg(h,sym,o);Real expected=sym.mode==Mode::Charge?ref_charge:ref;
        std::cout<<"complex Hubbard mode "<<int(sym.mode)<<" E "<<r.energy()<<" error "<<std::abs(r.energy()-expected)<<"\n";
        require(std::abs(r.energy()-expected)<2e-8,"complex Hubbard ED error");
        require(std::abs(overlap(r.state,r.state,threads)-Z(1))<2e-10,"complex MPS norm");
        require(std::abs(expectation(r.state,h,{threads,0})-expected)<2e-8,"complex energy measurement");
        if(sym.mode!=Mode::Charge){auto v=amplitudes(r.state,b);Real n=0;for(auto z:v)n+=std::norm(z);require(std::abs(n-1)<2e-9,"complex amplitude norm");require(std::abs(dense_expectation(matrix,v)-expected)<2e-8,"complex amplitude ED energy");}
        auto fixed=schmidt_spectrum(r.state,2,{threads,0});auto unknown=schmidt_spectrum(r.state,2,{threads,-1});
        require(fixed.size()==unknown.size(),"complex Schmidt sizes");for(size_t i=0;i<fixed.size();++i)require(std::abs(fixed[i].probability-unknown[i].probability)<2e-9,"complex Schmidt center mismatch");
        require(variance(r.state,h,{threads,0})<1e-7,"complex variance");
        ComplexOpSum hop(h.sites);hop.add(1,cdag(0,Up),c(1,Up));auto v=expectation(r.state,hop,{threads,0});
        std::cout<<"complex hopping "<<v<<"\n";require(std::abs(v.imag())>1e-4,"test lacks nonreal observable");
        MeasurementProfile shared,independent;MeasurementOptions measurement{.threads=threads,.center=0,.share_prefix=true,.profile=&shared};
        std::vector<ComplexOpSum> batch{hop,hop,h};auto a=expectations(r.state,batch,measurement);measurement.share_prefix=false;measurement.profile=&independent;auto c=expectations(r.state,batch,measurement);
        require(shared.shared_transfers>0&&shared.operator_transfers<independent.operator_transfers,"complex shared measurement did not reuse transfers");
        for(size_t j=0;j<a.size();++j)require(std::abs(a[j]-c[j])<2e-10,"complex shared measurement mismatch");
        require(std::abs(expectation(r.state,hop,{threads,-1})-v)<2e-10,"complex unknown-center measurement mismatch");
        auto path=dir/("mode-"+std::to_string(int(sym.mode))+".mps");save_state(path,r.state);auto loaded=load_complex_state(path);require(std::abs(overlap(loaded,r.state,threads)-Z(1))<2e-10,"complex state roundtrip");
    }
    {auto baseline=o;baseline.path="B";baseline.environment="serial";auto r=dmrg(h,ChargeSpinSU2{4,0},baseline);require(std::abs(r.energy()-ref)<2e-8,"complex direct reference ED error");}
    {auto gram=o;gram.svd="gram-all";auto r=dmrg(h,ChargeSpinSU2{4,0},gram);require(std::abs(r.energy()-ref)<2e-8,"complex Gram truncation ED error");}
    auto spin=chirality_model(.15);auto spin_ref=ed(chirality_ed(.15));
    for(auto sym:{sector(SpinSz{0}),sector(SpinSU2{0})}){auto r=dmrg(spin,sym,o);std::cout<<"complex chirality mode "<<int(sym.mode)<<" E "<<r.energy()<<" ED "<<spin_ref<<"\n";require(std::abs(r.energy()-spin_ref)<2e-8,"complex chirality ED error");}
    {
        ComplexOpSum bad(electron_sites(2));bad.add(Z(0,1),cdag(0,Up),c(1,Up));bool rejected=false;try{dmrg(bad,ChargeSz{2,0},o);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"non-Hermitian complex Hamiltonian accepted");
    }
    {
        ComplexOpSum dm(spin_half_sites(2));dm.add(Z(0,.3),Sp(0),Sm(1));dm.add(Z(0,-.3),Sm(0),Sp(1));
        auto r=dmrg(dm,SpinSz{0},o);require(std::abs(r.energy()+.3)<1e-10,"complex spin exchange ED error");
        bool rejected=false;try{dmrg(dm,SpinSU2{0},o);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"complex nonscalar spin operator accepted by SU(2)");
        ComplexOpSum transverse(electron_sites(2));transverse.add(-2,n(0));transverse.add(Z(0,.3),Sp(0));transverse.add(Z(0,-.3),Sm(0));
        auto charge=dmrg(transverse,Charge{1},o);require(std::abs(charge.energy()+2.3)<1e-10,"complex charge-only transverse field energy");
        rejected=false;try{dmrg(transverse,ChargeSz{1,1},o);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"complex nonconserving spin projection accepted");
    }
    {
        auto start=product_complex_mps(h.sites,ChargeSpinSU2{4,0},std::vector<int>{1,1,1,1},std::vector<int>{0,1,0,1,0});
        ComplexOptions fixed=o;fixed.cap=32;fixed.sweeps=4;fixed.fixed_krylov=5;fixed.stable_sweeps=10;fixed.initial_noise=1e-4;
        auto full=dmrg(h,start,fixed);fixed.checkpoint=(dir/"complex.restart").string();fixed.complex_observer=[](const ComplexObserverEvent& e){return ObserverDecision{false,e.sweep.index==2&&!e.sweep_complete};};
        auto partial=dmrg(h,start,fixed);require(partial.stopped&&partial.completed_sweeps==1,"complex partial restart stop");fixed.resume=fixed.checkpoint;fixed.complex_observer={};auto resumed=dmrg(h,ChargeSpinSU2{4,0},fixed);
        require(resumed.completed_sweeps==4&&std::abs(resumed.energy()-full.energy())<2e-10,"complex partial restart energy");
        std::cout<<"complex restart E "<<resumed.energy()<<"\n";
    }
    {
        auto h3=electron_model(4,4,.72);auto b3=electron_basis(4,3,1);auto m3=electron_matrix(b3,4,4,.72);auto e3=ed(m3);
        auto r=dmrg(h3,ChargeSpinSU2{3,1},o);require(std::abs(r.energy()-e3)<2e-8,"half-integer complex SU(2) Hubbard energy");
        auto v=amplitudes(r.state,b3);require(std::abs(dense_expectation(m3,v)-e3)<2e-8,"half-integer complex amplitude energy");
        auto spin3=chirality_model(.15,3);auto ref3=ed(chirality_ed(.15,3,1));auto s3=dmrg(spin3,SpinSU2{1},o);require(std::abs(s3.energy()-ref3)<2e-8,"half-integer complex spin energy");
        ComplexOpSum mag(spin3.sites);mag.add(1,Sz(0));require(std::abs(expectation(s3.state,mag,{threads,0}))<2e-10,"complex SU(2) multiplet average");
        std::cout<<"half-integer SU(2) energies "<<r.energy()<<" "<<s3.energy()<<"\n";
    }
    {
        ComplexOpSum gauged(h.sites);for(int i=0;i<4;++i){int j=(i+1)%4;Z t=std::polar(1.0,i==0?.72:0.0);for(auto spin:{Up,Down}){gauged.add(-t,cdag(i,spin),c(j,spin));gauged.add(-std::conj(t),cdag(j,spin),c(i,spin));}gauged.add(4,nup(i),ndn(i));}
        auto a=dmrg(gauged,ChargeSpinSU2{4,0},o);auto b=dmrg(electron_model(4,4,-.72),ChargeSpinSU2{4,0},o);
        require(std::abs(a.energy()-ref)<2e-8&&std::abs(b.energy()-ref)<2e-8,"complex gauge or flux reversal mismatch");
    }
    for(auto sym:{sector(ChargeSz{4,0}),sector(Charge{4}),sector(ChargeSpinSU2{4,0}),sector(SpinSz{0}),sector(SpinSU2{0})}){
        bool electron=sym.mode!=Mode::SpinSz&&sym.mode!=Mode::SpinSU2;const auto& model=electron?h:spin;Real expected=electron?ref:spin_ref;
        ComplexOptions single=o;single.cap=32;single.sweeps=16;single.algorithm="post-expansion";single.expansion_fraction=.25;single.expansion_alpha=.02;single.verify_expansion=true;
        auto initial=random_complex_mps(model.sites,sym,2,123);auto r=dmrg(model,std::move(initial),single);uint64_t added=0;for(auto&s:r.history)added+=s.timing.expansion_added;
        std::cout<<"complex post-expansion mode "<<int(sym.mode)<<" E "<<r.energy()<<" added "<<added<<"\n";require(added>0&&std::abs(r.energy()-expected)<2e-7,"complex post-expansion ED error");
    }
    {
        ComplexOptions scheduled=o;scheduled.fixed_krylov=5;scheduled.stable_sweeps=20;scheduled.initial_noise=1e-4;
        scheduled.schedule={{.sweeps=2,.cap=4,.fixed_krylov=5,.algorithm="two-site"},{.sweeps=2,.cap=12,.fixed_krylov=5,.expansion_fraction=.25,.expansion_alpha=.02,.algorithm="post-expansion"},{.sweeps=2,.cap=16,.fixed_krylov=5,.algorithm="two-site"}};
        auto initial=random_complex_mps(h.sites,ChargeSpinSU2{4,0},2,55);auto full=dmrg(h,initial,scheduled);
        scheduled.checkpoint=(dir/"complex-schedule.restart").string();scheduled.complex_observer=[](const ComplexObserverEvent& e){return ObserverDecision{false,e.sweep.index==3&&!e.sweep_complete&&e.site==2&&e.forward};};
        auto partial=dmrg(h,initial,scheduled);require(partial.stopped&&partial.completed_sweeps==2,"complex scheduled checkpoint stop");scheduled.resume=scheduled.checkpoint;scheduled.complex_observer={};auto resumed=dmrg(h,ChargeSpinSU2{4,0},scheduled);
        require(resumed.completed_sweeps==6&&std::abs(resumed.energy()-full.energy())<2e-10,"complex post-expansion scheduled resume mismatch");
        std::cout<<"complex scheduled restart E "<<resumed.energy()<<"\n";
    }
    {
        auto real=random_mps(h.sites,ChargeSpinSU2{4,0},4,123);auto path=dir/"real-warm.mps";save_state(path,real);auto z=load_complex_state(path);auto converted=to_complex(real);
        require(std::abs(overlap(z,converted,threads)-Z(1))<2e-10,"real state promotion");
    }
    std::cout<<"complex tests PASS\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
