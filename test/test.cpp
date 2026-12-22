#include "examples.hpp"
#include "solver.hpp"
#include "fast_plan.hpp"
#include <mkl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <unordered_map>

using namespace aifordmrg;
namespace independent_ed {
using Bits=uint64_t;
struct Fermion {int mode;bool create;};
struct ED {
    int L;
    std::vector<Bits> states;
    std::unordered_map<Bits,int> index;
    Mat H;
    ED(int l,int N,int z,bool fixed_sz=true):L(l){
        for(Bits b=0;b<(Bits(1)<<(2*L));++b){
            if(__builtin_popcountll(b)!=N)continue;
            int up=0,down=0;
            for(int i=0;i<L;++i){up+=(b>>(2*i))&1;down+=(b>>(2*i+1))&1;}
            if(fixed_sz&&up-down!=z)continue;
            index[b]=int(states.size());states.push_back(b);
        }
        H=Mat(int(states.size()),int(states.size()));
    }
    static int occ(Bits b,int i){return int((b>>(2*i))&1)+int((b>>(2*i+1))&1);}
    static int dbl(Bits b,int i){return ((b>>(2*i))&3)==3;}
    static double sz(Bits b,int i){return 0.5*(int((b>>(2*i))&1)-int((b>>(2*i+1))&1));}
    static bool apply(Bits&b,double&sign,Fermion f){
        Bits mask=Bits(1)<<f.mode;
        if(bool(b&mask)==f.create)return false;
        // Count occupied modes before the given mode, independent of solver matrices.
        int parity=0;for(int k=0;k<f.mode;++k)parity^=int((b>>k)&1);
        if(parity)sign=-sign;
        b^=mask;return true;
    }
    void add(double w,std::initializer_list<Fermion> product,int density_site=-1){
        std::vector<Fermion> ops(product);
        for(int j=0;j<int(states.size());++j){
            Bits b=states[j];double a=w*(density_site<0?1:occ(b,density_site));bool valid=true;
            for(auto it=ops.rbegin();it!=ops.rend();++it)if(!apply(b,a,*it)){valid=false;break;}
            if(valid&&a!=0){
                auto i=index.find(b);if(i==index.end())throw std::runtime_error("ED operator outside sector");
                H(i->second,j)+=a;
            }
        }
    }
    void hubbard(ArrayView<const Bond>bonds,ArrayView<const Real>U,ArrayView<const Real>mu){
        for(auto b:bonds)for(int spin=0;spin<2;++spin){
            add(-b.t,{{2*b.i+spin,true},{2*b.j+spin,false}});
            add(-b.t,{{2*b.j+spin,true},{2*b.i+spin,false}});
        }
        for(int j=0;j<int(states.size());++j){
            auto b=states[j];
            for(int i=0;i<L;++i)H(j,j)+=U[i]*dbl(b,i)+mu[i]*occ(b,i);
            for(auto e:bonds)H(j,j)+=e.V*occ(b,e.i)*occ(b,e.j);
        }
    }
    std::vector<int> config(int j)const{
        std::vector<int> c(L);for(int i=0;i<L;++i)c[i]=(states[j]>>(2*i))&3;return c;
    }
    std::pair<Real,std::vector<Real>> ground()const{
        Mat c=H;std::vector<Real> e(H.rows);
        int info=LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','U',H.rows,c.data.data(),H.rows,e.data());
        if(info)throw std::runtime_error("ED diagonalization failed");
        return {e[0],std::vector<Real>(c.data.begin(),c.data.begin()+H.rows)};
    }
};
}

static void require(bool condition,const std::string&msg){if(!condition)throw std::runtime_error(msg);}
static double scalar_dot(const std::vector<Real>&a,const std::vector<Real>&b){
    long double x=0;for(size_t k=0;k<a.size();++k)x+=(long double)a[k]*b[k];return double(x);
}
static double max_matrix_error(const Compiled&h,const independent_ed::ED&e){
    double err=0;std::vector<std::vector<int>> configs;
    for(int j=0;j<e.H.rows;++j)configs.push_back(e.config(j));
    for(int j=0;j<e.H.cols;++j)for(int i=0;i<e.H.rows;++i)
        err=std::max(err,std::abs(h.matrix_element(configs[i],configs[j])-e.H(i,j)));
    return err;
}
static std::vector<Real> amplitudes(const State&s,const independent_ed::ED&e){
    std::vector<Real>x(e.H.rows);for(int j=0;j<e.H.rows;++j)x[j]=s.amplitude(e.config(j));return x;
}
static double expectation(const Mat&H,const std::vector<Real>&x){
    long double b=0;
    for(int j=0;j<H.cols;++j)for(int i=0;i<H.rows;++i)b+=(long double)x[i]*H(i,j)*x[j];
    return double(b);
}
static double observable_error(const independent_ed::ED&e,const std::vector<Real>&x,const std::vector<Real>&exact){
    double error=0;
    for(int i=0;i<e.L;++i){
        double nx=0,ne=0,dx=0,de=0,cx=0,ce=0;
        for(int j=0;j<e.H.rows;++j){
            auto b=e.states[j];double p=x[j]*x[j],q=exact[j]*exact[j];
            using independent_ed::ED;
            nx+=p*ED::occ(b,i);ne+=q*ED::occ(b,i);dx+=p*ED::dbl(b,i);de+=q*ED::dbl(b,i);
            double zz=ED::sz(b,i)*ED::sz(b,(i+1)%e.L);cx+=p*zz;ce+=q*zz;
        }
        error=std::max({error,std::abs(nx-ne),std::abs(dx-de),std::abs(cx-ce)});
        // Full scalar spin correlation on a selected bond. This independently
        // applies the transverse exchange to the occupation-basis amplitudes.
        int j=(i+1)%e.L;
        using independent_ed::Fermion;
        for(int p=0;p<2;++p){
            double tx=0,te=0;
            std::array<Fermion,4> ops{{
                {2*i+p,true},{2*i+1-p,false},{2*j+1-p,true},{2*j+p,false}
            }};
            for(int k=0;k<e.H.rows;++k){
                auto b=e.states[k];double a=0.5;bool valid=true;
                for(auto it=ops.rbegin();it!=ops.rend();++it)if(!independent_ed::ED::apply(b,a,*it)){valid=false;break;}
                if(valid){
                    int row=e.index.at(b);
                    tx+=a*x[row]*x[k];te+=a*exact[row]*exact[k];
                }
            }
            error=std::max(error,std::abs(tx-te));
        }
    }
    return error;
}
static void check_case(const std::string&name,const OpSum&H,independent_ed::ED&e,Sector q,
                       const Options&o,bool dimer=false){
    auto exact=e.ground();
    double herm=0;for(int j=0;j<e.H.cols;++j)for(int i=0;i<e.H.rows;++i)herm=std::max(herm,std::abs(e.H(i,j)-e.H(j,i)));
    require(herm<1e-13,name+" ED Hermiticity");
    auto r=dmrg(H,q,o);
    double matrix=max_matrix_error(r.state.H,e);
    require(matrix<2e-12,name+" MPO vs ED matrix error "+std::to_string(matrix));
    auto x=amplitudes(r.state,e);
    double n=scalar_dot(x,x),actual=expectation(e.H,x)/n,error=std::abs(r.energy()-exact.first);
    double obs=observable_error(e,x,exact.second),overlap=std::abs(scalar_dot(x,exact.second));
    double residual=0,canon=0,discard=0,total_time=0,plan_error=0;
    for(auto&s:r.history){
        residual=std::max(residual,s.residual);canon=std::max(canon,s.canonical_error);discard=std::max(discard,s.discarded);total_time+=s.timing.seconds;
        plan_error=std::max(plan_error,s.captured_plan_error);
        require(s.states<=o.cap,name+" exceeds cap");
        require(s.norm_error<1e-10,name+" post-truncation norm");
        if(o.fixed_krylov)
            require(s.timing.calls<=uint64_t(2*(H.sites.count-1)*o.fixed_krylov+1),name+" exceeds fixed local matvec budget");
    }
    std::cout<<"{\"test\":\""<<name<<"\",\"dimension\":"<<e.H.rows<<",\"ed\":"<<exact.first<<",\"dmrg\":"<<r.energy()
        <<",\"energy_error\":"<<error<<",\"matrix_error\":"<<matrix<<",\"observable_error\":"<<obs<<",\"norm\":"<<n
        <<",\"actual_energy\":"<<actual<<",\"overlap\":"<<overlap<<",\"max_local_residual\":"<<residual
        <<",\"canonical_error\":"<<canon<<",\"discarded_weight\":"<<discard<<",\"captured_plan_error\":"<<plan_error<<",\"sweeps\":"<<r.history.size()
        <<",\"converged\":"<<(r.converged?"true":"false")<<",\"seconds\":"<<total_time<<"}\n"<<std::flush;
    require(error<1e-10,name+" energy mismatch");
    require(std::abs(actual-r.energy())<1e-10,name+" energy of actual MPS mismatch");
    require(std::abs(n-1)<1e-10,name+" reconstructed norm");
    require(obs<1e-8,name+" observable mismatch");
    require(residual<2e-10,name+" local residual");
    require(canon<1e-10,name+" canonicality");
    require(r.converged,name+" convergence");
    if(dimer)require(std::abs(exact.first-(8-std::sqrt(80.0))/2)<1e-12,"dimer analytic energy");
}
static void check_spin(const Options&o,const std::string& name="spin_u1_j1j2_four_spin") {
    constexpr int L=6;
    OpSum H(spin_half_sites(L));
    auto add_exchange=[&](int a,int b,double J){
        H.add(J,Sz(a),Sz(b));H.add(0.5*J,Sp(a),Sm(b));H.add(0.5*J,Sm(a),Sp(b));
    };
    for(int i=0;i<L-1;++i)add_exchange(i,i+1,1);
    for(int i=0;i<L-2;++i)add_exchange(i,i+2,0.43);
    for(int i=0;i<L;++i)H.add(0.03*(i-2),Sz(i));
    // Product of scalar spin exchanges on disjoint bonds.
    std::array<std::pair<double,std::vector<LocalOp>>,3> a{{
        {1,{Sz(0),Sz(1)}},{0.5,{Sp(0),Sm(1)}},{0.5,{Sm(0),Sp(1)}}}};
    std::array<std::pair<double,std::vector<LocalOp>>,3> b{{
        {1,{Sz(3),Sz(5)}},{0.5,{Sp(3),Sm(5)}},{0.5,{Sm(3),Sp(5)}}}};
    for(auto&[w,x]:a)for(auto&[v,y]:b){auto ops=x;ops.insert(ops.end(),y.begin(),y.end());H.add_product(0.17*w*v,ops);}
    std::vector<unsigned> basis;
    std::map<unsigned,int> index;
    for(unsigned bits=0;bits<(1u<<L);++bits)if(__builtin_popcount(bits)==L/2){index[bits]=int(basis.size());basis.push_back(bits);}
    Mat M(int(basis.size()),int(basis.size()));
    auto z=[](unsigned bits,int i){return (bits&(1u<<i))?-0.5:0.5;};
    auto exchange=[&](unsigned bits,int i,int j){
        std::vector<std::pair<unsigned,double>> out{{bits,z(bits,i)*z(bits,j)}};
        if(z(bits,i)!=z(bits,j))out.emplace_back(bits^(1u<<i)^(1u<<j),0.5);
        return out;
    };
    for(int k=0;k<int(basis.size());++k){
        auto bits=basis[k];
        for(int i=0;i<L-1;++i)for(auto [next,w]:exchange(bits,i,i+1))M(index.at(next),k)+=w;
        for(int i=0;i<L-2;++i)for(auto [next,w]:exchange(bits,i,i+2))M(index.at(next),k)+=0.43*w;
        for(int i=0;i<L;++i)M(k,k)+=0.03*(i-2)*z(bits,i);
        for(auto [mid,w]:exchange(bits,3,5))for(auto[next,v]:exchange(mid,0,1))M(index.at(next),k)+=0.17*w*v;
    }
    Mat vectors=M;std::vector<Real> eigen(M.rows);
    require(LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V','U',M.rows,vectors.data.data(),M.rows,eigen.data())==0,"spin ED");
    auto r=dmrg(H,SpinSz{0},o);
    std::vector<std::vector<int>> configs;
    std::vector<Real> x;
    for(auto bits:basis){std::vector<int> cfg(L);for(int i=0;i<L;++i)cfg[i]=(bits>>i)&1;configs.push_back(cfg);x.push_back(r.state.amplitude(cfg));}
    double err=0;for(int j=0;j<M.cols;++j)for(int i=0;i<M.rows;++i)
        err=std::max(err,std::abs(M(i,j)-r.state.H.matrix_element(configs[i],configs[j])));
    auto n2=scalar_dot(x,x);double energy_error=std::abs(r.energy()-eigen[0]);
    std::cout<<"{\"test\":\""<<name<<"\",\"ed\":"<<eigen[0]<<",\"dmrg\":"<<r.energy()
        <<",\"energy_error\":"<<energy_error<<",\"matrix_error\":"<<err<<",\"norm\":"<<n2<<",\"sweeps\":"<<r.history.size()<<"}\n";
    require(err<2e-12&&energy_error<1e-10&&std::abs(n2-1)<1e-10&&r.converged,"spin U(1) mismatch");
    require(std::abs(expectation(M,x)/n2-r.energy())<1e-10,"spin post-truncation energy");
}
#include "su2_tests.inc"
#include "onesite_tests.inc"
#include "output_tile_tests.inc"
#include "measurement_tests.inc"
#include "state_workflow_tests.inc"

int main(int argc,char**argv){
    try{
        std::cout<<std::setprecision(17);
        mkl_set_num_threads(1);mkl_set_dynamic(0);
        std::filesystem::path dir=argc>1?argv[1]:".";
        std::filesystem::create_directories(dir);
        Options o;o.cap=128;o.sweeps=7;o.krylov=48;o.local_tol=2e-12;o.path="B";o.orthog="mgs";
        if(argc>2)o.path=argv[2];
        if(argc>3)o.threads=std::stoi(argv[3]);
        if(argc>4)o.micro_cutoff=std::stoi(argv[4]);
        if(argc>5)o.blas_threads=std::stoi(argv[5]);
        if(argc>6)o.orthog=argv[6];
        if(argc>7)o.tile_bytes=std::stoull(argv[7]);
        if(argc>8)o.svd=argv[8];
        if(argc>9)o.svd_gram_min=std::stoi(argv[9]);
        if(argc>10)o.environment=argv[10];
        if(argc>11)o.plan_builder=argv[11];
        if(argc>12)o.fixed_solver=argv[12];
        if(argc>13)o.svd_inner_threads=std::stoi(argv[13]);
        if(argc>14)o.gemm=argv[14];
        if(argc>15)o.svd_back_threads=std::stoi(argv[15]);
        if(argc>16)o.su2_mpo=argv[16];
        if(argc>17)o.su2_fusion=argv[17];
        if(argc>18)o.svd_schedule=argv[18];
        if(argc>19)o.cache_ratio=std::stoi(argv[19]);
        if(argc>20)o.environment_adjoint=argv[20];
        if(argc>21)o.environment_stripes=std::stoi(argv[21])!=0;
        if(argc>22)o.one_site_cache=std::stoi(argv[22])!=0;
        if(argc>23)o.one_site_layout=argv[23];
        if(o.environment!="serial")o.verify_environment=true;
        if(o.threads>=4)test_output_tiles(o.threads);
        {
            double error=0;
            for(int n:{7,37,400,10003})for(bool avx:{false,true})
                error=std::max(error,verify_row_projection(n,19,o.threads,avx));
            std::cout<<"{\"test\":\"row_projection_reference\",\"threads\":"<<o.threads<<",\"max_error\":"<<error<<"}\n";
            require(error<2e-13,"row-panel projection mismatch");
        }
        auto run=[&](std::string name,int length,int width,bool periodic,int N,int z,bool extended=false,bool capture=false){
            int L=length*width;auto bonds=cylinder_bonds(length,width,periodic);
            std::vector<Real>U(L,8),mu(L,0);
            if(extended){
                for(size_t k=0;k<bonds.size();++k){bonds[k].t=0.73+0.07*k;bonds[k].V=0.27+0.03*k;}
                for(int k=0;k<L;++k){U[k]=6+0.23*k;mu[k]=0.1*k;}
            }
            auto H=hubbard(L,bonds,U,mu);
            independent_ed::ED e(L,N,z);e.hubbard(bonds,U,mu);
            auto opt=o;
            if(capture){opt.capture=(dir/(name+".capture")).string();opt.capture_sweep=1;opt.verify_captured_plan=true;}
            check_case(name,H,e,sector(ChargeSz{N,z}),opt,name=="dimer");
            if(capture){
                auto r=replay(opt.capture,10,opt.threads,opt.path,opt.micro_cutoff,opt.tile_bytes);
                std::cout<<"{\"test\":\""<<name<<"_replay\",\"vector_size\":"<<r.n<<",\"operations\":"<<r.operations
                    <<",\"recorded_error\":"<<r.reference_error<<",\"random_error\":"<<r.random_error
                    <<",\"seconds\":"<<r.seconds<<",\"checksum\":"<<r.checksum<<"}\n";
            }
        };
        run("dimer",2,1,false,2,0);
        {
            std::vector<Bond> bonds{{0,1,1,0}};
            std::vector<Real> u(2,8),mu(2,0);
            auto H=hubbard(2,bonds,u,mu);
            independent_ed::ED e(2,2,0);e.hubbard(bonds,u,mu);
            auto opt=o;opt.cap=4;opt.fixed_krylov=4;opt.initial_noise=0;
            check_case("fixed_krylov_dimer",H,e,sector(ChargeSz{2,0}),opt,true);
        }
        {
            auto roundtrip=[&](const OpSum& H,Sector sym,int cap,Real expected,const std::string& name){
                auto opt=o;opt.cap=cap;opt.sweeps=1;opt.fixed_krylov=5;opt.initial_noise=0;
                opt.export_mps=(dir/(name+".mps")).string();opt.export_sweep=1;
                auto a=dmrg(H,sym,opt);
                opt.import_mps=opt.export_mps;opt.export_mps.clear();
                auto b=dmrg(H,sym,opt);
                require(std::abs(a.energy()-expected)<1e-10&&std::abs(b.energy()-expected)<1e-10,
                    name+" checkpoint energy");
                require(b.state.bonds[1].dimension()==cap&&b.history.back().center_states==cap,
                    name+" checkpoint cap");
                std::cout<<"{\"test\":\""<<name<<"\",\"energy_error\":"<<std::abs(a.energy()-b.energy())
                    <<",\"passed\":true}\n";
                // Preserve the physical state while introducing a small gauge
                // error within the supported checkpoint import tolerance.
                auto approximate=dir/(name+"-approximate.mps");
                std::filesystem::copy_file(opt.import_mps,approximate,std::filesystem::copy_options::overwrite_existing);
                {
                    std::fstream f(approximate,std::ios::in|std::ios::out|std::ios::binary);
                    std::streamoff offset=24;
                    for(auto& space:a.state.bonds)offset+=4+12*space.labels.size();
                    constexpr Real gauge=1+1e-9;
                    for(size_t site=0;site<a.state.sites.size();++site){
                        offset+=4;
                        for(auto& block:a.state.sites[site].blocks){
                            offset+=12;
                            auto data=block.a.data;
                            for(auto& v:data)v*=site==0?1/gauge:gauge;
                            f.seekp(offset);
                            f.write(reinterpret_cast<const char*>(data.data()),std::streamsize(data.size()*sizeof(Real)));
                            offset+=std::streamoff(data.size()*sizeof(Real));
                        }
                    }
                    require(bool(f),name+" approximate checkpoint write");
                }
                opt.import_mps=approximate.string();opt.environment="auto";opt.verify_environment=true;
                auto c=dmrg(H,sym,opt);
                require(std::abs(c.energy()-expected)<1e-10&&c.history.back().timing.environment_identity_blocks==0,
                    name+" approximate canonical checkpoint");
                std::cout<<"{\"test\":\""<<name<<"_approximate_gauge\",\"passed\":true}\n";
            };
            std::vector<Bond> bonds{{0,1,1,0}};std::vector<Real> u(2,8),mu(2,0);
            roundtrip(hubbard(2,bonds,u,mu),sector(ChargeSz{2,0}),4,(8-std::sqrt(80.0))/2,"electron_checkpoint");
            OpSum spin(spin_half_sites(2));
            spin.add(1.0,Sz(0),Sz(1));
            spin.add(0.5,Sp(0),Sm(1));spin.add(0.5,Sm(0),Sp(1));
            roundtrip(spin,sector(SpinSz{0}),2,-0.75,"spin_checkpoint");
        }
        {
            const int L=6;auto bonds=cylinder_bonds(2,3,true);std::vector<Real>u(L,8),mu(L,0);
            auto H=hubbard(L,bonds,u,mu);
            auto check_restart=[&](const OpSum&model,Sector sym){
                for(const std::string algorithm:{"two-site","post-expansion"}){
                    Options opt;opt.threads=o.threads;opt.cap=12;opt.sweeps=4;opt.stable_sweeps=10;
                    opt.algorithm=algorithm;opt.fixed_krylov=5;opt.initial_noise=1e-3;opt.expansion_fraction=0.25;
                    opt.memory_profile=true;opt.verify_environment=true;opt.environment_adjoint="roundoff";opt.environment_storage="full";
                    auto reference=dmrg(model,sym,opt);opt.sweeps=3;
                    opt.environment_storage="adjoint";
                    auto name=algorithm+"-"+std::to_string(int(sym.mode));
                    opt.checkpoint=(dir/(name+".restart")).string();
                    opt.observer=[](const ObserverEvent&e){return ObserverDecision{false,e.sweep.index==1&&!e.forward&&e.site==2&&!e.sweep_complete};};
                    auto first=dmrg(model,sym,opt);
                    require(first.stopped&&first.completed_sweeps==0&&first.center>0,"first mid-sweep restart stop "+name);
                    opt.resume=opt.checkpoint;
                    opt.observer=[](const ObserverEvent&e){return ObserverDecision{false,e.sweep.index==2&&e.forward&&e.site==2&&!e.sweep_complete};};
                    auto second=dmrg(model,sym,opt);
                    require(second.stopped&&second.completed_sweeps==1&&second.history.size()==1,"second mid-sweep restart stop "+name);
                    opt.observer={};auto last=dmrg(model,sym,opt);
                    require(!last.stopped&&last.completed_sweeps==3&&last.center==0&&last.history.size()==2,"restart completed sweeps "+name);
                    require(std::abs(second.energy()-reference.history[0].energy)<1e-9&&
                            std::abs(last.history[0].energy-reference.history[1].energy)<1e-9&&
                            std::abs(last.energy()-reference.history[2].energy)<1e-9,"restart energy trajectory "+name);
                    require(second.history[0].timing.calls==reference.history[0].timing.calls&&
                            last.history[0].timing.calls==reference.history[1].timing.calls&&
                            last.history[1].timing.calls==reference.history[2].timing.calls,"restart local work trajectory "+name);
                    opt.sweeps=4;auto continued=dmrg(model,sym,opt);
                    require(continued.completed_sweeps==4&&continued.history.size()==1&&
                            std::abs(continued.energy()-reference.energy())<1e-9,"restart from completed sweep "+name);
                    auto changed=model;for(auto&term:changed.terms)term.weight*=1.01;bool rejected=false;
                    try{dmrg(changed,sym,opt);}catch(const std::runtime_error&){rejected=true;}
                    require(rejected,"restart rejected a changed Hamiltonian "+name);
                    std::cout<<"{\"test\":\"restart_"<<name<<"\",\"energy_error\":"<<std::abs(continued.energy()-reference.energy())<<",\"passed\":true}\n";
                }
            };
            for(auto sym:{sector(ChargeSz{6,0}),sector(ChargeSpinSU2{6,0}),sector(Charge{6})})check_restart(H,sym);
            OpSum spin(spin_half_sites(L));
            for(const auto&b:bonds){spin.add(1.0,Sz(b.i),Sz(b.j));spin.add(0.5,Sp(b.i),Sm(b.j));spin.add(0.5,Sm(b.i),Sp(b.j));}
            for(auto sym:{sector(SpinSz{0}),sector(SpinSU2{0})})check_restart(spin,sym);
        }
        run("chain6",6,1,false,6,0,false,true);
        run("rectangle2x3",2,3,false,6,0);
        run("cylinder2x3",2,3,true,6,0);
        run("doped_chain6",6,1,false,5,1,false,true);
        run("periodic_triangle",1,3,true,2,0);
        run("extended_rectangle",2,3,false,6,0,true);
        {
            auto b=cylinder_bonds(1,3,true);
            require(b.size()==3&&b[0].i==0&&b[0].j==1&&b[1].i==0&&b[1].j==2&&b[2].i==1&&b[2].j==2,"triangle graph");
            require(cylinder_bonds(2,3,false).size()==7,"rectangle graph");
            require(cylinder_bonds(8,4,true).size()==60,"target cylinder graph");
        }

        // A nonlocal density-assisted fermion hopping, plus a registered matrix.
        {
            int L=4;auto bonds=cylinder_bonds(L,1,false);
            std::vector<Real> u(L,5),mu(L,0);
            auto H=hubbard(L,bonds,u,mu);independent_ed::ED e(L,4,0);e.hubbard(bonds,u,mu);
            H.add(0.37,cdag(0,Up),c(3,Up),n(1));
            H.add(0.37,n(1),cdag(3,Up),c(0,Up));
            e.add(0.37,{{0,true},{6,false}},1);e.add(0.37,{{6,true},{0,false}},1);
            Mat custom(4,4);custom(1,1)=1;custom(2,2)=1;custom(3,3)=2;
            H.add(0.24,local_matrix(2,custom,false,"registered_density"));
            H.add(0.17,cdag(2,Up),c(2,Up),n(2));
            for(int j=0;j<e.H.rows;++j){
                auto b=e.states[j];auto density=independent_ed::ED::occ(b,2);
                e.H(j,j)+=0.24*density+0.17*density*((b>>4)&1);
            }
            check_case("registered_and_nonlocal_product",H,e,sector(ChargeSz{4,0}),o);
        }
        {
            int L=3;auto bonds=cylinder_bonds(L,1,false);std::vector<Real>u(L,5),mu(L,0);
            auto H=hubbard(L,bonds,u,mu);
            independent_ed::ED e(L,2,0,false);e.hubbard(bonds,u,mu);
            H.add(0.41,Sp(0));H.add(0.41,Sm(0));H.add(-0.19,Sz(2));
            e.add(0.41,{{0,true},{1,false}});e.add(0.41,{{1,true},{0,false}});
            for(int k=0;k<e.H.rows;++k)e.H(k,k)-=0.19*independent_ed::ED::sz(e.states[k],2);
            check_case("charge_only_spin_flip",H,e,sector(Charge{2}),o);
        }
        check_spin(o);
        check_su2(o,dir);
        check_post_expansion(o);
        check_measurements(o.threads);
        check_state_workflow(o.threads,dir);
        {
            OpSum H(spin_half_sites(2));H.add(1.0,Sz(0));H.add(-1.0,Sz(1));
            auto opt=o;opt.cap=1;
            for(uint64_t seed:{1,2,3,2026}){
                opt.seed=seed;
                auto r=dmrg(H,SpinSz{0},opt);
                require(std::abs(r.energy()+1)<1e-12,"diagonal dimer product-state local minimum");
            }
            std::cout<<"{\"test\":\"diagonal_spin_dimer_cap1\",\"passed\":true}\n";
        }
        // Independent expected truncation weight for an actual two-site update.
        {
            std::vector<Bond>bonds{{0,1,1,0}};std::vector<Real>u(2,8),mu(2,0);
            auto H=hubbard(2,bonds,u,mu);independent_ed::ED e(2,2,0);e.hubbard(bonds,u,mu);auto exact=e.ground();
            // The four allowed basis configurations have distinct left/right charge labels.
            Real largest=0;for(auto x:exact.second)largest=std::max(largest,x*x);
            auto opt=o;opt.cap=1;auto r=dmrg(H,ChargeSz{2,0},opt);
            auto x=amplitudes(r.state,e);double actual=expectation(e.H,x)/scalar_dot(x,x);
            double expected=1-largest;
            double error=std::abs(r.history.back().discarded-expected);
            std::cout<<"{\"test\":\"dimer_truncation\",\"expected\":"<<expected<<",\"discarded\":"<<r.history.back().discarded
                <<",\"error\":"<<error<<",\"actual_energy\":"<<actual<<",\"dmrg_energy\":"<<r.energy()<<"}\n";
            require(error<1e-10,"known discarded weight");
            require(std::abs(actual-r.energy())<1e-12,"truncated energy incorrect");
            require(r.state.bonds[1].dimension()==1,"truncated cap");
        }
        {
            OpSum H(electron_sites(2));H.add(1.0,Sp(0));H.add(1.0,Sm(0));
            bool rejected=false;
            try{compile(H,sector(ChargeSz{2,0}));}catch(const std::invalid_argument&){rejected=true;}
            require(rejected,"fixed Sz did not reject spin flips");
            rejected=false;
            try{compile(H,sector(ChargeSz{1,0}));}catch(const std::invalid_argument&){rejected=true;}
            require(rejected,"invalid charge sector accepted");
            OpSum nonhermitian(electron_sites(2));nonhermitian.add(1.0,cdag(0,Up),c(1,Up));
            rejected=false;
            try{compile(nonhermitian,sector(ChargeSz{2,0}));}catch(const std::invalid_argument&){rejected=true;}
            require(rejected,"non-Hermitian model accepted");
            std::cout<<"{\"test\":\"rejected_invalid_inputs\",\"passed\":true}\n";
        }
        std::cout<<"{\"status\":\"PASS\"}\n";
        return 0;
    }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
