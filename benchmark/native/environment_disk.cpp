#include "aifordmrg.hpp"
#include <iomanip>
#include <iostream>

using namespace aifordmrg;
int main(int argc,char**argv){try{
    if(argc!=9)throw std::invalid_argument("environment_disk WARM CAP THREADS SWEEPS ALGORITHM ram|sync|async CACHE_BYTES FLUX");
    auto initial=load_complex_state(argv[1]);int cap=std::stoi(argv[2]),threads=std::stoi(argv[3]),sweeps=std::stoi(argv[4]);
    std::string mode=argv[6];Real flux=std::stod(argv[8]);
    if(initial.lattice.count!=32||initial.bonds[16].dimension()!=cap)throw std::runtime_error("expected a full-cap 8x4 electron warm state");
    int maximum=0;for(auto& b:initial.bonds)maximum=std::max(maximum,b.dimension());if(maximum!=cap)throw std::runtime_error("warm maximum dimension mismatch");
    ComplexOpSum H(electron_sites(32));for(auto b:cylinder_bonds(8,4,true)){
        Complex t=1;if(b.i/4==b.j/4&&b.j-b.i==3)t=std::polar(1.,flux);
        for(auto spin:{Up,Down}){H.add(-t,cdag(b.i,spin),c(b.j,spin));H.add(-std::conj(t),cdag(b.j,spin),c(b.i,spin));}
    }for(int i=0;i<32;++i)H.add(8,nup(i),ndn(i));
    ComplexOptions o;o.cap=cap;o.sweeps=sweeps;o.threads=threads;o.fixed_krylov=5;o.energy_tol=1e-12;o.initial_noise=0;o.stable_sweeps=sweeps+1;o.diagnostics=false;o.algorithm=argv[5];
    o.expansion_fraction=.05;o.expansion_alpha=.001;o.memory_profile=true;o.verbose=true;
    if(mode!="ram"&&mode!="sync"&&mode!="async")throw std::invalid_argument("invalid disk mode");
    o.disk_environments=mode!="ram";o.environment_disk_async=mode=="async";o.environment_cache_bytes=std::stoull(argv[7]);
    o.complex_observer=[](const ComplexObserverEvent& e){if(!e.sweep_complete&&e.site%8==0)std::cerr<<"sweep="<<e.sweep.index<<" site="<<e.site<<" forward="<<e.forward<<" seconds="<<e.sweep.timing.seconds<<'\n'<<std::flush;return ObserverDecision{};};
    std::cerr<<"Starting complex DMRG, cap="<<cap<<", mode="<<mode<<'\n'<<std::flush;
    auto r=dmrg(H,std::move(initial),o);
    std::cout<<std::setprecision(17);
    for(auto& s:r.history){auto& t=s.timing;std::cout<<"{\"type\":\"sweep\",\"sweep\":"<<s.index<<",\"energy\":"<<s.energy<<",\"max_states\":"<<s.states<<",\"center_states\":"<<s.center_states<<",\"seconds\":"<<t.seconds<<",\"matvec_seconds\":"<<t.matvec<<",\"matvec_calls\":"<<t.calls<<",\"norm_error\":"<<s.norm_error<<",\"discarded\":"<<s.discarded<<",\"peak_environment_bytes\":"<<t.peak_environment_bytes<<",\"peak_rss_bytes\":"<<t.peak_rss_bytes<<"}\n";}
    const auto& d=r.disk_profile;std::cout<<"{\"type\":\"disk_environment\",\"reads\":"<<d.reads<<",\"writes\":"<<d.writes<<",\"read_bytes\":"<<d.read_bytes<<",\"write_bytes\":"<<d.write_bytes<<",\"peak_files\":"<<d.peak_files<<",\"peak_file_bytes\":"<<d.peak_file_bytes<<",\"peak_resident_bytes\":"<<d.peak_resident_bytes<<",\"peak_io_bytes\":"<<d.peak_io_bytes<<",\"read_seconds\":"<<d.read_seconds<<",\"write_seconds\":"<<d.write_seconds<<",\"wait_seconds\":"<<d.wait_seconds<<"}\n";
    for(auto&s:r.history)if(s.center_states!=cap||s.states!=cap)throw std::runtime_error("measured sweep did not retain target cap");
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
