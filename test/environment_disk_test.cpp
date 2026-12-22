#include "aifordmrg.hpp"
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <unistd.h>

using namespace aifordmrg;
namespace {
void require(bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);}
struct Scratch {
    std::filesystem::path path;
    Scratch(){auto name=(std::filesystem::temp_directory_path()/"aifordmrg-disk-test-XXXXXX").string();std::vector<char> bytes(name.begin(),name.end());bytes.push_back(0);auto p=mkdtemp(bytes.data());if(!p)throw std::runtime_error("cannot create disk-test scratch");path=p;}
    ~Scratch(){std::error_code ec;std::filesystem::remove_all(path,ec);}
};
OpSum spin_model(int L){OpSum h(spin_half_sites(L));for(int i=0;i<L-1;++i){h.add(1,Sz(i),Sz(i+1));h.add(.5,Sp(i),Sm(i+1));h.add(.5,Sm(i),Sp(i+1));}return h;}
OpSum electron_model(int L){OpSum h(electron_sites(L));for(int i=0;i<L;++i){int j=(i+1)%L;for(auto spin:{Up,Down}){h.add(-1,cdag(i,spin),c(j,spin));h.add(-1,cdag(j,spin),c(i,spin));}h.add(4,nup(i),ndn(i));}return h;}
ComplexOpSum flux_model(int L){ComplexOpSum h(electron_sites(L));Complex t=std::polar(1.,.6/L);for(int i=0;i<L;++i){int j=(i+1)%L;for(auto spin:{Up,Down}){h.add(-t,cdag(i,spin),c(j,spin));h.add(-std::conj(t),cdag(j,spin),c(i,spin));}h.add(4,nup(i),ndn(i));}return h;}
ComplexOpSum chirality_model(int L){ComplexOpSum h(spin_model(L));for(int i=0;i<L-2;++i){int j=i+1,k=i+2; // scalar chirality, SU(2)-invariant
    h.add(Complex(0,.1),Sz(i),Sp(j),Sm(k));h.add(Complex(0,-.1),Sz(i),Sm(j),Sp(k));
    h.add(Complex(0,.1),Sp(i),Sm(j),Sz(k));h.add(Complex(0,-.1),Sm(i),Sp(j),Sz(k));
    h.add(Complex(0,.1),Sm(i),Sz(j),Sp(k));h.add(Complex(0,-.1),Sp(i),Sz(j),Sm(k));
}return h;}
template<class R> void compare(const R& ref,const R& test,const std::string& label,int max_calls,bool two_site){
    require(ref.history.size()==test.history.size(),label+" sweep count");
    for(size_t j=0;j<ref.history.size();++j){const auto& a=ref.history[j];const auto& b=test.history[j];
        require(std::abs(a.energy-b.energy)<2e-8,label+" energy trajectory");
        require(a.timing.calls>0&&b.timing.calls>0&&a.timing.calls<=uint64_t(max_calls)&&b.timing.calls<=uint64_t(max_calls),label+" fixed Krylov work limit");
        if(a.timing.calls!=b.timing.calls){
            std::cout<<label<<" sweep "<<j+1<<" matvec counts "<<a.timing.calls<<'/'<<b.timing.calls<<" energy difference "<<std::abs(a.energy-b.energy)<<'\n';
            require(!two_site,label+" two-site matvec count");
        }
        require(b.norm_error<1e-8,label+" norm");
    }
}
template<class Model,class Opt> void run_cases(const Model& h,Sector sym,Opt options,const Scratch& scratch,const std::string& label){
    options.cap=16;options.sweeps=4;options.fixed_krylov=5;options.stable_sweeps=10;options.initial_noise=1e-4;options.expansion_fraction=.25;
    options.environment_disk_path=scratch.path;options.memory_profile=true;
    if constexpr(std::is_same_v<Opt,Options>){options.environment_adjoint="roundoff";options.verify_environment=true;}
    for(const std::string algorithm:{"two-site","post-expansion"}){
        options.algorithm=algorithm;options.disk_environments=false;auto ref=dmrg(h,sym,options);
        bool two_site=algorithm=="two-site";int max_calls=2*(h.sites.count-(two_site?1:0))*options.fixed_krylov+1;
        options.disk_environments=true;
        for(bool async:{false,true}){
            options.environment_disk_async=async;options.environment_cache_bytes=0;
            auto r=dmrg(h,sym,options);auto& p=r.disk_profile;compare(ref,r,label+" "+algorithm,max_calls,two_site);
            require(p.reads>0&&p.writes>0&&p.peak_files>0&&p.peak_files<=uint64_t(h.sites.count-1),label+" fixed cut disk slots");
            require(std::filesystem::is_empty(scratch.path),label+" scratch cleanup");
            std::cout<<label<<' '<<algorithm<<" async="<<async<<" E="<<r.energy()<<" files="<<p.peak_files<<" reads="<<p.reads<<" writes="<<p.writes<<" disk="<<p.peak_file_bytes<<'\n';
        }
        options.environment_cache_bytes=1ULL<<30;
        auto cached=dmrg(h,sym,options);compare(ref,cached,label+" "+algorithm+" all cached",max_calls,two_site);require(cached.disk_profile.writes==0,label+" cache should fit");options.environment_cache_bytes=0;
        require(std::filesystem::is_empty(scratch.path),label+" cached scratch cleanup");
    }
}
template<class Model,class Opt> void restart_cases(const Model&h,Sector sym,Opt opt,const Scratch&scratch,const std::filesystem::path& out,const std::string&label){
    opt.cap=16;opt.sweeps=4;opt.fixed_krylov=5;opt.stable_sweeps=10;opt.initial_noise=1e-4;
    opt.schedule={{.sweeps=2,.cap=8,.fixed_krylov=5,.algorithm="two-site"},{.sweeps=2,.cap=16,.fixed_krylov=5,.expansion_fraction=.25,.algorithm="post-expansion"},{.sweeps=1,.cap=16,.fixed_krylov=5,.algorithm="two-site"}};
    auto reference=dmrg(h,sym,opt);opt.disk_environments=true;opt.environment_disk_path=scratch.path;opt.checkpoint=(out/(label+".restart")).string();
    if constexpr(std::is_same_v<Opt,Options>)opt.observer=[](const ObserverEvent&e){return ObserverDecision{false,e.sweep.index==3&&!e.forward&&e.site==2&&!e.sweep_complete};};
    else opt.complex_observer=[](const ComplexObserverEvent&e){return ObserverDecision{false,e.sweep.index==3&&!e.forward&&e.site==2&&!e.sweep_complete};};
    auto partial=dmrg(h,sym,opt);require(partial.stopped&&partial.completed_sweeps==2,label+" partial disk restart stop");require(std::filesystem::is_empty(scratch.path),label+" stopped scratch cleanup");
    opt.resume=opt.checkpoint;if constexpr(std::is_same_v<Opt,Options>)opt.observer={};else opt.complex_observer={};
    auto resumed=dmrg(h,sym,opt);require(resumed.completed_sweeps==5&&std::abs(reference.energy()-resumed.energy())<2e-8,label+" resumed disk energy");require(std::filesystem::is_empty(scratch.path),label+" resumed scratch cleanup");
    opt.resume.clear();opt.checkpoint=(out/(label+"-limit.restart")).string();opt.environment_disk_limit_bytes=1;
    bool failed=false;try{(void)dmrg(h,sym,opt);}catch(const std::runtime_error&e){failed=std::string(e.what()).find("environment disk limit")!=std::string::npos;}
    require(failed&&std::filesystem::is_regular_file(opt.checkpoint)&&std::filesystem::is_empty(scratch.path),label+" disk quota and failure cleanup");
    opt.environment_disk_limit_bytes=0;opt.resume=opt.checkpoint;auto recovered=dmrg(h,sym,opt);
    require(recovered.completed_sweeps==5&&std::abs(recovered.energy()-reference.energy())<2e-8,label+" disk quota recovery");
    require(std::filesystem::is_empty(scratch.path),label+" recovered scratch cleanup");
    std::cout<<label<<" disk restart and quota PASS\n";
}
}
int main(int argc,char**argv){try{
    if(argc!=3)throw std::invalid_argument("environment_disk_test OUTPUT_DIR THREADS");std::filesystem::path out=argv[1];std::filesystem::create_directories(out);int threads=std::stoi(argv[2]);Scratch scratch;std::cout<<std::setprecision(16);
    Options o;o.threads=threads;ComplexOptions z;z.threads=threads;auto e=electron_model(6);auto s=spin_model(6);auto f=flux_model(6);auto c=chirality_model(6);
    for(auto sym:{sector(ChargeSz{6,0}),sector(Charge{6}),sector(ChargeSpinSU2{6,0})}){run_cases(e,sym,o,scratch,"real-"+std::to_string(int(sym.mode)));run_cases(f,sym,z,scratch,"complex-"+std::to_string(int(sym.mode)));}
    for(auto sym:{sector(SpinSz{0}),sector(SpinSU2{0})}){run_cases(s,sym,o,scratch,"real-"+std::to_string(int(sym.mode)));run_cases(c,sym,z,scratch,"complex-"+std::to_string(int(sym.mode)));}
    restart_cases(e,sector(ChargeSpinSU2{6,0}),o,scratch,out,"real");restart_cases(f,sector(ChargeSpinSU2{6,0}),z,scratch,out,"complex");
    std::cout<<"environment disk tests PASS\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
