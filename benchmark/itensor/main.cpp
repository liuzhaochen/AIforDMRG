#include "itensor/all.h"
#include <mkl.h>
#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <set>

using namespace itensor;
using Clock=std::chrono::steady_clock;
static double seconds(Clock::time_point t){
    return std::chrono::duration<double>(Clock::now()-t).count();
}
template<class T> T read_value(std::ifstream& in){
    T value{};
    in.read(reinterpret_cast<char*>(&value),sizeof(T));
    if(!in)throw std::runtime_error("truncated MPS file");
    return value;
}
static QN charge(int n,int z,bool spin){
    if(spin)return QN({"Sz",z});
    return QN({"Sz",z},{"Nf",n,-1});
}

template<class Sites>
static MPS load_mps(const std::string& path,const Sites& sites,int N,int z,bool spin=false){
    std::ifstream in(path,std::ios::binary);
    if(read_value<uint64_t>(in)!=0x3153504d464941ULL||read_value<uint32_t>(in)!=(spin?2u:1u))
        throw std::runtime_error("invalid exchange MPS header");
    int L=read_value<int32_t>(in),n=read_value<int32_t>(in),sz=read_value<int32_t>(in);
    if(L!=length(sites)||n!=N||sz!=z)throw std::runtime_error("MPS sector or length mismatch");
    struct Sector {int offset,dim;};
    std::vector<std::vector<Sector>> bonds(L+1);
    std::vector<Index> links(L+1);
    for(int i=0;i<=L;++i){
        int count=read_value<int32_t>(in),offset=0;
        std::vector<QNInt> qns;
        for(int j=0;j<count;++j){
            int np=read_value<int32_t>(in),zp=read_value<int32_t>(in),d=read_value<int32_t>(in);
            if(d<=0)throw std::runtime_error("invalid sector dimension");
            // Shift prefix charges to place the total flux at the known
            // orthogonality center, site 1.
            qns.emplace_back(charge(np-N,zp-z,spin),d);
            bonds[i].push_back({offset,d});
            offset+=d;
        }
        if(i>0&&i<L)links[i]=Index(std::move(qns),Out,TagSet("Link,l="+std::to_string(i)));
        else if(count!=1||offset!=1)throw std::runtime_error("invalid boundary bond");
    }

    MPS psi(L);
    for(int i=1;i<=L;++i){
        std::vector<Index> inds;
        if(i>1)inds.push_back(links[i-1]);
        inds.push_back(sites(i));
        if(i<L)inds.push_back(dag(links[i]));
        ITensor A(i==1?charge(N,z,spin):charge(0,0,spin),IndexSet(inds));
        int count=read_value<int32_t>(in);
        for(int b=0;b<count;++b){
            int p=read_value<int32_t>(in),l=read_value<int32_t>(in),r=read_value<int32_t>(in);
            auto left=bonds[i-1].at(l),right=bonds[i].at(r);
            for(int col=0;col<right.dim;++col)for(int row=0;row<left.dim;++row){
                double value=read_value<double>(in);
                if(i==1)A.set(sites(i)(p+1),links[i](right.offset+col+1),value);
                else if(i==L)A.set(links[i-1](left.offset+row+1),sites(i)(p+1),value);
                else A.set(links[i-1](left.offset+row+1),sites(i)(p+1),links[i](right.offset+col+1),value);
            }
        }
        psi.set(i,std::move(A));
    }
    if(in.peek()!=EOF)throw std::runtime_error("unexpected data at end of MPS file");
    psi.leftLim(0);
    psi.rightLim(2);
    if(totalQN(psi)!=charge(N,z,spin))throw std::runtime_error("imported MPS has wrong total QN");
    return psi;
}

static MPO hubbard(const Electron& sites,int lx,int ly,bool periodic,double U,double t){
    std::set<std::pair<int,int>> bonds;
    auto add=[&](int a,int b){if(a!=b)bonds.emplace(std::min(a,b),std::max(a,b));};
    for(int x=0;x<lx;++x)for(int y=0;y<ly;++y){
        int i=x*ly+y+1;
        if(x+1<lx)add(i,i+ly);
        if(y+1<ly)add(i,i+1);
        else if(periodic)add(i,x*ly+1);
    }
    AutoMPO a(sites);
    for(auto [i,j]:bonds){
        a+=-t,"Cdagup",i,"Cup",j;
        a+=-t,"Cdagup",j,"Cup",i;
        a+=-t,"Cdagdn",i,"Cdn",j;
        a+=-t,"Cdagdn",j,"Cdn",i;
    }
    for(int i=1;i<=lx*ly;++i)a+=U,"Nupdn",i;
    return toMPO(a);
}

static MPO spin_j1j2(const SpinHalf& sites,int lx,int ly,bool periodic){
    AutoMPO a(sites);
    auto exchange=[&](int i,int j,double J){
        a+=J,"Sz",i,"Sz",j;
        a+=0.5*J,"S+",i,"S-",j;
        a+=0.5*J,"S-",i,"S+",j;
    };
    std::set<std::pair<int,int>> nearest;
    auto add=[&](int i,int j){if(i!=j)nearest.emplace(std::min(i,j),std::max(i,j));};
    for(int x=0;x<lx;++x)for(int y=0;y<ly;++y){
        int i=x*ly+y+1;
        if(x+1<lx)add(i,i+ly);
        if(y+1<ly)add(i,i+1);
        else if(periodic)add(i,x*ly+1);
    }
    for(auto[i,j]:nearest)exchange(i,j,1.);
    for(int x=0;x+1<lx;++x)for(int y=0;y<ly;++y)for(int dy:{-1,1}){
        int v=y+dy;
        if(periodic)v=(v+ly)%ly;
        if(v>=0&&v<ly)exchange(x*ly+y+1,(x+1)*ly+v+1,0.4);
    }
    return toMPO(a);
}

class BenchObserver : public DMRGObserver {
    const MPO& H;
    Clock::time_point start;
    double previous=INFINITY,discarded=0,tolerance;
    int stable=0,maxdim=0,cap;
public:
    BenchObserver(const MPS& psi,const MPO& h,double tol,int maxdim)
      : DMRGObserver(psi),H(h),start(Clock::now()),tolerance(tol),cap(maxdim){}
    void measure(const Args& a) override{
        discarded=std::max(discarded,spectrum().truncerr());
        maxdim=std::max(maxdim,spectrum().numEigsKept());
    }
    bool checkDone(const Args& a) override{
        double wall=seconds(start);
        auto measure_start=Clock::now();
        double n2=inner(psi(),psi());
        double energy=inner(psi(),H,psi())/n2;
        double measure_seconds=seconds(measure_start);
        int full=0;
        for(int i=1;i<length(psi());++i)full+=dim(linkIndex(psi(),i))==cap;
        if(!std::isfinite(energy)||std::abs(n2-1)>1e-8)
            throw std::runtime_error("invalid sweep state");
        std::cout<<"{\"type\":\"sweep\",\"sweep\":"<<a.getInt("Sweep")
            <<",\"energy\":"<<energy<<",\"local_energy\":"<<a.getReal("Energy")
            <<",\"seconds\":"<<wall<<",\"measure_seconds\":"<<measure_seconds
            <<",\"discarded\":"<<discarded<<",\"norm_error\":"<<std::abs(n2-1)
            <<",\"max_states\":"<<maxdim<<",\"full_bonds\":"<<full
            <<",\"center_states\":"<<dim(linkIndex(psi(),length(psi())/2))<<"}"<<std::endl;
        stable=(std::abs(energy-previous)/length(psi())<tolerance)?stable+1:0;
        previous=energy;
        discarded=0;maxdim=0;
        start=Clock::now();
        return stable>=2;
    }
};

int main(int argc,char** argv){
    try{
        if(argc!=14&&argc!=15)throw std::runtime_error("arguments: MPS LX LY periodic N twoSz cap sweeps niter omp_threads mkl_threads energy_tol errgoal [spin-j1j2]");
        bool spin=argc==15;
        if(spin&&std::string(argv[14])!="spin-j1j2")throw std::runtime_error("unknown model");
        int lx=std::stoi(argv[2]),ly=std::stoi(argv[3]),periodic=std::stoi(argv[4]);
        int N=std::stoi(argv[5]),z=std::stoi(argv[6]),cap=std::stoi(argv[7]),nsweep=std::stoi(argv[8]);
        int niter=std::stoi(argv[9]),omp_threads=std::stoi(argv[10]),mkl_threads=std::stoi(argv[11]);
        double tol=std::stod(argv[12]),errgoal=std::stod(argv[13]);
        omp_set_dynamic(0);omp_set_num_threads(omp_threads);
        mkl_set_dynamic(0);mkl_set_num_threads(mkl_threads);
        std::cout<<std::setprecision(17);
        auto t=Clock::now();
        MPO H;
        MPS psi;
        if(spin){
            auto sites=SpinHalf(lx*ly,{"ConserveQNs",true,"ConserveSz",true});
            H=spin_j1j2(sites,lx,ly,periodic);
            psi=load_mps(argv[1],sites,N,z,true);
        }else{
            auto sites=Electron(lx*ly,{"ConserveNf",true,"ConserveSz",true});
            H=hubbard(sites,lx,ly,periodic,8.,1.);
            psi=load_mps(argv[1],sites,N,z);
        }
        auto n2=inner(psi,psi);
        auto e=inner(psi,H,psi)/n2;
        int full=0;
        for(int i=1;i<length(psi);++i)full+=dim(linkIndex(psi,i))==cap;
        if(std::abs(n2-1)>1e-8)throw std::runtime_error("invalid initial MPS norm");
        std::cout<<"{\"type\":\"input\",\"initial_energy\":"<<e<<",\"initial_norm\":"<<n2
            <<",\"setup_seconds\":"<<seconds(t)<<",\"cap_states\":"<<cap<<",\"niter\":"<<niter
            <<",\"omp_threads\":"<<omp_threads<<",\"mkl_threads\":"<<mkl_threads
            <<",\"initial_max_states\":"<<maxLinkDim(psi)<<",\"initial_full_bonds\":"<<full
            <<",\"initial_center_states\":"<<dim(linkIndex(psi,length(psi)/2))
            <<",\"mpo_maxdim\":"<<maxLinkDim(H)<<",\"energy_tol\":"<<tol<<",\"errgoal\":"<<errgoal<<"}"<<std::endl;
        auto sweeps=Sweeps(nsweep);
        sweeps.maxdim()=cap;
        sweeps.mindim()=1;
        sweeps.cutoff()=0.;
        sweeps.niter()=niter;
        sweeps.noise()=0.;
        BenchObserver obs(psi,H,tol,cap);
        auto start=Clock::now();
        dmrg(psi,H,sweeps,obs,{"Silent",true,"RespectDegenerate",false,"ErrGoal",errgoal});
        std::cout<<"{\"type\":\"summary\",\"dmrg_seconds\":"<<seconds(start)
            <<",\"energy\":"<<inner(psi,H,psi)/inner(psi,psi)<<"}"<<std::endl;
        return 0;
    }catch(const std::exception& e){
        std::cerr<<e.what()<<std::endl;
        return 1;
    }
}
