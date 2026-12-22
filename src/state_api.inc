State random_mps(Sites sites,Sector sym,int cap,uint64_t seed){
    if(cap<1)throw std::invalid_argument("invalid random MPS cap");
    Options o;o.cap=cap;o.seed=seed;return initial_state(compile(OpSum(sites),sym),o);
}
State product_mps(Sites sites,Sector sym,ArrayView<const int> physical,ArrayView<const int> bond_twoS){
    const int L=sites.count;auto h=compile(OpSum(sites),sym);bool reduced=reduced_spin(sym.mode);
    if(physical.size()!=size_t(L)||(!bond_twoS.size()?false:!reduced||bond_twoS.size()!=size_t(L+1)))
        throw std::invalid_argument("invalid product configuration or SU(2) fusion path");
    std::vector<std::set<Q>> reachable(L+1);reachable[0].insert({0,0});
    if(bond_twoS.size()&&bond_twoS[0]!=0)throw std::invalid_argument("invalid initial fusion irrep");
    for(int i=0;i<L;++i){
        int p=physical[i];if(p<0||p>=int(h.physical.size()))throw std::invalid_argument("invalid physical state index");
        for(auto q:reachable[i]){
            auto candidates=reduced?su2::fuse(q,h.physical[p]):std::vector<Q>{q+h.physical[p]};
            for(auto r:candidates)if(!bond_twoS.size()||r.z==bond_twoS[i+1])reachable[i+1].insert(r);
        }
    }
    if(!reachable[L].count(sym.target))throw std::invalid_argument("product configuration cannot reach target sector");
    State s{std::move(h),std::vector<BlockSpace>(L+1),std::vector<SiteTensor>(L)};
    Q q=sym.target;s.bonds[L]={{q},{1}};
    for(int i=L-1;i>=0;--i){
        int p=physical[i];auto& r=reachable[i];
        auto it=std::find_if(r.begin(),r.end(),[&](Q l){return reduced?su2::fuses(l,s.H.physical[p],q):l+s.H.physical[p]==q;});
        if(it==r.end())throw std::logic_error("unreachable product fusion path");
        q=*it;s.bonds[i]={{q},{1}};s.sites[i].blocks.push_back({p,0,0,identity(1)});s.sites[i].index(int(s.H.physical.size()),1,1);
    }
    return s;
}
void normalize_mps(State&s,const MeasurementOptions&o){
    check_measurement(s,o);MeasurementThreads budget(o.threads);
    Real n=state_norm_squared(s,o);
    for(auto&block:s.sites[std::max(0,o.center)].blocks)scale(1/std::sqrt(n),block.a.data);
}
void save_state(const std::filesystem::path&path,const State&s){
    if(s.sites.empty())throw std::invalid_argument("cannot save an empty MPS");
    Real n=0,error=0;for(const auto&b:s.sites.front().blocks)n+=dot(b.a.data,b.a.data);
    for(size_t i=1;i<s.sites.size();++i)error=std::max(error,canonical_error(s.sites[i],s.bonds[i],false));
    if(!std::isfinite(n)||std::abs(n-1)>1e-8||error>1e-8)throw std::invalid_argument("state exchange requires a normalized right-canonical MPS with center zero");
    save_mps(path.string(),s);
}
State load_state(const std::filesystem::path&path){
    std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("cannot open MPS: "+path.string());
    if(get<uint64_t>(in)!=0x3153504d464941ULL)throw std::runtime_error("invalid MPS file");
    Mode mode;SiteKind kind;switch(get<uint32_t>(in)){
        case 1:mode=Mode::ChargeSz;kind=SiteKind::Electron;break;
        case 2:mode=Mode::SpinSz;kind=SiteKind::SpinHalf;break;
        case 3:mode=Mode::ChargeSpinSU2;kind=SiteKind::Electron;break;
        case 4:mode=Mode::SpinSU2;kind=SiteKind::SpinHalf;break;
        case 5:mode=Mode::Charge;kind=SiteKind::Electron;break;
        default:throw std::runtime_error("unsupported MPS symmetry format");
    }
    int L=get<int32_t>(in),n=get<int32_t>(in),z=get<int32_t>(in);
    auto h=compile(OpSum({kind,L}),{mode,{n,z}});in.seekg(0);
    Real canonical=0;return read_mps(in,std::move(h),std::numeric_limits<int>::max(),0,canonical);
}
