#include "aifordmrg.hpp"
#include <iomanip>
#include <iostream>

using namespace aifordmrg;

// J1-J2 Heisenberg cylinder. Example: spin_cylinder auto 256 6 8 0
// The first five arguments choose contraction mode, cap, sweeps, threads
// and BLAS thread budget (0 = automatic). The optional arguments expose
// the same warm starts and performance controls used by benchmark scripts.
int main(int argc,char** argv){
    try{
        if(argc<6||argc>34)throw std::invalid_argument("spin_cylinder PATH CAP SWEEPS THREADS BLAS_THREADS [MPS_EXPORT] [MPS_IMPORT] [SVD] [SVD_THREADS] [EXPORT_SWEEP] [ENVIRONMENT] [PLAN_BUILDER] [FIXED_SOLVER] [SVD_INNER] [GEMM] [SVD_BACK_INNER] [sz|su2] [2Sz|2S] [SU2_MPO] [SU2_FUSION] [ALGORITHM] [EXPANSION_FRACTION] [EXPANSION_ALPHA] [EXPANSION_CUTOFF] [VERIFY_EXPANSION] [EXPANSION_QR] [ONE_SITE_HALF] [EXPANSION_SAMPLING] [EXPANSION_RANDOM] [ENVIRONMENT_ADJOINT] [ENVIRONMENT_STRIPES] [ONE_SITE_CACHE] [ONE_SITE_LAYOUT]");
        constexpr int length=8,width=4;
        OpSum H(spin_half_sites(length*width));
        // Map (x,y) to x*width+y. Each exchange term is SU(2) invariant.
        auto exchange=[&](int i,int j,double J){
            H.add(J,Sz(i),Sz(j));
            H.add(0.5*J,Sp(i),Sm(j));
            H.add(0.5*J,Sm(i),Sp(j));
        };
        // Nearest-neighbor J1=1 and diagonal J2=0.4, periodic around y.
        for(auto b:cylinder_bonds(length,width,true))exchange(b.i,b.j,1.0);
        for(int x=0;x+1<length;++x)for(int y=0;y<width;++y){
            exchange(x*width+y,(x+1)*width+(y+1)%width,0.4);
            exchange(x*width+y,(x+1)*width+(y+width-1)%width,0.4);
        }
        // Fixed-work local solver, useful for repeatable sweep comparisons.
        Options opts;
        opts.path=argv[1];
        opts.cap=std::stoi(argv[2]);
        opts.sweeps=std::stoi(argv[3]);
        opts.threads=std::stoi(argv[4]);
        opts.blas_threads=std::stoi(argv[5]);
        opts.fixed_krylov=5;
        opts.local_tol=1e-9;
        opts.energy_tol=1e-10;
        opts.initial_noise=0;
        opts.diagnostics=false;
        opts.verbose=true;
        // Optional state export/import and advanced execution controls.
        if(argc>=7&&std::string(argv[6])!="-")opts.export_mps=argv[6];
        if(argc>=8&&std::string(argv[7])!="-")opts.import_mps=argv[7];
        if(argc>=9)opts.svd=argv[8];
        if(argc>=10)opts.svd_threads=std::stoi(argv[9]);
        if(argc>=11)opts.export_sweep=std::stoi(argv[10]);
        if(argc>=12)opts.environment=argv[11];
        if(argc>=13)opts.plan_builder=argv[12];
        if(argc>=14)opts.fixed_solver=argv[13];
        if(argc>=15)opts.svd_inner_threads=std::stoi(argv[14]);
        if(argc>=16)opts.gemm=argv[15];
        if(argc>=17)opts.svd_back_threads=std::stoi(argv[16]);
        std::cout<<std::setprecision(17);
        std::string mode=argc>=18?argv[17]:"sz";
        int spin=argc>=19?std::stoi(argv[18]):0;
        if(argc>=20)opts.su2_mpo=argv[19];
        if(argc>=21)opts.su2_fusion=argv[20];
        if(argc>=22)opts.algorithm=argv[21];
        if(argc>=23)opts.expansion_fraction=std::stod(argv[22]);
        if(argc>=24)opts.expansion_alpha=std::stod(argv[23]);
        if(argc>=25)opts.expansion_cutoff=std::stod(argv[24]);
        if(argc>=26)opts.verify_expansion=std::stoi(argv[25])!=0;
        if(argc>=27)opts.expansion_qr_method=argv[26];
        if(argc>=28)opts.one_site_half=argv[27];
        if(argc>=29)opts.expansion_sampling=argv[28];
        if(argc>=30)opts.expansion_random=argv[29];
        if(argc>=31)opts.environment_adjoint=argv[30];
        if(argc>=32)opts.environment_stripes=std::stoi(argv[31])!=0;
        if(argc>=33)opts.one_site_cache=std::stoi(argv[32])!=0;
        if(argc>=34)opts.one_site_layout=argv[33];
        // Use either total 2*Sz (Abelian) or total 2*S (SU(2)). The solver
        // builds a random MPS in this sector unless an import was supplied.
        if(mode!="sz"&&mode!="su2")throw std::invalid_argument("spin mode must be sz or su2");
        auto result=dmrg(H,mode=="su2"?sector(SpinSU2{spin}):sector(SpinSz{spin}),opts);
        // Report one JSON record per complete sweep, including actual cap,
        // energy, truncation weight and detailed performance measurements.
        for(auto& s:result.history){
            std::cout<<"{\"sweep\":"<<s.index<<",\"energy\":"<<s.energy
                <<",\"max_states\":"<<s.states<<",\"seconds\":"<<s.timing.seconds
                <<",\"full_bonds\":"<<s.full_bonds<<",\"center_states\":"<<s.center_states
                <<",\"cap_unit\":\""<<(mode=="su2"?"multiplets":"states")<<"\",\"max_full_dimension\":"<<s.full_dimension<<",\"center_full_dimension\":"<<s.center_full_dimension
                <<",\"expansion_seconds\":"<<s.timing.expansion_seconds<<",\"expansion_plan_seconds\":"<<s.timing.expansion_plan<<",\"expansion_qr_seconds\":"<<s.timing.expansion_qr<<",\"expansion_added\":"<<s.timing.expansion_added<<",\"expansion_error\":"<<s.timing.expansion_error<<",\"svd_seconds\":"<<s.timing.split<<",\"svd_factor_seconds\":"<<s.timing.svd_factor
                <<",\"half_build_seconds\":"<<s.timing.half_build<<",\"half_blocks\":"<<s.timing.half_blocks<<",\"half_environment_updates\":"<<s.timing.half_environment_updates
                <<",\"expansion_direct_groups\":"<<s.timing.expansion_direct_groups<<",\"expansion_samples_nominal\":"<<s.timing.expansion_samples_nominal
                <<",\"expansion_samples_used\":"<<s.timing.expansion_samples_used<<",\"expansion_projected_columns\":"<<s.timing.expansion_projected_columns
                <<",\"svd_groups\":"<<s.timing.svd_groups<<",\"svd_gram_groups\":"<<s.timing.svd_gram_groups
                <<",\"svd_fallback_groups\":"<<s.timing.svd_fallback_groups
                <<",\"planning_seconds\":"<<s.timing.plan<<",\"environment_seconds\":"<<s.timing.environment
                <<",\"environment_adjoint_blocks\":"<<s.timing.environment_adjoint_blocks<<",\"environment_flops\":"<<s.timing.environment_flops
                <<",\"environment_stripes\":"<<s.timing.environment_stripes<<",\"environment_stripe_gemms_saved\":"<<s.timing.environment_stripe_gemms_saved
                <<",\"sector_updates\":"<<s.timing.sector_updates<<",\"sector_stripes\":"<<s.timing.sector_stripes<<",\"sector_stripe_gemms_saved\":"<<s.timing.sector_stripe_gemms_saved
                <<",\"plan_cache_hits\":"<<s.timing.plan_cache_hits<<",\"direction_cache_hits\":"<<s.timing.direction_cache_hits
                <<",\"solve_seconds\":"<<s.timing.solve
                <<",\"linear_plan_updates\":"<<s.timing.linear_plan_updates<<",\"plan_operations\":"<<s.timing.plan_operations
                <<",\"executed_flops\":"<<s.timing.executed_flops
                <<",\"packed_gemms\":"<<s.timing.packed_gemms<<",\"packed_bytes\":"<<s.timing.packed_bytes
                <<",\"input_combinations\":"<<s.timing.input_combinations<<",\"cached_products\":"<<s.timing.cached_products
                <<",\"norm_error\":"<<s.norm_error<<",\"residual\":"<<s.residual
                <<",\"matvec_seconds\":"<<s.timing.matvec<<",\"matvec_calls\":"<<s.timing.calls
                <<",\"discarded\":"<<s.discarded<<"}\n";
        }
        return 0;
    }catch(const std::exception& e){
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
