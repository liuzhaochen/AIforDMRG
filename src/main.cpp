#include "solver.hpp"
#include "examples.hpp"
#include <iomanip>
#include <iostream>
#include <csignal>
#include <fstream>
#include <map>
#include <sstream>
#include <string_view>

using namespace aifordmrg;
static volatile std::sig_atomic_t stop_signal=0;
static void request_stop(int signal){stop_signal=signal;}
static std::vector<SweepStage> read_schedule(const std::string&path){
    std::ifstream in(path);if(!in)throw std::runtime_error("cannot open sweep schedule: "+path);
    std::vector<SweepStage> stages;std::string line;
    while(std::getline(in,line)){
        line=line.substr(0,line.find('#'));std::istringstream row(line);row>>std::ws;if(row.eof())continue;
        SweepStage stage;int cap,fixed;Real cutoff,fraction,alpha;
        if(!(row>>stage.sweeps>>cap>>fixed>>stage.algorithm>>cutoff))throw std::invalid_argument("schedule row requires sweeps cap fixed_krylov algorithm cutoff [fraction alpha]");
        stage.cap=cap;stage.fixed_krylov=fixed;stage.cutoff=cutoff;
        row>>std::ws;if(!row.eof()){
            if(!(row>>fraction>>alpha))throw std::invalid_argument("incomplete schedule expansion controls");
            stage.expansion_fraction=fraction;stage.expansion_alpha=alpha;row>>std::ws;
            if(!row.eof())throw std::invalid_argument("unexpected sweep schedule field");
        }
        stages.push_back(std::move(stage));
    }
    if(stages.empty())throw std::invalid_argument("empty sweep schedule");return stages;
}
static void print_observables(const State&s,const OpSum&H,int threads,int center,int anchor,int cut,bool measure_variance,bool share){
    const int L=H.sites.count;MeasurementProfile profile;MeasurementOptions o{threads,center,share,&profile};std::vector<OpSum> ops;
    for(int i=0;i<L;++i){
        OpSum density(H.sites),doublon(H.sites),spin(H.sites),density_pair(H.sites),pair(H.sites);
        density.add(1,n(i));doublon.add(1,double_occ(i));
        spin.add(1,Sz(anchor),Sz(i));spin.add(.5,Sp(anchor),Sm(i));spin.add(.5,Sm(anchor),Sp(i));
        density_pair.add(1,n(anchor),n(i));pair.add(1,cdag(anchor,Up),cdag(anchor,Down),c(i,Down),c(i,Up));
        ops.push_back(std::move(density));ops.push_back(std::move(doublon));ops.push_back(std::move(spin));ops.push_back(std::move(density_pair));ops.push_back(std::move(pair));
    }
    auto values=expectations(s,ops,o);
    std::cout<<"{\"type\":\"measurement_profile\",\"seconds\":"<<profile.seconds<<",\"operator_transfers\":"<<profile.operator_transfers<<",\"shared_transfers\":"<<profile.shared_transfers<<",\"density_transfers\":"<<profile.density_transfers<<"}\n";
    for(int i=0;i<L;++i)std::cout<<"{\"type\":\"observable\",\"site\":"<<i<<",\"anchor\":"<<anchor<<",\"density\":"<<values[5*i]<<",\"double_occupancy\":"<<values[5*i+1]
        <<",\"spin_correlation\":"<<values[5*i+2]<<",\"density_correlation\":"<<values[5*i+3]<<",\"connected_density_correlation\":"<<values[5*i+3]-values[5*anchor]*values[5*i]<<",\"onsite_pair_correlation\":"<<values[5*i+4]<<"}\n";
    std::cout<<"{\"type\":\"entropy\",\"cut\":"<<cut<<",\"entropy\":"<<entanglement_entropy(s,cut,o)<<"}\n";
    if(measure_variance)std::cout<<"{\"type\":\"variance\",\"variance\":"<<variance(s,H,o)<<"}\n";
}
static void print_sweep(const Sweep&s,bool reduced){
    auto&t=s.timing;
    std::cout<<"{\"type\":\"sweep\",\"sweep\":"<<s.index<<",\"energy\":"<<s.energy
        <<",\"local_energy\":"<<s.local_energy<<",\"residual\":"<<s.residual<<",\"discarded\":"<<s.discarded
        <<",\"norm_error\":"<<s.norm_error<<",\"canonical_error\":"<<s.canonical_error<<",\"captured_plan_error\":"<<s.captured_plan_error<<",\"max_states\":"<<s.states
        <<",\"seconds\":"<<t.seconds<<",\"planning_seconds\":"<<t.plan<<",\"matvec_seconds\":"<<t.matvec
        <<",\"solve_seconds\":"<<t.solve<<",\"svd_seconds\":"<<t.split<<",\"environment_seconds\":"<<t.environment
        <<",\"expansion_seconds\":"<<t.expansion_seconds<<",\"expansion_plan_seconds\":"<<t.expansion_plan
        <<",\"expansion_sketch_worker_seconds\":"<<t.expansion_sketch<<",\"expansion_adjoint_worker_seconds\":"<<t.expansion_adjoint
        <<",\"expansion_factor_worker_seconds\":"<<t.expansion_factor<<",\"expansion_qr_seconds\":"<<t.expansion_qr
        <<",\"expansion_added\":"<<t.expansion_added<<",\"expansion_updates\":"<<t.expansion_updates<<",\"expansion_skipped\":"<<t.expansion_skipped<<",\"expansion_error\":"<<t.expansion_error
        <<",\"expansion_incremental_groups\":"<<t.expansion_incremental_groups<<",\"expansion_qr_fallback_groups\":"<<t.expansion_qr_fallback_groups
        <<",\"expansion_direct_groups\":"<<t.expansion_direct_groups<<",\"expansion_sketch_certified\":"<<t.expansion_sketch_certified
        <<",\"expansion_random_worker_seconds\":"<<t.expansion_random_seconds<<",\"expansion_random_values\":"<<t.expansion_random_values
        <<",\"expansion_samples_nominal\":"<<t.expansion_samples_nominal<<",\"expansion_samples_used\":"<<t.expansion_samples_used
        <<",\"expansion_rank_limited_groups\":"<<t.expansion_rank_limited_groups<<",\"expansion_empty_groups\":"<<t.expansion_empty_groups
        <<",\"expansion_columns_nominal\":"<<t.expansion_columns_nominal<<",\"expansion_columns_used\":"<<t.expansion_columns_used
        <<",\"expansion_projected_columns\":"<<t.expansion_projected_columns<<",\"expansion_transfer_flops_saved\":"<<t.expansion_transfer_flops_saved
        <<",\"expansion_sketch_flops\":"<<t.expansion_sketch_flops<<",\"expansion_sketch_gemms\":"<<t.expansion_sketch_gemms
        <<",\"expansion_adjoint_flops\":"<<t.expansion_adjoint_flops<<",\"expansion_adjoint_gemms\":"<<t.expansion_adjoint_gemms
        <<",\"half_build_seconds\":"<<t.half_build<<",\"half_raw_terms\":"<<t.half_raw_terms<<",\"half_blocks\":"<<t.half_blocks
        <<",\"half_recipes\":"<<t.half_recipes<<",\"half_bytes\":"<<t.half_bytes<<",\"half_environment_updates\":"<<t.half_environment_updates<<",\"half_plan_error\":"<<t.half_plan_error
        <<",\"half_environment_graph_attempts\":"<<t.half_environment_graph_attempts<<",\"half_environment_graph_updates\":"<<t.half_environment_graph_updates
        <<",\"environment_stripes\":"<<t.environment_stripes<<",\"environment_stripe_gemms_saved\":"<<t.environment_stripe_gemms_saved
        <<",\"sector_updates\":"<<t.sector_updates<<",\"sector_stripes\":"<<t.sector_stripes<<",\"sector_stripe_gemms_saved\":"<<t.sector_stripe_gemms_saved
        <<",\"svd_layout_seconds\":"<<t.svd_layout<<",\"svd_factor_seconds\":"<<t.svd_factor<<",\"svd_backtransform_seconds\":"<<t.svd_backtransform
        <<",\"plan_enumeration_seconds\":"<<t.plan_enumeration<<",\"plan_pack_seconds\":"<<t.plan_pack<<",\"join_seconds\":"<<t.join_seconds
        <<",\"plan_cache_hits\":"<<t.plan_cache_hits<<",\"plan_cache_misses\":"<<t.plan_cache_misses
        <<",\"direction_cache_hits\":"<<t.direction_cache_hits
        <<",\"linear_plan_updates\":"<<t.linear_plan_updates<<",\"plan_operations\":"<<t.plan_operations
        <<",\"packed_gemms\":"<<t.packed_gemms<<",\"packed_bytes\":"<<t.packed_bytes
        <<",\"input_combinations\":"<<t.input_combinations<<",\"cached_products\":"<<t.cached_products<<",\"full_products\":"<<t.full_products
        <<",\"environment_plan_seconds\":"<<t.environment_plan<<",\"environment_apply_seconds\":"<<t.environment_apply
        <<",\"environment_flops\":"<<t.environment_flops<<",\"environment_gemms\":"<<t.environment_gemms
        <<",\"environment_identity_blocks\":"<<t.environment_identity_blocks<<",\"environment_fused_groups\":"<<t.environment_fused_groups
        <<",\"environment_adjoint_blocks\":"<<t.environment_adjoint_blocks<<",\"environment_adjoint_elements\":"<<t.environment_adjoint_elements
        <<",\"environment_adjoint_flops_estimate\":"<<t.environment_adjoint_flops_estimate<<",\"environment_adjoint_seconds\":"<<t.environment_adjoint_seconds
        <<",\"environment_adjoint_proof_seconds\":"<<t.environment_adjoint_proof_seconds
        <<",\"environment_cache_hits\":"<<t.environment_cache_hits<<",\"environment_cached_products\":"<<t.environment_cached_products<<",\"environment_graph_updates\":"<<t.environment_graph_updates<<",\"environment_graph_cache_hits\":"<<t.environment_graph_cache_hits
        <<",\"environment_error\":"<<t.environment_error
        <<",\"svd_groups\":"<<t.svd_groups<<",\"svd_gram_groups\":"<<t.svd_gram_groups<<",\"svd_fallback_groups\":"<<t.svd_fallback_groups
        <<",\"svd_adaptive_updates\":"<<t.svd_adaptive_updates<<",\"svd_big_jobs\":"<<t.svd_big_jobs<<",\"svd_medium_jobs\":"<<t.svd_medium_jobs<<",\"svd_adaptive_back_updates\":"<<t.svd_adaptive_back_updates
        <<",\"svd_eigenvector_fallback_groups\":"<<t.svd_eigenvector_fallback_groups
        <<",\"svd_gram_corrected_groups\":"<<t.svd_gram_corrected_groups<<",\"svd_qr_groups\":"<<t.svd_qr_groups
        <<",\"full_bonds\":"<<s.full_bonds<<",\"center_states\":"<<s.center_states
        <<",\"matvec_calls\":"<<t.calls<<",\"gemms\":"<<t.gemms<<",\"useful_flops\":"<<t.flops
        <<",\"baseline_flops\":"<<t.baseline_flops<<",\"executed_flops\":"<<t.executed_flops
        <<",\"split_output_blocks\":"<<t.split_output_blocks<<",\"split_output_tasks\":"<<t.split_output_tasks<<",\"output_tile_tasks\":"<<t.output_tile_tasks
        <<",\"baseline_calls\":"<<t.path_calls[0]<<",\"micro_calls\":"<<t.path_calls[1]
        <<",\"group_calls\":"<<t.path_calls[2]<<",\"fused_calls\":"<<t.path_calls[3]<<",\"tile_calls\":"<<t.path_calls[4]<<",\"panel_updates\":"<<t.panel_updates
        <<",\"adaptive_updates\":"<<t.adaptive_updates<<",\"row_updates\":"<<t.row_updates<<",\"orthog_seconds\":"<<t.orthogonalization
        <<",\"orthog_panel_bytes\":"<<t.orthog_panel_bytes<<",\"orthog_passes\":"<<t.orthog_passes
        <<",\"orthog_iterations\":"<<t.orthog_iterations<<",\"identity_terms\":"<<t.identity_terms
        <<",\"retry_updates\":"<<t.retry_updates<<",\"retry_max_residual\":"<<t.retry_max_residual
        <<",\"max_full_dimension\":"<<s.full_dimension<<",\"center_full_dimension\":"<<s.center_full_dimension
        <<",\"peak_mps_bytes\":"<<t.peak_mps_bytes<<",\"peak_environment_bytes\":"<<t.peak_environment_bytes
        <<",\"peak_local_elements\":"<<t.peak_local_elements<<",\"peak_rss_bytes\":"<<t.peak_rss_bytes
        <<",\"peak_plan_bytes\":"<<t.peak_plan_bytes<<",\"peak_fixed_krylov_panel_bytes\":"<<t.peak_fixed_krylov_panel_bytes;
    if(reduced)std::cout<<",\"max_multiplets\":"<<s.states<<",\"center_multiplets\":"<<s.center_states;
    std::cout<<"}\n";
}
int main(int argc,char**argv){
    try{
        std::cout<<std::setprecision(17);
        if(argc<2||std::string_view(argv[1])=="--help"){
            std::cout<<"dmrg hubbard [--length 6] [--width 1] [--periodic 0] [--N 6] [--mode chargesz|charge|chargesu2] [--sz 0] [--twoS 0] [--cap 128] [--sweeps 6] [--threads 1] [--algorithm two-site|post-expansion] [--one-site-half auto|off|operators|all] [--one-site-split auto|off|balanced|fine|tile|tile-coarse] [--half-environment auto|local|global] [--expansion-fraction 0.1] [--expansion-alpha 0.02] [--expansion-cutoff 1e-12] [--expansion-qr incremental|full|direct] [--expansion-sampling legacy|rank|support] [--expansion-random scalar|batch] [--verify-expansion 0] [--capture path] [--capture-bond index] [--capture-sweep index]\n"
                <<"  --path auto|B|micro|group|group-right|fused|fused-right|tile|tile-right|tile-panel|outer-panel|double-panel|identity-fused|identity-cache|identity-numa|identity-lpt|identity-dynamic|identity-merge|identity-mixed|identity-mixed-merge|identity-mixed-dynamic|identity-mixed-local|identity-mixed-input|identity-mixed-merge-input|identity-mixed-cache|identity-mixed-input-cache|identity-mixed-cache-numa|identity-mixed-input-cache-numa|identity-mixed-input-cache-copyless|identity-global|identity-global-input|identity-global-full|identity-global-copyless|identity-global-numa|identity-global-pipeline|identity-global-fused|identity-global-direct-input|identity-global-affinity|identity-global-reuse|identity-global-split|identity-global-split-fine|identity-global-output-tile|identity-global-output-tile-coarse [--cache-ratio -1] [--micro-cutoff 32768] [--tile-bytes 2097152] [--blas-threads 0] [--orthog auto|mgs|gemv|adaptive|row|row-avx] [--fixed-krylov dimension] [--fixed-solver auto|davidson|projected] [--import-mps path] [--export-mps path] [--export-sweep index]\n"
                <<"  --svd auto|auto-classic|serial|parallel|qr|gram|gram-all|gram-range|gram-partial|gram-mrrr|auto-dc|auto-min|auto-dc-min|auto-mrrr|auto-partial|auto-inverse|auto-twist [--svd-schedule auto|uniform|adaptive|tiered|adaptive-both] [--svd-threads 0] [--svd-inner 1] [--svd-back-inner 0] [--svd-gram-min 1] [--svd-trace path]\n"
                <<"  --environment auto|serial|parallel|identity|fused|reusable|graph [--environment-adjoint auto|off|exact|roundoff] [--environment-threads 0] [--verify-environment 0] --plan-builder auto|legacy|compiled|cached|merged|linear --gemm auto|direct|packed|packed-all [--gemm-pack-ratio 8]\n"
                <<"  --su2-mpo auto|raw|proportional|rank --su2-fusion left|pair [--export-expanded-mps path]\n"
                <<"  --environment-stripes 0|1 --one-site-cache 0|1 --one-site-layout auto|legacy|fused|fused-replica\n"
                <<"  --compact-environments 0|1 --memory-profile 0|1 --checkpoint PATH --resume PATH --checkpoint-sweeps N --checkpoint-seconds S --time-limit-seconds S\n"
                <<"  --environment-storage full|adjoint\n"
                <<"  --disk-environments 0|1 --environment-disk-path /tmp --environment-disk-async 0|1 --environment-cache-bytes N --environment-disk-limit-bytes N\n"
                <<"  --schedule FILE --truncation-cutoff WEIGHT --measure 0|1 --measure-anchor SITE --entropy-cut BOND --variance 0|1 --measure-only 0|1 --measurement-prefix-sharing 0|1\n"
                <<"  --save-state FILE (save the final completed MPS, including early convergence)\n"
                <<"dmrg replay PATH [REPETITIONS=100] [THREADS=1] [EXECUTION] [MICRO_CUTOFF=32768] [TILE_BYTES=2097152] [GEMM] [CACHE_RATIO=8] [REFERENCE=scalar|blas]\n";
            return 0;
        }
        if(std::string_view(argv[1])=="replay"){
            if(argc<3||argc>11)throw std::invalid_argument("dmrg replay PATH [REPETITIONS] [THREADS] [EXECUTION] [MICRO_CUTOFF] [TILE_BYTES] [GEMM] [CACHE_RATIO] [REFERENCE]");
            int threads=argc>=5?std::stoi(argv[4]):1,cutoff=argc>=7?std::stoi(argv[6]):32768;
            std::string execution=argc>=6?argv[5]:"B";
            size_t tile_bytes=argc>=8?std::stoull(argv[7]):2097152;
            std::string gemm=argc>=9?argv[8]:"direct";
            int cache_ratio=argc>=10?std::stoi(argv[9]):8;
            std::string ref=argc>=11?argv[10]:"scalar";
            if(ref!="scalar"&&ref!="blas")throw std::invalid_argument("invalid replay reference");
            auto r=replay(argv[2],argc>=4?std::stoi(argv[3]):100,threads,execution,cutoff,tile_bytes,gemm,cache_ratio,ref=="blas");
            std::cout<<"{\"type\":\"replay\",\"vector_size\":"<<r.n<<",\"operations\":"<<r.operations
                <<",\"repetitions\":"<<r.repetitions<<",\"threads\":"<<threads<<",\"path\":\""<<execution<<"\",\"resolved_path\":\""<<r.resolved_path<<"\",\"micro_cutoff\":"<<cutoff
                <<",\"seconds\":"<<r.seconds<<",\"flops_per_call\":"<<r.flops<<",\"baseline_flops\":"<<r.baseline_flops
                <<",\"executed_flops\":"<<r.executed_flops<<",\"gemms_per_call\":"<<r.gemms<<",\"plan_seconds\":"<<r.plan_seconds
                <<",\"fixed_bytes\":"<<r.fixed_bytes<<",\"workspace_bytes\":"<<r.workspace_bytes<<",\"tiles\":"<<r.tiles<<",\"tile_bytes\":"<<tile_bytes
                <<",\"identity_matrices\":"<<r.identity_matrices<<",\"identity_terms\":"<<r.identity_terms<<",\"replicas\":"<<r.replicas<<",\"gemm\":\""<<gemm<<"\",\"packed_gemms\":"<<r.packed_gemms<<",\"packed_bytes\":"<<r.packed_bytes
                <<",\"input_combinations\":"<<r.input_combinations<<",\"cached_products\":"<<r.cached_products<<",\"full_products\":"<<r.full_products<<",\"cache_ratio\":"<<cache_ratio
                <<",\"reference\":\""<<ref<<"\""<<",\"remote_intermediate_bytes\":"<<r.remote_intermediate_bytes<<",\"first_tasks\":"<<r.first_tasks<<",\"output_tasks\":"<<r.output_tasks<<",\"split_output_blocks\":"<<r.split_output_blocks<<",\"split_output_tasks\":"<<r.split_output_tasks<<",\"output_tile_tasks\":"<<r.output_tile_tasks<<",\"partial_output_bytes\":"<<r.partial_output_bytes<<",\"max_output_cost\":"<<r.max_output_cost
                <<",\"zero_seconds\":"<<r.zero_seconds<<",\"pack_seconds\":"<<r.pack_seconds
                <<",\"first_seconds\":"<<r.first_seconds<<",\"first_wait_seconds\":"<<r.first_wait_seconds
                <<",\"output_seconds\":"<<r.output_seconds<<",\"output_wait_seconds\":"<<r.output_wait_seconds
                <<",\"recorded_error\":"<<r.reference_error<<",\"random_error\":"<<r.random_error<<",\"checksum\":"<<r.checksum<<"}\n";
            return 0;
        }
        if(std::string_view(argv[1])!="hubbard")throw std::invalid_argument("unknown command");
        std::map<std::string,std::string> args;
        for(int i=2;i<argc;i+=2){
            if(i+1==argc||std::string_view(argv[i]).substr(0,2)!="--")throw std::invalid_argument("options require --key value");
            args.emplace(std::string(argv[i]).substr(2),argv[i+1]);
        }
        auto string=[&](const std::string&k,const std::string&v){
            auto it=args.find(k);if(it==args.end())return v;auto t=it->second;args.erase(it);return t;};
        auto integer=[&](const std::string&k,int v){return std::stoi(string(k,std::to_string(v)));};
        auto bytes=[&](const std::string&k){auto value=string(k,"0");size_t end=0;if(value.empty()||value[0]=='-')throw std::invalid_argument("invalid byte budget: "+k);auto n=std::stoull(value,&end);if(end!=value.size())throw std::invalid_argument("invalid byte budget: "+k);return uint64_t(n);};
        auto real=[&](const std::string&k,Real v){auto text=string(k,"");return text.empty()?v:std::stod(text);};
        int length=integer("length",6),width=integer("width",1),periodic=integer("periodic",0);
        if(length<1||width<1||length*width<2)throw std::invalid_argument("invalid lattice");
        bool has_sz=args.count("sz"),has_spin=args.count("twoS");
        int L=length*width,N=integer("N",L),sz=integer("sz",N%2),twoS=integer("twoS",N%2);Real U=real("U",8),t=real("t",1),V=real("V",0);
        Options o;o.cap=integer("cap",128);o.sweeps=integer("sweeps",6);o.threads=integer("threads",1);
        o.algorithm=string("algorithm","two-site");o.expansion_fraction=real("expansion-fraction",0.1);o.expansion_alpha=real("expansion-alpha",0.02);o.expansion_cutoff=real("expansion-cutoff",1e-12);o.expansion_qr_method=string("expansion-qr",o.expansion_qr_method);o.expansion_sampling=string("expansion-sampling",o.expansion_sampling);o.expansion_random=string("expansion-random",o.expansion_random);o.verify_expansion=integer("verify-expansion",0)!=0;
        o.one_site_half=string("one-site-half","auto");
        o.one_site_split=string("one-site-split","auto");
        o.half_environment=string("half-environment","auto");
        o.environment_stripes=integer("environment-stripes",0)!=0;
        o.one_site_cache=integer("one-site-cache",1)!=0;
        o.one_site_layout=string("one-site-layout","auto");
        o.path=string("path","auto");o.gemm=string("gemm","auto");o.gemm_pack_ratio=integer("gemm-pack-ratio",8);o.micro_cutoff=integer("micro-cutoff",32768);
        o.tile_bytes=std::stoull(string("tile-bytes","2097152"));
        o.blas_threads=integer("blas-threads",0);o.orthog=string("orthog","auto");
        o.environment=string("environment","auto");o.environment_threads=integer("environment-threads",0);
        o.environment_adjoint=string("environment-adjoint",o.environment_adjoint);
        o.environment_storage=string("environment-storage",o.environment_storage);
        o.plan_builder=string("plan-builder","auto");o.verify_environment=integer("verify-environment",0)!=0;
        o.su2_mpo=string("su2-mpo","auto");
        o.su2_fusion=string("su2-fusion","left");
        o.cache_ratio=integer("cache-ratio",-1);
        o.svd=string("svd","auto");o.svd_schedule=string("svd-schedule","auto");o.svd_threads=integer("svd-threads",0);o.svd_inner_threads=integer("svd-inner",1);o.svd_back_threads=integer("svd-back-inner",0);o.svd_trace=string("svd-trace","");
        o.svd_gram_min=integer("svd-gram-min",1);
        o.krylov=integer("krylov",40);o.max_matvec=integer("max-matvec",1000);o.local_tol=real("local-tol",2e-12);
        o.fixed_krylov=integer("fixed-krylov",0);
        o.fixed_solver=string("fixed-solver","auto");
        o.truncation_cutoff=real("truncation-cutoff",0);
        auto schedule_path=string("schedule","");
        if(!schedule_path.empty()){
            o.schedule=read_schedule(schedule_path);o.sweeps=0;
            for(auto&stage:o.schedule){if(stage.sweeps<1||stage.sweeps>std::numeric_limits<int>::max()-o.sweeps)throw std::invalid_argument("invalid schedule length");o.sweeps+=stage.sweeps;}
        }
        bool measure=integer("measure",0)!=0,measure_only=integer("measure-only",0)!=0,measure_variance=integer("variance",0)!=0;
        bool share_measurement=integer("measurement-prefix-sharing",1)!=0;
        int anchor=integer("measure-anchor",0),entropy_cut=integer("entropy-cut",L/2);
        if(anchor<0||anchor>=L||entropy_cut<1||entropy_cut>=L)throw std::invalid_argument("invalid measurement site or cut");
        o.energy_tol=real("energy-tol",1e-11);o.initial_noise=real("initial-noise",1e-4);o.seed=std::stoull(string("seed","2026"));
        o.stable_sweeps=integer("stable-sweeps",2);o.diagnostics=integer("diagnostics",1)!=0;o.verbose=true;
        o.capture=string("capture","");o.capture_bond=integer("capture-bond",-1);o.capture_sweep=integer("capture-sweep",0);
        o.export_mps=string("export-mps","");o.export_sweep=integer("export-sweep",0);
        o.export_expanded_mps=string("export-expanded-mps","");
        auto save_final=string("save-state","");
        o.import_mps=string("import-mps","");
        o.compact_environments=integer("compact-environments",1)!=0;o.memory_profile=integer("memory-profile",0)!=0;
        o.disk_environments=integer("disk-environments",0)!=0;o.environment_disk_async=integer("environment-disk-async",1)!=0;
        o.environment_disk_path=string("environment-disk-path","/tmp");o.environment_cache_bytes=bytes("environment-cache-bytes");o.environment_disk_limit_bytes=bytes("environment-disk-limit-bytes");
        o.checkpoint=string("checkpoint","");o.resume=string("resume","");
        o.checkpoint_sweeps=integer("checkpoint-sweeps",1);o.checkpoint_seconds=real("checkpoint-seconds",0);
        o.time_limit_seconds=real("time-limit-seconds",0);
        if(!save_final.empty()&&(save_final==o.checkpoint||save_final==o.resume||save_final==o.export_mps||save_final==o.export_expanded_mps))throw std::invalid_argument("save-state overlaps another output or restart path");
        if(measure_only&&(o.import_mps.empty()||!o.resume.empty()||!o.checkpoint.empty()||!o.export_mps.empty()||!o.export_expanded_mps.empty()||!o.schedule.empty()))
            throw std::invalid_argument("measurement-only requires import-mps and no DMRG scheduling or checkpoint options");
        if(o.time_limit_seconds>0&&o.checkpoint.empty()&&o.resume.empty())throw std::invalid_argument("time limit requires checkpoint or resume path");
        if(!o.checkpoint.empty()||!o.resume.empty()){
            std::signal(SIGUSR1,request_stop);std::signal(SIGTERM,request_stop);std::signal(SIGINT,request_stop);
            o.observer=[](const ObserverEvent&){return ObserverDecision{false,stop_signal!=0};};
        }
        o.verify_captured_plan=integer("verify-captured-plan",0)!=0;
        std::string mode=string("mode","chargesz");
        if(mode!="chargesz"&&mode!="charge"&&mode!="chargesu2")throw std::invalid_argument("mode must be chargesz, charge or chargesu2");
        bool reduced=mode=="chargesu2";
        if((reduced&&has_sz)||(!reduced&&has_spin))throw std::invalid_argument("use --twoS for chargesu2 and --sz for chargesz");
        if(!args.empty())throw std::invalid_argument("unknown option: "+args.begin()->first);
        auto bonds=cylinder_bonds(length,width,periodic!=0);
        for(auto&b:bonds){b.t=t;b.V=V;}
        std::vector<Real> u(L,U),mu(L,0);
        auto H=hubbard(L,bonds,u,mu);
        std::cout<<"{\"type\":\"input\",\"length\":"<<length<<",\"width\":"<<width<<",\"periodic\":"<<periodic
            <<",\"N\":"<<N<<(reduced?",\"twoS\":":",\"twoSz\":")<<(reduced?twoS:sz)<<",\"mode\":\""<<mode<<"\",\"U\":"<<U<<",\"t\":"<<t<<",\"V\":"<<V
            <<",\"cap_unit\":\""<<(reduced?"multiplets":"states")<<"\",\""<<(reduced?"cap_multiplets":"cap_states")<<"\":"<<o.cap<<",\"sweeps\":"<<o.sweeps<<",\"threads\":"<<o.threads<<",\"path\":\""<<o.path<<"\",\"micro_cutoff\":"<<o.micro_cutoff
            <<",\"blas_threads\":"<<o.blas_threads<<",\"gemm\":\""<<o.gemm<<"\",\"gemm_pack_ratio\":"<<o.gemm_pack_ratio<<",\"cache_ratio\":"<<o.cache_ratio<<",\"orthog\":\""<<o.orthog<<"\",\"tile_bytes\":"<<o.tile_bytes<<",\"seed\":"<<o.seed
            <<",\"svd\":\""<<o.svd<<"\",\"svd_schedule\":\""<<o.svd_schedule<<"\",\"svd_threads\":"<<o.svd_threads<<",\"svd_inner_threads\":"<<o.svd_inner_threads<<",\"svd_back_threads\":"<<o.svd_back_threads<<",\"svd_gram_min\":"<<o.svd_gram_min
            <<",\"environment\":\""<<o.environment<<"\",\"environment_adjoint\":\""<<o.environment_adjoint<<"\",\"environment_storage\":\""<<o.environment_storage<<"\",\"environment_threads\":"<<o.environment_threads<<",\"plan_builder\":\""<<o.plan_builder<<"\",\"su2_mpo\":\""<<o.su2_mpo<<"\",\"su2_fusion\":\""<<o.su2_fusion<<"\""
            <<",\"algorithm\":\""<<o.algorithm<<"\",\"one_site_half\":\""<<o.one_site_half<<"\",\"one_site_split\":\""<<o.one_site_split<<"\",\"half_environment\":\""<<o.half_environment<<"\",\"environment_stripes\":"<<o.environment_stripes<<",\"one_site_cache\":"<<o.one_site_cache<<",\"one_site_layout\":\""<<o.one_site_layout<<"\",\"expansion_fraction\":"<<o.expansion_fraction<<",\"expansion_alpha\":"<<o.expansion_alpha<<",\"expansion_cutoff\":"<<o.expansion_cutoff<<",\"expansion_qr\":\""<<o.expansion_qr_method<<"\",\"expansion_sampling\":\""<<o.expansion_sampling<<"\",\"expansion_random\":\""<<o.expansion_random<<"\",\"krylov\":"<<o.krylov<<",\"fixed_krylov\":"<<o.fixed_krylov<<",\"fixed_solver\":\""<<o.fixed_solver<<"\",\"max_matvec\":"<<o.max_matvec<<",\"local_tol\":"<<o.local_tol
            <<",\"energy_tol\":"<<o.energy_tol<<",\"initial_noise\":"<<o.initial_noise<<",\"stable_sweeps\":"<<o.stable_sweeps<<",\"diagnostics\":"<<o.diagnostics
            <<",\"compact_environments\":"<<o.compact_environments<<",\"memory_profile\":"<<o.memory_profile
            <<",\"disk_environments\":"<<o.disk_environments<<",\"environment_disk_async\":"<<o.environment_disk_async<<",\"environment_cache_bytes\":"<<o.environment_cache_bytes<<",\"environment_disk_limit_bytes\":"<<o.environment_disk_limit_bytes
            <<",\"checkpoint_sweeps\":"<<o.checkpoint_sweeps<<",\"checkpoint_seconds\":"<<o.checkpoint_seconds<<",\"time_limit_seconds\":"<<o.time_limit_seconds
            <<",\"truncation_cutoff\":"<<o.truncation_cutoff<<",\"measure_only\":"<<measure_only<<",\"measurement_prefix_sharing\":"<<share_measurement<<",\"schedule\":[";
        for(size_t j=0;j<o.schedule.size();++j){auto&s=o.schedule[j];if(j)std::cout<<",";
            std::cout<<"{\"sweeps\":"<<s.sweeps<<",\"cap\":"<<*s.cap<<",\"fixed_krylov\":"<<*s.fixed_krylov<<",\"algorithm\":\""<<s.algorithm<<"\",\"cutoff\":"<<*s.cutoff;
            if(s.expansion_fraction)std::cout<<",\"expansion_fraction\":"<<*s.expansion_fraction<<",\"expansion_alpha\":"<<*s.expansion_alpha;
            std::cout<<"}";}
        std::cout<<"]}\n"<<std::flush;
        auto sym=reduced?sector(ChargeSpinSU2{N,twoS}):mode=="chargesz"?sector(ChargeSz{N,sz}):sector(Charge{N});
        Result r;
        if(measure_only){
            r.state=load_state(o.import_mps);
            if(r.state.H.sector.mode!=sym.mode||r.state.H.sector.target!=sym.target||r.state.H.sites.kind!=H.sites.kind||r.state.H.sites.count!=L)throw std::invalid_argument("measurement MPS lattice or sector mismatch");
            r.state.H=compile(H,sym);r.last_completed_energy=expectation(r.state,H,{o.threads,0});
        }else r=dmrg(H,sym,o);
        for(auto&s:r.history)print_sweep(s,reduced);
        if(o.disk_environments){const auto& d=r.disk_profile;std::cout<<"{\"type\":\"disk_environment\",\"reads\":"<<d.reads<<",\"writes\":"<<d.writes<<",\"read_bytes\":"<<d.read_bytes<<",\"write_bytes\":"<<d.write_bytes
            <<",\"cache_hits\":"<<d.cache_hits<<",\"cache_misses\":"<<d.cache_misses<<",\"peak_files\":"<<d.peak_files<<",\"peak_file_bytes\":"<<d.peak_file_bytes<<",\"peak_resident_bytes\":"<<d.peak_resident_bytes<<",\"peak_io_bytes\":"<<d.peak_io_bytes
            <<",\"read_seconds\":"<<d.read_seconds<<",\"write_seconds\":"<<d.write_seconds<<",\"wait_seconds\":"<<d.wait_seconds<<"}\n";}
        if(!r.stopped&&!save_final.empty())save_state(save_final,r.state);
        if(!r.stopped&&(measure||measure_only))print_observables(r.state,H,o.threads,r.center,anchor,entropy_cut,measure_variance,share_measurement);
        else if(!r.stopped&&measure_variance)std::cout<<"{\"type\":\"variance\",\"variance\":"<<variance(r.state,H,{o.threads,r.center})<<"}\n";
        std::cout<<"{\"type\":\"summary\",\"converged\":"<<(r.converged?"true":"false")<<",\"stopped\":"<<(r.stopped?"true":"false")
            <<",\"completed_sweeps\":"<<r.completed_sweeps<<",\"center\":"<<r.center<<",\"energy\":";
        if(std::isfinite(r.energy()))std::cout<<r.energy();else std::cout<<"null";
        std::cout<<",\"mpo_dimensions\":[";
        for(size_t i=0;i<r.state.H.flux.size();++i){if(i)std::cout<<",";std::cout<<r.state.H.flux[i].size();}
        std::cout<<"],\"bonds\":[";
        for(size_t i=0;i<r.state.bonds.size();++i){
            if(i)std::cout<<",";
            auto&b=r.state.bonds[i];std::cout<<"{\"dimension\":"<<b.dimension()<<",\"full_dimension\":"<<b.full_dimension(sym.mode)<<",\"sectors\":[";
            for(size_t j=0;j<b.labels.size();++j){if(j)std::cout<<",";std::cout<<"["<<b.labels[j].n<<","<<b.labels[j].z<<","<<b.dims[j]<<"]";}
            std::cout<<"]}";
        }
        std::cout<<"]}\n";
        return r.stopped?75:0;
    }catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<"\n";return 1;}
}
