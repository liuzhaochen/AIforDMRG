#pragma once
#include "model.hpp"
#include <filesystem>
#include <functional>
#include <random>
#include <limits>
#include <optional>

namespace aifordmrg {
struct BlockSpace {
    std::vector<Q> labels;
    std::vector<int> dims;
    int dimension() const;
    int full_dimension(Mode mode) const;
    int find(Q q) const;
};
struct TensorBlock {int p,left,right;Mat a;};
struct SiteTensor {
    std::vector<TensorBlock> blocks;
    std::vector<int> lookup;
    int nl=0,nr=0,d=0;
    const Mat* find(int p,int l,int r)const;
    Mat* find(int p,int l,int r);
    void index(int physical,int left,int right);
};
struct State {
    Compiled H;
    std::vector<BlockSpace> bonds;
    std::vector<SiteTensor> sites;
    Real amplitude(ArrayView<const int> config) const;
    Real amplitude(ArrayView<const int> config,int twoM) const;
};
struct MeasurementProfile {
    uint64_t operator_transfers=0,shared_transfers=0,density_transfers=0;
    double seconds=0;
};
struct MeasurementOptions {
    int threads=1;
    // -1 contracts both sides explicitly. Otherwise this is the known
    // mixed-canonical center, including for observer states.
    int center=-1;
    bool share_prefix=true;
    MeasurementProfile* profile=nullptr;
};
struct SchmidtValue {
    Q sector;
    Real probability;
    int degeneracy;
};
Real overlap(const State&bra,const State&ket,int threads=1);
Real expectation(const State&,const OpSum&,const MeasurementOptions& options={});
std::vector<Real> expectations(const State&,const std::vector<OpSum>&,const MeasurementOptions& options={});
Real variance(const State&,const OpSum&,const MeasurementOptions& options={});
std::vector<SchmidtValue> schmidt_spectrum(const State&,int cut,const MeasurementOptions& options={});
Real entanglement_entropy(const State&,int cut,const MeasurementOptions& options={});
struct ObserverEvent;
struct ObserverDecision {bool checkpoint=false,stop=false;};
struct DiskEnvironmentProfile {
    uint64_t reads=0,writes=0,read_bytes=0,write_bytes=0,cache_hits=0,cache_misses=0;
    uint64_t peak_files=0,peak_file_bytes=0,peak_resident_bytes=0,peak_io_bytes=0;
    double read_seconds=0,write_seconds=0,wait_seconds=0;
};
struct SweepStage {
    int sweeps=1;
    std::optional<int> cap,krylov,fixed_krylov;
    std::optional<Real> cutoff,local_tol,expansion_fraction,expansion_alpha;
    std::string algorithm;
};
struct Options {
    int cap=128,sweeps=6,krylov=40,max_matvec=1000;
    int fixed_krylov=0;
    std::string algorithm="two-site";
    std::string one_site_half="auto";
    std::string one_site_split="auto";
    std::string half_environment="auto";
    bool environment_stripes=false,one_site_cache=true;
    std::string one_site_layout="auto";
    std::string expansion_qr_method="direct";
    std::string expansion_sampling="support";
    std::string expansion_random="batch";
    Real expansion_fraction=0.1,expansion_alpha=0.02,expansion_cutoff=1e-12;
    std::optional<Real> expansion_strength;
    Real truncation_cutoff=0;
    std::vector<SweepStage> schedule;
    bool verify_expansion=false;
    std::string fixed_solver="auto";
    Real local_tol=2e-12,energy_tol=1e-11,initial_noise=1e-4;
    uint64_t seed=2026;
    int threads=1;
    std::string path="auto";
    std::string gemm="auto";
    int gemm_pack_ratio=8;
    int cache_ratio=-1;
    int micro_cutoff=32768;
    size_t tile_bytes=2097152;
    int blas_threads=0;
    std::string orthog="auto";
    std::string environment="auto";
    std::string environment_adjoint="auto";
    std::string environment_storage="adjoint";
    std::string plan_builder="auto";
    std::string su2_mpo="auto";
    std::string su2_fusion="left";
    int environment_threads=0;
    bool verify_environment=false;
    std::string svd="auto";
    std::string svd_schedule="auto";
    int svd_threads=0;
    int svd_inner_threads=1;
    int svd_back_threads=0;
    int svd_gram_min=1;
    std::string svd_trace;
    std::string capture;
    int capture_sweep=0,capture_bond=-1;
    std::string export_mps;
    std::string export_expanded_mps;
    std::string import_mps;
    int export_sweep=0;
    bool compact_environments=true,memory_profile=false;
    bool disk_environments=false,environment_disk_async=true;
    std::filesystem::path environment_disk_path="/tmp";
    uint64_t environment_cache_bytes=0,environment_disk_limit_bytes=0;
    std::string checkpoint,resume;
    int checkpoint_sweeps=1;
    Real checkpoint_seconds=0,time_limit_seconds=0;
    std::function<ObserverDecision(const ObserverEvent&)> observer;
    bool diagnostics=true,verbose=false,verify_captured_plan=false;
    // Require two consecutive full sweeps with energy change below tolerance.
    int stable_sweeps=2;
};
struct Timing {
    double plan=0,matvec=0,solve=0,split=0,environment=0,seconds=0,orthogonalization=0;
    double svd_layout=0,svd_factor=0,svd_backtransform=0;
    double plan_enumeration=0,plan_pack=0,join_seconds=0;
    double expansion_seconds=0,expansion_plan=0,expansion_sketch=0,expansion_adjoint=0,expansion_factor=0,expansion_qr=0;
    double expansion_random_seconds=0;
    uint64_t expansion_random_values=0;
    uint64_t expansion_updates=0,expansion_skipped=0,expansion_added=0;
    uint64_t expansion_incremental_groups=0,expansion_qr_fallback_groups=0;
    uint64_t expansion_direct_groups=0,expansion_sketch_certified=0;
    uint64_t expansion_samples_nominal=0,expansion_samples_used=0,expansion_rank_limited_groups=0;
    uint64_t expansion_empty_groups=0,expansion_columns_nominal=0,expansion_columns_used=0,expansion_projected_columns=0;
    uint64_t expansion_transfer_flops_saved=0;
    uint64_t expansion_sketch_flops=0,expansion_sketch_gemms=0,expansion_adjoint_flops=0,expansion_adjoint_gemms=0;
    Real expansion_error=0;
    double half_build=0;
    uint64_t half_raw_terms=0,half_blocks=0,half_recipes=0,half_bytes=0,half_environment_updates=0;
    uint64_t half_environment_graph_attempts=0,half_environment_graph_updates=0;
    uint64_t environment_stripes=0,environment_stripe_gemms_saved=0;
    uint64_t sector_stripes=0,sector_stripe_gemms_saved=0,sector_updates=0;
    Real half_plan_error=0;
    uint64_t plan_cache_hits=0,plan_cache_misses=0;
    uint64_t direction_cache_hits=0;
    uint64_t linear_plan_updates=0,plan_operations=0;
    uint64_t packed_gemms=0,packed_bytes=0;
    uint64_t input_combinations=0,cached_products=0,full_products=0;
    double environment_plan=0,environment_apply=0;
    uint64_t environment_flops=0,environment_gemms=0,environment_identity_blocks=0,environment_fused_groups=0;
    uint64_t environment_adjoint_blocks=0,environment_adjoint_elements=0,environment_adjoint_flops_estimate=0;
    double environment_adjoint_seconds=0,environment_adjoint_proof_seconds=0;
    uint64_t environment_cache_hits=0,environment_cached_products=0,environment_graph_updates=0,environment_graph_cache_hits=0;
    Real environment_error=0;
    uint64_t svd_groups=0,svd_gram_groups=0,svd_fallback_groups=0,svd_eigenvector_fallback_groups=0;
    uint64_t svd_gram_corrected_groups=0,svd_qr_groups=0;
    uint64_t svd_adaptive_updates=0,svd_big_jobs=0,svd_medium_jobs=0,svd_adaptive_back_updates=0;
    uint64_t calls=0,gemms=0,flops=0,baseline_flops=0,executed_flops=0;
    uint64_t split_output_blocks=0,split_output_tasks=0,output_tile_tasks=0;
    std::array<uint64_t,5> path_calls{};
    uint64_t orthog_panel_bytes=0,orthog_passes=0,orthog_iterations=0;
    uint64_t identity_terms=0;
    int panel_updates=0,adaptive_updates=0,row_updates=0;
    int retry_updates=0;
    Real retry_max_residual=0;
    uint64_t peak_mps_bytes=0,peak_environment_bytes=0,peak_local_elements=0,peak_rss_bytes=0;
    uint64_t peak_plan_bytes=0,peak_fixed_krylov_panel_bytes=0;
};
struct Sweep {
    int index=0,states=0;
    int full_bonds=0,center_states=0;
    int full_dimension=0,center_full_dimension=0;
    Real energy=0,local_energy=0,residual=0,discarded=0,norm_error=0,canonical_error=0,captured_plan_error=0;
    Timing timing;
};
struct ObserverEvent {
    const State& state;
    const Sweep& sweep;
    int site,center;
    bool forward,sweep_complete;
};
struct Result {
    State state;
    std::vector<Sweep> history;
    bool converged=false,stopped=false;
    int completed_sweeps=0,center=0;
    Real last_completed_energy=std::numeric_limits<Real>::quiet_NaN();
    DiskEnvironmentProfile disk_profile;
    Real energy()const{return history.empty()?last_completed_energy:history.back().energy;}
};
Result dmrg(const OpSum&,Sector,const Options& options={});
template<class Sym> Result dmrg(const OpSum&h,Sym sym,const Options&o={}){return dmrg(h,sector(sym),o);}
Result dmrg(const OpSum&,State initial,const Options& options={});
State random_mps(Sites,Sector,int cap=1,uint64_t seed=2026);
State product_mps(Sites,Sector,ArrayView<const int> physical,ArrayView<const int> bond_twoS={});
template<class Sym> State random_mps(Sites s,Sym sym,int cap=1,uint64_t seed=2026){return random_mps(s,sector(sym),cap,seed);}
template<class Sym> State product_mps(Sites s,Sym sym,ArrayView<const int> physical,ArrayView<const int> bond_twoS={}){return product_mps(s,sector(sym),physical,bond_twoS);}
void normalize_mps(State&,const MeasurementOptions& options={});
void save_state(const std::filesystem::path&,const State&);
State load_state(const std::filesystem::path&);
struct ReplayResult {
    int n=0,operations=0,repetitions=0;
    Real reference_error=0,random_error=0,checksum=0;
    double seconds=0;
    uint64_t flops=0,baseline_flops=0,executed_flops=0,gemms=0,fixed_bytes=0,workspace_bytes=0,tiles=0,identity_matrices=0,identity_terms=0,replicas=1;
    uint64_t packed_gemms=0,packed_bytes=0;
    uint64_t input_combinations=0,cached_products=0,full_products=0;
    double plan_seconds=0;
    double zero_seconds=0, pack_seconds=0, first_seconds=0, first_wait_seconds=0, output_seconds=0, output_wait_seconds=0;
    uint64_t first_tasks=0,output_tasks=0,max_output_cost=0,remote_intermediate_bytes=0;
    uint64_t split_output_blocks=0,split_output_tasks=0,partial_output_bytes=0,output_tile_tasks=0;
    std::string resolved_path;
};
ReplayResult replay(const std::filesystem::path&,int repetitions,int threads,const std::string& path="B",int micro_cutoff=32768,size_t tile_bytes=2097152,const std::string& gemm="direct",int cache_ratio=8,bool blas_reference=false);
Real verify_row_projection(int n,int width,int threads,bool avx);
}
