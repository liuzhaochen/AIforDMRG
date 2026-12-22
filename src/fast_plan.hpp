#pragma once
#include "model.hpp"
#include <immintrin.h>
#include <mkl.h>
#include <omp.h>
#include <numeric>
#include <memory>
#include <limits>
#include <unordered_map>
#include <atomic>
#include <deque>
#include <chrono>
#include <exception>
#include <iterator>
#include <sys/syscall.h>
#include <unistd.h>

namespace aifordmrg {
struct Operation {
    const Mat* L;const Mat* R;
    size_t x,y;
    Real alpha;
    bool left_first;
    ScalarChannel left_identity,right_identity;
};

namespace fast {
inline int pad4(int x){return (x+3)&~3;}
inline size_t pad8(size_t x){return (x+7)&~size_t(7);}

// All A and C rows are padded to four doubles. B is column major with
// its real K entries in each column. Each register holds four output rows.
template<int V,int J,bool Add>
inline void tile(const Real*a,int lda,const Real*b,int ldb,Real*c,int ldc,int k,Real alpha){
    __m256d accum[J][V];
    #pragma unroll
    for(int j=0;j<J;++j)
        #pragma unroll
        for(int v=0;v<V;++v)accum[j][v]=_mm256_setzero_pd();
    for(int p=0;p<k;++p){
        __m256d av[V];
        #pragma unroll
        for(int v=0;v<V;++v)av[v]=_mm256_loadu_pd(a+size_t(p)*lda+4*v);
        #pragma unroll
        for(int j=0;j<J;++j){
            __m256d bv=_mm256_broadcast_sd(b+size_t(j)*ldb+p);
            #pragma unroll
            for(int v=0;v<V;++v)accum[j][v]=_mm256_fmadd_pd(av[v],bv,accum[j][v]);
        }
    }
    const __m256d av=_mm256_set1_pd(alpha);
    #pragma unroll
    for(int j=0;j<J;++j)
        #pragma unroll
        for(int v=0;v<V;++v){
            auto dst=c+size_t(j)*ldc+4*v;
            if constexpr(Add)_mm256_storeu_pd(dst,_mm256_fmadd_pd(av,accum[j][v],_mm256_loadu_pd(dst)));
            else _mm256_storeu_pd(dst,_mm256_mul_pd(av,accum[j][v]));
        }
}
template<int J,bool Add>
inline void columns(const Real*a,int lda,const Real*b,int ldb,Real*c,int ldc,int m,int k,Real alpha){
    int i=0;
    for(;i+8<=m;i+=8)tile<2,J,Add>(a+i,lda,b,ldb,c+i,ldc,k,alpha);
    if(i<m)tile<1,J,Add>(a+i,lda,b,ldb,c+i,ldc,k,alpha);
}
template<bool Add>
inline void mm(int m,int n,int k,const Real*a,int lda,const Real*b,int ldb,Real*c,int ldc,Real alpha,int cutoff){
    if(cutoff>0&&k==1){
        if(alpha==1||alpha==-1){
            for(int j=0;j<n;++j){
                auto v=_mm256_set1_pd(alpha*b[size_t(j)*ldb]);
                Real* dest=c+size_t(j)*ldc;
                for(int i=0;i<m;i+=4){
                    auto x=_mm256_loadu_pd(a+i);
                    if constexpr(Add)_mm256_storeu_pd(dest+i,_mm256_fmadd_pd(x,v,_mm256_loadu_pd(dest+i)));
                    else _mm256_storeu_pd(dest+i,_mm256_mul_pd(x,v));
                }
            }
            return;
        }
        const __m256d scale=_mm256_set1_pd(alpha);
        for(int j=0;j<n;++j){
            const auto v=_mm256_broadcast_sd(b+size_t(j)*ldb);
            Real* dest=c+size_t(j)*ldc;
            for(int i=0;i<m;i+=4){
                auto product=_mm256_mul_pd(_mm256_loadu_pd(a+i),v);
                if constexpr(Add)_mm256_storeu_pd(dest+i,_mm256_fmadd_pd(scale,product,_mm256_loadu_pd(dest+i)));
                else _mm256_storeu_pd(dest+i,_mm256_mul_pd(scale,product));
            }
        }
        return;
    }
    if(cutoff<=0||uint64_t(m)*n*k>uint64_t(cutoff)){
        if(n==1){
            cblas_dgemv(CblasColMajor,CblasNoTrans,m,k,alpha,a,lda,b,1,Add?1:0,c,1);
            return;
        }
        cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,m,n,k,alpha,a,lda,b,ldb,Add?1:0,c,ldc);
        return;
    }
    int j=0;
    for(;j+4<=n;j+=4)columns<4,Add>(a,lda,b+size_t(j)*ldb,ldb,c+size_t(j)*ldc,ldc,m,k,alpha);
    switch(n-j){
        case 3:columns<3,Add>(a,lda,b+size_t(j)*ldb,ldb,c+size_t(j)*ldc,ldc,m,k,alpha);break;
        case 2:columns<2,Add>(a,lda,b+size_t(j)*ldb,ldb,c+size_t(j)*ldc,ldc,m,k,alpha);break;
        case 1:columns<1,Add>(a,lda,b+size_t(j)*ldb,ldb,c+size_t(j)*ldc,ldc,m,k,alpha);break;
    }
}
inline void weighted_copy(Real*dest,const Real*src,size_t size,Real factor){
    __m256d a=_mm256_set1_pd(factor);
    for(size_t p=0;p<size;p+=4)_mm256_storeu_pd(dest+p,_mm256_mul_pd(a,_mm256_loadu_pd(src+p)));
}
inline void weighted_add(Real*dest,const Real*src,size_t size,Real factor){
    __m256d a=_mm256_set1_pd(factor);
    for(size_t p=0;p<size;p+=4)_mm256_storeu_pd(dest+p,_mm256_fmadd_pd(a,_mm256_loadu_pd(src+p),_mm256_loadu_pd(dest+p)));
}
struct Free {void operator()(Real*p)const{mkl_free(p);}};
struct Buffer {
    std::unique_ptr<Real,Free> ptr;
    size_t capacity=0;
    void resize(size_t n){
        if(!n){ptr.reset();capacity=0;return;}
        if(n>std::numeric_limits<size_t>::max()/sizeof(Real))throw std::length_error("contraction workspace size overflow");
        ptr.reset(static_cast<Real*>(mkl_malloc(n*sizeof(Real),64)));
        if(!ptr)throw std::bad_alloc();
        capacity=n;
    }
    void ensure(size_t n){if(n&&(!ptr||capacity<n))resize(n);}
    Real* data(){return ptr.get();}
    const Real* data()const{return ptr.get();}
};
struct PackedWorkspace {
    std::vector<Buffer> buffers;
    std::vector<size_t> capacity;
    void ensure(int replicas,size_t words){
        if(int(buffers.size())<replicas){buffers.resize(replicas);capacity.resize(replicas);}
        for(int r=0;r<replicas;++r)if(capacity[r]<words){
            buffers[r].resize(words);
            capacity[r]=words;
        }
    }
};
struct FastWorkspace {
    Buffer input,intermediate,scratch,fixed_replicas,partial_output;
    size_t input_stride=0,fixed_stride=0,scratch_stride=0;
    int replicas=0,threads=0;
};
struct Block {
    size_t original,offset;
    int m,n,ld;
};
struct Matrix {
    size_t offset;
    int m,n,ld;
    bool identity=false;
    Real scale=0;
};
struct Term {
    int l,r,in,out;
    Real alpha;
    bool left;
    int cached=-1;
    int packed=-1;
};
struct First {
    int matrix,in;
    size_t offset;
    int m,n,ld;
    uint64_t cost;
    bool left=true;
};
struct Contribution {int first;Real alpha;};
struct Group {
    int outer,out;
    std::vector<Contribution> terms;
    bool left=true;
    int packed=-1;
    int full=-1;
    int linear_count=0;
    uint64_t cost=0;
    bool spatial=false;
};
struct Task {
    int out;
    std::vector<int> work;
    uint64_t cost=0;
    size_t partial=size_t(-1);
    int tile_begin=0,tile_extent=0;
};
struct OutputReduction {int out;std::vector<size_t> partials;};
struct PackedA {
    int matrix,m,n,k;
    Real alpha;
    size_t offset,words;
    int uses;
};
struct InputCombination {
    std::vector<std::pair<int,Real>> terms;
};
struct FullProduct {
    int l,r,in,m,n,ld;
    size_t offset;
    uint64_t cost;
    bool left;
};
struct TileInput {int first;size_t offset;};
struct TileContribution {size_t offset;Real alpha;};
struct TileGroup {
    int outer,m,n,ld;
    std::vector<TileContribution> terms;
};
struct TileOutput {int out;std::vector<TileGroup> groups;};
struct Panel {
    int matrix,rows,k,n;
    size_t output;
    std::vector<int> inputs;
};
struct WorkTile {
    std::vector<TileInput> first;
    std::vector<Panel> panels;
    std::vector<TileOutput> outputs;
    size_t size=0;
    uint64_t cost=0;
};
struct InnerPanel {
    int group,col,n,k,ldb;
    size_t left;
};
struct OuterPanel {
    int out,k,ldb;
    size_t right;
    std::vector<InnerPanel> inner;
};

// Combine fixed matrices before applying the operator: if the input,
// output and opposite matrix agree, sum the varying matrices once.
// Equal normalized combinations are shared across physical block pairs.
static inline std::vector<Operation> combine_fixed_operands(const std::vector<Operation>& ops,
        bool left,std::deque<Mat>& storage,int threads){
    struct Source {const Mat* matrix;ScalarChannel proof;};
    std::unordered_map<const Mat*,int> ids;
    std::vector<Source> sources;
    ids.reserve(ops.size()/4+1);
    auto source_id=[&](const Mat* matrix,ScalarChannel proof){
        auto[it,added]=ids.emplace(matrix,int(sources.size()));
        if(added)sources.push_back({matrix,proof});
        return it->second;
    };
    struct Bucket {Operation op;std::vector<std::pair<int,Real>> terms;};
    std::map<std::tuple<int,size_t,size_t>,int> buckets;
    std::vector<Bucket> work;
    for(auto op:ops){
        int outer=source_id(left?op.R:op.L,left?op.right_identity:op.left_identity);
        int inner=source_id(left?op.L:op.R,left?op.left_identity:op.right_identity);
        auto[it,added]=buckets.emplace(std::make_tuple(outer,op.x,op.y),int(work.size()));
        if(added)work.push_back({op,{}});
        work[it->second].terms.push_back({inner,op.alpha});
    }
    struct Job {
        Mat* dest;
        std::vector<std::pair<const Mat*,Real>> terms;
        std::exception_ptr error;
    };
    using Key=std::vector<std::pair<int,Real>>;
    std::map<Key,Source> combinations;
    std::vector<Job> jobs;
    std::vector<Operation> result;
    result.reserve(work.size());
    for(auto& bucket:work){
        if(bucket.terms.size()==1){result.push_back(bucket.op);continue;}
        std::sort(bucket.terms.begin(),bucket.terms.end());
        Key key;
        for(size_t i=0;i<bucket.terms.size();){
            int id=bucket.terms[i].first;long double weight=0;
            do{weight+=bucket.terms[i++].second;}while(i<bucket.terms.size()&&bucket.terms[i].first==id);
            if(weight!=0)key.push_back({id,Real(weight)});
        }
        if(key.empty())continue;
        Real scale=0;
        for(auto [id,weight]:key)if(std::abs(weight)>std::abs(scale))scale=weight;
        if(!std::isfinite(scale)||scale==0){
            for(auto [id,weight]:bucket.terms){
                auto op=bucket.op;op.alpha=weight;
                if(left){op.L=sources[id].matrix;op.left_identity=sources[id].proof;}
                else{op.R=sources[id].matrix;op.right_identity=sources[id].proof;}
                result.push_back(op);
            }
            continue;
        }
        Source combined;
        if(key.size()==1)combined=sources[key.front().first];
        else{
            for(auto [id,weight]:key)if(weight/scale==0){scale=1;break;}
            for(auto& part:key)part.second/=scale;
            if(auto it=combinations.find(key);it!=combinations.end())combined=it->second;
            else{
                const Mat* first=sources[key.front().first].matrix;
                storage.emplace_back();auto& dest=storage.back();
                dest.rows=first->rows;dest.cols=first->cols;
                Job job{&dest,{},{}};
                ScalarChannel proof{true,0};
                long double identity_scale=0;
                for(auto [id,weight]:key){
                    const auto& src=sources[id];
                    if(src.matrix->rows!=dest.rows||src.matrix->cols!=dest.cols)throw std::logic_error("fixed matrix combination shape");
                    job.terms.push_back({src.matrix,weight});
                    proof.identity&=src.proof.identity;
                    identity_scale+=static_cast<long double>(weight)*src.proof.scale;
                }
                proof.scale=Real(identity_scale);
                combined={&dest,proof};
                combinations.emplace(key,combined);jobs.push_back(std::move(job));
            }
        }
        auto op=bucket.op;op.alpha=scale;
        if(left){op.L=combined.matrix;op.left_identity=combined.proof;}
        else{op.R=combined.matrix;op.right_identity=combined.proof;}
        result.push_back(op);
    }
    std::atomic<int> next{0};
    int total=int(jobs.size());
    #pragma omp parallel num_threads(threads) if(threads>1&&total>1)
    {
        for(int i=next.fetch_add(1,std::memory_order_relaxed);i<total;i=next.fetch_add(1,std::memory_order_relaxed)){
            auto& job=jobs[i];
            try{
                auto& dest=*job.dest;size_t n=size_t(dest.rows)*dest.cols;
                dest.data.resize(n);
                const auto& first=job.terms.front();
                for(size_t k=0;k<n;++k)dest.data[k]=first.second*first.first->data[k];
                for(size_t j=1;j<job.terms.size();++j){
                    auto [src,weight]=job.terms[j];
                    for(size_t k=0;k<n;++k)dest.data[k]+=weight*src->data[k];
                }
            }catch(...){job.error=std::current_exception();}
        }
    }
    for(auto& job:jobs)if(job.error)std::rethrow_exception(job.error);
    return result;
}

// A plan owns its packed numeric copies and all temporary storage. A new
// instance is constructed for every effective Hamiltonian, even if its
// dimensions and topology happen to match the previous bond.
// Directed minimum cut for the contraction DAG. A term lies on the
// source side for left-first, on the sink side for right-first. Activation
// vertices account for a common outer contraction and a cached inner
// product exactly once.
struct ContractionCut {
    struct Arc {int to,reverse;uint64_t capacity;};
    std::vector<std::vector<Arc>> edges;
    std::vector<int> level,cursor,queue;
    explicit ContractionCut(int n):edges(n){}
    int vertex(){int n=int(edges.size());edges.emplace_back();return n;}
    void arc(int a,int b,uint64_t capacity){
        if(!capacity)return;
        edges[a].push_back({b,int(edges[b].size()),capacity});
        edges[b].push_back({a,int(edges[a].size())-1,0});
    }
    bool levels(){
        level.assign(edges.size(),-1);queue.clear();queue.push_back(0);level[0]=0;
        for(size_t j=0;j<queue.size();++j){
            int a=queue[j];
            for(const auto& e:edges[a])if(e.capacity&&level[e.to]<0){
                level[e.to]=level[a]+1;queue.push_back(e.to);
            }
        }
        return level[1]>=0;
    }
    uint64_t push(int a,uint64_t limit){
        if(a==1)return limit;
        for(int& i=cursor[a];i<int(edges[a].size());++i){
            auto& e=edges[a][i];
            if(!e.capacity||level[e.to]!=level[a]+1)continue;
            uint64_t f=push(e.to,std::min(limit,e.capacity));
            if(f){e.capacity-=f;edges[e.to][e.reverse].capacity+=f;return f;}
        }
        return 0;
    }
    void solve(){
        while(levels()){
            cursor.assign(edges.size(),0);
            while(push(0,1ULL<<60)){}
        }
    }
};
struct DirectionCache {
    std::vector<int> signature;
    std::vector<unsigned char> left;
};
struct FastPlan {
    std::string mode;
    int threads,cutoff;
    bool grouped,left_group,fused,limit_mkl,tiled,paneled,outer_paneled,double_paneled,identity_mode,cache_mode,infer_identity,mixed_cache;
    size_t tile_budget;
    std::vector<Block> blocks;
    std::vector<Matrix> matrices;
    std::vector<Real> fixed;
    std::vector<Term> terms;
    std::vector<First> first;
    std::vector<Group> groups;
    std::vector<Task> tasks;
    std::vector<int> first_order,task_order;
    std::vector<std::vector<int>> worker_tasks;
    std::vector<OutputReduction> output_reductions;
    Buffer partial_output;
    size_t partial_words=0;
    uint64_t split_tasks=0,split_blocks=0,output_tile_tasks=0;
    std::vector<std::vector<int>> socket_tasks,socket_firsts;
    std::vector<std::vector<int>> consumers;
    std::vector<int> dependencies;
    std::vector<std::pair<size_t,size_t>> output_gaps;
    size_t output_end=0;
    bool copyless=false,pipeline=false,fused_linear=false,direct_input=false,affinity=false;
    uint64_t remote_intermediate_bytes=0;
    const Real* current_input=nullptr;
    struct PhaseTimes {double pack=0,first=0,first_wait=0,output=0,output_wait=0;};
    std::vector<PhaseTimes> profile;
    double profile_zero=0;
    using ProfileClock=std::chrono::steady_clock;
    static double profile_elapsed(ProfileClock::time_point t){return std::chrono::duration<double>(ProfileClock::now()-t).count();}
    std::vector<WorkTile> tiles;
    std::vector<OuterPanel> outer_panels;
    Buffer input,intermediate,scratch,tile_scratch;
    Buffer fixed_replicas;
    std::vector<PackedA> packed_matrices;
    std::vector<InputCombination> input_combinations;
    std::vector<FullProduct> full_products;
    PackedWorkspace owned_packed;
    PackedWorkspace* packed_workspace=nullptr;
    size_t packed_stride=0;
    uint64_t packed_bytes=0,packed_calls=0;
    int replicas=1,active_threads=1;
    size_t fixed_stride=0;
    std::vector<int> thread_replica,thread_rank,replica_threads;
    size_t input_size=0,input_stride=0,intermediate_size=0,tmp_size=0,local_y_size=0,scratch_size=0,scratch_stride=0;
    FastWorkspace* fast_workspace=nullptr;
    size_t input_combination_size=0;
    uint64_t flops=0,executed_flops=0,gemms=0;
    uint64_t fixed_bytes=0,workspace_bytes=0;
    uint64_t identity_matrices=0,identity_terms=0;
    bool direction_cache_hit=false,single_fixed_buffer=false;
    size_t tile_size=0,panel_size=0,tile_stride=0;

    static bool valid(const std::string& p){return p=="B"||p=="auto"||p=="micro"||p=="group"||p=="group-right"||p=="fused"||p=="fused-right"||p=="tile"||p=="tile-right"||p=="tile-panel"||p=="outer-panel"||p=="double-panel"||p=="identity-fused"||p=="identity-cache"||p=="identity-numa"||p=="identity-lpt"||p=="identity-dynamic"||p=="identity-merge"||p=="identity-mixed"||p=="identity-mixed-merge"||p=="identity-mixed-dynamic"||p=="identity-mixed-local"||p=="identity-mixed-input"||p=="identity-mixed-merge-input"||p=="identity-mixed-cache"||p=="identity-mixed-input-cache"||p=="identity-mixed-cache-numa"||p=="identity-mixed-input-cache-numa"||p=="identity-global"||p=="identity-global-input"||p=="identity-global-full"||p=="identity-global-copyless"||p=="identity-global-numa"||p=="identity-global-pipeline"||p=="identity-global-fused"||p=="identity-global-direct-input"||p=="identity-global-affinity"||p=="identity-global-reuse"||p=="identity-global-split"||p=="identity-global-split-fine"||p=="identity-global-output-tile"||p=="identity-global-output-tile-coarse"||p=="identity-mixed-input-cache-copyless";}
    FastPlan(const std::vector<Operation>& ops,std::string path,int nt,int co,int blas_threads=1,size_t tile_bytes=2097152,bool infer=false,
             bool parallel_pack=false,bool trust_identity=false,int packed_gemm=0,int pack_ratio=16,PackedWorkspace* workspace=nullptr,int cache_ratio=8,
             DirectionCache* direction_cache=nullptr,FastWorkspace* reuse_workspace=nullptr,bool graph_only=false,bool persistent_fixed=false):
        mode(std::move(path)),threads(nt),cutoff(co),grouped(mode!="micro"),
        left_group(mode!="group-right"&&mode!="fused-right"&&mode!="tile-right"),
        fused(mode=="fused"||mode=="fused-right"||mode=="outer-panel"||mode=="double-panel"||mode.rfind("identity-",0)==0),limit_mkl(blas_threads!=1),
        tiled(mode=="tile"||mode=="tile-right"||mode=="tile-panel"),paneled(mode=="tile-panel"),
        outer_paneled(mode=="outer-panel"||mode=="double-panel"),double_paneled(mode=="double-panel"),
        identity_mode(mode.rfind("identity-",0)==0),cache_mode(mode=="identity-cache"),infer_identity(infer),
        mixed_cache(mode=="identity-mixed-cache"||mode=="identity-mixed-input-cache"||mode=="identity-mixed-cache-numa"||mode=="identity-mixed-input-cache-numa"||mode=="identity-global"||mode=="identity-global-input"||mode=="identity-global-full"||mode=="identity-global-copyless"||mode=="identity-global-numa"||mode=="identity-global-pipeline"||mode=="identity-global-fused"||mode=="identity-global-direct-input"||mode=="identity-global-affinity"||mode=="identity-global-reuse"||mode=="identity-global-split"||mode=="identity-global-split-fine"||mode=="identity-global-output-tile"||mode=="identity-global-output-tile-coarse"||mode=="identity-mixed-input-cache-copyless"),tile_budget(tile_bytes){
        if(mode=="B"||mode=="auto"||!valid(mode)||threads<1||cutoff<0||cache_ratio<0||cache_ratio>1024)throw std::invalid_argument("invalid fast plan");
        std::unordered_map<size_t,int> ids;
        std::unordered_map<const Mat*,int> env[2];
        ids.reserve(std::min<size_t>(ops.size(),4096));
        for(auto& table:env)table.reserve(std::min<size_t>(ops.size(),2048));
        struct PackJob {const Mat* source;bool transpose;int matrix;};
        std::vector<PackJob> packing;
        size_t fixed_end=0;
        bool global_mode=mode.rfind("identity-global",0)==0;
        bool coarse_output_tiles=mode=="identity-global-output-tile-coarse";
        bool output_tile_mode=mode=="identity-global-output-tile"||coarse_output_tiles;
        bool split_mode=mode=="identity-global-split"||mode=="identity-global-split-fine"||output_tile_mode;
        pipeline=mode=="identity-global-pipeline";
        affinity=mode=="identity-global-affinity";
        fused_linear=mode=="identity-global-fused"||mode=="identity-global-direct-input"||mode=="identity-global-reuse"||split_mode||mode=="identity-mixed-input-cache-copyless"||affinity;
        direct_input=mode=="identity-global-direct-input"||mode=="identity-global-reuse"||split_mode||mode=="identity-mixed-input-cache-copyless";
        fast_workspace=reuse_workspace;
        if(fast_workspace){
            input=std::move(fast_workspace->input);intermediate=std::move(fast_workspace->intermediate);
            scratch=std::move(fast_workspace->scratch);fixed_replicas=std::move(fast_workspace->fixed_replicas);partial_output=std::move(fast_workspace->partial_output);
        }
        copyless=pipeline||fused_linear||mode=="identity-global-copyless"||mode=="identity-global-numa";
        bool input_mode=mode=="identity-global-input"||mode=="identity-mixed-input-cache-copyless"||mode=="identity-mixed-input"||mode=="identity-mixed-merge-input"||mode=="identity-mixed-input-cache"||mode=="identity-mixed-input-cache-numa";
        bool merge_mode=mode=="identity-merge"||mode=="identity-mixed-merge"||mode=="identity-mixed-merge-input";
        bool mixed_mode=mode=="identity-mixed"||mode=="identity-mixed-merge"||mode=="identity-mixed-dynamic"||mode=="identity-mixed-local"||input_mode||mixed_cache;
        bool dynamic_mode=mode=="identity-dynamic"||mode=="identity-mixed-dynamic"||input_mode||mixed_cache;
        bool lpt_mode=mode=="identity-lpt"||(merge_mode&&!dynamic_mode)||(mixed_mode&&!dynamic_mode);
        bool replica_mode=lpt_mode||mode=="identity-numa"||dynamic_mode;
        bool numa_pack=parallel_pack&&replica_mode&&(threads>8||(persistent_fixed&&fast_workspace));
        std::deque<Mat> combined_matrices;
        std::vector<Operation> optimized;
        if(merge_mode){
            optimized=combine_fixed_operands(ops,true,combined_matrices,threads);
            if(mixed_mode)optimized=combine_fixed_operands(optimized,false,combined_matrices,threads);
        }
        auto get_block=[&](size_t original,int m,int n){
            if(auto it=ids.find(original);it!=ids.end()){
                auto&b=blocks[it->second];if(b.m!=m||b.n!=n)throw std::logic_error("fast block shape mismatch");
                return it->second;
            }
            int id=int(blocks.size()),ld=pad4(m);ids[original]=id;
            blocks.push_back({original,input_size,m,n,ld});
            input_size=pad8(input_size+size_t(ld)*n);
            return id;
        };
        auto get_matrix=[&](const Mat* src,bool transpose,ScalarChannel proof){
            auto& table=env[transpose];
            if(auto it=table.find(src);it!=table.end())return it->second;
            int m=transpose?src->cols:src->rows,n=transpose?src->rows:src->cols,ld=pad4(m);
            int id=int(matrices.size());size_t off=pad8(fixed_end);
            if(identity_mode&&m==n&&(m==1||proof.identity||infer_identity)){
                Real s=m==1?(*src)(0,0):(proof.identity?proof.scale:(*src)(0,0));
                Real error=0,maxval=std::abs(s);
                if(!(trust_identity&&proof.identity)){
                    for(int j=0;j<src->cols;++j)for(int i=0;i<src->rows;++i){
                        Real v=(*src)(i,j);maxval=std::max(maxval,std::abs(v));
                        error=std::max(error,std::abs(v-(i==j?s:0)));
                    }
                }
                // In live DMRG a proof is required except for a 1x1 matrix.
                // For old captures we separately test the numerical identity
                // and validate the result against the complete original input.
                if(error<=256*std::numeric_limits<Real>::epsilon()*maxval){
                    matrices.push_back({off,m,n,ld,true,s});table[src]=id;
                    ++identity_matrices;return id;
                }
            }
            fixed_end=off+size_t(ld)*n;
            if(parallel_pack)packing.push_back({src,transpose,id});
            else{
                fixed.resize(fixed_end,0);
                for(int j=0;j<n;++j)for(int i=0;i<m;++i)
                    fixed[off+size_t(j)*ld+i]=transpose?(*src)(j,i):(*src)(i,j);
            }
            matrices.push_back({off,m,n,ld});table[src]=id;
            return id;
        };
        for(auto op:merge_mode?optimized:ops){
            int in=get_block(op.x,op.L->cols,op.R->cols);
            int out=get_block(op.y,op.L->rows,op.R->rows);
            int l=get_matrix(op.L,false,op.left_identity),r=get_matrix(op.R,true,op.right_identity);
            if(matrices[l].identity||matrices[r].identity)++identity_terms;
            terms.push_back({l,r,in,out,op.alpha,op.left_first});
        }
        if(input_mode)combine_inputs();
        if(global_mode&&direction_cache){
            std::vector<int> signature;
            signature.reserve(4+3*blocks.size()+3*matrices.size()+5*terms.size());
            signature.insert(signature.end(),{cache_ratio,int(input_mode),int(blocks.size()),int(matrices.size())});
            for(auto b:blocks)signature.insert(signature.end(),{b.m,b.n,b.ld});
            for(auto m:matrices)signature.insert(signature.end(),{m.m,m.n,int(m.identity)});
            for(auto t:terms)signature.insert(signature.end(),{t.l,t.r,t.in,t.out,t.cached});
            if(signature==direction_cache->signature&&direction_cache->left.size()==terms.size()){
                for(size_t j=0;j<terms.size();++j)terms[j].left=direction_cache->left[j];
                direction_cache_hit=true;
            }else{
                choose_directions();choose_global(cache_ratio);
                direction_cache->signature=std::move(signature);direction_cache->left.resize(terms.size());
                for(size_t j=0;j<terms.size();++j)direction_cache->left[j]=terms[j].left;
            }
        }else{
            if(mixed_mode)choose_directions();
            if(global_mode)choose_global(cache_ratio);
        }
        auto pack_matrix=[&](Real* base,const PackJob& p){
                auto a=matrices[p.matrix];
                Real* dest=base+a.offset;
                if(!p.transpose){
                    for(int j=0;j<a.n;++j)std::copy_n(p.source->data.data()+size_t(j)*p.source->rows,a.m,dest+size_t(j)*a.ld);
                }else{
                    for(int jb=0;jb<a.n;jb+=32)for(int ib=0;ib<a.m;ib+=32)
                        for(int j=jb;j<std::min(a.n,jb+32);++j)for(int i=ib;i<std::min(a.m,ib+32);++i)
                            dest[size_t(j)*a.ld+i]=(*p.source)(j,i);
                }
                for(int j=0;j<a.n;++j)std::fill(dest+size_t(j)*a.ld+a.m,dest+size_t(j+1)*a.ld,0);
        };
        auto pack_fixed=[&](bool reusable=false){
            Real* base;
            if(reusable&&fixed_end){
                single_fixed_buffer=true;fixed_stride=fast::pad8(fixed_end);
                if(fast_workspace&&fast_workspace->replicas==1)fixed_stride=std::max(fixed_stride,fast_workspace->fixed_stride);
                fixed_replicas.ensure(fixed_stride);base=fixed_replicas.data();
            }else{fixed.resize(fixed_end,0);base=fixed.data();}
            int count=int(packing.size());
            if(threads==1||fixed_end<=32768){
                for(int job=0;job<count;++job)pack_matrix(base,packing[job]);
            }else{
                std::atomic<int> next{0};
                #pragma omp parallel num_threads(threads)
                {
                    for(int job=next.fetch_add(1,std::memory_order_relaxed);job<count;job=next.fetch_add(1,std::memory_order_relaxed))
                        pack_matrix(base,packing[job]);
                }
            }
        };
        if(parallel_pack&&!numa_pack&&!graph_only)pack_fixed();
        std::vector<int> task_ids(blocks.size(),-1);
        auto task=[&](int ob)->Task&{
            if(task_ids[ob]>=0)return tasks[task_ids[ob]];
            task_ids[ob]=int(tasks.size());tasks.push_back({ob,{},0});
            auto b=blocks[ob];local_y_size=std::max(local_y_size,size_t(b.ld)*b.n);
            return tasks.back();
        };
        auto count_mm=[&](int m,int ld,int n,int k){
            flops+=2ULL*m*n*k;executed_flops+=2ULL*ld*n*k;++gemms;
        };
        std::vector<int> full_terms;
        if(mode=="identity-global-full"){
            full_terms=choose_full_products(cache_ratio);
            for(auto f:full_products){
                auto ib=blocks[f.in];
                if(f.left){
                    count_mm(f.m,f.ld,ib.n,ib.m);count_mm(f.m,f.ld,f.n,ib.n);
                    tmp_size=std::max(tmp_size,size_t(f.ld)*ib.n);
                }else{
                    count_mm(ib.m,ib.ld,f.n,ib.n);count_mm(f.m,f.ld,f.n,ib.m);
                    tmp_size=std::max(tmp_size,size_t(ib.ld)*f.n);
                }
            }
        }
        if(cache_mode||mixed_cache){
            std::map<std::tuple<bool,int,int>,int> counts,ids;
            auto key_for=[&](const Term& t){
                bool left=!mixed_cache||t.left;return std::tuple(left,left?t.l:t.r,t.in);
            };
            for(size_t j=0;j<terms.size();++j){
                auto t=terms[j];
                if(t.cached==-1&&(full_terms.empty()||full_terms[j]<0)&&!matrices[std::get<1>(key_for(t))].identity)++counts[key_for(t)];
            }
            for(size_t j=0;j<terms.size();++j)if(terms[j].cached==-1&&(full_terms.empty()||full_terms[j]<0)){
                auto& t=terms[j];
                auto key=key_for(t);auto [left,mat,in]=key;int uses=counts[key];
                auto a=matrices[mat];auto b=blocks[in];
                if(a.identity||uses<2)continue;
                int m=left?a.m:b.m,n=left?b.n:a.n,ld=pad4(m),k=left?b.m:b.n;
                uint64_t f=2ULL*ld*n*k,bytes=8ULL*ld*n*(uses+1);
                if(f*(uses-1)<(mixed_cache?uint64_t(cache_ratio):2ULL)*bytes+(global_mode?2ULL*ld*n*uses:0))continue;
                if(auto it=ids.find(key);it!=ids.end()){t.cached=it->second;continue;}
                t.cached=int(first.size());ids[key]=t.cached;
                first.push_back({mat,in,intermediate_size,m,n,ld,f,left});
                intermediate_size=pad8(intermediate_size+size_t(ld)*n);
                count_mm(m,ld,n,k);
            }
        }
        if(!grouped){
            for(int i=0;i<int(terms.size());++i){
                auto t=terms[i];auto ib=blocks[t.in],ob=blocks[t.out];
                uint64_t before=executed_flops;
                if(t.left){
                    count_mm(ob.m,ob.ld,ib.n,ib.m);
                    count_mm(ob.m,ob.ld,ob.n,ib.n);
                    tmp_size=std::max(tmp_size,size_t(ob.ld)*ib.n);
                }else{
                    count_mm(ib.m,ib.ld,ob.n,ib.n);
                    count_mm(ob.m,ob.ld,ob.n,ib.m);
                    tmp_size=std::max(tmp_size,size_t(ib.ld)*ob.n);
                }
                auto& job=task(t.out);job.work.push_back(i);job.cost+=executed_flops-before;
            }
        }else if(fused){
            std::unordered_map<uint64_t,int> group_ids;
            group_ids.reserve(terms.size());
            for(int i=0;i<int(terms.size());++i){
                auto t=terms[i];bool left=mixed_mode?t.left:left_group;int outer=left?t.r:t.l;
                auto key=(uint64_t(outer)<<32)|uint32_t(t.out);
                int gid;
                if(auto it=group_ids.find(key);it!=group_ids.end())gid=it->second;
                else{gid=int(groups.size());group_ids[key]=gid;groups.push_back({outer,t.out,{},left});}
                groups[gid].terms.push_back({i,t.alpha});
            }
            for(int i=0;i<int(groups.size());++i){
                auto&g=groups[i];auto ob=blocks[g.out];auto a=matrices[g.outer];
                uint64_t before=executed_flops;
                if(!full_terms.empty()&&g.terms.size()==1&&(g.full=full_terms[g.terms.front().first])>=0){
                    flops+=2ULL*ob.m*ob.n;executed_flops+=2ULL*ob.ld*ob.n;
                    auto& job=task(g.out);job.work.push_back(i);job.cost+=executed_flops-before;
                    continue;
                }
                if(fused_linear&&g.terms.size()>1){
                    auto end=std::stable_partition(g.terms.begin(),g.terms.end(),[&](auto z){
                        const auto& t=terms[z.first];return t.cached>=0||(t.cached==-1&&matrices[g.left?t.l:t.r].identity);
                    });
                    g.linear_count=int(end-g.terms.begin());
                    if(g.linear_count<2)g.linear_count=0;
                }
                bool direct=identity_mode&&a.identity;
                const auto& single=terms[g.terms.front().first];
                bool direct_operand=copyless&&!direct&&g.terms.size()==1&&
                    (single.cached>=0||(single.cached==-1&&matrices[g.left?single.l:single.r].identity));
                bool add=direct;
                for(auto z:g.terms){
                    auto t=terms[z.first];auto ib=blocks[t.in];
                    if(t.cached<-1){
                        auto count=2*input_combinations[-2-t.cached].terms.size()-1;
                        flops+=count*uint64_t(ib.m)*ib.n;executed_flops+=count*uint64_t(ib.ld)*ib.n;
                    }
                    if(identity_mode&&(matrices[g.left?t.l:t.r].identity||t.cached>=0)){
                        if(direct_operand)continue;
                        flops+=(add?2ULL:1ULL)*(g.left?ob.m:ib.m)*(g.left?ib.n:ob.n);
                        executed_flops+=(add?2ULL:1ULL)*(g.left?ob.ld:ib.ld)*(g.left?ib.n:ob.n);
                    }else if(g.left)count_mm(ob.m,ob.ld,ib.n,ib.m);
                    else count_mm(ib.m,ib.ld,ob.n,ib.n);
                    add=true;
                }
                if(g.left){
                    if(!direct){
                        tmp_size=std::max(tmp_size,size_t(ob.ld)*a.m);
                        count_mm(ob.m,ob.ld,ob.n,a.m);
                    }
                }else if(!direct){
                    tmp_size=std::max(tmp_size,size_t(pad4(a.n))*ob.n);
                    count_mm(ob.m,ob.ld,ob.n,a.n);
                }
                g.cost=executed_flops-before;auto& job=task(g.out);job.work.push_back(i);job.cost+=g.cost;
            }
        }else{
            // The first contraction is shared for all subsequent uses of
            // the same fixed side and input block. The second stage merges
            // contributions with a common output block and outer operator.
            std::map<std::pair<int,int>,int> first_ids,group_ids;
            for(auto t:terms){
                int fixed_id=left_group?t.l:t.r,outer=left_group?t.r:t.l;
                auto key=std::make_pair(fixed_id,t.in);
                int fid;
                if(auto it=first_ids.find(key);it!=first_ids.end())fid=it->second;
                else{
                    auto ib=blocks[t.in];auto a=matrices[fixed_id];
                    int m=left_group?a.m:ib.m,n=left_group?ib.n:a.n,ld=pad4(m);
                    int k=left_group?ib.m:ib.n;
                    fid=int(first.size());first_ids[key]=fid;
                    first.push_back({fixed_id,t.in,intermediate_size,m,n,ld,2ULL*ld*n*k});
                    intermediate_size=pad8(intermediate_size+size_t(ld)*n);
                    count_mm(m,ld,n,k);
                }
                auto gkey=std::make_pair(outer,t.out);
                int gid;
                if(auto it=group_ids.find(gkey);it!=group_ids.end())gid=it->second;
                else{gid=int(groups.size());group_ids[gkey]=gid;groups.push_back({outer,t.out,{}});}
                groups[gid].terms.push_back({fid,t.alpha});
            }
            for(int i=0;i<int(groups.size());++i){
                auto&g=groups[i];auto ob=blocks[g.out];auto f=first[g.terms.front().first];
                size_t size=size_t(f.ld)*f.n;uint64_t before=executed_flops;
                if(g.terms.size()>1){
                    tmp_size=std::max(tmp_size,size);
                    uint64_t count=2*g.terms.size()-1;
                    flops+=count*uint64_t(f.m)*f.n;executed_flops+=count*size;
                }
                for(auto v:g.terms){const auto&z=first[v.first];if(z.m!=f.m||z.n!=f.n)throw std::logic_error("group intermediate mismatch");}
                count_mm(ob.m,ob.ld,ob.n,left_group?f.n:f.m);
                auto& job=task(g.out);job.work.push_back(i);job.cost+=executed_flops-before;
            }
        }
        if(graph_only)return;
        if(tiled)compile_tiles();
        if(outer_paneled)compile_outer_panels();
        if(split_mode&&threads>1){
            if(output_tile_mode)compile_output_tiles(coarse_output_tiles?2:4);
            else compile_output_splits(mode=="identity-global-split-fine");
            partial_output.ensure(partial_words);
            std::vector<int> counts(blocks.size());
            for(const auto& job:tasks)if(++counts[job.out]==2)++split_blocks;
        }
        tmp_size=pad8(tmp_size);local_y_size=pad8(local_y_size);
        input_combination_size=pad8(input_combination_size);
        scratch_stride=tmp_size+local_y_size+input_combination_size;
        if(fast_workspace&&fast_workspace->threads==threads)scratch_stride=std::max(scratch_stride,fast_workspace->scratch_stride);
        scratch_size=scratch_stride*threads;
        fixed_bytes=8*fixed.size();
        if(numa_pack&&!tasks.empty()){
            setup_replicas(fixed_end,false);
            if(replicas>1){
                std::atomic<int> next{0};
                #pragma omp parallel num_threads(threads)
                {
                    if(omp_get_num_threads()==active_threads){
                        int t=omp_get_thread_num(),r=thread_replica[t],rank=thread_rank[t],nt=replica_threads[r];
                        for(int j=rank;j<int(packing.size());j+=nt)pack_matrix(fixed_replicas.data()+size_t(r)*fixed_stride,packing[j]);
                    }else{
                        for(int j=next.fetch_add(1,std::memory_order_relaxed);j<int(packing.size())*replicas;j=next.fetch_add(1,std::memory_order_relaxed))
                            pack_matrix(fixed_replicas.data()+size_t(j/int(packing.size()))*fixed_stride,packing[j%int(packing.size())]);
                    }
                }
            }else{pack_fixed(persistent_fixed&&fast_workspace);fixed_bytes=8*(single_fixed_buffer?fixed_stride:fixed.size());}
        }else if(replica_mode&&threads>1&&!tasks.empty())setup_replicas();
        if(packed_gemm&&identity_mode)prepare_packed_a(packed_gemm==2?0:pack_ratio,workspace);
        input_stride=input_size;
        if(fast_workspace&&fast_workspace->replicas==replicas)input_stride=std::max(input_stride,fast_workspace->input_stride);
        if(fast_workspace){input.ensure(input_stride*replicas);intermediate.ensure(intermediate_size);scratch.ensure(scratch_size);}
        else{input.resize(input_stride*replicas);intermediate.resize(intermediate_size);scratch.resize(scratch_size);}
        workspace_bytes=8*(input.capacity+intermediate.capacity+scratch.capacity+tile_stride*threads+partial_output.capacity);
        tile_scratch.resize(tile_stride*threads);
        first_order.resize(first.size());std::iota(first_order.begin(),first_order.end(),0);
        for(int i=0;i<int(full_products.size());++i)first_order.push_back(-1-i);
        auto precompute_cost=[&](int id){return id>=0?first[id].cost:full_products[-1-id].cost;};
        std::sort(first_order.begin(),first_order.end(),[&](int a,int b){return precompute_cost(a)>precompute_cost(b);});
        task_order.resize(tasks.size());std::iota(task_order.begin(),task_order.end(),0);
        std::sort(task_order.begin(),task_order.end(),[&](int a,int b){return tasks[a].cost>tasks[b].cost;});
        if(replicas>1&&mixed_cache&&!first.empty()&&(mode=="identity-mixed-cache-numa"||mode=="identity-mixed-input-cache-numa"||mode=="identity-global-numa"||affinity))
            schedule_sockets();
        if(copyless){
            std::vector<std::pair<size_t,size_t>> written;
            for(const auto& task:tasks){const auto& b=blocks[task.out];written.push_back({b.original,b.original+size_t(b.m)*b.n});}
            std::sort(written.begin(),written.end());
            for(auto [begin,end]:written){
                if(begin>output_end)output_gaps.push_back({output_end,begin});
                output_end=std::max(output_end,end);
            }
        }
        if(pipeline){
            consumers.resize(first.size());dependencies.resize(tasks.size());
            for(int j:task_order){
                std::vector<int> needed;
                for(int g:tasks[j].work)for(auto z:groups[g].terms){int k=terms[z.first].cached;if(k>=0)needed.push_back(k);}
                std::sort(needed.begin(),needed.end());needed.erase(std::unique(needed.begin(),needed.end()),needed.end());
                dependencies[j]=int(needed.size());
                for(int k:needed)consumers[k].push_back(j);
            }
        }
        if(lpt_mode){
            worker_tasks.resize(threads);
            std::vector<uint64_t> loads(threads);
            for(int index:task_order){
                int t=int(std::min_element(loads.begin(),loads.end())-loads.begin());
                worker_tasks[t].push_back(index);
                loads[t]+=tasks[index].cost+512*tasks[index].work.size();
            }
            if(mode=="identity-mixed-local")for(auto& worker:worker_tasks)
                std::sort(worker.begin(),worker.end(),[&](int a,int b){return blocks[tasks[a].out].original<blocks[tasks[b].out].original;});
        }
    }
    void compile_output_splits(bool fine,uint64_t total=0){
        if(!total)for(const auto&t:tasks)total+=t.cost;
        uint64_t target=std::max<uint64_t>(1,total/(threads*(fine?4:2)));
        std::vector<Task> divided;divided.reserve(tasks.size());
        for(auto&job:tasks){
            const auto& b=blocks[job.out];const size_t words=size_t(b.ld)*b.n;
            int parts=int(std::min<uint64_t>({uint64_t(job.work.size()),fine?4ULL:3ULL,(job.cost+target-1)/target}));
            if(parts<2||job.cost<64ULL*words){divided.push_back(std::move(job));continue;}
            std::vector<int> order=job.work;
            std::sort(order.begin(),order.end(),[&](int a,int c){return groups[a].cost>groups[c].cost;});
            std::vector<Task> pieces(parts);
            for(auto& t:pieces)t.out=job.out;
            for(int g:order){auto it=std::min_element(pieces.begin(),pieces.end(),[](auto&a,auto&c){return a.cost<c.cost;});
                it->work.push_back(g);it->cost+=groups[g].cost;}
            uint64_t largest=0;for(auto&t:pieces)largest=std::max(largest,t.cost);
            if(largest+32ULL*words>=job.cost){divided.push_back(std::move(job));continue;}
            OutputReduction reduction{job.out,{}};
            for(auto& t:pieces)if(!t.work.empty()){
                std::sort(t.work.begin(),t.work.end());
                if(!reduction.partials.empty()||&t!=&pieces.front()){
                    t.partial=partial_words;partial_words=pad8(partial_words+words);reduction.partials.push_back(t.partial);
                    flops+=uint64_t(b.m)*b.n;executed_flops+=uint64_t(b.m)*b.n;++split_tasks;
                }
                divided.push_back(std::move(t));
            }
            if(!reduction.partials.empty())output_reductions.push_back(std::move(reduction));
        }
        tasks=std::move(divided);
    }
    // A group with a common right outer factor can be cut into row panels;
    // a group with a common left outer factor can be cut into column panels.
    // Each panel performs its own disjoint part of both contractions, so no
    // matrix product is repeated across panels. Only different groups need
    // the existing partial-output reduction.
    void compile_output_tiles(int tiles_per_thread){
        uint64_t total=0;for(const auto& job:tasks)total+=job.cost;
        uint64_t target=std::max<uint64_t>(1,total/(uint64_t(tiles_per_thread)*threads));
        std::vector<Task> divided,fallback;divided.reserve(tasks.size());fallback.reserve(tasks.size());
        for(auto& job:tasks){
            const auto& b=blocks[job.out];const size_t words=size_t(b.ld)*b.n;
            Task pieces[2]={{job.out,{}},{job.out,{}}};
            bool eligible=true;
            for(int id:job.work){
                const auto& g=groups[id];
                if(g.full>=0||std::any_of(g.terms.begin(),g.terms.end(),[&](auto z){return terms[z.first].cached<-1;}))eligible=false;
                auto& piece=pieces[g.left?0:1];piece.work.push_back(id);piece.cost+=g.cost;
            }
            int extents[2]={b.ld,b.n},parts[2]={1,1};
            if(eligible)for(int side=0;side<2;++side){
                const auto& piece=pieces[side];
                if(piece.cost<=target||piece.cost<=64ULL*words)continue;
                int wanted=int(std::min<uint64_t>(uint64_t(extents[side]/64),1+(piece.cost-1)/target));
                if(wanted>1&&piece.cost-piece.cost/wanted>32ULL*words)parts[side]=wanted;
            }
            if(parts[0]==1&&parts[1]==1){fallback.push_back(std::move(job));continue;}
            bool first_piece=true;
            OutputReduction reduction{job.out,{}};
            for(int side=0;side<2;++side){
                auto& piece=pieces[side];if(piece.work.empty())continue;
                if(first_piece)first_piece=false;
                else{
                    piece.partial=partial_words;partial_words=pad8(partial_words+words);
                    reduction.partials.push_back(piece.partial);
                    flops+=uint64_t(b.m)*b.n;executed_flops+=uint64_t(b.m)*b.n;++split_tasks;
                }
                if(parts[side]==1){divided.push_back(std::move(piece));continue;}
                uint64_t calls=0;
                for(int id:piece.work){
                    auto& g=groups[id];g.spatial=true;calls+=!matrices[g.outer].identity;
                    for(auto z:g.terms){const auto& t=terms[z.first];if(t.cached<0&&!matrices[g.left?t.l:t.r].identity)++calls;}
                }
                const int grain=side==0?4:1,extent=extents[side],units=extent/grain,tiles=parts[side];
                gemms+=calls*(tiles-1);
                for(int p=0;p<tiles;++p){
                    int begin=grain*(units*p/tiles),end=grain*(units*(p+1)/tiles);
                    divided.push_back({job.out,piece.work,piece.cost/extent*uint64_t(end-begin),piece.partial,begin,end-begin});
                }
                split_tasks+=tiles-1;output_tile_tasks+=tiles;
            }
            if(!reduction.partials.empty())output_reductions.push_back(std::move(reduction));
        }
        tasks=std::move(fallback);
        compile_output_splits(false,total);
        tasks.insert(tasks.end(),std::make_move_iterator(divided.begin()),std::make_move_iterator(divided.end()));
    }
    void reduce_output(const OutputReduction&r,Real*y)const{
        auto b=blocks[r.out];Real* dest=y+b.original;
        for(size_t offset:r.partials){const Real* source=partial_output.data()+offset;
            for(int c=0;c<b.n;++c){Real* d=dest+size_t(c)*b.m;const Real* s=source+size_t(c)*b.ld;
                for(int i=0;i<b.m;++i)d[i]+=s[i];}
        }
    }
    ~FastPlan(){
        if(fast_workspace){
            fast_workspace->input=std::move(input);fast_workspace->intermediate=std::move(intermediate);
            fast_workspace->scratch=std::move(scratch);fast_workspace->fixed_replicas=std::move(fixed_replicas);fast_workspace->partial_output=std::move(partial_output);
            fast_workspace->input_stride=input_stride;fast_workspace->fixed_stride=fixed_stride;
            fast_workspace->scratch_stride=scratch_stride;fast_workspace->replicas=replicas;fast_workspace->threads=threads;
        }
    }
    void schedule_sockets(){
        socket_tasks.resize(replicas);socket_firsts.resize(replicas);
        std::vector<uint64_t> load(replicas);
        std::vector<std::vector<int>> demand(first.size(),std::vector<int>(replicas));
        std::vector<int> assigned(tasks.size());
        std::vector<std::vector<int>> needed(tasks.size());
        for(int id:task_order){
            const auto& job=tasks[id];
            int replica=0;uint64_t best=std::numeric_limits<uint64_t>::max();
            for(int r=0;r<replicas;++r){
                uint64_t cost=(load[r]+job.cost)/replica_threads[r];
                if(cost<best){best=cost;replica=r;}
            }
            assigned[id]=replica;load[replica]+=job.cost;
            for(int g:job.work)for(auto z:groups[g].terms){
                int cached=terms[z.first].cached;if(cached>=0){++demand[cached][replica];needed[id].push_back(cached);}
            }
        }
        if(affinity&&replicas==2){
            for(auto& list:needed)std::sort(list.begin(),list.end());
            for(int pass=0;pass<4;++pass){
                bool changed=false;
                for(int id:task_order){
                    int r=assigned[id],q=1-r;auto cost=tasks[id].cost;
                    double old=std::max(double(load[r])/replica_threads[r],double(load[q])/replica_threads[q]);
                    double after=std::max(double(load[r]-cost)/replica_threads[r],double(load[q]+cost)/replica_threads[q]);
                    int64_t delta=0;
                    auto& list=needed[id];
                    for(size_t j=0;j<list.size();){
                        int f=list[j];size_t end=j+1;while(end<list.size()&&list[end]==f)++end;
                        int count=int(end-j),a=demand[f][r],b=demand[f][q];
                        int diff=std::min(a-count,b+count)-std::min(a,b);
                        delta+=int64_t(diff)*8*first[f].ld*first[f].n;j=end;
                    }
                    if(after+double(delta)*8/threads>=old)continue;
                    for(int f:list){--demand[f][r];++demand[f][q];}
                    load[r]-=cost;load[q]+=cost;assigned[id]=q;changed=true;
                }
                if(!changed)break;
            }
        }
        for(int id:task_order)socket_tasks[assigned[id]].push_back(id);
        std::fill(load.begin(),load.end(),0);
        for(int id:first_order){
            const auto& f=first[id];uint64_t bytes=8ULL*f.ld*f.n;
            int total=std::accumulate(demand[id].begin(),demand[id].end(),0);
            int replica=0;uint64_t best=std::numeric_limits<uint64_t>::max();
            for(int r=0;r<replicas;++r){
                uint64_t cost=(load[r]+f.cost+8*bytes*(total-demand[id][r]))/replica_threads[r];
                if(cost<best){best=cost;replica=r;}
            }
            socket_firsts[replica].push_back(id);load[replica]+=f.cost;
            remote_intermediate_bytes+=bytes*(total-demand[id][replica]);
        }
    }
    // L (sum_a c_a X_a) R^T. Distinct SU(2) fusion paths with the
    // same exterior sectors have identical matrix shapes.
    void combine_inputs(){
        std::map<std::tuple<int,int,int>,std::vector<int>> buckets;
        for(int i=0;i<int(terms.size());++i){
            const auto& t=terms[i];
            if(!matrices[t.l].identity&&!matrices[t.r].identity)buckets[{t.l,t.r,t.out}].push_back(i);
        }
        std::vector<bool> eliminated(terms.size(),false);
        for(auto& [key,ids]:buckets){
            if(ids.size()<2)continue;
            auto& t=terms[ids[0]];auto ib=blocks[t.in],ob=blocks[t.out];
            uint64_t words=uint64_t(ib.ld)*ib.n;
            uint64_t inner=std::min(2ULL*ob.ld*ib.n*ib.m,2ULL*ib.ld*ob.n*ib.n);
            if(inner<8*words)continue;
            std::map<int,long double> coefficients;
            for(int id:ids)coefficients[terms[id].in]+=terms[id].alpha;
            InputCombination combination;
            Real scale=0;
            for(auto [in,w]:coefficients)if(w!=0){
                combination.terms.push_back({in,Real(w)});
                if(std::abs(w)>std::abs(scale))scale=Real(w);
            }
            if(combination.terms.size()<2||scale==0||!std::isfinite(scale))continue;
            if(std::any_of(combination.terms.begin(),combination.terms.end(),[&](auto p){return p.second/scale==0;}))continue;
            for(auto& [in,w]:combination.terms)w/=scale;
            t.alpha=scale;t.cached=-2-int(input_combinations.size());
            input_combinations.push_back(std::move(combination));
            input_combination_size=std::max(input_combination_size,size_t(words));
            for(size_t j=1;j<ids.size();++j)eliminated[ids[j]]=true;
        }
        size_t out=0;
        for(size_t i=0;i<terms.size();++i)if(!eliminated[i])terms[out++]=terms[i];
        terms.resize(out);
    }
    // Choosing an inner contraction also chooses which outer matrix can
    // be shared by the other terms of the same output block. Optimize
    // the joint cost, including the first activation of each outer group.
    void choose_directions(){
        struct Cost {int group[2];uint64_t inner[2];};
        std::vector<Cost> costs;
        costs.reserve(terms.size());
        std::vector<uint64_t> outer_cost;
        std::vector<std::vector<int>> by_output(blocks.size());
        std::unordered_map<uint64_t,int> group_ids;
        group_ids.reserve(terms.size()*2);
        auto group=[&](int mat,int out,uint64_t cost){
            uint64_t key=(uint64_t(mat)<<32)|uint32_t(out);
            auto[it,added]=group_ids.emplace(key,int(outer_cost.size()));
            if(added)outer_cost.push_back(cost);
            return it->second;
        };
        constexpr uint64_t launch=512;
        for(int i=0;i<int(terms.size());++i){
            auto t=terms[i];auto ib=blocks[t.in],ob=blocks[t.out];
            auto l=matrices[t.l],r=matrices[t.r];
            uint64_t left_inner=l.identity?2ULL*ob.ld*ib.n:2ULL*ob.ld*ib.n*ib.m+launch;
            uint64_t right_inner=r.identity?2ULL*ib.ld*ob.n:2ULL*ib.ld*ob.n*ib.n+launch;
            uint64_t left_outer=r.identity?0:2ULL*ob.ld*ob.n*r.m+launch;
            uint64_t right_outer=l.identity?0:2ULL*ob.ld*ob.n*l.n+launch;
            costs.push_back({{group(t.r,t.out,left_outer),group(t.l,t.out,right_outer)},{left_inner,right_inner}});
            by_output[t.out].push_back(i);
        }
        std::vector<int> active(outer_cost.size());
        std::vector<unsigned char> choice;
        for(auto& output:by_output)if(!output.empty()){
            uint64_t best=std::numeric_limits<uint64_t>::max();
            for(int start:{0,1}){
                choice.assign(output.size(),start);
                uint64_t total=0;
                for(int i:output){
                    const auto& c=costs[i];int g=c.group[start];
                    total+=c.inner[start]+(active[g]++==0?outer_cost[g]:0);
                }
                for(;;){
                    int selected=-1;int64_t largest=0;
                    for(int j=0;j<int(output.size());++j){
                        const auto& c=costs[output[j]];int b=choice[j];
                        int before=c.group[b],after=c.group[1-b];
                        int64_t gain=int64_t(c.inner[b])-int64_t(c.inner[1-b]);
                        if(active[before]==1)gain+=int64_t(outer_cost[before]);
                        if(active[after]==0)gain-=int64_t(outer_cost[after]);
                        if(gain>largest){largest=gain;selected=j;}
                    }
                    if(selected<0)break;
                    const auto& c=costs[output[selected]];int b=choice[selected];
                    --active[c.group[b]];++active[c.group[1-b]];
                    choice[selected]=1-b;
                    total-=uint64_t(largest);
                }
                if(total<best){
                    best=total;
                    for(size_t j=0;j<output.size();++j)terms[output[j]].left=choice[j]==0;
                }
                for(size_t j=0;j<output.size();++j)--active[costs[output[j]].group[choice[j]]];
            }
        }
    }
    void choose_global(int ratio){
        struct Product {int uses=0,node=-1;uint64_t flops=0,words=0;bool left=true;};
        struct Direction {int outer=-1,inner=-1;uint64_t unary=0;};
        struct Decision {std::array<Direction,2> direction;};
        std::vector<Product> products;
        std::map<std::tuple<bool,int,int>,int> product_ids,outer_ids;
        std::vector<uint64_t> outer_cost;
        std::vector<Decision> decisions(terms.size());
        constexpr uint64_t launch=512;
        for(size_t i=0;i<terms.size();++i){
            const auto& t=terms[i];const auto& ib=blocks[t.in];const auto& ob=blocks[t.out];
            for(int side=0;side<2;++side){
                bool left=side==0;int inner=left?t.l:t.r,outer=left?t.r:t.l;
                const auto& a=matrices[inner];const auto& b=matrices[outer];
                auto& d=decisions[i].direction[side];
                uint64_t words=left?uint64_t(ob.ld)*ib.n:uint64_t(ib.ld)*ob.n;
                uint64_t f=2*words*(left?ib.m:ib.n);
                uint64_t outer_f=b.identity?0:2ULL*ob.ld*ob.n*(left?b.m:b.n)+launch;
                auto [it,added]=outer_ids.emplace(std::tuple(left,outer,t.out),int(outer_cost.size()));
                if(added)outer_cost.push_back(outer_f);
                d.outer=it->second;
                d.unary=a.identity?2*words:f+launch;
                if(!a.identity&&t.cached==-1){
                    auto [id,fresh]=product_ids.emplace(std::tuple(left,inner,t.in),int(products.size()));
                    if(fresh)products.push_back({0,-1,f,words,left});
                    d.inner=id->second;++products[d.inner].uses;
                }
            }
        }
        auto profitable=[&](const Product& p,int uses){
            return uses>1&&p.flops*uint64_t(uses-1)>=uint64_t(ratio)*8*p.words*(uses+1)+2*p.words*uses;
        };
        auto shared_cost=[&](const Product& p,int uses){
            return p.flops+launch+uint64_t(ratio)*8*p.words*(uses+1)+2*p.words*uses;
        };
        // Compare both the original mixed-direction schedule and the min-cut
        // schedule using the actual multiplicity of each selected product.
        auto objective=[&]{
            uint64_t cost=0;
            std::vector<int> uses(products.size());
            std::vector<bool> active(outer_cost.size());
            for(size_t i=0;i<terms.size();++i){
                auto d=decisions[i].direction[terms[i].left?0:1];
                if(!active[d.outer]){cost+=outer_cost[d.outer];active[d.outer]=true;}
                if(d.inner>=0)++uses[d.inner];else cost+=d.unary;
            }
            for(size_t j=0;j<products.size();++j){
                const auto& p=products[j];int n=uses[j];
                if(n)cost+=profitable(p,n)?shared_cost(p,n):uint64_t(n)*(p.flops+launch);
            }
            return cost;
        };
        uint64_t best=objective();
        std::vector<bool> previous;previous.reserve(terms.size());
        for(auto t:terms)previous.push_back(t.left);
        ContractionCut graph(2+int(terms.size()));
        std::vector<int> outer_node(outer_cost.size());
        for(auto [key,id]:outer_ids){
            bool left=std::get<0>(key);
            int node=graph.vertex();outer_node[id]=node;
            if(left)graph.arc(node,1,outer_cost[id]);
            else graph.arc(0,node,outer_cost[id]);
        }
        for(auto& p:products)if(profitable(p,p.uses)){
            p.node=graph.vertex();
            uint64_t activation=p.flops+launch+uint64_t(ratio)*8*p.words;
            if(p.left)graph.arc(p.node,1,activation);else graph.arc(0,p.node,activation);
        }
        constexpr uint64_t infinity=1ULL<<60;
        for(size_t i=0;i<terms.size();++i){
            int node=2+int(i);
            for(int side=0;side<2;++side){
                auto d=decisions[i].direction[side];int outer=outer_node[d.outer];
                if(side==0)graph.arc(node,outer,infinity);else graph.arc(outer,node,infinity);
                uint64_t unary=d.unary;
                if(d.inner>=0){
                    const auto& p=products[d.inner];
                    if(p.node>=0){
                        unary=2*p.words+uint64_t(ratio)*8*p.words;
                        if(side==0)graph.arc(node,p.node,infinity);else graph.arc(p.node,node,infinity);
                    }
                }
                if(side==0)graph.arc(node,1,unary);else graph.arc(0,node,unary);
            }
        }
        graph.solve();
        for(size_t i=0;i<terms.size();++i)terms[i].left=graph.level[2+i]>=0;
        if(objective()>best)for(size_t i=0;i<terms.size();++i)terms[i].left=previous[i];
    }
    std::vector<int> choose_full_products(int ratio){
        using InnerKey=std::tuple<bool,int,int>;
        std::map<std::pair<int,int>,int> outer_uses;
        std::map<InnerKey,int> inner_uses;
        auto inner_key=[](const Term& t){return InnerKey(t.left,t.left?t.l:t.r,t.in);};
        auto outer_key=[](const Term& t){return std::pair(t.left?t.r:t.l,t.out);};
        for(auto t:terms){++outer_uses[outer_key(t)];++inner_uses[inner_key(t)];}
        std::map<std::tuple<int,int,int>,std::vector<int>> buckets;
        for(int i=0;i<int(terms.size());++i){
            const auto& t=terms[i];
            if(t.cached==-1&&!matrices[t.l].identity&&!matrices[t.r].identity&&outer_uses[outer_key(t)]==1)
                buckets[{t.l,t.r,t.in}].push_back(i);
        }
        auto inner_cost=[&](InnerKey key,int uses){
            if(!uses)return uint64_t(0);
            auto [left,mat,in]=key;auto a=matrices[mat];auto b=blocks[in];
            uint64_t words=left?uint64_t(a.ld)*b.n:uint64_t(b.ld)*a.n;
            uint64_t f=2*words*(left?b.m:b.n)+512;
            uint64_t direct=f*uses;
            uint64_t cached=f+8*uint64_t(ratio)*words*(uses+1)+2*words*uses;
            return std::min(direct,cached);
        };
        std::vector<int> result(terms.size(),-1);
        for(auto& [key,ids]:buckets)if(ids.size()>1){
            auto [l,r,in]=key;auto ib=blocks[in];auto ob=blocks[terms[ids[0]].out];
            uint64_t fi=2ULL*ob.ld*ib.m*ib.n,fo=2ULL*ob.ld*ob.n*ib.n;
            uint64_t gi=2ULL*ib.ld*ib.n*ob.n,go=2ULL*ob.ld*ob.n*ib.m;
            bool left=fi+fo<=gi+go;uint64_t cost=std::min(fi+fo,gi+go);
            uint64_t words=uint64_t(ob.ld)*ob.n,saved=0;
            std::map<InnerKey,int> removed;
            for(int id:ids){
                auto t=terms[id];saved+=(t.left?fo:go)+512;++removed[inner_key(t)];
            }
            for(auto [k,count]:removed)saved+=inner_cost(k,inner_uses[k])-inner_cost(k,inner_uses[k]-count);
            uint64_t replacement=cost+1024+8*uint64_t(ratio)*words*(ids.size()+1)+2*words*ids.size();
            if(saved<=replacement)continue;
            int id=int(full_products.size());
            full_products.push_back({l,r,in,ob.m,ob.n,ob.ld,intermediate_size,cost,left});
            intermediate_size=pad8(intermediate_size+size_t(words));
            for(int j:ids)result[j]=id;
            for(auto [k,count]:removed)inner_uses[k]-=count;
        }
        return result;
    }
    void prepare_packed_a(int ratio,PackedWorkspace* workspace){
        int previous=mkl_set_num_threads_local(1);
        std::map<std::tuple<int,int,Real>,int> ids;
        auto create=[&](int mat,int n,Real alpha){
            const auto& a=matrices[mat];
            if(a.identity||std::min({a.m,n,a.n})<128||uint64_t(a.ld)*n*a.n<8388608)return -1;
            auto key=std::make_tuple(mat,n,alpha);
            if(auto it=ids.find(key);it!=ids.end()){++packed_matrices[it->second].uses;return it->second;}
            size_t bytes=cblas_dgemm_pack_get_size(CblasAMatrix,a.ld,n,a.n);
            if(!bytes)return -1;
            int id=int(packed_matrices.size());ids[key]=id;
            size_t words=pad8((bytes+sizeof(Real)-1)/sizeof(Real));
            packed_matrices.push_back({mat,a.ld,n,a.n,alpha,0,words,1});
            return id;
        };
        for(auto& g:groups){
            if(g.full>=0||g.spatial)continue;
            auto ob=blocks[g.out];auto outer=matrices[g.outer];
            if(g.left){
                int begin=g.linear_count;
                for(int j=begin;j<int(g.terms.size());++j){
                    auto& t=terms[g.terms[j].first];auto ib=blocks[t.in];
                    if(t.cached<0)t.packed=create(t.l,ib.n,t.alpha*(outer.identity?outer.scale:1));
                }
            }else if(!outer.identity){
                const auto& t=terms[g.terms.front().first];
                bool direct=copyless&&g.terms.size()==1&&(t.cached>=0||(t.cached==-1&&matrices[t.r].identity));
                if(!direct)g.packed=create(g.outer,ob.n,1);
            }
        }
        std::vector<int> remap(packed_matrices.size(),-1);
        std::vector<PackedA> selected;
        // Fixed-Krylov sweeps amortize packing across a few applications.
        // Charge both NUMA copies to the cost, and keep only combinations
        // with enough repeated arithmetic per byte of packed storage.
        for(size_t j=0;j<packed_matrices.size();++j){
            auto p=packed_matrices[j];
            uint64_t work=2ULL*p.m*p.n*p.k*p.uses;
            size_t bytes=p.words*sizeof(Real)*replicas;
            if(work<uint64_t(ratio)*bytes)continue;
            remap[j]=int(selected.size());
            p.offset=packed_stride;
            packed_stride+=p.words;
            selected.push_back(p);
            packed_calls+=p.uses;
        }
        for(auto& t:terms)if(t.packed>=0)t.packed=remap[t.packed];
        for(auto& g:groups)if(g.packed>=0)g.packed=remap[g.packed];
        packed_matrices=std::move(selected);
        if(packed_matrices.empty()){mkl_set_num_threads_local(previous);return;}
        packed_workspace=workspace?workspace:&owned_packed;
        packed_workspace->ensure(replicas,packed_stride);
        packed_bytes=8*packed_stride*replicas;
        int count=int(packed_matrices.size());
        std::atomic<int> next{0};
        auto pack_job=[&](int j,int replica){
            auto p=packed_matrices[j];auto a=matrices[p.matrix];
            const Real* base=fixed_address(replica);
            cblas_dgemm_pack(CblasColMajor,CblasAMatrix,CblasNoTrans,p.m,p.n,p.k,p.alpha,
                base+a.offset,a.ld,packed_workspace->buffers[replica].data()+p.offset);
        };
        #pragma omp parallel num_threads(threads) if(threads>1)
        {
            int old=mkl_set_num_threads_local(1);
            if(replicas>1&&omp_get_num_threads()==active_threads){
                int t=omp_get_thread_num(),r=thread_replica[t],rank=thread_rank[t],nt=replica_threads[r];
                for(int j=rank;j<count;j+=nt)pack_job(j,r);
            }else{
                for(int j=next.fetch_add(1,std::memory_order_relaxed);j<count*replicas;j=next.fetch_add(1,std::memory_order_relaxed))
                    pack_job(j%count,j/count);
            }
            mkl_set_num_threads_local(old);
        }
        fixed_bytes+=packed_bytes;
        mkl_set_num_threads_local(previous);
    }
    template<bool Add>
    inline void fixed_a_mm(int packed,int replica,int m,int n,int k,const Real* a,int lda,
                           const Real* b,int ldb,Real* c,int ldc,Real alpha){
        if(packed<0)mm<Add>(m,n,k,a,lda,b,ldb,c,ldc,alpha,cutoff);
        else{
            const Real* p=packed_workspace->buffers[replica].data()+packed_matrices[packed].offset;
            cblas_dgemm_compute(CblasColMajor,CblasPacked,CblasNoTrans,m,n,k,p,lda,b,ldb,Add?1:0,c,ldc);
        }
    }
    void setup_replicas(size_t words=0,bool copy=true){
        std::vector<int> nodes(threads,-1);
        #pragma omp parallel num_threads(threads)
        {
            unsigned cpu=0,node=0;
            if(syscall(SYS_getcpu,&cpu,&node,nullptr)!=0)node=0;
            nodes[omp_get_thread_num()]=int(node);
            #pragma omp single
            active_threads=omp_get_num_threads();
        }
        std::map<int,int> ids;
        thread_replica.assign(threads,0);thread_rank.assign(threads,0);
        for(int t=0;t<active_threads;++t){
            int r;
            if(auto it=ids.find(nodes[t]);it!=ids.end())r=it->second;
            else{r=int(ids.size());ids[nodes[t]]=r;replica_threads.push_back(0);}
            thread_replica[t]=r;thread_rank[t]=replica_threads[r]++;
        }
        replicas=int(ids.size());
        if(replicas<=1){replicas=1;return;}
        size_t used=copy?fixed.size():words;
        fixed_stride=std::max<size_t>(8,pad8(used));
        if(fast_workspace&&fast_workspace->replicas==replicas)fixed_stride=std::max(fixed_stride,fast_workspace->fixed_stride);
        if(fast_workspace)fixed_replicas.ensure(fixed_stride*replicas);else fixed_replicas.resize(fixed_stride*replicas);
        fixed_bytes=8*fixed_stride*replicas;
        if(!copy)return;
        #pragma omp parallel num_threads(threads)
        {
            int t=omp_get_thread_num();
            if(omp_get_num_threads()==active_threads){
                int r=thread_replica[t],rank=thread_rank[t],nt=replica_threads[r];
                size_t start=fixed.size()*rank/nt,end=fixed.size()*(rank+1)/nt;
                if(end>start)std::copy_n(fixed.data()+start,end-start,fixed_replicas.data()+size_t(r)*fixed_stride+start);
            }else{
                #pragma omp for schedule(static)
                for(int r=0;r<replicas;++r)
                    if(!fixed.empty())std::copy_n(fixed.data(),fixed.size(),fixed_replicas.data()+size_t(r)*fixed_stride);
            }
        }
        std::vector<Real>().swap(fixed);
    }
    void compile_tiles(){
        // A weighted partition of the output blocks. Only the first
        // contractions used by a tile are resident in that worker's arena.
        // Shared products are recomputed between tiles when that permits
        // independent execution and keeps the intermediate set compact.
        for(auto f:first){flops-=2ULL*f.m*f.n*(left_group?blocks[f.in].m:blocks[f.in].n);executed_flops-=f.cost;--gemms;}
        std::vector<std::vector<int>> wants(tasks.size()),users(first.size());
        std::vector<size_t> words(first.size());
        std::vector<uint64_t> cost(tasks.size());
        for(int i=0;i<int(first.size());++i)words[i]=pad8(size_t(first[i].ld)*first[i].n);
        for(int t=0;t<int(tasks.size());++t){
            for(int g:tasks[t].work)for(auto z:groups[g].terms)wants[t].push_back(z.first);
            auto&v=wants[t];std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());
            cost[t]=tasks[t].cost;
            for(int f:v){users[f].push_back(t);cost[t]+=first[f].cost;}
        }
        std::vector<int> order(tasks.size());std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){return cost[a]>cost[b];});
        std::vector<char> used(tasks.size(),0);
        for(int seed:order)if(!used[seed]){
            std::vector<char> present(first.size(),0);
            std::vector<uint64_t> benefit(tasks.size(),0);
            std::vector<int> chosen,needed;
            size_t total=0;
            auto include=[&](int t){
                chosen.push_back(t);used[t]=1;
                for(int f:wants[t])if(!present[f]){
                    present[f]=1;needed.push_back(f);total+=words[f];
                    for(int u:users[f])if(!used[u])benefit[u]+=first[f].cost;
                }
            };
            include(seed);
            while(chosen.size()<32){
                int best=-1;double best_score=0;
                for(int t:order)if(!used[t]&&benefit[t]){
                    size_t add=0;for(int f:wants[t])if(!present[f])add+=words[f];
                    if(add&&8*(total+add)>tile_budget)continue;
                    double score=double(benefit[t])/(1+double(add));
                    if(score>best_score){best_score=score;best=t;}
                }
                if(best<0)break;
                include(best);
            }
            WorkTile tile;
            std::vector<size_t> offsets(first.size());
            auto account=[&](int f){
                auto a=first[f];flops+=2ULL*a.m*a.n*(left_group?blocks[a.in].m:blocks[a.in].n);
                executed_flops+=a.cost;tile.cost+=a.cost;
            };
            if(!paneled){
                for(int f:needed){
                    offsets[f]=tile.size;
                    tile.first.push_back({f,tile.size});
                    tile.size+=words[f];account(f);++gemms;
                }
            }else{
                std::map<int,std::vector<int>> by_matrix;
                for(int f:needed)by_matrix[first[f].matrix].push_back(f);
                for(auto&[matrix,fs]:by_matrix){
                    auto a=matrices[matrix];
                    tile.size=pad8(tile.size);
                    Panel p{matrix,a.ld,a.n,0,tile.size,{}};
                    for(int f:fs){
                        auto z=first[f];offsets[f]=tile.size;
                        p.inputs.push_back(z.in);p.n+=z.n;tile.size+=size_t(z.ld)*z.n;
                        account(f);
                    }
                    ++gemms;
                    if(p.inputs.size()>1)panel_size=std::max(panel_size,size_t(blocks[p.inputs[0]].ld)*p.n);
                    tile.panels.push_back(std::move(p));
                }
            }
            for(int t:chosen){
                const auto& job=tasks[t];TileOutput out{job.out,{}};
                tile.cost+=job.cost;
                for(int gi:job.work){
                    const auto&g=groups[gi];const auto&f=first[g.terms.front().first];
                    TileGroup inner{g.outer,f.m,f.n,f.ld,{}};
                    for(auto z:g.terms)inner.terms.push_back({offsets[z.first],z.alpha});
                    out.groups.push_back(std::move(inner));
                }
                tile.outputs.push_back(std::move(out));
            }
            tile_size=std::max(tile_size,pad8(tile.size));
            tiles.push_back(std::move(tile));
        }
        panel_size=pad8(panel_size);tile_stride=tile_size+panel_size;
        std::sort(tiles.begin(),tiles.end(),[](auto&a,auto&b){return a.cost>b.cost;});
        intermediate_size=0;
    }
    void compile_outer_panels(){
        // Y is the sum W_1 R_1^T + ... + W_d R_d^T.
        // Concatenate all W in columns and vertically stack the fixed
        // right matrices. The whole output block uses one outer GEMM.
        // The double-panel path also contracts a concatenation of the
        // inner operators and input blocks in one first GEMM per group.
        gemms-=groups.size();gemms+=tasks.size();
        if(double_paneled){gemms-=terms.size();gemms+=groups.size();}
        for(auto&job:tasks){
            auto ob=blocks[job.out];
            int k=0;
            for(int gi:job.work)k+=matrices[groups[gi].outer].m;
            int ld=pad4(k);size_t roff=pad8(fixed.size());
            fixed.resize(roff+size_t(ld)*ob.n,0);
            OuterPanel out{job.out,k,ld,roff,{}};
            int col=0;
            for(int gi:job.work){
                auto&g=groups[gi];auto r=matrices[g.outer];
                for(int j=0;j<ob.n;++j)for(int i=0;i<r.m;++i)
                    fixed[roff+size_t(j)*ld+col+i]=fixed[r.offset+size_t(j)*r.ld+i];
                InnerPanel inner{gi,col,r.m,0,0,0};
                if(double_paneled&&g.terms.size()>1){
                    for(auto z:g.terms)inner.k+=blocks[terms[z.first].in].m;
                    inner.ldb=pad4(inner.k);inner.left=pad8(fixed.size());
                    fixed.resize(inner.left+size_t(ob.ld)*inner.k,0);
                    int p=0;
                    for(auto z:g.terms){
                        auto t=terms[z.first];auto l=matrices[t.l];
                        for(int j=0;j<l.n;++j)for(int i=0;i<l.ld;++i)
                            fixed[inner.left+size_t(p+j)*ob.ld+i]=t.alpha*fixed[l.offset+size_t(j)*l.ld+i];
                        p+=l.n;
                    }
                    panel_size=std::max(panel_size,size_t(inner.ldb)*inner.n);
                }
                out.inner.push_back(inner);col+=r.m;
            }
            tile_size=std::max(tile_size,pad8(size_t(ob.ld)*k));
            outer_panels.push_back(std::move(out));
        }
        panel_size=pad8(panel_size);tile_stride=tile_size+panel_size;
    }
    const Real* fixed_address(int replica)const{
        return replicas>1||single_fixed_buffer?fixed_replicas.data()+size_t(replica)*fixed_stride:fixed.data();
    }
    const Real* matrix(int i)const{return fixed_address(0)+matrices[i].offset;}
    const Real* xblock(int i)const{return input.data()+blocks[i].offset;}
    const Real* input_address(int id,int replica)const{
        const auto& b=blocks[id];
        if(direct_input&&replica==0&&b.ld==b.m)return current_input+b.original;
        return input.data()+size_t(replica)*input_stride+b.offset;
    }
    void pack(int i,const Real*x,int replica=0){
        auto b=blocks[i];if(direct_input&&replica==0&&b.ld==b.m)return;
        Real* dst=input.data()+size_t(replica)*input_stride+b.offset;
        for(int j=0;j<b.n;++j){
            std::copy_n(x+b.original+size_t(j)*b.m,b.m,dst+size_t(j)*b.ld);
            std::fill(dst+size_t(j)*b.ld+b.m,dst+size_t(j+1)*b.ld,0);
        }
    }
    void compute_full(int id){
        const auto& f=full_products[id];auto ib=blocks[f.in];
        auto l=matrices[f.l],r=matrices[f.r];
        int thread=omp_get_thread_num(),replica=replicas>1?thread_replica[thread]:0;
        const Real* fb=fixed_address(replica);
        const Real* xb=input_address(f.in,replica);
        Real* tmp=scratch.data()+size_t(thread)*scratch_stride;
        Real* y=intermediate.data()+f.offset;
        if(f.left){
            mm<false>(f.ld,ib.n,ib.m,fb+l.offset,l.ld,xb,ib.ld,tmp,f.ld,1,cutoff);
            mm<false>(f.ld,f.n,ib.n,tmp,f.ld,fb+r.offset,r.ld,y,f.ld,1,cutoff);
        }else{
            mm<false>(ib.ld,f.n,ib.n,xb,ib.ld,fb+r.offset,r.ld,tmp,ib.ld,1,cutoff);
            mm<false>(f.ld,f.n,ib.m,fb+l.offset,l.ld,tmp,ib.ld,y,f.ld,1,cutoff);
        }
    }
    void compute_first(int i){
        if(i<0){compute_full(-1-i);return;}
        auto f=first[i];auto ib=blocks[f.in];auto a=matrices[f.matrix];
        Real* dst=intermediate.data()+f.offset;
        int replica=replicas>1?thread_replica[omp_get_thread_num()]:0;
        const Real* fb=fixed_address(replica);
        const Real* xb=input_address(f.in,replica);
        if(mixed_cache?f.left:left_group)mm<false>(f.ld,f.n,ib.m,fb+a.offset,a.ld,xb,ib.ld,dst,f.ld,1,cutoff);
        else mm<false>(f.ld,f.n,ib.n,xb,ib.ld,fb+a.offset,a.ld,dst,f.ld,1,cutoff);
    }
    inline const Real* combined_input(const Term& t,const Block& b,int replica,Real* temp)const{
        const auto& combination=input_combinations[-2-t.cached].terms;
        size_t words=size_t(b.ld)*b.n;
        auto [first,weight]=combination.front();
        weighted_copy(temp,input_address(first,replica),words,weight);
        for(size_t j=1;j<combination.size();++j){
            auto [id,w]=combination[j];weighted_add(temp,input_address(id,replica),words,w);
        }
        return temp;
    }
    template<int N,bool Add>
    static inline void sum_vectors(Real* dest,const Real*const* src,const Real* weight,size_t size){
        __m256d w[N];
        #pragma unroll
        for(int j=0;j<N;++j)w[j]=_mm256_set1_pd(weight[j]);
        for(size_t i=0;i<size;i+=4){
            __m256d value;
            if constexpr(Add)value=_mm256_fmadd_pd(w[0],_mm256_loadu_pd(src[0]+i),_mm256_loadu_pd(dest+i));
            else value=_mm256_mul_pd(w[0],_mm256_loadu_pd(src[0]+i));
            #pragma unroll
            for(int j=1;j<N;++j)value=_mm256_fmadd_pd(w[j],_mm256_loadu_pd(src[j]+i),value);
            _mm256_storeu_pd(dest+i,value);
        }
    }
    void fused_sum(const Group& g,int replica,Real* dest,size_t size,Real factor,bool add){
        for(int j=0;j<g.linear_count;){
            const Real* src[4];Real weight[4];int count=std::min(4,g.linear_count-j);
            for(int k=0;k<count;++k){
                const auto& t=terms[g.terms[j+k].first];
                const auto& inner=matrices[g.left?t.l:t.r];
                src[k]=t.cached>=0?intermediate.data()+first[t.cached].offset:input_address(t.in,replica);
                weight[k]=t.alpha*factor*(t.cached>=0?1:inner.scale);
            }
            if(add){
                switch(count){case 4:sum_vectors<4,true>(dest,src,weight,size);break;case 3:sum_vectors<3,true>(dest,src,weight,size);break;case 2:sum_vectors<2,true>(dest,src,weight,size);break;default:weighted_add(dest,src[0],size,weight[0]);}
            }else{
                switch(count){case 4:sum_vectors<4,false>(dest,src,weight,size);break;case 3:sum_vectors<3,false>(dest,src,weight,size);break;case 2:sum_vectors<2,false>(dest,src,weight,size);break;default:weighted_copy(dest,src[0],size,weight[0]);}
            }
            add=true;j+=count;
        }
    }
    static void weighted_slice(Real* dest,int ldd,const Real* source,int lds,int rows,int columns,Real weight,bool add){
        if(ldd==rows&&lds==rows){
            if(add)weighted_add(dest,source,size_t(rows)*columns,weight);
            else weighted_copy(dest,source,size_t(rows)*columns,weight);
        }else for(int col=0;col<columns;++col){
            Real* d=dest+size_t(col)*ldd;const Real* s=source+size_t(col)*lds;
            if(add)weighted_add(d,s,rows,weight);else weighted_copy(d,s,rows,weight);
        }
    }
    void fused_sum_slice(const Group& g,int replica,Real* dest,int ldd,int lds,int row_begin,int col_begin,
                         int rows,int columns,Real factor,bool add){
        for(int j=0;j<g.linear_count;){
            const Real* src[4];Real weight[4];int count=std::min(4,g.linear_count-j);
            for(int k=0;k<count;++k){
                const auto& t=terms[g.terms[j+k].first];
                const auto& inner=matrices[g.left?t.l:t.r];
                src[k]=(t.cached>=0?intermediate.data()+first[t.cached].offset:input_address(t.in,replica))
                    +row_begin+size_t(col_begin)*lds;
                weight[k]=t.alpha*factor*(t.cached>=0?1:inner.scale);
            }
            const bool contiguous=ldd==rows&&lds==rows;
            int scans=contiguous?1:columns;size_t words=contiguous?size_t(rows)*columns:size_t(rows);
            for(int col=0;col<scans;++col){
                const Real* slice[4];for(int k=0;k<count;++k)slice[k]=src[k]+size_t(col)*lds;
                Real* target=dest+size_t(col)*ldd;
                if(add){
                    switch(count){case 4:sum_vectors<4,true>(target,slice,weight,words);break;case 3:sum_vectors<3,true>(target,slice,weight,words);break;case 2:sum_vectors<2,true>(target,slice,weight,words);break;default:weighted_add(target,slice[0],words,weight[0]);}
                }else{
                    switch(count){case 4:sum_vectors<4,false>(target,slice,weight,words);break;case 3:sum_vectors<3,false>(target,slice,weight,words);break;case 2:sum_vectors<2,false>(target,slice,weight,words);break;default:weighted_copy(target,slice[0],words,weight[0]);}
                }
            }
            add=true;j+=count;
        }
    }
    void compute_output_tile(const Task& job,int thread,Real* y){
        bool left=groups[job.work.front()].left;const auto b=blocks[job.out];
        int rb=left?job.tile_begin:0,cb=left?0:job.tile_begin;
        int rows=left?job.tile_extent:b.ld,cols=left?b.n:job.tile_extent;
        int replica=replicas>1?thread_replica[thread]:0;
        const Real* fb=fixed_address(replica);
        Real* tmp=scratch.data()+size_t(thread)*scratch_stride;
        bool partial=job.partial!=size_t(-1),copy=!partial&&b.ld!=b.m;
        int ldd=copy?rows:b.ld;
        Real* out=copy?tmp+tmp_size:(partial?partial_output.data()+job.partial:y+b.original)+rb+size_t(cb)*b.ld;
        bool output_add=false;
        for(int id:job.work){
            const auto& g=groups[id];const auto outer=matrices[g.outer];
            const auto& single=terms[g.terms.front().first];
            const auto& ib=blocks[single.in];const auto& inner=matrices[left?single.l:single.r];
            if(!outer.identity&&g.terms.size()==1&&(single.cached>=0||inner.identity)){
                const Real* source=single.cached>=0?intermediate.data()+first[single.cached].offset:input_address(single.in,replica);
                Real alpha=single.alpha*(single.cached>=0?1:inner.scale);
                if(left){
                    if(output_add)mm<true>(rows,cols,outer.m,source+rb,b.ld,fb+outer.offset,outer.ld,out,ldd,alpha,cutoff);
                    else mm<false>(rows,cols,outer.m,source+rb,b.ld,fb+outer.offset,outer.ld,out,ldd,alpha,cutoff);
                }else{
                    if(output_add)mm<true>(rows,cols,outer.n,fb+outer.offset,outer.ld,source+size_t(cb)*ib.ld,ib.ld,out,ldd,alpha,cutoff);
                    else mm<false>(rows,cols,outer.n,fb+outer.offset,outer.ld,source+size_t(cb)*ib.ld,ib.ld,out,ldd,alpha,cutoff);
                }
            }else{
                int wr=left?rows:pad4(outer.n),wc=left?outer.m:cols;
                int lds=left?b.ld:pad4(outer.n);
                Real* target=outer.identity?out:tmp;int ldt=outer.identity?ldd:wr;
                Real factor=outer.identity?outer.scale:1;bool add=outer.identity&&output_add;
                if(g.linear_count){fused_sum_slice(g,replica,target,ldt,lds,rb,cb,wr,wc,factor,add);add=true;}
                for(size_t j=g.linear_count;j<g.terms.size();++j){
                    const auto& t=terms[g.terms[j].first];const auto in=blocks[t.in];const auto a=matrices[left?t.l:t.r];
                    const Real* source=input_address(t.in,replica);Real alpha=t.alpha*factor;
                    if(t.cached>=0||a.identity){
                        if(t.cached>=0)source=intermediate.data()+first[t.cached].offset;
                        else alpha*=a.scale;
                        weighted_slice(target,ldt,source+rb+size_t(cb)*lds,lds,wr,wc,alpha,add);
                    }else if(left){
                        if(add)mm<true>(wr,wc,in.m,fb+a.offset+rb,a.ld,source,in.ld,target,ldt,alpha,cutoff);
                        else mm<false>(wr,wc,in.m,fb+a.offset+rb,a.ld,source,in.ld,target,ldt,alpha,cutoff);
                    }else{
                        if(add)mm<true>(wr,wc,in.n,source,in.ld,fb+a.offset+size_t(cb)*a.ld,a.ld,target,ldt,alpha,cutoff);
                        else mm<false>(wr,wc,in.n,source,in.ld,fb+a.offset+size_t(cb)*a.ld,a.ld,target,ldt,alpha,cutoff);
                    }
                    add=true;
                }
                if(!outer.identity){
                    if(left){
                        if(output_add)mm<true>(rows,cols,outer.m,tmp,wr,fb+outer.offset,outer.ld,out,ldd,1,cutoff);
                        else mm<false>(rows,cols,outer.m,tmp,wr,fb+outer.offset,outer.ld,out,ldd,1,cutoff);
                    }else{
                        if(output_add)mm<true>(rows,cols,outer.n,fb+outer.offset,outer.ld,tmp,wr,out,ldd,1,cutoff);
                        else mm<false>(rows,cols,outer.n,fb+outer.offset,outer.ld,tmp,wr,out,ldd,1,cutoff);
                    }
                }
            }
            output_add=true;
        }
        if(copy)for(int col=0;col<cols;++col)
            std::copy_n(out+size_t(col)*ldd,std::min(rows,b.m-rb),y+b.original+rb+size_t(cb+col)*b.m);
    }
    void compute_task(int index,int thread,Real*y){
        if(outer_paneled){compute_outer(index,thread,y);return;}
        const auto& job=tasks[index];auto ob=blocks[job.out];
        if(job.tile_extent){compute_output_tile(job,thread,y);return;}
        Real*tmp=scratch.data()+size_t(thread)*scratch_stride;
        bool partial=job.partial!=size_t(-1);
        Real*out=partial?partial_output.data()+job.partial:copyless&&ob.ld==ob.m?y+ob.original:tmp+tmp_size;
        Real*combined=tmp+tmp_size+local_y_size;
        bool output_add=!copyless;
        if(output_add)std::fill(out,out+size_t(ob.ld)*ob.n,0);
        if(!grouped){
            for(int idx:job.work){
                auto t=terms[idx];auto ib=blocks[t.in];auto l=matrices[t.l];auto r=matrices[t.r];
                if(t.left){
                    mm<false>(ob.ld,ib.n,ib.m,matrix(t.l),l.ld,xblock(t.in),ib.ld,tmp,ob.ld,1,cutoff);
                    mm<true>(ob.ld,ob.n,ib.n,tmp,ob.ld,matrix(t.r),r.ld,out,ob.ld,t.alpha,cutoff);
                }else{
                    mm<false>(ib.ld,ob.n,ib.n,xblock(t.in),ib.ld,matrix(t.r),r.ld,tmp,ib.ld,1,cutoff);
                    mm<true>(ob.ld,ob.n,ib.m,matrix(t.l),l.ld,tmp,ib.ld,out,ob.ld,t.alpha,cutoff);
                }
            }
        }else if(identity_mode)for(int idx:job.work){
            auto& g=groups[idx];auto r=matrices[g.outer];
            if(g.full>=0){
                auto& f=full_products[g.full];
                weighted_add(out,intermediate.data()+f.offset,size_t(ob.ld)*ob.n,terms[g.terms.front().first].alpha);
                continue;
            }
            int replica=replicas>1?thread_replica[thread]:0;
            const Real* fbase=fixed_address(replica);
            if(copyless&&!r.identity&&g.terms.size()==1){
                const auto& t=terms[g.terms.front().first];const auto& ib=blocks[t.in];
                const auto& inner=matrices[g.left?t.l:t.r];
                if(t.cached>=0||(t.cached==-1&&inner.identity)){
                    const Real* source=t.cached>=0?intermediate.data()+first[t.cached].offset:input_address(t.in,replica);
                    Real alpha=t.alpha*(t.cached>=0?1:inner.scale);
                    if(g.left){
                        if(output_add)mm<true>(ob.ld,ob.n,r.m,source,ob.ld,fbase+r.offset,r.ld,out,ob.ld,alpha,cutoff);
                        else mm<false>(ob.ld,ob.n,r.m,source,ob.ld,fbase+r.offset,r.ld,out,ob.ld,alpha,cutoff);
                    }else{
                        if(output_add)mm<true>(ob.ld,ob.n,r.n,fbase+r.offset,r.ld,source,ib.ld,out,ob.ld,alpha,cutoff);
                        else mm<false>(ob.ld,ob.n,r.n,fbase+r.offset,r.ld,source,ib.ld,out,ob.ld,alpha,cutoff);
                    }
                    output_add=true;continue;
                }
            }
            if(!g.left){
                auto l=r;
                bool add=l.identity&&output_add;Real* target=l.identity?out:tmp;
                Real outer_factor=l.identity?l.scale:1;
                if(g.linear_count){fused_sum(g,replica,target,size_t(pad4(l.n))*ob.n,outer_factor,add);add=true;}
                for(size_t j=g.linear_count;j<g.terms.size();++j){
                    auto t=terms[g.terms[j].first];auto ib=blocks[t.in];auto inner=matrices[t.r];
                    Real alpha=t.alpha*outer_factor;
                    const Real* source=t.cached<-1?combined_input(t,ib,replica,combined):input_address(t.in,replica);
                    if(t.cached>=0){
                        const Real* cached=intermediate.data()+first[t.cached].offset;
                        if(add)weighted_add(target,cached,size_t(ib.ld)*ob.n,alpha);
                        else weighted_copy(target,cached,size_t(ib.ld)*ob.n,alpha);
                    }else if(inner.identity){
                        if(add)weighted_add(target,source,size_t(ib.ld)*ob.n,alpha*inner.scale);
                        else weighted_copy(target,source,size_t(ib.ld)*ob.n,alpha*inner.scale);
                    }else if(add)mm<true>(ib.ld,ob.n,ib.n,source,ib.ld,fbase+inner.offset,inner.ld,target,ib.ld,alpha,cutoff);
                    else mm<false>(ib.ld,ob.n,ib.n,source,ib.ld,fbase+inner.offset,inner.ld,target,ib.ld,alpha,cutoff);
                    add=true;
                }
                if(!l.identity){
                    if(output_add)fixed_a_mm<true>(g.packed,replica,ob.ld,ob.n,l.n,fbase+l.offset,l.ld,tmp,pad4(l.n),out,ob.ld,1);
                    else fixed_a_mm<false>(g.packed,replica,ob.ld,ob.n,l.n,fbase+l.offset,l.ld,tmp,pad4(l.n),out,ob.ld,1);
                }
                output_add=true;continue;
            }
            bool add=r.identity&&output_add;Real* target=r.identity?out:tmp;
            Real outer_factor=r.identity?r.scale:1;
            if(g.linear_count){fused_sum(g,replica,target,size_t(ob.ld)*r.m,outer_factor,add);add=true;}
            for(size_t j=g.linear_count;j<g.terms.size();++j){
                auto t=terms[g.terms[j].first];auto ib=blocks[t.in];auto l=matrices[t.l];
                Real alpha=t.alpha*outer_factor;
                const Real* source=t.cached<-1?combined_input(t,ib,replica,combined):input_address(t.in,replica);
                if(t.cached>=0){
                    const Real* cached=intermediate.data()+first[t.cached].offset;
                    if(add)weighted_add(target,cached,size_t(ob.ld)*ib.n,alpha);
                    else weighted_copy(target,cached,size_t(ob.ld)*ib.n,alpha);
                }else if(l.identity){
                    if(add)weighted_add(target,source,size_t(ob.ld)*ib.n,alpha*l.scale);
                    else weighted_copy(target,source,size_t(ob.ld)*ib.n,alpha*l.scale);
                }else if(add)fixed_a_mm<true>(t.packed,replica,ob.ld,ib.n,ib.m,fbase+l.offset,l.ld,source,ib.ld,target,ob.ld,alpha);
                else fixed_a_mm<false>(t.packed,replica,ob.ld,ib.n,ib.m,fbase+l.offset,l.ld,source,ib.ld,target,ob.ld,alpha);
                add=true;
            }
            if(!r.identity){
                if(output_add)mm<true>(ob.ld,ob.n,r.m,tmp,ob.ld,fbase+r.offset,r.ld,out,ob.ld,1,cutoff);
                else mm<false>(ob.ld,ob.n,r.m,tmp,ob.ld,fbase+r.offset,r.ld,out,ob.ld,1,cutoff);
            }
            output_add=true;
        }else if(fused)for(int idx:job.work){
            auto& g=groups[idx];auto a=matrices[g.outer];
            bool add=false;
            for(auto z:g.terms){
                auto t=terms[z.first];auto ib=blocks[t.in];
                auto l=matrices[t.l],r=matrices[t.r];
                if(left_group){
                    if(add)mm<true>(ob.ld,ib.n,ib.m,matrix(t.l),l.ld,xblock(t.in),ib.ld,tmp,ob.ld,t.alpha,cutoff);
                    else mm<false>(ob.ld,ib.n,ib.m,matrix(t.l),l.ld,xblock(t.in),ib.ld,tmp,ob.ld,t.alpha,cutoff);
                }else{
                    if(add)mm<true>(ib.ld,ob.n,ib.n,xblock(t.in),ib.ld,matrix(t.r),r.ld,tmp,ib.ld,t.alpha,cutoff);
                    else mm<false>(ib.ld,ob.n,ib.n,xblock(t.in),ib.ld,matrix(t.r),r.ld,tmp,ib.ld,t.alpha,cutoff);
                }
                add=true;
            }
            if(left_group)mm<true>(ob.ld,ob.n,a.m,tmp,ob.ld,matrix(g.outer),a.ld,out,ob.ld,1,cutoff);
            else mm<true>(ob.ld,ob.n,a.n,matrix(g.outer),a.ld,tmp,pad4(a.n),out,ob.ld,1,cutoff);
        }else for(int idx:job.work){
            auto& g=groups[idx];auto a=matrices[g.outer];
            auto f0=g.terms.front();auto f=first[f0.first];
            const Real* w=intermediate.data()+f.offset;Real alpha=f0.alpha;
            if(g.terms.size()>1){
                size_t size=size_t(f.ld)*f.n;
                weighted_copy(tmp,w,size,alpha);
                for(size_t k=1;k<g.terms.size();++k){auto z=g.terms[k];weighted_add(tmp,intermediate.data()+first[z.first].offset,size,z.alpha);}
                w=tmp;alpha=1;
            }
            if(left_group)mm<true>(ob.ld,ob.n,f.n,w,f.ld,matrix(g.outer),a.ld,out,ob.ld,alpha,cutoff);
            else mm<true>(ob.ld,ob.n,f.m,matrix(g.outer),a.ld,w,f.ld,out,ob.ld,alpha,cutoff);
        }
        if(!partial&&out!=y+ob.original)for(int j=0;j<ob.n;++j)std::copy_n(out+size_t(j)*ob.ld,ob.m,y+ob.original+size_t(j)*ob.m);
    }
    void compute_tile(int index,int thread,Real*y){
        const auto&tile=tiles[index];
        Real* cache=tile_scratch.data()+size_t(thread)*tile_stride;
        Real* packed=cache+tile_size;
        Real*tmp=scratch.data()+size_t(thread)*scratch_stride;
        Real*out=tmp+tmp_size;
        for(auto local:tile.first){
            auto f=first[local.first];auto ib=blocks[f.in];auto a=matrices[f.matrix];
            Real* dest=cache+local.offset;
            if(left_group)mm<false>(f.ld,f.n,ib.m,matrix(f.matrix),a.ld,xblock(f.in),ib.ld,dest,f.ld,1,cutoff);
            else mm<false>(f.ld,f.n,ib.n,xblock(f.in),ib.ld,matrix(f.matrix),a.ld,dest,f.ld,1,cutoff);
        }
        for(auto&panel:tile.panels){
            auto a=matrices[panel.matrix];int ldb=blocks[panel.inputs[0]].ld;
            const Real*src=xblock(panel.inputs[0]);
            if(panel.inputs.size()>1){
                size_t offset=0;
                for(int id:panel.inputs){auto ib=blocks[id];size_t size=size_t(ib.ld)*ib.n;std::copy_n(xblock(id),size,packed+offset);offset+=size;}
                src=packed;
            }
            mm<false>(panel.rows,panel.n,panel.k,matrix(panel.matrix),a.ld,src,ldb,cache+panel.output,panel.rows,1,cutoff);
        }
        for(auto&job:tile.outputs){
            auto ob=blocks[job.out];std::fill(out,out+size_t(ob.ld)*ob.n,0);
            for(auto&g:job.groups){
                auto a=matrices[g.outer];auto f0=g.terms.front();const Real* w=cache+f0.offset;Real alpha=f0.alpha;
                if(g.terms.size()>1){
                    size_t size=size_t(g.ld)*g.n;weighted_copy(tmp,w,size,alpha);
                    for(size_t k=1;k<g.terms.size();++k)weighted_add(tmp,cache+g.terms[k].offset,size,g.terms[k].alpha);
                    w=tmp;alpha=1;
                }
                if(left_group)mm<true>(ob.ld,ob.n,g.n,w,g.ld,matrix(g.outer),a.ld,out,ob.ld,alpha,cutoff);
                else mm<true>(ob.ld,ob.n,g.m,matrix(g.outer),a.ld,w,g.ld,out,ob.ld,alpha,cutoff);
            }
            for(int j=0;j<ob.n;++j)std::copy_n(out+size_t(j)*ob.ld,ob.m,y+ob.original+size_t(j)*ob.m);
        }
    }
    void compute_outer(int index,int thread,Real*y){
        const auto& job=outer_panels[index];auto ob=blocks[job.out];
        Real* cache=tile_scratch.data()+size_t(thread)*tile_stride;
        Real* packed=cache+tile_size;
        Real*out=scratch.data()+size_t(thread)*scratch_stride+tmp_size;
        for(auto inner:job.inner){
            auto& g=groups[inner.group];Real* w=cache+size_t(inner.col)*ob.ld;
            if(inner.k){
                int off=0;
                for(auto z:g.terms){
                    auto ib=blocks[terms[z.first].in];const Real*x=xblock(terms[z.first].in);
                    for(int j=0;j<ib.n;++j)std::copy_n(x+size_t(j)*ib.ld,ib.m,packed+size_t(j)*inner.ldb+off);
                    off+=ib.m;
                }
                mm<false>(ob.ld,inner.n,inner.k,fixed.data()+inner.left,ob.ld,packed,inner.ldb,w,ob.ld,1,cutoff);
            }else{
                bool add=false;
                for(auto z:g.terms){
                    auto t=terms[z.first];auto ib=blocks[t.in];auto l=matrices[t.l];
                    if(add)mm<true>(ob.ld,ib.n,ib.m,matrix(t.l),l.ld,xblock(t.in),ib.ld,w,ob.ld,t.alpha,cutoff);
                    else mm<false>(ob.ld,ib.n,ib.m,matrix(t.l),l.ld,xblock(t.in),ib.ld,w,ob.ld,t.alpha,cutoff);
                    add=true;
                }
            }
        }
        mm<false>(ob.ld,ob.n,job.k,cache,ob.ld,fixed.data()+job.right,job.ldb,out,ob.ld,1,cutoff);
        for(int j=0;j<ob.n;++j)std::copy_n(out+size_t(j)*ob.ld,ob.m,y+ob.original+size_t(j)*ob.m);
    }
    void apply(ArrayView<const Real>x,ArrayView<Real>y){
        current_input=x.data();
        const bool profiling=!profile.empty();
        auto zero_start=profiling?ProfileClock::now():ProfileClock::time_point{};
        if(copyless&&!tasks.empty()){
            for(auto [begin,end]:output_gaps)std::fill(y.begin()+begin,y.begin()+end,0);
            std::fill(y.begin()+output_end,y.end(),0);
        }else std::fill(y.begin(),y.end(),0);
        if(profiling)profile_zero+=profile_elapsed(zero_start);
        if(tasks.empty())return;
        if(threads==1){
            int prior=limit_mkl?mkl_set_num_threads_local(1):0;
            for(int i=0;i<int(blocks.size());++i)pack(i,x.data());
            if(tiled){for(int i=0;i<int(tiles.size());++i)compute_tile(i,0,y.data());}
            else{for(int i:first_order)compute_first(i);for(int i:task_order)compute_task(i,0,y.data());}
            if(limit_mkl)mkl_set_num_threads_local(prior);
        }else{
            // A single MKL thread per independent output task. No worker
            // writes another worker's output block.
            std::atomic<int> next_task{0},next_first{0};
            std::vector<std::atomic<int>> local_task(socket_tasks.size()),local_first(socket_firsts.size());
            for(auto& n:local_task)n.store(0,std::memory_order_relaxed);
            for(auto& n:local_first)n.store(0,std::memory_order_relaxed);
            int total_tasks=int(task_order.size());
            std::vector<std::atomic<int>> pending(pipeline?tasks.size():0),ready(pipeline?tasks.size():0);
            std::atomic<int> ready_head{0},ready_tail{0},finished{0};
            if(pipeline){
                for(int j=0;j<total_tasks;++j){pending[j].store(dependencies[j],std::memory_order_relaxed);ready[j].store(-1,std::memory_order_relaxed);}
                for(int j:task_order)if(!dependencies[j])ready[ready_tail.fetch_add(1,std::memory_order_relaxed)].store(j,std::memory_order_relaxed);
            }
            #pragma omp parallel num_threads(threads)
            {
                int prior=limit_mkl?mkl_set_num_threads_local(1):0;
                int worker=omp_get_thread_num();
                auto phase=profiling?ProfileClock::now():ProfileClock::time_point{};
                if(replicas>1&&omp_get_num_threads()==active_threads){
                    int t=omp_get_thread_num(),r=thread_replica[t],rank=thread_rank[t],nt=replica_threads[r];
                    for(int i=rank;i<int(blocks.size());i+=nt)pack(i,x.data(),r);
                    #pragma omp barrier
                }else{
                    #pragma omp for schedule(static)
                    for(int j=0;j<int(blocks.size())*replicas;++j)pack(j%int(blocks.size()),x.data(),j/int(blocks.size()));
                }
                if(profiling){profile[worker].pack+=profile_elapsed(phase);phase=ProfileClock::now();}
                if(pipeline){
                    bool prefer_output=false;
                    while(finished.load(std::memory_order_acquire)<total_tasks){
                        int j=-1;
                        if(prefer_output||next_first.load(std::memory_order_relaxed)>=int(first_order.size())){
                            int head=ready_head.load(std::memory_order_relaxed);
                            while(head<ready_tail.load(std::memory_order_acquire)){
                                if(ready_head.compare_exchange_weak(head,head+1,std::memory_order_relaxed)){
                                    while((j=ready[head].load(std::memory_order_acquire))<0)_mm_pause();
                                    break;
                                }
                            }
                        }
                        if(j>=0){
                            auto t=profiling?ProfileClock::now():ProfileClock::time_point{};
                            compute_task(j,worker,y.data());
                            if(profiling)profile[worker].output+=profile_elapsed(t);
                            finished.fetch_add(1,std::memory_order_release);prefer_output=false;
                        }else if(next_first.load(std::memory_order_relaxed)<int(first_order.size())){
                            int k=next_first.fetch_add(1,std::memory_order_relaxed);
                            if(k>=int(first_order.size()))continue;
                            k=first_order[k];
                            auto t=profiling?ProfileClock::now():ProfileClock::time_point{};
                            compute_first(k);
                            if(profiling)profile[worker].first+=profile_elapsed(t);
                            for(int q:consumers[k])if(pending[q].fetch_sub(1,std::memory_order_acq_rel)==1){
                                int slot=ready_tail.fetch_add(1,std::memory_order_acq_rel);
                                ready[slot].store(q,std::memory_order_release);
                            }
                            prefer_output=true;
                        }else{prefer_output=true;_mm_pause();}
                    }
                }else if(tiled){
                    #pragma omp for schedule(static,1)
                    for(int i=0;i<int(tiles.size());++i)compute_tile(i,omp_get_thread_num(),y.data());
                }else{
                    bool local=!socket_tasks.empty()&&omp_get_num_threads()==active_threads;
                    int replica=local?thread_replica[omp_get_thread_num()]:0;
                    if(!first_order.empty()){
                        if(local){
                            auto& jobs=socket_firsts[replica];auto& next=local_first[replica];
                            for(int i=next.fetch_add(1,std::memory_order_relaxed);i<int(jobs.size());i=next.fetch_add(1,std::memory_order_relaxed))
                                compute_first(jobs[i]);
                        }else{
                            for(int i=next_first.fetch_add(1,std::memory_order_relaxed);i<int(first_order.size());i=next_first.fetch_add(1,std::memory_order_relaxed))
                                compute_first(first_order[i]);
                        }
                        if(profiling){profile[worker].first+=profile_elapsed(phase);phase=ProfileClock::now();}
                        #pragma omp barrier
                        if(profiling){profile[worker].first_wait+=profile_elapsed(phase);phase=ProfileClock::now();}
                    }
                    if(local){
                        auto& jobs=socket_tasks[replica];auto& next=local_task[replica];
                        for(int i=next.fetch_add(1,std::memory_order_relaxed);i<int(jobs.size());i=next.fetch_add(1,std::memory_order_relaxed))
                            compute_task(jobs[i],omp_get_thread_num(),y.data());
                    }else if(!worker_tasks.empty()&&omp_get_num_threads()==threads){
                        int t=omp_get_thread_num();
                        for(int i:worker_tasks[t])compute_task(i,t,y.data());
                    }else if(mode=="identity-dynamic"||mode=="identity-mixed-dynamic"||mode=="identity-mixed-input"||mode=="identity-mixed-merge-input"||mixed_cache){
                        for(int i=next_task.fetch_add(1,std::memory_order_relaxed);i<total_tasks;i=next_task.fetch_add(1,std::memory_order_relaxed))
                            compute_task(task_order[i],omp_get_thread_num(),y.data());
                    }else{
                        #pragma omp for schedule(static,1)
                        for(int i=0;i<int(task_order.size());++i)compute_task(task_order[i],omp_get_thread_num(),y.data());
                    }
                }
                if(profiling&&!pipeline){profile[worker].output+=profile_elapsed(phase);phase=ProfileClock::now();}
                if(profiling){
                    #pragma omp barrier
                    if(!pipeline)profile[worker].output_wait+=profile_elapsed(phase);
                }
                if(limit_mkl)mkl_set_num_threads_local(prior);
            }
        }
        // All producers have returned from the OpenMP region before the
        // split blocks are reduced. The reduction has independent output
        // ownership and never accesses a worker's scratch storage.
        if(!output_reductions.empty()){
            #pragma omp parallel for schedule(dynamic,1) num_threads(threads) if(threads>1)
            for(int j=0;j<int(output_reductions.size());++j)reduce_output(output_reductions[j],y.data());
        }
    }
};
}
}
