#include "fast_plan.hpp"
#include <fstream>
#include <iostream>

using namespace aifordmrg;
template<class T>static T read(std::ifstream& in){
    T value{};in.read(reinterpret_cast<char*>(&value),sizeof(T));
    if(!in)throw std::runtime_error("truncated capture");return value;
}
int main(int argc,char** argv){
    try{
        if(argc!=4&&argc!=5)throw std::invalid_argument("analyze_output_groups CAPTURE THREADS PATH [stripes]");
        bool stripes=argc==5&&std::string(argv[4])=="stripes";
        if(argc==5&&!stripes)throw std::invalid_argument("unknown analysis mode");
        std::ifstream in(argv[1],std::ios::binary);
        if(read<uint64_t>(in)!=0x314d524447464941ULL||read<uint32_t>(in)!=1)throw std::runtime_error("capture format");
        int n=read<int32_t>(in);auto blocks=read<uint64_t>(in);
        struct Label {int p,q,l,r,m,n;};
        std::map<size_t,Label> labels;
        for(uint64_t j=0;j<blocks;++j){
            Label b; b.p=read<int32_t>(in);b.q=read<int32_t>(in);
            b.l=read<int32_t>(in);b.r=read<int32_t>(in);b.m=read<int32_t>(in);b.n=read<int32_t>(in);
            auto offset=read<uint64_t>(in);labels.emplace(offset,b);
        }
        std::vector<Mat> mats;auto count=read<uint64_t>(in);mats.reserve(count);
        for(uint64_t j=0;j<count;++j){
            int m=read<int32_t>(in),k=read<int32_t>(in);if(m<1||k<1)throw std::runtime_error("matrix shape");
            mats.emplace_back(m,k);auto& a=mats.back();in.read(reinterpret_cast<char*>(a.data.data()),a.data.size()*sizeof(Real));
            if(!in)throw std::runtime_error("truncated matrix");
        }
        std::vector<Operation> ops;count=read<uint64_t>(in);ops.reserve(count);
        for(uint64_t j=0;j<count;++j){
            int a=read<int32_t>(in),b=read<int32_t>(in);auto x=read<uint64_t>(in),y=read<uint64_t>(in);Real alpha=read<Real>(in);
            const auto& l=mats.at(a);const auto& r=mats.at(b);
            if(x+size_t(l.cols)*r.cols>size_t(n)||y+size_t(l.rows)*r.rows>size_t(n))throw std::runtime_error("capture offset");
            uint64_t li=l.cols,lo=l.rows,ri=r.cols,ro=r.rows;
            ops.push_back({&l,&r,x,y,alpha,lo*li*ri+lo*ri*ro<=li*ri*ro+lo*li*ro,{},{}});
        }
        mkl_set_num_threads(1);mkl_set_dynamic(0);omp_set_dynamic(0);
        fast::FastPlan plan(ops,argv[3],std::stoi(argv[2]),32768,1,2097152,true,true,false,0,16,nullptr,4);
        if(stripes){
            // Count consecutive physical/exterior segments with the same
            // outer matrix in a directionally fused center layout.
            for(bool left:{true,false}){
                using Key=std::tuple<int,int>;
                std::map<int,std::vector<size_t>> sectors;
                for(auto [offset,b]:labels)sectors[left?b.r:b.l].push_back(offset);
                std::map<size_t,int> positions;
                for(auto&entry:sectors){
                    auto& offsets=entry.second;
                    std::sort(offsets.begin(),offsets.end(),[&](size_t x,size_t y){
                        auto a=labels.at(x),b=labels.at(y);
                        return left?std::tie(a.p,a.l,a.q,a.r)<std::tie(b.p,b.l,b.q,b.r):
                            std::tie(a.p,a.r,a.q,a.l)<std::tie(b.p,b.r,b.q,b.l);
                    });
                    for(int i=0;i<int(offsets.size());++i)positions[offsets[i]]=i;
                }
                struct Item {int position;uint64_t flops;};
                std::map<Key,std::vector<Item>> common;
                std::map<int,std::vector<uint64_t>> per_output;
                uint64_t outer=0,outer_flops=0,eligible=0,groups_fused=0,launches_saved=0,fused_flops=0;
                uint64_t stripe_groups=0,stripe_launches=0,stripe_flops=0;
                for(const auto&g:plan.groups){
                    if(g.left!=left||g.full>=0||plan.matrices[g.outer].identity)continue;
                    auto b=plan.blocks[g.out];auto a=plan.matrices[g.outer];
                    auto label=labels.at(b.original);
                    uint64_t cost=2ULL*b.m*b.n*(left?a.m:a.n);
                    ++outer;outer_flops+=cost;
                    common[{g.outer,left?label.r:label.l}].push_back({positions.at(b.original),cost});
                    // A stripe can be constructed directly by uncached GEMMs;
                    // shared products require a different placement strategy.
                    bool direct=std::all_of(g.terms.begin(),g.terms.end(),[&](auto v){
                        auto t=plan.terms[v.first];return t.cached==-1&&!plan.matrices[left?t.l:t.r].identity;
                    });
                    if(direct){++eligible;per_output[g.out].push_back(cost);}
                }
                for(auto&entry:common){
                    auto& v=entry.second;
                    std::sort(v.begin(),v.end(),[](auto a,auto b){return a.position<b.position;});
                    for(size_t begin=0;begin<v.size();){
                        size_t end=begin+1;while(end<v.size()&&v[end].position==v[end-1].position+1)++end;
                        if(end-begin>1){groups_fused+=end-begin;launches_saved+=end-begin-1;
                            for(size_t j=begin;j<end;++j)fused_flops+=v[j].flops;}
                        begin=end;
                    }
                }
                for(const auto&entry:per_output)if(entry.second.size()>1){
                    stripe_groups+=entry.second.size();stripe_launches+=entry.second.size()-1;
                    stripe_flops+=std::accumulate(entry.second.begin(),entry.second.end(),uint64_t(0));
                }
                std::cout<<"{\"direction\":\""<<(left?"left-first":"right-first")<<"\",\"outer_groups\":"<<outer<<",\"outer_flops\":"<<outer_flops
                    <<",\"fused_rows_groups\":"<<groups_fused<<",\"fused_rows_launches_saved\":"<<launches_saved<<",\"fused_rows_flops\":"<<fused_flops
                    <<",\"uncached_groups\":"<<eligible<<",\"direct_stripe_groups\":"<<stripe_groups<<",\"direct_stripe_launches_saved\":"<<stripe_launches
                    <<",\"direct_stripe_flops\":"<<stripe_flops<<",\"total_executed_flops\":"<<plan.executed_flops<<"}\n";
            }
            return 0;
        }
        std::vector<int> groups(plan.groups.size());std::iota(groups.begin(),groups.end(),0);
        std::sort(groups.begin(),groups.end(),[&](int a,int b){return plan.groups[a].cost>plan.groups[b].cost;});
        std::cout<<"group\tout\tdirection\tm\tn\touter_m\touter_n\tterms\tcached\tidentity\touter_identity\tgroup_cost\touter_cost\n";
        for(size_t j=0;j<std::min<size_t>(groups.size(),40);++j){
            int id=groups[j];const auto& g=plan.groups[id];const auto b=plan.blocks[g.out];const auto a=plan.matrices[g.outer];
            int cache=0,identity=0;
            for(auto z:g.terms){const auto& t=plan.terms[z.first];cache+=t.cached>=0;identity+=plan.matrices[g.left?t.l:t.r].identity;}
            std::cout<<id<<'\t'<<g.out<<'\t'<<(g.left?"left":"right")<<'\t'<<b.m<<'\t'<<b.n<<'\t'<<a.m<<'\t'<<a.n<<'\t'
                <<g.terms.size()<<'\t'<<cache<<'\t'<<identity<<'\t'<<a.identity<<'\t'<<g.cost<<'\t'<<(a.identity?0:2ULL*b.ld*b.n*(g.left?a.m:a.n))<<'\n';
        }
        std::cout<<"task\tout\tcost\tgroups\n";
        for(size_t j=0;j<std::min<size_t>(plan.task_order.size(),20);++j){
            int id=plan.task_order[j];const auto& t=plan.tasks[id];
            std::cout<<id<<'\t'<<t.out<<'\t'<<t.cost<<'\t';for(int g:t.work)std::cout<<g<<',';std::cout<<'\n';
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
