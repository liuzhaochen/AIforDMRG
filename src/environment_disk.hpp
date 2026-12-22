#pragma once
#include "solver.hpp"
#include <cerrno>
#include <climits>
#include <cmath>
#include <algorithm>
#include <memory>
#include <type_traits>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <future>
#include <mutex>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace aifordmrg::disk_env {
using Clock=std::chrono::steady_clock;
inline double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
class Error : public std::runtime_error {public:using std::runtime_error::runtime_error;};
inline void io_error(const char* operation,const std::filesystem::path&path,int code=errno){
    throw Error(std::string(operation)+" "+path.string()+": "+std::error_code(code,std::generic_category()).message());
}
inline uint64_t add(uint64_t a,uint64_t b){if(b>UINT64_MAX-a)throw Error("environment file size overflow");return a+b;}
inline uint64_t multiply(uint64_t a,uint64_t b){if(a&&b>UINT64_MAX/a)throw Error("environment file size overflow");return a*b;}

class File {
    int fd_;
    std::filesystem::path path_;
public:
    File(const std::filesystem::path&path,int flags):fd_(::open(path.c_str(),flags|O_CLOEXEC,0600)),path_(path){if(fd_<0)io_error("open environment",path_);}
    ~File(){if(fd_>=0)::close(fd_);}
    File(const File&)=delete;
    uint64_t size()const{struct stat st{};if(fstat(fd_,&st))io_error("stat environment",path_);return st.st_size;}
    void allocate(uint64_t bytes){
        if(bytes>uint64_t(std::numeric_limits<off_t>::max()))throw Error("environment file exceeds file offset range");
        int rc=posix_fallocate(fd_,0,off_t(bytes));
        if(rc&&rc!=EOPNOTSUPP&&rc!=ENOSYS&&rc!=EINVAL)io_error("allocate environment",path_,rc);
    }
    void transfer(std::vector<iovec>& buffers,bool writing){
        // Linux limits each vectored syscall even when the file is larger than 2 GiB.
        size_t first=0;
        while(first<buffers.size()){
            int count=int(std::min<size_t>(1024,buffers.size()-first));
            ssize_t n=writing ? ::writev(fd_,buffers.data()+first,count) : ::readv(fd_,buffers.data()+first,count);
            if(n<0){if(errno==EINTR)continue;io_error(writing?"write environment":"read environment",path_);}
            if(n==0)throw Error("incomplete environment transfer: "+path_.string());
            size_t remaining=size_t(n);
            while(first<buffers.size()&&remaining>=buffers[first].iov_len){remaining-=buffers[first].iov_len;++first;}
            if(remaining){buffers[first].iov_base=static_cast<char*>(buffers[first].iov_base)+remaining;buffers[first].iov_len-=remaining;}
        }
    }
    void sync_and_discard(){
        int rc;do{rc=fdatasync(fd_);}while(rc&&errno==EINTR);
        if(rc)io_error("sync environment",path_);
        discard();
    }
    void discard(){(void)posix_fadvise(fd_,0,0,POSIX_FADV_DONTNEED);}
};
inline void append_buffer(std::vector<iovec>&v,const void*p,uint64_t bytes){
    if(bytes){if(bytes>SIZE_MAX)throw Error("environment matrix exceeds address space");v.push_back({const_cast<void*>(p),size_t(bytes)});}
}

struct Header {
    uint64_t magic=0x31564e4546524941ULL,version=1,scalar_bytes=0,mapped=0;
    uint64_t cut=0,direction=0,generation=0,channels=0,blocks=0,materialized=1,bytes=0;
};
struct Block {
    uint32_t channel=0,ket=0,bra=0,rows=0,cols=0,source=UINT32_MAX;
    uint64_t elements=0;
    double scale=0;
};

template<class Env> struct Codec {
    using Channels=decltype(std::declval<Env>().channels);
    using Channel=typename Channels::value_type;
    static constexpr bool mapped=requires(typename Channel::value_type m){m.second;};
    using Matrix=std::remove_reference_t<decltype([](Channel& c)->decltype(auto){if constexpr(mapped)return (c.begin()->second);else return (c[0]);}(std::declval<Channel&>()))>;
    using Scalar=typename decltype(std::declval<Matrix>().data)::value_type;
    static constexpr bool adjoints=requires(Env e){e.storage.adjoints;e.storage.materialized;};
    template<class E,class F> static void each(E& e,F&& f){
        for(size_t c=0;c<e.channels.size();++c){auto&channel=e.channels[c];
            if constexpr(mapped){for(auto&[key,m]:channel)if(m.rows)f(c,key.first,key.second,m);}
            else{for(size_t k=0;k<channel.size();++k)if(channel[k].rows)f(c,k,0,channel[k]);}
        }
    }
    static uint64_t memory(const Env&e){uint64_t n=0;each(e,[&](auto,auto,auto,const auto&m){n+=m.data.capacity()*sizeof(Scalar);});return n;}
    static void compress(Env&e){
        if constexpr(adjoints){if(e.storage.materialized&&!e.storage.adjoints.empty()){
            for(auto a:e.storage.adjoints)std::vector<Scalar>().swap(a.dest->data);
            e.storage.materialized=false;
        }}
    }
    static uint64_t file_size(const Env&e){
        uint64_t n=add(sizeof(Header),multiply(e.channels.size(),sizeof(uint64_t)));
        each(e,[&](auto,auto,auto,const auto&m){n=add(n,add(sizeof(Block),multiply(m.data.size(),sizeof(Scalar))));});
        return n;
    }
    static double write(const Env&e,const std::filesystem::path&path,int cut,bool left,uint64_t generation,uint64_t expected){
        auto start=Clock::now();Header h;h.scalar_bytes=sizeof(Scalar);h.mapped=mapped;h.cut=cut;h.direction=left;h.generation=generation;
        h.channels=e.channels.size();h.bytes=expected;if constexpr(adjoints)h.materialized=e.storage.materialized;
        std::vector<uint64_t> channels;channels.reserve(e.channels.size());for(auto& c:e.channels)channels.push_back(c.size());
        std::vector<Block> blocks;std::vector<const Matrix*> matrices;
        each(e,[&](auto c,auto k,auto b,const Matrix&m){
            if(blocks.size()>=UINT32_MAX||c>UINT32_MAX||uint64_t(k)>UINT32_MAX||uint64_t(b)>UINT32_MAX||m.cols<=0)throw Error("invalid environment block");
            blocks.push_back({uint32_t(c),uint32_t(k),uint32_t(b),uint32_t(m.rows),uint32_t(m.cols),UINT32_MAX,m.data.size(),0});matrices.push_back(&m);
        });
        if constexpr(adjoints){if(!e.storage.adjoints.empty()){
            std::unordered_map<const Matrix*,uint32_t> ids;ids.reserve(matrices.size());for(uint32_t j=0;j<matrices.size();++j)ids.emplace(matrices[j],j);
            for(auto a:e.storage.adjoints){auto& b=blocks.at(ids.at(a.dest));b.source=ids.at(a.source);b.scale=a.scale;}
        }}
        h.blocks=blocks.size();uint64_t bytes=add(sizeof(Header),add(multiply(channels.size(),sizeof(uint64_t)),multiply(blocks.size(),sizeof(Block))));
        std::vector<iovec> buffers;buffers.reserve(3+matrices.size());append_buffer(buffers,&h,sizeof(h));
        append_buffer(buffers,channels.data(),channels.size()*sizeof(uint64_t));append_buffer(buffers,blocks.data(),blocks.size()*sizeof(Block));
        for(size_t i=0;i<matrices.size();++i){const auto& m=*matrices[i];const auto& b=blocks[i];uint64_t count=multiply(b.rows,b.cols);
            if(b.elements!=count&&(b.elements!=0||b.source==UINT32_MAX||h.materialized))throw Error("invalid compressed environment block");
            uint64_t n=multiply(b.elements,sizeof(Scalar));bytes=add(bytes,n);append_buffer(buffers,m.data.data(),n);
        }
        if(bytes!=expected)throw Error("environment file size changed during write");
        File file(path,O_WRONLY|O_CREAT|O_TRUNC);file.allocate(expected);file.transfer(buffers,true);file.sync_and_discard();
        return seconds(start);
    }
    struct Read {Env env;double time;};
    static Read read(const std::filesystem::path&path,int cut,bool left,uint64_t generation,uint64_t expected){
        auto start=Clock::now();File file(path,O_RDONLY);
        if(file.size()!=expected||expected<sizeof(Header))throw Error("unexpected environment file size: "+path.string());
        Header h;std::vector<iovec> buffers;append_buffer(buffers,&h,sizeof(h));file.transfer(buffers,false);
        if(h.magic!=Header{}.magic||h.version!=1||h.scalar_bytes!=sizeof(Scalar)||h.mapped!=mapped||h.cut!=uint64_t(cut)||h.direction!=uint64_t(left)||h.generation!=generation||h.bytes!=expected||h.materialized>1||h.channels>INT_MAX||h.blocks>=UINT32_MAX)throw Error("invalid environment file header");
        uint64_t meta=add(sizeof(h),add(multiply(h.channels,sizeof(uint64_t)),multiply(h.blocks,sizeof(Block))));if(meta>expected)throw Error("truncated environment metadata");
        std::vector<uint64_t> channels(h.channels);std::vector<Block> blocks(h.blocks);buffers.clear();append_buffer(buffers,channels.data(),channels.size()*sizeof(uint64_t));append_buffer(buffers,blocks.data(),blocks.size()*sizeof(Block));file.transfer(buffers,false);
        Env e;e.channels.resize(h.channels);
        if constexpr(!mapped)for(size_t c=0;c<channels.size();++c){if(channels[c]>INT_MAX)throw Error("invalid environment channel size");e.channels[c].resize(channels[c]);}
        std::vector<Matrix*> matrices;matrices.reserve(blocks.size());buffers.clear();uint64_t bytes=meta;
        for(const auto& b:blocks){
            uint64_t count=multiply(b.rows,b.cols);
            if(b.channel>=channels.size()||b.ket>INT_MAX||b.bra>INT_MAX||!b.rows||!b.cols||b.rows>INT_MAX||b.cols>INT_MAX||
               (b.elements!=count&&(b.elements!=0||b.source==UINT32_MAX||h.materialized))||(b.source!=UINT32_MAX&&b.source>=blocks.size()))throw Error("invalid environment matrix metadata");
            uint64_t n=multiply(b.elements,sizeof(Scalar));bytes=add(bytes,n);if(bytes>expected)throw Error("environment payload exceeds file size");
            auto& channel=e.channels[b.channel];Matrix* m;
            if constexpr(mapped){auto [it,ok]=channel.try_emplace({int(b.ket),int(b.bra)});if(!ok)throw Error("duplicate environment block");m=&it->second;}
            else{if(b.ket>=channel.size()||channel[b.ket].rows)throw Error("invalid environment matrix index");m=&channel[b.ket];}
            m->rows=b.rows;m->cols=b.cols;m->data.resize(b.elements);matrices.push_back(m);append_buffer(buffers,m->data.data(),n);
        }
        if(bytes!=expected)throw Error("environment payload length mismatch");
        file.transfer(buffers,false);file.discard();
        for(size_t j=0;j<blocks.size();++j)if(blocks[j].source!=UINT32_MAX){
            if constexpr(adjoints){auto* source=matrices[blocks[j].source];auto* dest=matrices[j];
                if(source==dest||source->rows!=dest->cols||source->cols!=dest->rows||source->data.size()!=size_t(source->rows)*source->cols||!std::isfinite(blocks[j].scale))throw Error("invalid environment adjoint reference");
                e.storage.adjoints.push_back({source,dest,blocks[j].scale});
            }else throw Error("unexpected environment adjoint reference");
        }
        if constexpr(adjoints)e.storage.materialized=h.materialized;
        return {std::move(e),seconds(start)};
    }
};

// A single background worker; at most one read and one write may be queued.
class Worker {
    std::mutex mutex_;std::condition_variable cv_;std::deque<std::packaged_task<void()>> queue_;bool stopping_=false;
    std::thread thread_;
    void run(){for(;;){std::packaged_task<void()> task;{
            std::unique_lock lock(mutex_);cv_.wait(lock,[&]{return stopping_||!queue_.empty();});if(queue_.empty())return;
            task=std::move(queue_.front());queue_.pop_front();}
        task();}}
public:
    Worker():thread_([this]{run();}){}
    ~Worker(){{std::lock_guard lock(mutex_);stopping_=true;}cv_.notify_one();thread_.join();}
    template<class Fn> auto submit(Fn fn,bool priority){
        using R=std::invoke_result_t<Fn>;std::packaged_task<R()> job(std::move(fn));auto result=job.get_future();
        std::packaged_task<void()> task([job=std::move(job)]()mutable{job();});
        {std::lock_guard lock(mutex_);if(priority)queue_.push_front(std::move(task));else queue_.push_back(std::move(task));}
        cv_.notify_one();return result;
    }
};

// The active environments remain in the solver's vectors; only inactive cuts
// can be moved to the worker. A cut has one generation and one file slot.
template<class Env> class Cache {
    using C=Codec<Env>;
    struct Slot {bool valid=false,left=false,resident=false;uint64_t generation=0,bytes=0,allocated=0;};
    std::vector<Env>& left_;std::vector<Env>& right_;std::vector<Slot> slots_;
    DiskEnvironmentProfile& profile_;std::filesystem::path directory_;std::unique_ptr<Worker> worker_;
    uint64_t cache_limit_,disk_limit_=0,block_size_=4096,allocated_=0,files_=0;
    int read_cut_=-1,write_cut_=-1;
    uint64_t read_memory_=0,write_memory_=0;
    std::future<typename C::Read> pending_read_;std::future<double> pending_write_;
    int length()const{return int(slots_.size())-1;}
    bool internal(int cut)const{return cut>0&&cut<length();}
    Env& env(int cut){return slots_[cut].left?left_[cut]:right_[cut];}
    std::filesystem::path path(int cut)const{return directory_/("cut-"+std::to_string(cut)+".bin");}
    uint64_t rounded(uint64_t n)const{return multiply(add(n,block_size_-1)/block_size_,block_size_);}
    void update_profile(){
        uint64_t memory=read_memory_+write_memory_;profile_.peak_io_bytes=std::max(profile_.peak_io_bytes,memory);
        for(int k=1;k<length();++k)if(slots_[k].resident)memory+=C::memory(env(k));
        profile_.peak_resident_bytes=std::max(profile_.peak_resident_bytes,memory);
        profile_.peak_files=std::max(profile_.peak_files,files_);profile_.peak_file_bytes=std::max(profile_.peak_file_bytes,allocated_);
    }
    void finish_write(){if(write_cut_<0)return;int cut=write_cut_;auto start=Clock::now();write_cut_=-1;
        auto elapsed=pending_write_.get();profile_.wait_seconds+=seconds(start);profile_.write_seconds+=elapsed;++profile_.writes;profile_.write_bytes+=slots_[cut].bytes;write_memory_=0;}
    void finish_read(){if(read_cut_<0)return;int cut=read_cut_;auto start=Clock::now();read_cut_=-1;
        auto result=pending_read_.get();profile_.wait_seconds+=seconds(start);profile_.read_seconds+=result.time;++profile_.reads;profile_.read_bytes+=slots_[cut].bytes;
        env(cut)=std::move(result.env);slots_[cut].resident=true;read_memory_=0;update_profile();}
    void remove_file(int cut){auto&slot=slots_[cut];if(!slot.allocated)return;
        std::error_code ec;std::filesystem::remove(path(cut),ec);if(ec)throw Error("remove environment: "+ec.message());
        allocated_-=slot.allocated;--files_;slot.bytes=slot.allocated=0;
    }
    void load(int cut,bool left){if(!internal(cut))return;auto& slot=slots_[cut];
        if(!slot.valid||slot.left!=left)throw Error("environment direction mismatch at cut "+std::to_string(cut));
        if(slot.resident){++profile_.cache_hits;return;}++profile_.cache_misses;
        if(read_cut_==cut){finish_read();return;}
        if(write_cut_==cut)finish_write();
        if(!slot.bytes)throw Error("environment is missing at cut "+std::to_string(cut));
        auto start=Clock::now();auto r=C::read(path(cut),cut,left,slot.generation,slot.bytes);profile_.wait_seconds+=seconds(start);profile_.read_seconds+=r.time;++profile_.reads;profile_.read_bytes+=slot.bytes;
        env(cut)=std::move(r.env);slot.resident=true;update_profile();
    }
    void prefetch(int cut,bool left){
        if(!worker_||!internal(cut))return;auto&slot=slots_[cut];
        if(!slot.valid||slot.left!=left||slot.resident||read_cut_==cut)return;
        if(read_cut_>=0)finish_read();if(write_cut_==cut)finish_write();
        if(!slot.bytes)throw Error("prefetch environment missing at cut "+std::to_string(cut));
        auto file=path(cut);auto gen=slot.generation,bytes=slot.bytes;
        pending_read_=worker_->submit([file,cut,left,gen,bytes]{return C::read(file,cut,left,gen,bytes);},true);
        read_cut_=cut;read_memory_=bytes;update_profile();
    }
    void spill(int cut){auto&slot=slots_[cut];auto& e=env(cut);C::compress(e);
        if(slot.bytes){e=Env{};slot.resident=false;return;}
        finish_write();uint64_t bytes=C::file_size(e),reserved=rounded(bytes);
        std::error_code ec;auto available=std::filesystem::space(directory_,ec).available;
        if(ec)throw Error("cannot query environment disk space: "+ec.message());
        if(reserved>disk_limit_-allocated_||reserved>available)throw Error("environment disk limit at cut "+std::to_string(cut)+": need "+std::to_string(reserved)+" bytes, available budget "+std::to_string(std::min(disk_limit_-allocated_,available)));
        slot.bytes=bytes;slot.allocated=reserved;allocated_+=reserved;++files_;
        auto file=path(cut);auto gen=slot.generation;bool left=slot.left;
        if(worker_){write_memory_=C::memory(e);pending_write_=worker_->submit([e=std::move(e),file,cut,left,gen,bytes]()mutable{auto t=C::write(e,file,cut,left,gen,bytes);e=Env{};return t;},false);write_cut_=cut;}
        else{auto start=Clock::now();profile_.write_seconds+=C::write(e,file,cut,left,gen,bytes);profile_.wait_seconds+=seconds(start);++profile_.writes;profile_.write_bytes+=bytes;}
        e=Env{};slot.resident=false;update_profile();
    }
public:
    Cache(std::vector<Env>&left,std::vector<Env>&right,const Options&o,DiskEnvironmentProfile&p):left_(left),right_(right),slots_(left.size()),profile_(p),cache_limit_(o.environment_cache_bytes){
        std::error_code ec;auto root=std::filesystem::absolute(o.environment_disk_path,ec);if(ec)throw Error("resolve environment directory: "+ec.message());
        std::filesystem::create_directories(root,ec);if(ec)throw Error("create environment directory: "+ec.message());
        auto available=std::filesystem::space(root,ec).available;if(ec)throw Error("query environment space: "+ec.message());
        disk_limit_=available-available/5;if(o.environment_disk_limit_bytes)disk_limit_=std::min(disk_limit_,o.environment_disk_limit_bytes);
        struct statvfs v{};if(!statvfs(root.c_str(),&v)&&v.f_frsize)block_size_=v.f_frsize;
        std::string pattern=(root/"aifordmrg-XXXXXX").string();std::vector<char> name(pattern.begin(),pattern.end());name.push_back(0);
        const char* made=mkdtemp(name.data());if(!made)io_error("create environment scratch",root);directory_=made;
        try{if(o.environment_disk_async)worker_=std::make_unique<Worker>();}catch(...){std::filesystem::remove_all(directory_,ec);throw;}
    }
    ~Cache(){try{flush();}catch(...){}worker_.reset();std::error_code ec;std::filesystem::remove_all(directory_,ec);}
    Cache(const Cache&)=delete;
    void publish(int cut,bool left){if(!internal(cut))return;
        if(read_cut_==cut)finish_read();if(write_cut_==cut)finish_write();remove_file(cut);
        auto&slot=slots_[cut];slot.valid=true;slot.left=left;slot.resident=true;++slot.generation;
        (left?right_[cut]:left_[cut])=Env{};update_profile();
    }
    void prepare(int l,int r,bool forward){load(l,true);load(r,false);prefetch(forward?r+1:l-1,!forward);update_profile();}
    void need(int cut,bool left){load(cut,left);}
    void trim(int l,int r,bool forward){
        // Keep the environments that will be needed first, including across
        // the next reversal, while evicting the farthest valid cuts.
        struct Candidate {int cut,distance;uint64_t memory;};std::vector<Candidate> candidates;uint64_t used=0;
        for(int k=1;k<length();++k)if(slots_[k].resident&&k!=l&&k!=r){
            uint64_t memory=C::memory(env(k));used=add(used,memory);int distance;
            if(forward)distance=slots_[k].left?2*length()-std::max(l,0)-k:std::max(0,k-r);
            else distance=slots_[k].left?std::max(0,l-k):k+std::max(r,0);
            candidates.push_back({k,distance,memory});
        }
        if(used<=cache_limit_)return;
        std::sort(candidates.begin(),candidates.end(),[](auto a,auto b){return a.distance>b.distance;});
        for(auto c:candidates){if(used<=cache_limit_)break;spill(c.cut);used-=c.memory;}
    }
    void flush(){finish_read();finish_write();}
    uint64_t resident_peak()const{return profile_.peak_resident_bytes;}
};
} // namespace aifordmrg::disk_env
