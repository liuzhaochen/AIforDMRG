static void test_output_tiles(int threads){
    std::deque<Mat> matrices;
    std::vector<Operation> operations;
    size_t words=7;
    auto block=[&](int m,int n){size_t offset=words;words+=size_t(m)*n+3;return offset;};
    auto matrix=[&](int m,int n,bool identity=false){
        matrices.emplace_back(m,n);auto& a=matrices.back();
        for(int j=0;j<n;++j)for(int i=0;i<m;++i)a(i,j)=identity?Real(i==j):Real(int((i*37+j*19+matrices.size()*11)%127)-63)/127;
        return &a;
    };
    auto add_case=[&](int m,int mi,int n,int ni,bool left){
        auto out=block(m,n),x1=block(mi,ni),x2=block(mi,ni),x3=block(m,ni),x4=block(mi,n);
        auto l1=matrix(m,mi),l2=matrix(m,mi),r1=matrix(n,ni),r2=matrix(n,ni);
        auto lid=matrix(m,m,true),rid=matrix(n,n,true);
        operations.push_back({l1,r1,x1,out,0.7,left,{},{}});
        operations.push_back({l2,r1,x2,out,-0.3,left,{},{}});
        operations.push_back({l1,r2,x1,out,0.8,left,{},{}});
        operations.push_back({l2,r2,x2,out,-0.2,left,{},{}});
        operations.push_back({lid,r1,x3,out,0.4,left,{true,1},{}});
        operations.push_back({l1,rid,x4,out,0.6,left,{}, {true,1}});
    };
    // Both contraction directions, shared intermediate products, identities,
    // extra output contributions, and dimensions with nontrivial row padding.
    add_case(257,509,193,103,true);
    add_case(193,103,257,509,false);
    add_case(256,416,192,132,true);
    double error=0;uint64_t row_tiles=0,column_tiles=0;
    std::vector<Real>x(words),y(words),reference(words);
    std::vector<std::vector<Operation>> workloads{operations,{operations[0]},{operations[6]}};
    for(auto path:{"identity-global-output-tile","identity-global-output-tile-coarse"})for(const auto& work:workloads)for(int packing:{0,2}){
        fast::FastPlan plan(work,path,threads,32768,1,2097152,true,true,false,packing,16,nullptr,4);
        for(const auto& job:plan.tasks)if(job.tile_extent){
            if(plan.groups[job.work.front()].left)++row_tiles;else ++column_tiles;
        }
        for(int trial=0;trial<2;++trial){
            for(size_t j=0;j<x.size();++j)x[j]=Real(int((j*17+trial*7)%211)-105)/211;
            std::fill(reference.begin(),reference.end(),0);
            for(const auto& op:work){
                const auto& l=*op.L;const auto& r=*op.R;Mat tmp(l.rows,r.cols);
                cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,l.rows,r.cols,l.cols,
                    1,l.data.data(),l.rows,x.data()+op.x,l.cols,0,tmp.data.data(),tmp.rows);
                cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,l.rows,r.rows,r.cols,
                    op.alpha,tmp.data.data(),tmp.rows,r.data.data(),r.rows,1,reference.data()+op.y,l.rows);
            }
            plan.apply(x,y);
            double delta=0,norm=0;
            for(size_t j=0;j<y.size();++j){
                require(std::isfinite(y[j]),"non-finite output tile");
                delta=std::max(delta,std::abs(y[j]-reference[j]));norm=std::max(norm,std::abs(reference[j]));
            }
            error=std::max(error,delta/std::max(1.0,norm));
        }
    }
    std::cout<<"{\"test\":\"output_tiles\",\"row_tiles\":"<<row_tiles<<",\"column_tiles\":"<<column_tiles<<",\"error\":"<<error<<"}\n";
    require(row_tiles&&column_tiles,"both output tile orientations must execute");
    require(error<2e-12,"output tile mismatch");
}
