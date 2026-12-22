// The two RSVD products use the fused (physical, exterior) row layout.
// A column segment shares its input contraction across all half blocks.
static Mat half_expansion_sketch(const OneSiteTruncation&trn,OneSiteSector&g,const Mat&omega){
    Mat y(g.rows,omega.cols),tmp;
    std::vector<int> order(g.terms.size());std::iota(order.begin(),order.end(),0);
    auto key=[&](int j){const auto& t=g.terms[j];return std::tuple(t.column,t.row_in);};
    std::sort(order.begin(),order.end(),[&](int a,int b){return key(a)<key(b);});
    auto contract=[&](const ExpansionTerm&t,const Real* data,int ld){auto row=g.segments[t.row];auto in=trn.sectors[t.source].segments[t.row_in];
        if(t.identity){for(int c=0;c<omega.cols;++c)cblas_daxpy(row.dim,t.weight,data+size_t(c)*ld,1,y.data.data()+size_t(c)*y.rows+row.offset,1);}
        else{cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,row.dim,omega.cols,in.dim,t.weight,
            t.environment->data.data(),t.environment->rows,data,ld,1,y.data.data()+row.offset,y.rows);
            g.sketch_flops+=2ULL*row.dim*omega.cols*in.dim;++g.sketch_gemms;}
    };
    for(size_t begin=0;begin<order.size();){const auto& first=g.terms[order[begin]];const auto&src=trn.sectors[first.source];auto col=g.column_segments[first.column];
        size_t end=begin;int rows=0,segments=0,last=-1;
        while(end<order.size()&&g.terms[order[end]].column==first.column){int r=g.terms[order[end++]].row_in;
            if(r!=last){rows+=src.segments[r].dim;++segments;last=r;}}
        bool full=segments>1&&5LL*rows>=4LL*src.rows;
        if(full){tmp.rows=src.rows;tmp.cols=omega.cols;tmp.data.resize(size_t(tmp.rows)*tmp.cols);
            cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,src.rows,omega.cols,src.keep,1,
                src.weighted.data.data(),src.rows,omega.data.data()+col.offset,omega.rows,0,tmp.data.data(),tmp.rows);
            g.sketch_flops+=2ULL*src.rows*omega.cols*src.keep;++g.sketch_gemms;
            for(size_t j=begin;j<end;++j){const auto&t=g.terms[order[j]];contract(t,tmp.data.data()+src.segments[t.row_in].offset,tmp.rows);}
        }else for(size_t k=begin;k<end;){const auto& t=g.terms[order[k]];auto in=src.segments[t.row_in];
            tmp.rows=in.dim;tmp.cols=omega.cols;tmp.data.resize(size_t(tmp.rows)*tmp.cols);
            cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,in.dim,omega.cols,src.keep,1,
                src.weighted.data.data()+in.offset,src.rows,omega.data.data()+col.offset,omega.rows,0,tmp.data.data(),tmp.rows);
            g.sketch_flops+=2ULL*in.dim*omega.cols*src.keep;++g.sketch_gemms;
            do{contract(g.terms[order[k]],tmp.data.data(),tmp.rows);++k;}while(k<end&&g.terms[order[k]].row_in==t.row_in);
        }
        begin=end;
    }
    return y;
}

static Mat half_expansion_adjoint(const OneSiteTruncation&trn,OneSiteSector&g,const Mat&q){
    Mat result(g.columns,q.cols),scratch,merged;
    struct Product {int uses=0;Mat value;};
    std::map<std::pair<uintptr_t,int>,int> ids;
    std::vector<Product> products;
    std::vector<int> product_ids(g.terms.size(),-1),order(g.terms.size());
    for(int j=0;j<int(g.terms.size());++j){order[j]=j;const auto&t=g.terms[j];if(t.identity)continue;
        auto[it,added]=ids.emplace(std::pair(reinterpret_cast<uintptr_t>(t.environment),t.row),int(products.size()));
        if(added)products.emplace_back();product_ids[j]=it->second;++products[it->second].uses;
    }
    auto key=[&](int j){const auto& t=g.terms[j];return std::tuple(t.column,t.row_in);};
    std::sort(order.begin(),order.end(),[&](int a,int b){return key(a)<key(b);});
    auto product=[&](int j)->std::pair<const Real*,int>{const auto&t=g.terms[j];auto out=g.segments[t.row];
        if(t.identity)return {q.data.data()+out.offset,q.rows};
        auto& p=products[product_ids[j]];Mat& w=p.uses>1?p.value:scratch;
        if(p.uses==1||w.rows==0){w.rows=t.environment->cols;w.cols=q.cols;w.data.resize(size_t(w.rows)*w.cols);
            cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,w.rows,w.cols,out.dim,1,
                t.environment->data.data(),t.environment->rows,q.data.data()+out.offset,q.rows,0,w.data.data(),w.rows);
            g.adjoint_flops+=2ULL*w.rows*w.cols*out.dim;++g.adjoint_gemms;}
        return {w.data.data(),w.rows};
    };
    for(size_t begin=0;begin<order.size();){const auto&first=g.terms[order[begin]];const auto&src=trn.sectors[first.source];auto col=g.column_segments[first.column];
        size_t end=begin;int rows=0,segments=0,last=-1;
        while(end<order.size()&&g.terms[order[end]].column==first.column){int r=g.terms[order[end++]].row_in;
            if(r!=last){rows+=src.segments[r].dim;++segments;last=r;}}
        bool full=segments>1&&5LL*rows>=4LL*src.rows;
        if(full){merged.rows=src.rows;merged.cols=q.cols;merged.data.assign(size_t(merged.rows)*merged.cols,0);}
        auto back=[&](const Real* a,int ld,const Real*w,int wld,int k,Real alpha){
            cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,src.keep,q.cols,k,alpha,a,ld,w,wld,1,result.data.data()+col.offset,result.rows);
            g.adjoint_flops+=2ULL*src.keep*q.cols*k;++g.adjoint_gemms;
        };
        for(size_t k=begin;k<end;){const auto& t=g.terms[order[k]];auto in=src.segments[t.row_in];size_t stop=k+1;
            while(stop<end&&g.terms[order[stop]].row_in==t.row_in)++stop;
            if(!full&&stop==k+1){auto [w,ld]=product(order[k]);back(src.weighted.data.data()+in.offset,src.rows,w,ld,in.dim,t.weight);}
            else{
                int offset=full?in.offset:0;
                if(!full){merged.rows=in.dim;merged.cols=q.cols;merged.data.resize(size_t(merged.rows)*merged.cols);}
                for(size_t j=k;j<stop;++j){auto [w,ld]=product(order[j]);Real weight=g.terms[order[j]].weight;
                    for(int c=0;c<q.cols;++c){Real* d=merged.data.data()+size_t(c)*merged.rows+offset;const Real* z=w+size_t(c)*ld;
                        if(j==k)for(int r=0;r<in.dim;++r)d[r]=weight*z[r];else for(int r=0;r<in.dim;++r)d[r]+=weight*z[r];}
                }
                if(!full)back(src.weighted.data.data()+in.offset,src.rows,merged.data.data(),merged.rows,in.dim,1);
            }
            k=stop;
        }
        if(full)back(src.weighted.data.data(),src.rows,merged.data.data(),merged.rows,src.rows,1);
        begin=end;
    }
    return result;
}
