namespace {
struct RowSegment {int p,external,offset,dim;};
struct ExpansionColumn {int source,offset,dim;};
struct ExpansionTerm {int row,source,source_row,column;const ZMat* env;Z weight;};
struct CenterGroup {
    Q label;int old=-1,old_dim=0,rows=0,keep=0,columns=0,samples=0;
    std::vector<RowSegment> segments;std::map<Key,int> ids;
    ZMat basis,weighted,transfer,expanded;
    std::vector<Real> singular,expansion_values;
    Real verification_error=0;
    std::vector<ExpansionColumn> cols;std::vector<ExpansionTerm> terms;
};
void project_out(ZMat& a,const ZMat& basis){
    if(!basis.cols||!a.cols)return;ZMat c(basis.cols,a.cols);
    for(int pass=0;pass<2;++pass){gemm(basis,CblasConjTrans,a,CblasNoTrans,c);gemm(basis,CblasNoTrans,c,CblasNoTrans,a,-1,1);}
}
ZMat first_columns(const ZMat&a,int count){ZMat b(a.rows,count);std::copy_n(a.data.begin(),b.data.size(),b.data.begin());return b;}
ZMat sketch(const CenterGroup& g,const std::vector<CenterGroup>&groups,const ZMat&omega,bool adjoint){
    ZMat result(adjoint?g.columns:g.rows,omega.cols),tmp;
    for(auto t:g.terms){const auto& source=groups[t.source];auto in=source.segments[t.source_row],out=g.segments[t.row];auto col=g.cols[t.column];
        if(!adjoint){tmp.rows=in.dim;tmp.cols=omega.cols;tmp.data.resize(size_t(tmp.rows)*tmp.cols);
            gemm(CblasNoTrans,CblasNoTrans,in.dim,omega.cols,source.keep,source.weighted.data.data()+in.offset,source.rows,omega.data.data()+col.offset,omega.rows,tmp.data.data(),tmp.rows);
            gemm(CblasNoTrans,CblasNoTrans,out.dim,omega.cols,in.dim,t.env->data.data(),t.env->rows,tmp.data.data(),tmp.rows,result.data.data()+out.offset,result.rows,t.weight,1);
        }else{tmp.rows=in.dim;tmp.cols=omega.cols;tmp.data.resize(size_t(tmp.rows)*tmp.cols);
            gemm(CblasConjTrans,CblasNoTrans,in.dim,omega.cols,out.dim,t.env->data.data(),t.env->rows,omega.data.data()+out.offset,omega.rows,tmp.data.data(),tmp.rows);
            gemm(CblasConjTrans,CblasNoTrans,source.keep,omega.cols,in.dim,source.weighted.data.data()+in.offset,source.rows,tmp.data.data(),tmp.rows,result.data.data()+col.offset,result.rows,std::conj(t.weight),1);
        }
    }return result;
}
void expand_center(const ComplexState&s,const MPO&h,int i,bool forward,const Env&env,std::vector<CenterGroup>&groups,const std::map<Q,int>&ids,int target,Real strength,const Options&o,su2::Recoupling&cg,std::mt19937_64&rng,Timing&timing){
    if(!target||!(strength>0)){++timing.expansion_skipped;return;}
    auto begin=Clock::now();bool reduced=reduced_spin(s.symmetry.mode);const auto& ext=s.bonds[forward?i:i+1];const auto& outside=s.bonds[forward?i+2:i-1];int cut=forward?i+1:i,channels=int(h.flux[cut].size());
    std::vector<std::vector<std::pair<int,int>>> targets(size_t(groups.size())*channels);
    for(int j=0;j<int(groups.size());++j)if(groups[j].keep)for(int c=0;c<channels;++c)for(Q q:matches(reduced,groups[j].label,h.flux[cut][c])){
        auto it=ids.find(q);if(it==ids.end())continue;auto& g=groups[it->second];if(g.rows<=g.keep)continue;
        bool possible=false;for(Q p:h.physical)for(Q b:outside.labels)possible|=allowed(reduced,forward?q:b,p,forward?b:q);if(!possible)continue;
        int column=int(g.cols.size());g.cols.push_back({j,g.columns,groups[j].keep});g.columns+=groups[j].keep;targets[size_t(j)*channels+c].push_back({it->second,column});
    }
    for(auto t:h.terms[i]){int cin=forward?t.from:t.to,cout=forward?t.to:t.from;
        for(int j=0;j<int(groups.size());++j){const auto& source=groups[j];if(!source.keep)continue;const auto& dests=targets[size_t(j)*channels+cout];if(dests.empty())continue;
            for(int r=0;r<int(source.segments.size());++r){auto in=source.segments[r];if(in.p!=t.p)continue;
                for(Q b:matches(reduced,ext.labels[in.external],h.flux[forward?i:i+1][cin])){int bra=ext.find(b);if(bra<0)continue;auto e=env.get(cin,in.external,bra);if(!e)continue;
                    for(auto [k,col]:dests){auto& g=groups[k];auto row=g.ids.find({t.po,bra});if(row==g.ids.end())continue;Z w=t.weight;
                        if(reduced){Q lk=forward?ext.labels[in.external]:source.label,lb=forward?b:g.label,rk=forward?source.label:ext.labels[in.external],rb=forward?g.label:b;
                            w*=cg(lk.z,lb.z,h.physical[t.p].z,h.physical[t.po].z,rk.z,rb.z,h.flux[i][t.from].z,t.rank,h.flux[i+1][t.to].z);}
                        if(w!=Z{})g.terms.push_back({row->second,j,r,col,e,w});
                    }
                }
            }
        }
    }
    // Limit sample counts to the available orthogonal complement. Distribute
    // the total expansion budget across sectors by their column support.
    std::vector<int> cap(groups.size());for(int j=0;j<int(groups.size());++j){auto&g=groups[j];cap[j]=g.terms.empty()?0:std::min(g.columns,g.rows-g.keep);}
    for(int k=0;k<target;++k){int best=-1;Real score=-1;for(int j=0;j<int(groups.size());++j)if(groups[j].samples<cap[j]){Real w=Real(groups[j].columns)/(groups[j].samples+1);if(w>score){best=j;score=w;}}if(best<0)break;++groups[best].samples;}
    std::vector<int> jobs;std::vector<uint64_t> seeds;for(int j=0;j<int(groups.size());++j)if(groups[j].samples){jobs.push_back(j);seeds.push_back(rng());}
    timing.expansion_plan+=elapsed(begin);begin=Clock::now();
    parallel_jobs(jobs.size(),o.threads,[&](size_t k){auto& g=groups[jobs[k]];std::mt19937_64 local(seeds[k]);std::normal_distribution<Real> gaussian(0,1/std::sqrt(2.0));ZMat omega(g.columns,g.samples);for(auto&v:omega.data)v=Z(gaussian(local),gaussian(local));
        auto y=sketch(g,groups,omega,false);project_out(y,g.basis);auto factor=svd(std::move(y));
        int rank=0;if(!factor.values.empty()&&factor.values[0]>0)while(rank<int(factor.values.size())&&factor.values[rank]>64*std::numeric_limits<Real>::epsilon()*g.rows*factor.values[0])++rank;
        if(!rank)return;auto q=first_columns(factor.u,rank);auto b=sketch(g,groups,q,true);auto small=svd(std::move(b));g.expansion_values=small.values;
        ZMat vectors(q.cols,small.vt.rows);for(int j=0;j<vectors.cols;++j)for(int r=0;r<vectors.rows;++r)vectors(r,j)=std::conj(small.vt(j,r));
        g.expanded=ZMat(g.rows,vectors.cols);gemm(q,CblasNoTrans,vectors,CblasNoTrans,g.expanded);project_out(g.expanded,g.basis);
        if(o.verify_expansion){
            // Compare the matrix-free adjoint with the actual half operator.
            ZMat reference(g.rows,g.columns);
            for(auto t:g.terms){const auto& source=groups[t.source];auto in=source.segments[t.source_row],out=g.segments[t.row];auto col=g.cols[t.column];
                gemm(CblasNoTrans,CblasNoTrans,out.dim,source.keep,in.dim,t.env->data.data(),t.env->rows,source.weighted.data.data()+in.offset,source.rows,reference.data.data()+size_t(col.offset)*reference.rows+out.offset,reference.rows,t.weight,1);}
            auto implicit=sketch(g,groups,q,true);ZMat exact(g.columns,q.cols);gemm(reference,CblasConjTrans,q,CblasNoTrans,exact);Real n=norm(exact.data);axpy(-1,exact.data,implicit.data);
            g.verification_error=norm(implicit.data)/std::max(Real(1),n);
            auto forward_product=sketch(g,groups,omega,false);ZMat dense(g.rows,omega.cols);gemm(reference,CblasNoTrans,omega,CblasNoTrans,dense);
            n=norm(dense.data);axpy(-1,dense.data,forward_product.data);g.verification_error=std::max(g.verification_error,norm(forward_product.data)/std::max(Real(1),n));
            if(g.verification_error>2e-10)throw std::runtime_error("complex matrix-free expansion product mismatch");
        }
    });
    std::vector<Rank> ranks;for(int j:jobs){auto&g=groups[j];for(int k=0;k<int(g.expansion_values.size());++k)if(g.expansion_values[k]>64*std::numeric_limits<Real>::epsilon()*g.rows*g.expansion_values.front())ranks.push_back({g.expansion_values[k],j,k});}
    std::sort(ranks.begin(),ranks.end(),[](auto a,auto b){return a.value!=b.value?a.value>b.value:std::tie(a.group,a.index)<std::tie(b.group,b.index);});
    std::vector<int> requested(groups.size());for(int k=0;k<std::min(target,int(ranks.size()));++k)++requested[ranks[k].group];
    int added=0;for(int j:jobs){auto&g=groups[j];if(!requested[j])continue;
        // Reorthogonalize and append only nonzero independent vectors.
        ZMat basis(g.rows,g.keep+requested[j]);std::copy(g.basis.data.begin(),g.basis.data.end(),basis.data.begin());int cols=g.keep;
        for(int k=0;k<requested[j];++k){ArrayView<Z> v{g.expanded.data.data()+size_t(k)*g.rows,size_t(g.rows)};for(int pass=0;pass<2;++pass)for(int p=0;p<cols;++p){ArrayView<const Z> u{basis.data.data()+size_t(p)*g.rows,size_t(g.rows)};axpy(-dot(u,v),u,v);}
            Real n=norm(v);if(n<=128*std::numeric_limits<Real>::epsilon()*std::sqrt(Real(g.rows)))continue;scale(1/n,v);std::copy_n(v.data(),g.rows,basis.data.data()+size_t(cols++)*g.rows);}
        added+=cols-g.keep;basis.cols=cols;basis.data.resize(size_t(g.rows)*cols);g.basis=std::move(basis);
    }
    for(const auto& g:groups)timing.expansion_error=std::max(timing.expansion_error,g.verification_error);
    timing.expansion_seconds+=elapsed(begin);timing.expansion_added+=added;++timing.expansion_updates;
}
Real shift_center(ComplexState&s,const MPO&h,int i,const Layout&layout,ArrayView<const Z>x,bool forward,const Env&env,const Options&o,su2::Recoupling&cg,std::mt19937_64&rng,Real strength,Timing&timing){
    auto begin=Clock::now();bool reduced=reduced_spin(s.symmetry.mode);const auto& ext=s.bonds[forward?i:i+1];const auto& outgoing=s.bonds[forward?i+1:i];const auto& outside=s.bonds[forward?i+2:i-1];
    const auto& neighbor=s.sites[forward?i+1:i-1];std::map<Q,std::vector<Key>> rows;
    for(int p=0;p<int(h.physical.size());++p)for(int a=0;a<int(ext.labels.size());++a){Q q=h.physical[p];if(!forward){q.n=-q.n;if(!reduced)q.z=-q.z;}for(Q label:matches(reduced,ext.labels[a],q))rows[label].push_back({p,a});}
    std::vector<CenterGroup> groups;std::map<Q,int> ids;
    for(auto&[q,rs]:rows){int j=int(groups.size());ids[q]=j;groups.emplace_back();auto&g=groups.back();g.label=q;for(auto[p,a]:rs){g.ids[{p,a}]=int(g.segments.size());g.segments.push_back({p,a,g.rows,ext.dims[a]});g.rows+=ext.dims[a];}g.old=outgoing.find(q);if(g.old>=0){g.old_dim=outgoing.dims[g.old];g.weighted=ZMat(g.rows,g.old_dim);}}
    for(auto b:layout.blocks){auto& g=groups[ids.at(outgoing.labels[forward?b.r:b.l])];auto row=g.segments[g.ids.at({b.p,forward?b.l:b.r})];auto a=x.data()+b.offset;
        if(forward)for(int c=0;c<b.n;++c)std::copy_n(a+size_t(c)*b.m,b.m,g.weighted.data.data()+size_t(c)*g.rows+row.offset);
        else for(int c=0;c<b.m;++c)for(int r=0;r<b.n;++r)g.weighted(row.offset+r,c)=a[size_t(r)*b.m+c];}
    std::vector<int> jobs;for(int j=0;j<int(groups.size());++j)if(groups[j].old_dim)jobs.push_back(j);
    int svd_budget=o.svd=="serial"?1:o.svd_threads?std::min(o.threads,o.svd_threads):o.threads;
    parallel_jobs(jobs.size(),svd_budget,[&](size_t j){auto&g=groups[jobs[j]];auto f=svd(std::move(g.weighted));g.basis=std::move(f.u);g.transfer=std::move(f.vt);g.singular=std::move(f.values);});
    std::vector<Rank> ranks;for(int j:jobs)for(int k=0;k<int(groups[j].singular.size());++k)ranks.push_back({groups[j].singular[k],j,k});
    int extra=strength>0?std::min(o.cap-1,int(std::ceil(o.cap*o.expansion_fraction))):0;Real discarded,retained;int keep=truncate(ranks,o.cap-extra,std::max(o.truncation_cutoff,o.expansion_cutoff*o.expansion_cutoff),discarded,retained);
    for(int k=0;k<keep;++k)++groups[ranks[k].group].keep;
    for(auto&g:groups){g.basis=first_columns(g.basis,g.keep);g.weighted=g.basis;for(int j=0;j<g.keep;++j)scale(g.singular[j],{g.weighted.data.data()+size_t(j)*g.rows,size_t(g.rows)});ZMat v(g.keep,g.old_dim);for(int j=0;j<g.old_dim;++j)for(int k=0;k<g.keep;++k)v(k,j)=g.singular[k]*g.transfer(k,j);g.transfer=std::move(v);}
    timing.split+=elapsed(begin);int target=std::min({extra,keep,o.cap-keep});expand_center(s,h,i,forward,env,groups,ids,target,strength,o,cg,rng,timing);begin=Clock::now();
    BlockSpace mid;ComplexSiteTensor site,next;int other=forward?i+1:i-1;
    for(auto&g:groups)if(g.basis.cols){int b=int(mid.labels.size()),dim=g.basis.cols;mid.labels.push_back(g.label);mid.dims.push_back(dim);
        for(auto seg:g.segments){ZMat a(forward?seg.dim:dim,forward?dim:seg.dim);for(int j=0;j<dim;++j)for(int r=0;r<seg.dim;++r){Z v=g.basis(seg.offset+r,j);if(forward)a(r,j)=v;else a(j,r)=v;}site.blocks.push_back({seg.p,forward?seg.external:b,forward?b:seg.external,std::move(a)});}
        for(int p=0;p<int(h.physical.size());++p)for(int k=0;k<int(outside.labels.size());++k){if(!allowed(reduced,forward?g.label:outside.labels[k],h.physical[p],forward?outside.labels[k]:g.label))continue;
            const ZMat* old=g.old>=0?neighbor.find(p,forward?g.old:k,forward?k:g.old):nullptr;ZMat a(forward?dim:outside.dims[k],forward?outside.dims[k]:dim);
            if(old&&g.keep){if(forward)gemm(CblasNoTrans,CblasNoTrans,g.keep,a.cols,g.old_dim,g.transfer.data.data(),g.transfer.rows,old->data.data(),old->rows,a.data.data(),a.rows);
                else gemm(CblasNoTrans,CblasTrans,a.rows,g.keep,g.old_dim,old->data.data(),old->rows,g.transfer.data.data(),g.transfer.rows,a.data.data(),a.rows);}
            next.blocks.push_back({p,forward?b:k,forward?k:b,std::move(a)});
        }
    }
    Real n=0;for(auto&b:next.blocks){Real x=norm(b.a.data);n+=x*x;}if(!(n>0))throw std::runtime_error("zero complex shifted norm");for(auto&b:next.blocks)scale(1/std::sqrt(n),b.a.data);
    site.index(layout.d,forward?layout.nl:int(mid.dims.size()),forward?int(mid.dims.size()):layout.nr);
    next.index(layout.d,forward?int(mid.dims.size()):int(outside.dims.size()),forward?int(outside.dims.size()):int(mid.dims.size()));
    s.bonds[forward?i+1:i]=std::move(mid);s.sites[i]=std::move(site);s.sites[other]=std::move(next);timing.split+=elapsed(begin);timing.svd_groups+=jobs.size();return discarded;
}
}
