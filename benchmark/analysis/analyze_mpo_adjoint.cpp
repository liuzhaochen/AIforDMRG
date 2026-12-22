#include "mpo_adjoint.hpp"
#include "examples.hpp"
#include <iostream>
#include <iomanip>
using namespace aifordmrg;

int main(int argc,char**argv){
    bool roundoff=argc>1&&std::string(argv[1])=="roundoff";
    auto bonds=cylinder_bonds(8,4,true);
    auto H=hubbard(32,bonds,std::vector<Real>(32,8),std::vector<Real>(32,0));
    OpSum spin(spin_half_sites(32));
    auto exchange=[&](int i,int j,double J){
        spin.add(J,Sz(i),Sz(j));spin.add(.5*J,Sp(i),Sm(j));spin.add(.5*J,Sm(i),Sp(j));
    };
    for(auto b:bonds)exchange(b.i,b.j,1);
    for(int x=0;x<7;++x)for(int y=0;y<4;++y){
        exchange(4*x+y,4*(x+1)+(y+1)%4,.4);
        exchange(4*x+y,4*(x+1)+(y+3)%4,.4);
    }
    std::cout<<std::setprecision(17);
    auto analyze=[&](const OpSum&model,Sector sym,const char* name){
        bool reduced=reduced_spin(sym.mode);
        auto h=reduced?su2::compile_reduced(model,sym):compile(model,sym);
        auto proofs=mpo_adjoints(h,roundoff);
        for(bool forward:{true,false}){
            const auto& p=forward?proofs.prefix:proofs.suffix;
            int total=0,pairs=0,self=0;Real error=0;
            for(int i=1;i<h.sites.count;++i){
                int cp=0,cs=0;
                for(int c=0;c<int(p[i].size());++c){
                    cp+=p[i][c].partner>c;cs+=p[i][c].partner==c;
                    error=std::max(error,p[i][c].error);
                }
                total+=p[i].size();pairs+=cp;self+=cs;
                if(i==h.sites.count/2){
                    std::cout<<"{\"model\":\""<<name<<"\",\"prefix\":"<<forward<<",\"cut\":"<<i
                        <<",\"channels\":"<<p[i].size()<<",\"pairs\":"<<cp<<",\"self\":"<<cs<<",\"proofs\":[";
                    bool comma=false;
                    for(int c=0;c<int(p[i].size());++c)if(p[i][c].partner>=c){
                        if(comma)std::cout<<',';comma=true;
                        std::cout<<"["<<c<<","<<p[i][c].partner<<","<<h.flux[i][c].n<<","<<h.flux[i][c].z;
                        for(Real v:p[i][c].scale)std::cout<<","<<v;
                        std::cout<<"]";
                    }
                    std::cout<<"]}\n";
                }
            }
            std::cout<<"{\"model\":\""<<name<<"\",\"prefix\":"<<forward<<",\"total_channels\":"<<total
                <<",\"pairs\":"<<pairs<<",\"self\":"<<self<<",\"operator_error_bound\":"<<error<<"}\n";
        }
    };
    analyze(H,sector(ChargeSz{28,0}),"Hubbard-charge-sz");
    analyze(H,sector(Charge{28}),"Hubbard-charge");
    analyze(H,sector(ChargeSpinSU2{28,0}),"Hubbard-su2");
    analyze(spin,sector(SpinSz{0}),"J1J2-sz");
    analyze(spin,sector(SpinSU2{0}),"J1J2-su2");
}
