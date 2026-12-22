#pragma once
#include "solver.hpp"
#include <complex>

namespace aifordmrg {

using Complex = std::complex<double>;

struct ComplexMat {
    int rows=0,cols=0;
    std::vector<Complex> data;
    ComplexMat()=default;
    ComplexMat(int m,int n):rows(m),cols(n){
        if(m<0||n<0||(m&&size_t(n)>data.max_size()/size_t(m)))throw std::length_error("invalid complex matrix shape");
        data.resize(size_t(m)*n);
    }
    Complex& operator()(int i,int j){return data[size_t(j)*rows+i];}
    Complex operator()(int i,int j)const{return data[size_t(j)*rows+i];}
};

struct ComplexLocalOp {
    LocalOp real;
    Mat imaginary;
    ComplexLocalOp(LocalOp op):real(std::move(op)){}
    ComplexLocalOp(LocalOp op,Mat imaginary_matrix):real(std::move(op)),imaginary(std::move(imaginary_matrix)){}
};
ComplexLocalOp local_matrix(int i,ComplexMat matrix,bool odd=false,std::string name="custom");

struct ComplexTerm {
    Complex weight;
    std::vector<ComplexLocalOp> ops;
};
struct ComplexOpSum {
    Sites sites;
    std::vector<ComplexTerm> terms;
    explicit ComplexOpSum(Sites s):sites(s){if(s.count<2)throw std::invalid_argument("DMRG needs at least two sites");}
    ComplexOpSum(const OpSum&);
    template<class... Ops> void add(Complex coefficient,Ops&&... ops){
        add_product(coefficient,{std::forward<Ops>(ops)...});
    }
    void add_product(Complex,std::vector<ComplexLocalOp>);
};

struct ComplexTensorBlock {int p,left,right;ComplexMat a;};
struct ComplexSiteTensor {
    std::vector<ComplexTensorBlock> blocks;
    std::vector<int> lookup;
    int nl=0,nr=0,d=0;
    const ComplexMat* find(int p,int l,int r)const;
    ComplexMat* find(int p,int l,int r);
    void index(int physical,int left,int right);
};
struct ComplexState {
    Sites lattice{SiteKind::Electron,0};
    Sector symmetry{Mode::ChargeSz,{}};
    std::vector<BlockSpace> bonds;
    std::vector<ComplexSiteTensor> sites;
    Complex amplitude(ArrayView<const int> config)const;
    Complex amplitude(ArrayView<const int> config,int twoM)const;
};
struct ComplexObserverEvent {
    const ComplexState& state;
    const Sweep& sweep;
    int site,center;
    bool forward,sweep_complete;
};
struct ComplexOptions : Options {
    std::function<ObserverDecision(const ComplexObserverEvent&)> complex_observer;
    ComplexOptions()=default;
    ComplexOptions(const Options&o):Options(o){}
};
struct ComplexResult {
    ComplexState state;
    std::vector<Sweep> history;
    bool converged=false,stopped=false;
    int completed_sweeps=0,center=0;
    Real last_completed_energy=std::numeric_limits<Real>::quiet_NaN();
    DiskEnvironmentProfile disk_profile;
    Real energy()const{return history.empty()?last_completed_energy:history.back().energy;}
};

ComplexState to_complex(const State&);
ComplexState random_complex_mps(Sites,Sector,int cap=1,uint64_t seed=2026);
ComplexState product_complex_mps(Sites,Sector,ArrayView<const int> physical,ArrayView<const int> bond_twoS={});
template<class Sym> ComplexState random_complex_mps(Sites s,Sym sym,int cap=1,uint64_t seed=2026){return random_complex_mps(s,sector(sym),cap,seed);}
template<class Sym> ComplexState product_complex_mps(Sites s,Sym sym,ArrayView<const int> p,ArrayView<const int> path={}){return product_complex_mps(s,sector(sym),p,path);}
ComplexResult dmrg(const ComplexOpSum&,Sector,const ComplexOptions& options={});
template<class Sym> ComplexResult dmrg(const ComplexOpSum& h,Sym sym,const ComplexOptions&o={}){return dmrg(h,sector(sym),o);}
ComplexResult dmrg(const ComplexOpSum&,ComplexState initial,const ComplexOptions& options={});

Complex overlap(const ComplexState&,const ComplexState&,int threads=1);
Complex expectation(const ComplexState&,const ComplexOpSum&,const MeasurementOptions& options={});
std::vector<Complex> expectations(const ComplexState&,const std::vector<ComplexOpSum>&,const MeasurementOptions& options={});
Real variance(const ComplexState&,const ComplexOpSum&,const MeasurementOptions& options={});
std::vector<SchmidtValue> schmidt_spectrum(const ComplexState&,int cut,const MeasurementOptions& options={});
Real entanglement_entropy(const ComplexState&,int cut,const MeasurementOptions& options={});
void normalize_mps(ComplexState&,const MeasurementOptions& options={});
void save_state(const std::filesystem::path&,const ComplexState&);
ComplexState load_complex_state(const std::filesystem::path&);

}
