using MKL, LinearAlgebra
using DMRGKit, TensorKit, KrylovKit, JSON3
include("checkpoint.jl")

emit(; kwargs...) = (println(JSON3.write((; kwargs...))); flush(stdout))

function make_dk_mpo(c,args)
    c.electron || error("DMRGKit benchmark requires an electron checkpoint")
    sites = siteinds("Electron", c.nsites; symmetry=c.reduced ? :U1xSU2 : :U1xU1)
    nearest,_ = lattice_edges(args.length,args.width)
    os = OpSum()
    for i in 1:c.nsites
        os += (8.0,"NupNdn",i)
    end
    for (i,j) in nearest
        os += (-1.0,"Hopp",i,j)
        os += (-1.0,"Hopp",j,i)
    end
    MPO(os,sites),sites
end

function import_dk_mps(c,sites)
    P = first(sites).space
    S = sectortype(P)
    charge(n,z) = S(n,mod(n,2),z//2)
    physical = c.reduced ? [(0,0),(1,1),(2,0)] : [(0,0),(1,1),(1,-1),(2,0)]
    physical_q = [charge(n,z) for (n,z) in physical]
    bond_q = [[charge(n,z) for (n,z,_) in b] for b in c.bonds]
    spaces = [Vect[S](q => d for (q,(_,_,d)) in zip(bond_q[i],b)) for (i,b) in enumerate(c.bonds)]
    tensors = map(1:c.nsites) do i
        A = zeros(Float64, spaces[i] ⊗ P ← spaces[i+1])
        data = Dict((bond_q[i][l],physical_q[p],bond_q[i+1][r]) => (l,r,matrix) for (p,l,r,matrix) in c.tensors[i])
        for (f1,f2) in fusiontrees(A)
            key = (f1.uncoupled[1],f1.uncoupled[2],f2.uncoupled[1])
            haskey(data,key) || continue
            l,r,matrix = data[key]
            weight = c.reduced ? sqrt((c.bonds[i][l][2]+1)/(c.bonds[i+1][r][2]+1)) : 1.0
            A[f1,f2] .= weight .* reshape(matrix,size(matrix,1),1,size(matrix,2))
        end
        A
    end
    psi = DMRGKit.MPS(convert(Vector{DMRGKit.MPSTensor{Float64,typeof(P)}},tensors),0,c.nsites+1)
    orthogonalize!(psi,1)
    psi
end

function dk_energy(H,psi)
    orthogonalize!(psi,1)
    P = ProjMPO(H;factorize=false)
    position!(P,psi,1)
    theta = twosite_tensor(psi,1)
    n = real(dot(theta,theta))
    real(dot(theta,P(theta)))/n,n
end

function configure_dk_threads(nt,nb)
    BLAS.set_num_threads(nb)
    TensorKit.Strided.set_num_threads(1)
    TensorKit.set_num_transformer_threads(nt)
    TensorKit.set_num_manipulation_threads(nt)
    DMRGKit.set_mul_threads!(nb == 1 ? nt : 1)
end

# Count the library's actual Krylov operations without replacing its solver.
const DK_OPERATIONS = Int[]
function DMRGKit._eigsolve_dmrg(PH::DMRGKit.ProjMPO,theta::AbstractTensorMap;kwargs...)
    eigs,vecs,info = invoke(DMRGKit._eigsolve_dmrg,Tuple{DMRGKit.AbstractProjMPO,AbstractTensorMap},PH,theta;kwargs...)
    push!(DK_OPERATIONS,info.numops)
    eigs,vecs,info
end

mutable struct DKObserver <: DMRGKit.AbstractObserver
    cap::Int
    previous::Float64
    records::Vector{NamedTuple}
end
DMRGKit.measure!(::DKObserver;kwargs...) = nothing
function DMRGKit.checkdone!(obs::DKObserver;energy,sweep,psi,kwargs...)
    now = time()
    dims,full = linkdims(psi),expandedlinkdims(psi)
    center = length(psi) ÷ 2
    push!(obs.records,(;sweep,seconds=now-obs.previous,local_energy=energy,
                        max_states=maximum(dims),center_states=dims[center],
                        full_bonds=count(==(obs.cap),dims),center_full_dimension=full[center],
                        max_full_dimension=maximum(full),norm_error=abs(norm(psi[orthocenter(psi)])^2-1)))
    obs.previous = time()
    false
end

function dk_solve(H,initial,args)
    psi = deepcopy(initial)
    PH = ProjMPO(H;factorize=false)
    sweeps = Sweeps(args.sweeps;maxdims=[args.cap],cutoffs=[0.0],noises=[0.0])
    obs = DKObserver(args.cap,time(),NamedTuple[])
    empty!(DK_OPERATIONS)
    result = @timed dmrg(PH,psi,sweeps;observer=obs,eigsolve_tol=1e-9,
                         eigsolve_krylovdim=args.krylov,eigsolve_maxiter=1)
    result,obs.records,copy(DK_OPERATIONS)
end

function main()
    args = benchmark_args()
    configs = String.(split(get(ENV,"BENCH_CONFIGS","16:1"),','))
    screen = get(ENV,"BENCH_SCREEN","0") == "1"
    configure_dk_threads(parse.(Int,split(first(configs),':'))...)
    c = load_checkpoint(args.checkpoint)
    c.nsites == args.length * args.width || error("cylinder size mismatch")
    H,sites = make_dk_mpo(c,args)
    initial = import_dk_mps(c,sites)
    dims,full = linkdims(initial),expandedlinkdims(initial)
    center = c.nsites ÷ 2
    maximum(dims) == dims[center] == args.cap || error("initial cap mismatch")
    energy,n = dk_energy(H,initial)
    emit(type="input",package="DMRGKit",cap=args.cap,sector=c.sector,
         initial_energy=energy,initial_norm=n,initial_max_states=maximum(dims),
         initial_center_states=dims[center],initial_center_full_dimension=full[center],
         initial_full_bonds=count(==(args.cap),dims),mpo_dimensions=DMRGKit.mpo_linkdims(H),factorize=false)
    abs(n-1) < 1e-9 || error("initial norm mismatch")
    if haskey(ENV,"BENCH_INITIAL_ENERGY")
        abs(energy-parse(Float64,ENV["BENCH_INITIAL_ENERGY"])) < 1e-7 || error("initial energy mismatch")
    end
    if get(ENV,"BENCH_INPUT_ONLY","0") == "1"
        return
    end
    screened = Pair{String,Float64}[]
    for (index,entry) in enumerate(screen ? vcat(configs,["selected"]) : configs)
        selected = entry == "selected"
        config = selected ? first(screened[argmin(last.(screened))]) : entry
        phase = screen && !selected ? "screen" : "formal"
        case_args = phase == "screen" ? merge(args,(;sweeps=1)) : args
        nt,nb = parse.(Int,split(config,':'))
        configure_dk_threads(nt,nb)
        emit(type="configuration",phase=phase,configuration=String(config),tensor_threads=nt,blas_threads=nb,
             mul_threads=DMRGKit.mul_threads(),strided_threads=1,factorize=false)
        if get(ENV,"BENCH_WARMUP","1") == "1" && index == 1
            warm_cap = min(args.cap,parse(Int,get(ENV,"BENCH_WARMUP_CAP","128")))
            warm_initial = haskey(ENV,"BENCH_WARMUP_CHECKPOINT") ? import_dk_mps(load_checkpoint(ENV["BENCH_WARMUP_CHECKPOINT"]),sites) : initial
            warm,_,ops = dk_solve(H,warm_initial,merge(args,(;cap=warm_cap,sweeps=1)))
            emit(type="warmup",seconds=warm.time,compile_seconds=warm.compile_time,matvec_calls=sum(ops))
            warm = nothing
            GC.gc()
        end
        result,records,ops = dk_solve(H,initial,case_args)
        if get(ENV,"BENCH_WARMUP","1") == "1" && result.compile_time > max(2.0,0.02*result.time)
            emit(type="warmup",seconds=result.time,compile_seconds=result.compile_time,matvec_calls=sum(ops))
            result = nothing
            GC.gc()
            result,records,ops = dk_solve(H,initial,case_args)
        end
        updates = 2*(c.nsites-1)
        length(records) == case_args.sweeps && length(ops) == updates*case_args.sweeps || error("incomplete sweep or local solve count")
        for (i,r) in enumerate(records)
            emit(;type="sweep",phase,configuration=String(config),r...,matvec_calls=sum(view(ops,(i-1)*updates+1:i*updates)),local_updates=updates)
            r.max_states == r.center_states == args.cap || error("actual sweep cap mismatch")
        end
        _,final = result.value
        energy,n = dk_energy(H,final)
        emit(type="summary",package="DMRGKit",phase=phase,configuration=String(config),sweeps=case_args.sweeps,
             seconds=result.time,gc_seconds=result.gctime,compile_seconds=result.compile_time,
             matvec_calls=sum(ops),local_updates=length(ops),energy=energy,norm=n,
             center_states=linkdims(final)[center],max_states=maximum(linkdims(final)),
             center_full_dimension=expandedlinkdims(final)[center],factorize=false)
        if phase == "screen"
            push!(screened,config=>result.time)
        end
        result = nothing
        GC.gc()
    end
end

main()
