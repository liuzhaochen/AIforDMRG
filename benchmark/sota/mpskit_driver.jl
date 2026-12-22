using MKL, LinearAlgebra
using MPSKit, MPSKitModels, TensorKit, KrylovKit, JSON3, Logging
include("checkpoint.jl")

emit(; kwargs...) = (println(JSON3.write((; kwargs...))); flush(stdout))

# TensorKit's standard truncrank counts magnetic dimensions for non-Abelian spaces.
# Retain a fixed number of multiplets ordered by their total Schmidt weight here.
struct MultipletRank <: TensorKit.Factorizations.MAK.TruncationStrategy
    cap::Int
end
function TensorKit.Factorizations.MAK.findtruncated_svd(values::TensorKit.SectorVector, strategy::MultipletRank)
    entries = [(sqrt(dim(q))*abs(v), q, i) for (q, block) in pairs(values) for (i,v) in enumerate(block)]
    sort!(entries; by=first, rev=true)
    selected = TensorKit.SectorDict(q => Int[] for q in keys(values))
    for (_,q,i) in Iterators.take(entries, strategy.cap)
        push!(selected[q],i)
    end
    for v in Base.values(selected)
        sort!(v)
    end
    selected
end

function make_mpo(c,args)
    S = c.reduced ? SU2Irrep : U1Irrep
    nearest, diagonal = lattice_edges(args.length, args.width)
    lattice = FiniteChain(c.nsites)
    if c.electron
        hopping = MPSKitModels.e_plusmin(Float64,U1Irrep,S) + MPSKitModels.e_minplus(Float64,U1Irrep,S)
        double = MPSKitModels.e_number_updown(Float64,U1Irrep,S)
        return @mpoham begin
            sum(-hopping{lattice[i],lattice[j]} for (i,j) in nearest) +
            sum(8.0*double{lattice[i]} for i in 1:c.nsites)
        end
    else
        exchange = MPSKitModels.S_exchange(Float64,S;spin=1//2)
        return @mpoham begin
            sum(exchange{lattice[i],lattice[j]} for (i,j) in nearest) +
            sum(0.4*exchange{lattice[i],lattice[j]} for (i,j) in diagonal)
        end
    end
end

function import_mps(c,H)
    P = physicalspace(H,1)
    S = sectortype(P)
    charge(n,z) = c.electron ? S(mod(n,2),n,z//2) : S(z//2)
    physical = c.electron ? (c.reduced ? [(0,0),(1,1),(2,0)] : [(0,0),(1,1),(1,-1),(2,0)]) :
                            (c.reduced ? [(0,1)] : [(0,1),(0,-1)])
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
    FiniteMPS(tensors; normalize=true)
end

function actual_dims(psi)
    spaces = [right_virtualspace(psi,i) for i in 1:length(psi)-1]
    [sum(dim(V,q) for q in sectors(V)) for V in spaces], dim.(spaces)
end

function solve(H,psi,args,c;verbosity=2)
    truncation = c.reduced ? MultipletRank(args.cap) : truncrank(args.cap)
    alg = DMRG2(;maxiter=args.sweeps,miniter=args.sweeps,tol=0.0,
                alg_eigsolve=KrylovKit.Lanczos(;krylovdim=args.krylov,maxiter=1,tol=1e-9,verbosity=2),
                trunc=truncation,verbosity)
    find_groundstate(psi,H,alg)
end

function configure_threads(tensor_threads, blas_threads)
    BLAS.set_num_threads(blas_threads)
    TensorKit.set_num_transformer_threads(tensor_threads)
    TensorKit.set_num_manipulation_threads(tensor_threads)
    TensorKit.Strided.set_num_threads(tensor_threads)
end

function main()
    args = benchmark_args()
    configs = split(get(ENV,"BENCH_CONFIGS","$(Threads.nthreads()):$(args.blas_threads)"), ',')
    configure_threads(parse.(Int,split(first(configs),':'))...)
    t = time()
    c = load_checkpoint(args.checkpoint)
    c.nsites == args.length * args.width || error("cylinder size mismatch")
    H = make_mpo(c,args)
    psi = import_mps(c,H)
    initial,full = actual_dims(psi)
    center = c.nsites ÷ 2
    emit(type="input", package="MPSKit", sector=c.sector, cap=args.cap,
         initial_energy=real(expectation_value(psi,H)), initial_norm=real(dot(psi,psi)),
         initial_max_states=maximum(initial),initial_center_states=initial[center],
         initial_center_full_dimension=full[center],initial_max_full_dimension=maximum(full),
         initial_full_bonds=count(==(args.cap),initial),setup_seconds=time()-t,
         threads=Threads.nthreads(),blas_threads=BLAS.get_num_threads())
    maximum(initial) == initial[center] == args.cap || error("initial cap mismatch")
    for config in configs
        nt, nb = parse.(Int,split(config,':'))
        configure_threads(nt,nb)
        emit(type="configuration",package="MPSKit",tensor_threads=nt,blas_threads=nb,threads=Threads.nthreads())
        if get(ENV,"BENCH_WARMUP","1") == "1"
            warm_cap = min(args.cap, parse(Int,get(ENV,"BENCH_WARMUP_CAP",string(args.cap >= 4096 ? 256 : args.cap))))
            warm,calls,updates = timed_solve(() -> solve(H,psi,merge(args,(;sweeps=1,cap=warm_cap)),c;verbosity=2))
            emit(type="warmup",seconds=warm.time,temporary_cap=warm_cap,matvec_calls=calls,local_updates=updates)
            warm = nothing
            GC.gc()
        end
        result,calls,updates = timed_solve(() -> solve(H,psi,args,c))
        if get(ENV,"BENCH_WARMUP","1") == "1" && result.compile_time > max(2.0,0.02*result.time)
            emit(type="warmup",seconds=result.time,temporary_cap=args.cap,compile_seconds=result.compile_time,
                 matvec_calls=calls,local_updates=updates)
            result = nothing
            GC.gc()
            result,calls,updates = timed_solve(() -> solve(H,psi,args,c))
        end
        final,envs,info = result.value
        dims,full = actual_dims(final)
        maximum(dims) == args.cap || error("final maximum bond dimension $(maximum(dims)) differs from cap $(args.cap); central dimension $(dims[center])")
        emit(type="summary",package="MPSKit",sweeps=args.sweeps,seconds=result.time,
             configuration=String(config),tensor_threads=nt,blas_threads=nb,
             compile_seconds=result.compile_time,gc_seconds=result.gctime,energy=real(expectation_value(final,H,envs)),
             matvec_calls=calls,local_updates=updates,extra_local_residual_matvec_calls=updates,
             max_states=maximum(dims),center_states=dims[center],full_bonds=count(==(args.cap),dims),
             center_full_dimension=full[center],max_full_dimension=maximum(full),cap_unit=c.reduced ? "multiplets" : "states")
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
