using MKL, LinearAlgebra
using ITensors, ITensorMPS, JSON3, Logging
include("checkpoint.jl")

emit(; kwargs...) = (println(JSON3.write((; kwargs...))); flush(stdout))

function import_mps(c)
    c.reduced && error("ITensorMPS uses Abelian symmetry; provide an Abelian checkpoint")
    sites = siteinds(c.electron ? "Electron" : "S=1/2", c.nsites; conserve_qns=true)
    q(n,z) = c.electron ? QN(("Nf", n, -1), ("Sz", z)) : QN(("Sz", z))
    links = [Index([q(n-c.particles, z-c.twospin) => d for (n,z,d) in c.bonds[i+1]], "Link,l=$i"; dir=ITensors.Out) for i in 1:c.nsites-1]
    tensors = ITensor[]
    for i in 1:c.nsites
        A = if i == 1
            ITensor(q(c.particles,c.twospin), sites[i], dag(links[i]))
        elseif i == c.nsites
            ITensor(QN(), links[i-1], sites[i])
        else
            ITensor(QN(), links[i-1], sites[i], dag(links[i]))
        end
        for (p,l,r,data) in c.tensors[i]
            block = i == 1 ? ITensors.Block(p,r) : i == c.nsites ? ITensors.Block(l,p) : ITensors.Block(l,p,r)
            view = A[block]
            copyto!(ITensors.NDTensors.data(view), vec(data))
        end
        push!(tensors,A)
    end
    MPS(tensors; ortho_lims=1:1), sites
end

function make_mpo(c, sites, args)
    nearest, diagonal = lattice_edges(args.length, args.width)
    os = OpSum()
    if c.electron
        for (i,j) in nearest, (a,b) in ((i,j),(j,i))
            os += -1.0, "Cdagup", a, "Cup", b
            os += -1.0, "Cdagdn", a, "Cdn", b
        end
        for i in 1:c.nsites
            os += 8.0, "Nupdn", i
        end
    else
        for (edges,J) in ((nearest,1.0),(diagonal,0.4)), (i,j) in edges
            os += J, "Sz", i, "Sz", j
            os += J/2, "S+", i, "S-", j
            os += J/2, "S-", i, "S+", j
        end
    end
    splitblocks = get(ENV,"BENCH_SPLITBLOCKS","1")
    splitblocks in ("0","1","explicit") || error("BENCH_SPLITBLOCKS must be 0, 1, or explicit")
    H = MPO(os, sites; splitblocks=splitblocks=="1")
    # ITensorMPS 0.4.4's QN OpSum constructor returns before applying the
    # splitblocks keyword. Use the public operation explicitly for this trial.
    return splitblocks=="explicit" ? ITensors.splitblocks(linkinds,H) : H
end

function mpo_profile(H)
    links = [linkind(H,i) for i in 1:length(H)-1]
    (; mpo_maxdim=maximum(dim.(links)), mpo_max_link_blocks=maximum(ITensors.nblocks.(links)),
       mpo_nonzero_blocks=sum(ITensors.nnzblocks,H),
       mpo_splitblocks=get(ENV,"BENCH_SPLITBLOCKS","1"))
end

actual_dims(psi) = [dim(linkind(psi,i)) for i in 1:length(psi)-1]
energy(H,psi) = real(inner(psi', H, psi))/real(inner(psi,psi))
function solve(H,psi,args; verbosity=1, eigverbosity=2)
    dmrg(H, deepcopy(psi); nsweeps=args.sweeps, maxdim=args.cap, mindim=1, cutoff=0.0,
         noise=0.0, eigsolve_krylovdim=args.krylov, eigsolve_maxiter=1, eigsolve_tol=1e-9,
         outputlevel=verbosity, eigsolve_verbosity=eigverbosity)
end

function configure_threads(mode, blas)
    # MKL exposes thread settings for individual domains. Set its global
    # budget as well as BLAS, and retain a way to reproduce the historical run.
    global_threads = get(ENV,"BENCH_MKL_THREADS",string(blas))
    if global_threads != "legacy"
        n = parse(Int,global_threads)
        n > 0 || error("BENCH_MKL_THREADS must be positive or legacy")
        MKL.set_num_threads(n)
    end
    BLAS.set_num_threads(blas)
    strided = parse(Int,get(ENV,"BENCH_STRIDED_THREADS","1"))
    1 <= strided <= Threads.nthreads() || error("invalid BENCH_STRIDED_THREADS")
    ITensors.Strided.set_num_threads(strided)
    if mode == "block"
        ITensors.enable_threaded_blocksparse()
    elseif mode == "blas"
        ITensors.disable_threaded_blocksparse()
    else
        error("unknown thread configuration: $mode")
    end
end

function thread_profile()
    domain_threads(d) = Int(ccall((:MKL_Domain_Get_Max_Threads,MKL.libmkl_rt), Cint, (Cint,), d))
    (; threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(), mkl_threads=MKL.get_num_threads(),
       lapack_threads=domain_threads(5), strided_threads=ITensors.Strided.get_num_threads(),
       blocksparse_threads=ITensors.NDTensors.using_threaded_blocksparse() ? Threads.nthreads() : 1,
       mkl_dynamic=Int(ccall((:mkl_get_dynamic,MKL.libmkl_rt),Cint,())),
       julia_exclusive=get(ENV,"JULIA_EXCLUSIVE","0")=="1")
end

function main()
    args = benchmark_args()
    configs = split(get(ENV, "BENCH_CONFIGS", "block:$(args.blas_threads)"), ',')
    mode, blas = split(first(configs), ':')
    configure_threads(mode, parse(Int,blas))
    t = time()
    c = load_checkpoint(args.checkpoint)
    c.nsites == args.length * args.width || error("cylinder size mismatch")
    psi, sites = import_mps(c)
    H = make_mpo(c, sites, args)
    initial = actual_dims(psi)
    center = c.nsites ÷ 2
    emit(;type="input", package="ITensorMPS", sector=c.sector, cap=args.cap,
         initial_energy=energy(H,psi), initial_norm=real(inner(psi,psi)),
         initial_max_states=maximum(initial), initial_center_states=initial[center],
         initial_full_bonds=count(==(args.cap), initial), setup_seconds=time()-t,
         thread_profile()..., mpo_profile(H)...)
    maximum(initial) == initial[center] == args.cap || error("initial cap mismatch")
    for config in configs
        mode, blas = split(config, ':')
        configure_threads(mode, parse(Int,blas))
        emit(;type="configuration", package="ITensorMPS", mode=String(mode), thread_profile()...)
        # Compile identical DMRG method and storage paths on a copy.
        if get(ENV,"BENCH_WARMUP","1") == "1"
            warm_cap = min(args.cap, parse(Int,get(ENV,"BENCH_WARMUP_CAP",string(args.cap >= 4096 ? 256 : args.cap))))
            warm, calls, updates = timed_solve(() -> solve(H,psi,merge(args,(;sweeps=1,cap=warm_cap));verbosity=0,eigverbosity=2))
            emit(type="warmup", seconds=warm.time, temporary_cap=warm_cap, matvec_calls=calls, local_updates=updates)
            warm = nothing
            GC.gc()
        end
        result, calls, updates = timed_solve(() -> solve(H,psi,args))
        if get(ENV,"BENCH_WARMUP","1") == "1" && result.compile_time > max(2.0,0.02*result.time)
            emit(type="warmup", seconds=result.time, temporary_cap=args.cap, compile_seconds=result.compile_time,
                 matvec_calls=calls,local_updates=updates)
            result = nothing
            GC.gc()
            result,calls,updates = timed_solve(() -> solve(H,psi,args))
        end
        local_energy, final = result.value
        dims = actual_dims(final)
        # A full-cap input and full-cap maximum on output suffice for a fixed-work sweep.
        # Some symmetry sectors become rank deficient, so retain the actual central dimension.
        maximum(dims) == args.cap || error("final maximum bond dimension $(maximum(dims)) differs from cap $(args.cap); central dimension $(dims[center])")
        emit(;type="summary", package="ITensorMPS", sweeps=args.sweeps, seconds=result.time,
             configuration=String(config), thread_profile()..., mpo_profile(H)..., allocated_bytes=result.bytes,
             compile_seconds=result.compile_time, gc_seconds=result.gctime, energy=energy(H,final),
             matvec_calls=calls, local_updates=updates,
             local_energy=local_energy, max_states=maximum(dims), center_states=dims[center], full_bonds=count(==(args.cap),dims),
             cap_unit="states")
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
