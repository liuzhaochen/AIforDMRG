include("itensor_driver.jl")

mutable struct SweepProbe <: ITensorMPS.AbstractObserver
    records::Vector{NamedTuple}
    previous::Float64
    cap::Int
end

function ITensorMPS.measure!(probe::SweepProbe; psi, sweep, sweep_is_done, energy, kwargs...)
    if sweep_is_done
        dims = actual_dims(psi)
        now = time()
        push!(probe.records, (; sweep, seconds=now-probe.previous, local_energy=energy,
                              max_states=maximum(dims), center_states=dims[length(psi)÷2],
                              full_bonds=count(==(probe.cap),dims)))
        probe.previous = now
    end
    nothing
end

function repeat_solve(H,psi,args)
    probe = SweepProbe(NamedTuple[],time(),args.cap)
    logger = WorkLogger(Logging.current_logger(),Int[])
    result = @timed Logging.with_logger(logger) do
        dmrg(H,deepcopy(psi); nsweeps=args.sweeps,maxdim=args.cap,mindim=1,cutoff=0.0,
             noise=0.0,eigsolve_krylovdim=args.krylov,eigsolve_maxiter=1,eigsolve_tol=1e-9,
             outputlevel=1,eigsolve_verbosity=2,observer=probe)
    end
    result,probe.records,logger.operations
end

function repeat_main()
    args = benchmark_args()
    mode, nb = split(get(ENV,"BENCH_CONFIGS","block:1"),':')
    configure_threads(mode,parse(Int,nb))
    c = load_checkpoint(args.checkpoint)
    psi,sites = import_mps(c)
    H = make_mpo(c,sites,args)
    initial = actual_dims(psi)
    center = c.nsites ÷ 2
    maximum(initial) == initial[center] == args.cap || error("initial cap mismatch")
    emit(;type="input",package="ITensorMPS",cap=args.cap,sector=c.sector,initial_energy=energy(H,psi),
         initial_norm=real(inner(psi,psi)),initial_max_states=maximum(initial),initial_center_states=initial[center],
         configuration=String(mode)*":"*String(nb),thread_profile()...,mpo_profile(H)...)
    warm,_,_ = repeat_solve(H,psi,merge(args,(;sweeps=1)))
    emit(type="warmup",seconds=warm.time)
    warm = nothing
    GC.gc()
    result,records,ops = repeat_solve(H,psi,args)
    if result.compile_time > max(2.0,0.02*result.time)
        emit(type="warmup",seconds=result.time,compile_seconds=result.compile_time)
        result = nothing
        GC.gc()
        result,records,ops = repeat_solve(H,psi,args)
    end
    nupdates = 2*(c.nsites-1)
    length(ops) == nupdates*args.sweeps || error("unexpected local work count")
    length(records) == args.sweeps || error("incomplete sweep records")
    for (i,r) in enumerate(records)
        emit(;type="sweep",r...,matvec_calls=sum(view(ops,(i-1)*nupdates+1:i*nupdates)),local_updates=nupdates)
    end
    _,final = result.value
    dims = actual_dims(final)
    emit(;type="summary",package="ITensorMPS",sweeps=args.sweeps,seconds=result.time,
         gc_seconds=result.gctime,compile_seconds=result.compile_time,allocated_bytes=result.bytes,thread_profile()...,mpo_profile(H)...,energy=energy(H,final),
         max_states=maximum(dims),center_states=dims[center],full_bonds=count(==(args.cap),dims),
         matvec_calls=sum(ops),local_updates=length(ops))
end

repeat_main()
