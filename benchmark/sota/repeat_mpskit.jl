include("mpskit_driver.jl")

function repeat_solve(H,psi,args,c)
    records = NamedTuple[]
    previous = Ref(time())
    finalize = function (iter,state,operator,envs)
        dims,full = actual_dims(state)
        now = time()
        push!(records,(;sweep=iter,seconds=now-previous[],energy=real(expectation_value(state,operator,envs)),
                        max_states=maximum(dims),center_states=dims[c.nsites÷2],
                        full_bonds=count(==(args.cap),dims),center_full_dimension=full[c.nsites÷2],
                        max_full_dimension=maximum(full)))
        previous[] = now
        state,envs
    end
    truncation = c.reduced ? MultipletRank(args.cap) : truncrank(args.cap)
    alg = DMRG2(;maxiter=args.sweeps,miniter=args.sweeps,tol=0.0,
                alg_eigsolve=KrylovKit.Lanczos(;krylovdim=args.krylov,maxiter=1,tol=1e-9,verbosity=2),
                trunc=truncation,verbosity=3,finalize)
    logger = WorkLogger(Logging.current_logger(),Int[])
    previous[] = time()
    result = @timed Logging.with_logger(logger) do
        find_groundstate(psi,H,alg)
    end
    result,records,logger.operations
end

function repeat_main()
    args = benchmark_args()
    nt,nb = parse.(Int,split(get(ENV,"BENCH_CONFIGS","2:8"),':'))
    configure_threads(nt,nb)
    c = load_checkpoint(args.checkpoint)
    H = make_mpo(c,args)
    psi = import_mps(c,H)
    initial,full = actual_dims(psi)
    center = c.nsites ÷ 2
    maximum(initial) == initial[center] == args.cap || error("initial cap mismatch")
    emit(type="input",package="MPSKit",cap=args.cap,sector=c.sector,initial_energy=real(expectation_value(psi,H)),
         initial_norm=real(dot(psi,psi)),initial_max_states=maximum(initial),initial_center_states=initial[center],
         initial_center_full_dimension=full[center],configuration="$nt:$nb",threads=Threads.nthreads(),blas_threads=nb)
    warm,_,_ = repeat_solve(H,psi,merge(args,(;sweeps=1)),c)
    emit(type="warmup",seconds=warm.time)
    warm = nothing
    GC.gc()
    result,records,ops = repeat_solve(H,psi,args,c)
    if result.compile_time > max(2.0,0.02*result.time)
        emit(type="warmup",seconds=result.time,compile_seconds=result.compile_time)
        result = nothing
        GC.gc()
        result,records,ops = repeat_solve(H,psi,args,c)
    end
    nupdates = 2*c.nsites-3
    length(records) == args.sweeps || error("incomplete sweep records")
    length(ops) == nupdates*args.sweeps || error("unexpected local work count")
    for (i,r) in enumerate(records)
        emit(;type="sweep",r...,matvec_calls=sum(view(ops,(i-1)*nupdates+1:i*nupdates)),
             local_updates=nupdates,extra_local_residual_matvec_calls=nupdates)
    end
    final,envs,_ = result.value
    dims,full = actual_dims(final)
    emit(type="summary",package="MPSKit",sweeps=args.sweeps,seconds=result.time,
         gc_seconds=result.gctime,compile_seconds=result.compile_time,energy=real(expectation_value(final,H,envs)),
         max_states=maximum(dims),center_states=dims[center],full_bonds=count(==(args.cap),dims),
         center_full_dimension=full[center],max_full_dimension=maximum(full),
         matvec_calls=sum(ops),local_updates=length(ops),extra_local_residual_matvec_calls=length(ops))
end

repeat_main()
