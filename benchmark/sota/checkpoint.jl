# Native MPS exchange format, with one column-major FP64 matrix per symmetry block.
using Logging

struct WorkLogger{L} <: AbstractLogger
    parent::L
    operations::Vector{Int}
end
Logging.min_enabled_level(l::WorkLogger) = min(Logging.Info, Logging.min_enabled_level(l.parent))
Logging.shouldlog(l::WorkLogger, level, mod, group, id) =
    (mod isa Module && nameof(mod) == :KrylovKit) || Logging.shouldlog(l.parent, level, mod, group, id)
Logging.catch_exceptions(::WorkLogger) = false
function Logging.handle_message(l::WorkLogger, level, message, mod, group, id, file, line; kwargs...)
    if mod isa Module && nameof(mod) == :KrylovKit
        matched = match(r"number of operations = (\d+)", string(message))
        if matched !== nothing
            push!(l.operations, parse(Int,matched.captures[1]))
            return
        end
    end
    Logging.handle_message(l.parent, level, message, mod, group, id, file, line; kwargs...)
end

function timed_solve(f)
    logger = WorkLogger(Logging.current_logger(), Int[])
    result = @timed Logging.with_logger(f, logger)
    result, sum(logger.operations), length(logger.operations)
end

function load_checkpoint(path)
    open(path, "r") do io
        read(io, UInt64) == 0x3153504d464941 || error("invalid MPS magic")
        version = Int(read(io, UInt32))
        version in 1:4 || error("invalid MPS version")
        nsites, particles, twospin = ntuple(_ -> Int(read(io, Int32)), 3)
        bonds = [[ntuple(_ -> Int(read(io, Int32)), 3) for _ in 1:read(io, Int32)] for _ in 1:nsites+1]
        tensors = [map(1:read(io, Int32)) do _
            p, l, r = ntuple(_ -> Int(read(io, Int32)) + 1, 3)
            m, n = bonds[i][l][3], bonds[i+1][r][3]
            (p, l, r, read!(io, Matrix{Float64}(undef, m, n)))
        end for i in 1:nsites]
        eof(io) || error("trailing MPS data")
        (; version, nsites, particles, twospin, bonds, tensors,
           electron = version in (1, 3), reduced = version in (3, 4),
           sector = ("chargesz", "spinsz", "chargesu2", "spinsu2")[version])
    end
end

function lattice_edges(length, width)
    nearest = Set{Tuple{Int,Int}}()
    diagonal = Tuple{Int,Int}[]
    for x in 0:length-1, y in 0:width-1
        i = x * width + y + 1
        if x + 1 < length
            push!(nearest, (i, i + width))
            for dy in (-1, 1)
                push!(diagonal, (i, (x + 1) * width + mod(y + dy, width) + 1))
            end
        end
        j = x * width + mod(y + 1, width) + 1
        i == j || push!(nearest, minmax(i, j))
    end
    sort!(collect(nearest)), diagonal
end

# Positional arguments shared by both external Julia drivers.
function benchmark_args()
    length(ARGS) >= 2 || error("usage: DRIVER CHECKPOINT CAP [SWEEPS [LENGTH [WIDTH [KRYLOV [BLAS_THREADS]]]]]")
    defaults = [1, 8, 4, 5, 1]
    for i in 3:length(ARGS)
        defaults[i-2] = parse(Int, ARGS[i])
    end
    (; checkpoint=ARGS[1], cap=parse(Int, ARGS[2]), sweeps=defaults[1],
       length=defaults[2], width=defaults[3], krylov=defaults[4], blas_threads=defaults[5])
end
