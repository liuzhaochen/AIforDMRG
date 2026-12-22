#!/usr/bin/env python3
"""Run hardware calibration inside an existing single-node CPU allocation."""

import argparse
import ctypes.util
import itertools
import json
import os
from pathlib import Path
import socket
import subprocess


def topology():
    groups = {}
    cores = set()
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        core = tuple((path / "topology" / key).read_text().strip()
                     for key in ("physical_package_id", "core_id"))
        if core in cores:
            continue
        cores.add(core)
        nodes = sorted(path.glob("node[0-9]*"))
        node = int(nodes[0].name[4:]) if nodes else 0
        l3 = next((cache / "shared_cpu_list").read_text().strip()
                  for cache in path.glob("cache/index*")
                  if (cache / "level").read_text().strip() == "3")
        groups.setdefault((node, l3), []).append(cpu)
    return list(groups.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibrate", type=Path)
    parser.add_argument("blas_calibrate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("all", "scale", "blas", "shapes", "decomp"), default="all")
    parser.add_argument("--threads", type=int, nargs="+", help="Limit measurements to these physical-core counts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups = topology()
    close = list(itertools.chain.from_iterable(groups))
    spread = [cpu for row in itertools.zip_longest(*groups) for cpu in row if cpu is not None]
    maximum = len(close)
    if args.threads and any(n < 1 or n > maximum for n in args.threads):
        parser.error("requested core count exceeds the allocated physical cores")
    counts = sorted(set([n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n <= maximum] + [maximum]))
    libraries = {"mkl-gnu": str(Path(os.environ["MKLROOT"]) / "lib/libmkl_rt.so")}
    for name in ("openblas", "blis"):
        library = ctypes.util.find_library(name)
        if library:
            libraries[name] = library
    metadata = {"host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"),
                "numa_l3_groups": groups, "allowed_cpus": sorted(os.sched_getaffinity(0)),
                "libraries": libraries, "phase": args.phase, "requested_threads": args.threads}
    phase = args.phase
    (args.output / f"{phase}-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = (args.output / f"{phase}.jsonl").open("w", buffering=1)
    log = (args.output / f"{phase}.log").open("w", buffering=1)
    failures = []

    def run(program, arguments, threads, layout="close", backend="mkl-intel", blas_threads=None):
        cpus = sorted((close if layout == "close" else spread)[:threads])
        mask = ",".join(map(str, cpus))
        env = os.environ.copy()
        inner = threads if blas_threads is None else blas_threads
        # A pthread BLAS can discover only the master thread's affinity if an
        # earlier OpenMP first-touch team pinned it to one core. Keep the
        # allocation-wide taskset mask for stand-alone multithreaded BLAS.
        bind = "false" if backend != "mkl-intel" and arguments[1] == "dense" else "close"
        env.update(OMP_NUM_THREADS=str(threads), OMP_PLACES="cores", OMP_PROC_BIND=bind,
                   OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", KMP_BLOCKTIME="0",
                   MKL_NUM_THREADS=str(inner), OPENBLAS_NUM_THREADS=str(inner), BLIS_NUM_THREADS=str(inner),
                   MKL_THREADING_LAYER="INTEL" if backend == "mkl-intel" else "GNU",
                   MKL_INTERFACE_LAYER="LP64", OPENBLAS_MAIN_FREE="1")
        command = ["taskset", "-c", mask, str(program.resolve()), *map(str, arguments)]
        log.write(json.dumps({"command": command, "backend": backend, "layout": layout, "inner": inner}) + "\n")
        try:
            process = subprocess.run(command, env=env, text=True, capture_output=True, timeout=180)
            log.write(process.stdout + process.stderr)
            if process.returncode:
                raise RuntimeError(f"exit status {process.returncode}")
            records = [json.loads(line) for line in process.stdout.splitlines() if line.startswith("{")]
            if not records:
                raise RuntimeError("no JSON records")
            for record in records:
                record.update(backend=backend, layout=layout, cpus=cpus, requested_blas_threads=inner, omp_proc_bind=bind)
                results.write(json.dumps(record) + "\n")
                if record.get("info", 0) != 0:
                    raise RuntimeError(f"LAPACK info {record['info']}")
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            failure = {"command": command, "backend": backend, "layout": layout, "error": str(exc)}
            failures.append(failure)
            log.write(json.dumps(failure) + "\n")

    def layouts(threads):
        return ("close", "spread") if set(close[:threads]) != set(spread[:threads]) else ("close",)

    if phase in ("all", "scale"):
        print(f"Scaling calibration on {maximum} physical cores", flush=True)
        for threads in args.threads or counts:
            for layout in layouts(threads):
                run(args.calibrate, ("dense", threads, 4096), threads, layout)
                run(args.calibrate, ("triad", threads, 64*1024*1024), threads, layout)
                if threads >= 16:
                    run(args.calibrate, ("dense", threads, 8192), threads, layout)
            print(f"  {threads} cores measured", flush=True)
    if phase in ("all", "scale", "blas"):
        print("BLAS library dense GEMM calibration", flush=True)
        for threads in args.threads or sorted(set([n for n in (1, 8, 16, 32, 64, 128) if n <= maximum] + [maximum])):
            n = 2048 if threads == 1 else 8192
            for backend, library in libraries.items():
                run(args.blas_calibrate, (library, "dense", n, n, n, threads, 1, 3), threads, backend=backend)
        if maximum >= 64 and (not args.threads or maximum in args.threads):
            for backend, library in libraries.items():
                run(args.blas_calibrate, (library, "dense", 12288, 12288, 12288, maximum, 1, 3), maximum, backend=backend)

    if phase in ("all", "shapes"):
        print("Symmetry block GEMM calibration", flush=True)
        shapes = [(9, 8, 9), (16, 16, 16), (32, 64, 48), (99, 117, 117),
                  (264, 434, 416), (384, 434, 416)]
        shape_counts = sorted(set([n for n in (1, 8, 16, 64, 128) if n <= maximum] + [maximum]))
        for threads in args.threads or shape_counts:
            for m, n, k in shapes:
                reps = max(3, min(20000, 300_000_000 // (2*m*n*k)))
                run(args.calibrate, ("shape", m, n, k, threads, reps), threads, blas_threads=1)
                for backend, library in libraries.items():
                    run(args.blas_calibrate, (library, "batch", m, n, k, threads, reps, 5), threads,
                        backend=backend, blas_threads=1)
            print(f"  {threads} cores measured", flush=True)

    if phase in ("all", "decomp"):
        print("SVD/EVD calibration", flush=True)
        for threads in args.threads or (n for n in (1, 2, 4, 8, 16, 32) if n <= maximum):
            for n, keep in ((558, 167), (1523, 512), (1856, 558)):
                for mode in ("evd", "dc-tail"):
                    run(args.calibrate, ("evd", n, keep, threads, mode), threads)
            for m, n, keep in ((1837, 558, 502), (1576, 464, 418)):
                run(args.calibrate, ("svd", m, n, keep, threads), threads)
            print(f"  {threads} cores measured", flush=True)

    (args.output / f"{phase}-failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    results.close()
    log.close()
    print(f"Calibration finished with {len(failures)} failed commands", flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
