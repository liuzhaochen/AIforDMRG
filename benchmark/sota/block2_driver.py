#!/usr/bin/env python3
"""Fixed-work two-site DMRG comparison using the public Block2 API."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from pyblock2.algebra.core import MPS, SubTensor, Tensor
from pyblock2.algebra.io import MPSTools
from pyblock2.driver.core import DMRGDriver, SymmetryTypes as ST

from checkpoint import lattice_edges, load_checkpoint


def emit(**data):
    print(json.dumps(data), flush=True)


def construct_driver(checkpoint, args):
    mode = {"chargesz": ST.SZ, "chargesu2": ST.SU2, "spinsz": ST.SGB, "spinsu2": ST.SU2}[checkpoint.sector]
    driver = DMRGDriver(scratch=args.scratch, symm_type=mode, n_threads=args.threads,
                        n_mkl_threads=args.blas_threads, stack_mem=args.stack_gib << 30,
                        fp_codec_cutoff=0.0, compressed_mps_storage=False)
    n = checkpoint.length
    Q = driver.bw.SX
    if checkpoint.electron:
        driver.initialize_system(n_sites=n, n_elec=checkpoint.particles, spin=checkpoint.two_spin)
    elif checkpoint.reduced:
        driver.initialize_system(n_sites=n, n_elec=n, spin=checkpoint.two_spin, heis_twos=1)
    else:
        driver.initialize_system(n_sites=n, target=Q(checkpoint.two_spin, 0), vacuum=Q(0, 0), heis_twos=1)
    nearest, diagonal = lattice_edges(args.length, args.width)
    b = driver.expr_builder()
    directed = np.asarray([(i, j) for edge in nearest for i, j in (edge, edge[::-1])], dtype=np.int32).ravel()
    if checkpoint.electron:
        onsite = np.repeat(np.arange(n, dtype=np.int32), 4)
        if checkpoint.reduced:
            b.add_term("(C+D)0", directed, -np.sqrt(2.0))
            b.add_term("((C+(C+D)0)1+D)0", onsite, 8.0)
        else:
            b.add_term("CD", directed, -1.0)
            b.add_term("cd", directed, -1.0)
            b.add_term("cdCD", onsite, 8.0)
        expression = b.finalize()
    else:
        edges = nearest + diagonal
        weights = np.asarray([1.0] * len(nearest) + [0.4] * len(diagonal))
        pairs = np.asarray(edges, dtype=np.int32).ravel()
        if checkpoint.reduced:
            b.add_term("(T+T)0", pairs, -np.sqrt(3.0) / 2 * weights)
            expression = b.finalize(adjust_order=False)
        else:
            b.add_term("PM", pairs, weights / 2)
            b.add_term("MP", pairs, weights / 2)
            b.add_term("ZZ", pairs, weights)
            expression = b.finalize()
    mpo = driver.get_mpo(expression, iprint=0)
    return driver, mpo


def import_mps(driver, checkpoint):
    Q = driver.bw.SX
    if checkpoint.electron:
        physical = [(0, 0), (1, 1), (2, 0)] if checkpoint.reduced else [(0, 0), (1, 1), (1, -1), (2, 0)]
        charges = [Q(n, z, 0) for n, z in physical]
        bond = lambda i, n, z: Q(n, z, 0)
    elif checkpoint.reduced:
        charges = [Q(1, 1, 0)]
        bond = lambda i, n, z: Q(i, z, 0)
    else:
        charges = [Q(1, 0), Q(-1, 0)]
        bond = lambda i, n, z: Q(z, 0)
    qlabels = [[bond(i, n, z) for n, z, _ in b] for i, b in enumerate(checkpoint.bonds)]
    tensors = []
    for i, blocks in enumerate(checkpoint.tensors):
        subs = []
        for p, l, r, data in blocks:
            tags = (qlabels[i][l], charges[p], qlabels[i + 1][r])
            array = np.ascontiguousarray(data.reshape(data.shape[0], 1, data.shape[1]))
            if i == 0:
                tags, array = tags[1:], array[0]
            elif i == checkpoint.length - 1:
                tags, array = tags[:-1], array[:, :, 0]
            subs.append(SubTensor(q_labels=tags, reduced=array))
        tensors.append(Tensor(blocks=subs))
    basis = [Counter({q: 1 for q in charges}) for _ in tensors]
    ket = MPSTools.to_block2(MPS(tensors=tensors), basis, center=0, tag="BENCH", left_vacuum=driver.vacuum)
    return ket


def actual_dimensions(driver, ket, reduced):
    # Read the saved bond spaces on the canonical side of the center.
    info = ket.info
    info.load_mutable()
    active, full = [], []
    for i in range(1, ket.n_sites):
        space = info.left_dims[i] if i <= ket.center else info.right_dims[i]
        active.append(int(space.n_states_total))
        full.append(sum((int(space.quanta[j].twos) + 1) * int(space.n_states[j])
                        for j in range(space.n)) if reduced else active[-1])
    return active, full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--krylov", type=int, default=5)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--stack-gib", type=int, default=16)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--dav-type", choices=("NoPrecond", "Normal", "DavidsonPrecond"), default="NoPrecond")
    parser.add_argument("--decomp-type", choices=("DensityMatrix", "SVD", "PureSVD"), default="DensityMatrix")
    parser.add_argument("--cutoff", type=float, default=0.0)
    parser.add_argument("--print-level", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint.length != args.length * args.width:
        raise ValueError("checkpoint and cylinder use different lengths")
    Path(args.scratch).mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    driver, mpo = construct_driver(checkpoint, args)
    ket = import_mps(driver, checkpoint)
    dims, full = actual_dimensions(driver, ket, checkpoint.reduced)
    identity = driver.get_identity_mpo()
    norm = float(driver.expectation(ket, identity, ket))
    initial_energy = float(driver.expectation(ket, mpo, ket))/norm
    driver.adjust_mps(ket, dot=2)
    emit(type="input", package="block2", sector=checkpoint.sector, cap=args.cap,
         cap_unit="multiplets" if checkpoint.reduced else "states", initial_energy=initial_energy, initial_norm=norm,
         initial_max_states=max(dims), initial_center_states=dims[checkpoint.length // 2 - 1],
         initial_center_full_dimension=full[checkpoint.length // 2 - 1],
         initial_max_full_dimension=max(full), initial_full_bonds=dims.count(args.cap),
         setup_seconds=time.perf_counter()-start, threads=args.threads, blas_threads=args.blas_threads,
         davidson_type=args.dav_type, decomposition=args.decomp_type, cutoff=args.cutoff)
    if args.check_only:
        driver.finalize()
        return
    if max(dims) != args.cap or dims[checkpoint.length // 2 - 1] != args.cap:
        raise ValueError("imported MPS does not have requested central and maximum cap")
    half_times = []
    def callback(event, value):
        if event == "DMRG::sweep.end":
            half_times.append(time.perf_counter())
    driver.set_callback(callback)
    start = time.perf_counter()
    energy = driver.dmrg(mpo, ket, n_sweeps=2*args.sweeps, bond_dims=[args.cap],
                         noises=[0.0], thrds=[args.tol**2], tol=0.0, cutoff=args.cutoff,
                         dav_max_iter=args.krylov, dav_def_max_size=args.krylov,
                         dav_type=args.dav_type,
                         noise_type="Nothing", decomp_type=args.decomp_type, iprint=args.print_level,
                         store_wfn_spectra=False)
    wall = time.perf_counter()-start
    dims, full = actual_dimensions(driver, ket, checkpoint.reduced)
    final_energy = float(driver.expectation(ket, mpo, ket))
    if max(dims) != args.cap:
        raise ValueError(f"final maximum bond dimension {max(dims)} differs from cap {args.cap}")
    emit(type="summary", package="block2", seconds=wall, sweeps=args.sweeps,
         half_sweep_ends=[t-start for t in half_times], local_energy=float(energy), energy=final_energy,
         max_states=max(dims), center_states=dims[checkpoint.length // 2 - 1],
         full_bonds=dims.count(args.cap), center_full_dimension=full[checkpoint.length // 2 - 1],
         max_full_dimension=max(full), cap_unit="multiplets" if checkpoint.reduced else "states")
    driver.finalize()


if __name__ == "__main__":
    main()
