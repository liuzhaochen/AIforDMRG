"""Read the native FP64 MPS exchange format without densifying its sectors."""

from dataclasses import dataclass
import struct

import numpy as np


@dataclass
class Checkpoint:
    sector: str
    length: int
    particles: int
    two_spin: int
    bonds: list
    tensors: list

    @property
    def reduced(self):
        return self.sector in ("chargesu2", "spinsu2")

    @property
    def electron(self):
        return self.sector in ("chargesz", "chargesu2")

    def dimensions(self, full=False):
        return [sum(d * (z + 1 if full and self.reduced else 1) for _, z, d in bond)
                for bond in self.bonds]


def load_checkpoint(path):
    with open(path, "rb") as stream:
        magic, version, length, particles, two_spin = struct.unpack("<QIiii", stream.read(24))
        if magic != 0x3153504D464941 or version not in (1, 2, 3, 4):
            raise ValueError("unsupported native MPS format")
        sector = {1: "chargesz", 2: "spinsz", 3: "chargesu2", 4: "spinsu2"}[version]
        def integer():
            return struct.unpack("<i", stream.read(4))[0]
        bonds = [[struct.unpack("<iii", stream.read(12)) for _ in range(integer())]
                 for _ in range(length + 1)]
        tensors = []
        for i in range(length):
            blocks = []
            for _ in range(integer()):
                p, l, r = struct.unpack("<iii", stream.read(12))
                m, n = bonds[i][l][2], bonds[i + 1][r][2]
                data = np.fromfile(stream, dtype="<f8", count=m * n).reshape((m, n), order="F")
                blocks.append((p, l, r, data))
            tensors.append(blocks)
        if stream.read(1):
            raise ValueError("trailing MPS data")
    return Checkpoint(sector, length, particles, two_spin, bonds, tensors)


def lattice_edges(length, width):
    """Native cylinder ordering, open x, periodic y."""
    nearest = set()
    diagonal = []
    for x in range(length):
        for y in range(width):
            i = x * width + y
            if x + 1 < length:
                nearest.add((i, i + width))
                for dy in (-1, 1):
                    diagonal.append((i, (x + 1) * width + (y + dy) % width))
            j = x * width + (y + 1) % width
            if i != j:
                nearest.add(tuple(sorted((i, j))))
    return sorted(nearest), diagonal
