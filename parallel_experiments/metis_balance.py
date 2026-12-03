"""Compare METIS settings on the cluster-contracted md-graph (serial, no MPI ranks).

Run: python metis_balance.py [cell_size] [nparts]

For each setting, prints the load per rank (md cells), the imbalance
max(load) / (total / nparts), and the number of cut faces (md-graph edges between
ranks), and whether each part is connected.

"""

import sys

import numpy as np
import scipy.sparse as sps
from scipy.sparse.csgraph import connected_components

import mdg_distribute as md

cell_size = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
nparts = int(sys.argv[2]) if len(sys.argv) > 2 else 4

model = md.MyModel(params={
    "grid_type": "simplex",
    "meshing_arguments": {"cell_size": cell_size},
    "gmsh_file_name": "gmsh_metis_balance",
    "fracture_extent": (0.0, 1.0),
})
model.set_materials()
model.set_geometry()
mdg = model.mdg
grids, offsets = md.md_cell_offsets(mdg)
face_adj = md.subdomain_adjacency(mdg, grids, offsets, via="faces").tocoo()
n = offsets[-1]
print(f"cell_size {cell_size}, {nparts} parts, {n} md cells, ideal {n / nparts:.0f}")

settings = [
    ("recursive (default for nparts<=8)", dict(recursive=True)),
    ("k-way", dict(recursive=False)),
    ("k-way, ufactor 10 (1%)", dict(recursive=False, ufactor=10)),
    ("k-way, ufactor 50 (5%)", dict(recursive=False, ufactor=50)),
    ("recursive, ufactor 10", dict(recursive=True, ufactor=10)),
]
for label, kw in settings:
    for seed in range(3):
        part = md.partition_mdg(mdg, nparts, strategy="cluster", halo=1, seed=seed, **kw)
        load = np.bincount(part.owner, minlength=nparts)
        cut = int(np.sum(part.owner[face_adj.row] != part.owner[face_adj.col]) // 2)
        ncomp = []
        for r in range(nparts):
            idx = np.flatnonzero(part.owner == r)
            sub = (face_adj.tocsr()[idx][:, idx]
                   + md.coupling_adjacency(mdg, grids, offsets)[idx][:, idx])
            ncomp.append(connected_components(sps.csr_matrix(sub), directed=False)[0])
        print(f"{label:36s} seed {seed}: load {load.tolist()} "
              f"imbalance {load.max() / (n / nparts):.2f} cut {cut} "
              f"pieces per rank {ncomp}", flush=True)
