"""Prototype: build the global mdg on rank 0, partition it, distribute, build local mdgs.

Run with, e.g.::

    mpiexec -n 2 python mdg_distribute.py --cell-size 0.1 --fractures full \
        --strategy cluster

``--strategy coupling`` (default) merges only coupled cells; ``--strategy cluster``
keeps every connected fracture cluster, with its side cells, on a single rank.
``--fractures full`` makes the two fractures cross the whole domain.

Algorithm:

1. Rank 0 runs the model's ``set_geometry`` and gets the global mdg. Everything that
   ``set_geometry`` does to the grids (splitting, interfaces, moving cell centers) is
   done once, globally.
2. Rank 0 partitions the mdg (:func:`partition_mdg`). The partition is computed on the
   contracted md-graph: every mortar cell, its 2D side cells and its fracture cell (and
   the 0D cell with all its coupled cells) form one super-vertex, so a partition never
   cuts along/through a fracture, only across it. With strategy ``cluster``, fracture
   cells connected through fracture faces are merged as well, so each fracture cluster
   with all its mortar cells and 2D side cells is one super-vertex and lies on a single
   rank; METIS adds 2D cells around it for balance.
3. Rank 0 adds a ghost layer for each rank (:func:`local_md_cells`) and slices the
   global mdg into one picklable payload per rank (:func:`slice_mdg`). Payloads contain
   only numpy and scipy arrays, no porepy objects.
4. The payloads are scattered. Rank 0 keeps its own payload and drops the global mdg.
5. Every rank, rank 0 included, builds its local mdg from its payload
   (:func:`build_local_mdg`) and checks it (:func:`check_local_mdg`).

Index conventions:

- md cell index: cells of all subdomains (in ``mdg.subdomains()`` order), then mortar
  cells of all interfaces (in ``mdg.interfaces()`` order), numbered consecutively.
- Local numbering of cells, faces and nodes is the *sorted* global numbering
  restricted to the local entities (a monotone map). This keeps every ordering that
  porepy relies on, e.g. original fracture faces before their duplicates, which decides
  the left/right side of the mortar grid in ``MortarGrid._init_projections``.

Prototype fields added to each local grid (subdomain and mortar):

- ``cell_l2g``: global cell index of each local cell.
- ``cell_owner``: rank owning each local cell; ghost cells are ``cell_owner != rank``.
- ``face_l2g``, ``node_l2g`` (subdomains only): global face and node index. Only used
  for checks here.
- Face tag ``partition_faces``: faces at the edge of the local part, i.e. faces whose
  neighbour cell exists globally but not locally. Such faces are *not* tagged as
  domain boundary, fracture or tip faces.

Ghost layer: one layer of cells sharing a grid node with an owned cell (what MPFA and
MPSA need), then closed over coupling groups so that every local mortar cell has its
side cells and fracture cell locally, and vice versa.

"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
import porepy as pp
import pymetis
import scipy.sparse as sps
from mpi4py import MPI
from porepy.applications.md_grids import fracture_sets
from porepy.applications.md_grids.model_geometries import (
    SquareDomainOrthogonalFractures,
)
from porepy.grids.mortar_grid import MortarSides
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------
class TwoFracGeometry(SquareDomainOrthogonalFractures):
    """Unit square with two fractures crossing at (0.5, 0.5).

    ``params["fracture_extent"]``: ``(0.2, 0.8)`` (default) keeps the tips off the
    boundary, ``(0.0, 1.0)`` makes the fractures touch the boundary.

    """

    def set_fractures(self) -> None:
        extent = np.array(self.params.get("fracture_extent", (0.2, 0.8)))
        self._fractures = fracture_sets.orthogonal_fractures_2d(
            self.domain_size, [extent, extent]
        )

    def set_wells(self) -> None:
        self._wells = []


class MyModel(TwoFracGeometry, pp.SinglePhaseFlow):
    pass


# ---------------------------------------------------------------------------------------
# md-graph and partitioning (rank 0)
# ---------------------------------------------------------------------------------------
@dataclass
class MdPartition:
    """Partition of the md cells of a mixed-dimensional grid."""

    grids: list
    """Subdomains, then interfaces, in global mdg order."""
    offsets: np.ndarray
    """Start of each grid's cells in the md cell numbering, ``len(grids) + 1``."""
    owner: np.ndarray
    """Owning rank of each md cell."""
    group: np.ndarray
    """Coupling group of each md cell (cells joined by mortar couplings). Ghost layers
    are closed over these groups."""
    super_vertex: np.ndarray
    """Vertex of the contracted md-graph given to METIS, per md cell. Equal to the
    coupling groups for strategy ``coupling``; whole fracture clusters for
    ``cluster``."""
    node_adjacency: sps.csr_matrix
    """md cells sharing a grid node, within one subdomain. Used for the ghost layer."""


def md_cell_offsets(mdg: pp.MixedDimensionalGrid) -> tuple[list, np.ndarray]:
    """Grids in md cell order and the offset of each grid's cells."""
    grids = list(mdg.subdomains()) + list(mdg.interfaces())
    offsets = np.r_[0, np.cumsum([g.num_cells for g in grids])].astype(int)
    return grids, offsets


def _symmetric(rows: list, cols: list, n: int) -> sps.csr_matrix:
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=int)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=int)
    a = sps.csr_matrix((np.ones(2 * r.size), (np.r_[r, c], np.r_[c, r])), shape=(n, n))
    a.data[:] = 1  # duplicates were summed; this is an adjacency, not a count
    return a


def subdomain_adjacency(mdg, grids, offsets, via: str) -> sps.csr_matrix:
    """md cells of the same subdomain sharing a face (``via="faces"``) or a node."""
    rows, cols = [], []
    for i, sd in enumerate(grids):
        if not isinstance(sd, pp.Grid) or sd.dim == 0:
            continue  # mortar grids and 0D grids have no internal connections
        inc = abs(sd.cell_faces) if via == "faces" else sd.cell_nodes()
        a = (inc.T @ inc).tocoo()
        keep = a.row < a.col
        rows.append(a.row[keep] + offsets[i])
        cols.append(a.col[keep] + offsets[i])
    return _symmetric(rows, cols, offsets[-1])


def coupling_adjacency(mdg, grids, offsets) -> sps.csr_matrix:
    """Edges primary cell - mortar cell - secondary cell, for all interfaces."""
    index = {g: i for i, g in enumerate(grids)}
    rows, cols = [], []
    for intf in mdg.interfaces():
        sd_p, sd_s = mdg.interface_to_subdomain_pair(intf)
        to_primary = intf.primary_to_mortar_int()
        if intf.codim < 2:  # mortar -> primary faces -> primary cells
            to_primary = to_primary @ abs(sd_p.cell_faces)
        to_primary = to_primary.tocsr()
        to_secondary = intf.secondary_to_mortar_int().tocsr()
        for m2c in (to_primary, to_secondary):
            assert np.all(np.diff(m2c.indptr) == 1), "mortar cell must couple one cell"
        m = np.arange(intf.num_cells) + offsets[index[intf]]
        rows += [m, m]
        cols += [
            to_primary.indices + offsets[index[sd_p]],
            to_secondary.indices + offsets[index[sd_s]],
        ]
    return _symmetric(rows, cols, offsets[-1])


def partition_mdg(
    mdg: pp.MixedDimensionalGrid,
    nparts: int,
    strategy: str = "coupling",
    halo: int = 1,
    seed: int = 0,
    recursive: bool | None = None,
    ufactor: int | None = None,
) -> MdPartition:
    """Partition the md cells of ``mdg`` into ``nparts`` parts with METIS.

    Coupled cells (mortar cell, its primary and secondary cells; transitively, so a 0D
    cell takes all its coupled fracture cells and their side cells) are contracted into
    one super-vertex, weighted by its number of md cells. Edge weights count the
    cell-cell face connections between super-vertices. Hence METIS cannot cut
    along/through a fracture; it can only produce imbalance.

    With ``strategy="cluster"``, fracture cells sharing a face (in any subdomain of
    dimension below the maximum) are merged too, so a connected fracture cluster with
    all its mortar cells and 2D side cells becomes one super-vertex. Then ``halo``
    times, the cells sharing a grid node with a cluster are merged into it. With
    ``halo >= n_layers`` of :func:`local_md_cells`, no other rank needs ghost cells
    from a cluster's fractures, mortars or side cells.

    Raises:
        ValueError: If a part is empty.

    """
    grids, offsets = md_cell_offsets(mdg)
    n = offsets[-1]
    face_adj = subdomain_adjacency(mdg, grids, offsets, via="faces")
    coupling = coupling_adjacency(mdg, grids, offsets)

    node_adj = subdomain_adjacency(mdg, grids, offsets, via="nodes")
    _, group = connected_components(coupling, directed=False)
    if strategy == "coupling":
        merge = coupling
    elif strategy == "cluster":
        # Add face connections inside fractures and intersections.
        is_lower = np.zeros(n)
        for i, g in enumerate(grids):
            if isinstance(g, pp.Grid) and g.dim < mdg.dim_max():
                is_lower[offsets[i] : offsets[i + 1]] = 1
        lower = sps.diags(is_lower)
        merge = (coupling + lower @ face_adj @ lower).tocsr()
        # Halo: merge cells sharing a grid node with a cluster, ``halo`` times.
        for _ in range(halo):
            _, sv = connected_components(merge, directed=False)
            in_cluster = np.isin(sv, np.unique(sv[is_lower > 0])).astype(float)
            merge = (merge + sps.diags(in_cluster) @ node_adj).tocsr()
    else:
        raise ValueError(f"Unknown strategy {strategy}")
    ngroups, super_vertex = connected_components(merge, directed=False)
    to_group = sps.csr_matrix(
        (np.ones(n), (np.arange(n), super_vertex)), shape=(n, ngroups)
    )
    contracted = (to_group.T @ face_adj @ to_group).tocsr()
    contracted.setdiag(0)
    contracted.eliminate_zeros()
    contracted.sort_indices()
    vweights = np.bincount(super_vertex, minlength=ngroups)

    if vweights.max() > n / nparts:
        print(
            f"WARNING: largest super-vertex has {vweights.max()} md cells, more than "
            f"the ideal part size {n / nparts:.1f}; expect imbalance.",
            flush=True,
        )
    if nparts == 1:
        membership = np.zeros(ngroups, dtype=int)
    else:
        _, membership = pymetis.part_graph(
            nparts,
            adjacency=pymetis.CSRAdjacency(
                adj_starts=contracted.indptr, adjacent=contracted.indices
            ),
            vweights=vweights.tolist(),
            eweights=contracted.data.astype(int).tolist(),
            recursive=recursive,
            options=pymetis.Options(
                seed=seed, **({} if ufactor is None else {"ufactor": ufactor})
            ),
        )
        membership = np.asarray(membership)
    owner = membership[super_vertex]
    # METIS numbers parts arbitrarily. Renumber by decreasing number of
    # lower-dimensional cells (subdomains and mortars), so fractures go to rank 0.
    is_fine = np.ones(n, dtype=bool)
    for i, g in enumerate(grids):
        if isinstance(g, pp.Grid) and g.dim == mdg.dim_max():
            is_fine[offsets[i] : offsets[i + 1]] = False
    n_lower = np.bincount(owner[is_fine], minlength=nparts)
    order = np.lexsort((np.arange(nparts), -n_lower))  # stable: ties keep METIS order
    owner = np.argsort(order)[owner]

    empty = sorted(set(range(nparts)) - set(owner.tolist()))
    if empty:
        raise ValueError(f"METIS left parts {empty} empty.")
    # The rule: merged cells (coupled cells; clusters) are never on different ranks.
    c = merge.tocoo()
    assert np.all(owner[c.row] == owner[c.col])

    return MdPartition(grids, offsets, owner, group, super_vertex, node_adj)


def local_md_cells(part: MdPartition, rank: int, n_layers: int = 1) -> np.ndarray:
    """Mask of md cells present on ``rank``: owned cells plus ``n_layers`` ghost layers.

    One layer = cells sharing a grid node with a present cell, closed over coupling
    groups. Not over the partition's super-vertices: with strategy ``cluster`` that
    would pull a whole fracture cluster in as ghosts.

    """
    local = part.owner == rank
    for _ in range(n_layers):
        local = local | (part.node_adjacency @ local.astype(int) > 0)
        local = np.isin(part.group, np.unique(part.group[local]))
    return local


# ---------------------------------------------------------------------------------------
# Slicing the global mdg into per-rank payloads (rank 0)
# ---------------------------------------------------------------------------------------
def _renumber_rows(mat: sps.csc_matrix, rows: np.ndarray) -> sps.csc_matrix:
    """Restrict a csc matrix's row indices to the sorted ``rows`` (monotone map)."""
    return sps.csc_matrix(
        (mat.data, np.searchsorted(rows, mat.indices), mat.indptr),
        shape=(rows.size, mat.shape[1]),
    )


def slice_subdomain(sd: pp.Grid, cells: np.ndarray, owner: np.ndarray) -> dict:
    """Payload of a subdomain restricted to the sorted global ``cells``."""
    cf = sd.cell_faces.tocsc()[:, cells]
    faces = np.unique(cf.indices)
    fn = sd.face_nodes.tocsc()[:, faces]
    nodes = np.unique(fn.indices)
    cf = _renumber_rows(cf, faces)
    fn = _renumber_rows(fn, nodes)

    tags = {}
    for key, val in sd.tags.items():
        # Standard tags end with _faces/_nodes; split_fractures adds node_is_* tags.
        if key.endswith("_faces") or key.startswith("face_"):
            tags[key] = np.asarray(val)[faces]
        elif key.endswith("_nodes") or key.startswith("node_"):
            tags[key] = np.asarray(val)[nodes]
        else:
            raise NotImplementedError(f"Unknown tag type: {key}")
    n_global = np.diff(abs(sd.cell_faces).tocsr().indptr)[faces]
    n_local = np.diff(abs(cf).tocsr().indptr)
    tags["partition_faces"] = n_local < n_global

    return {
        "dim": sd.dim,
        "name": sd.name,
        "history": list(sd.history),
        "frac_num": sd.frac_num,
        "well_num": sd.well_num,
        "nodes": sd.nodes[:, nodes],
        "face_nodes": fn,
        "cell_faces": cf,
        "tags": tags,
        "cell_centers": sd.cell_centers[:, cells],
        "cell_volumes": sd.cell_volumes[cells],
        "face_centers": sd.face_centers[:, faces],
        "face_normals": sd.face_normals[:, faces],
        "face_areas": sd.face_areas[faces],
        "cell_l2g": cells,
        "face_l2g": faces,
        "node_l2g": nodes,
        "cell_owner": owner,
    }


def slice_interface(
    mdg, intf: pp.MortarGrid, cells: np.ndarray, owner: np.ndarray, sds: list, pay: list
) -> dict:
    """Payload of an interface restricted to the sorted global mortar ``cells``."""
    sd_p, sd_s = mdg.interface_to_subdomain_pair(intf)
    i_p, i_s = sds.index(sd_p), sds.index(sd_s)
    prim_key = "cell_l2g" if intf.codim == 2 else "face_l2g"
    prim_l2g, sec_l2g = pay[i_p][prim_key], pay[i_s]["cell_l2g"]

    # face_cells: secondary cells x primary faces (cells for codim 2).
    face_cells = mdg.interface_data(intf)["face_cells"].tocsr()[sec_l2g]
    local_fc = face_cells.tocsc()[:, prim_l2g]
    if local_fc.nnz != face_cells.nnz:
        raise ValueError("A local fracture cell lacks a local primary face.")

    # Global primary face / secondary cell of each local mortar cell, for checking.
    to_p = intf.primary_to_mortar_int().tocsr()[cells]
    to_s = intf.secondary_to_mortar_int().tocsr()[cells]
    if not np.all(np.isin(to_s.indices, sec_l2g)) or local_fc.nnz != cells.size:
        raise ValueError("Local mortar cells and local fracture cells do not match.")

    name = [s for s in intf.name if s != "mortar_grid"]
    return {
        "dim": intf.dim,
        "codim": intf.codim,
        "name": name,
        "num_sides": intf.num_sides(),
        "primary": i_p,
        "secondary": i_s,
        "face_cells": type(mdg.interface_data(intf)["face_cells"])(local_fc),
        "cell_l2g": cells,
        "cell_owner": owner,
        "expect_primary_l2g": to_p.indices,
        "expect_secondary_l2g": to_s.indices,
    }


def slice_mdg(mdg, part: MdPartition, rank: int, n_layers: int = 1) -> dict:
    """Picklable payload (numpy/scipy only) of the local part of ``rank``."""
    local = local_md_cells(part, rank, n_layers)
    sds = list(mdg.subdomains())
    payload: dict = {"rank": rank, "subdomains": [], "interfaces": []}
    for i, g in enumerate(part.grids):
        sl = slice(part.offsets[i], part.offsets[i + 1])
        cells = np.flatnonzero(local[sl])
        owner = part.owner[sl][cells]
        if isinstance(g, pp.MortarGrid):
            payload["interfaces"].append(
                slice_interface(mdg, g, cells, owner, sds, payload["subdomains"])
            )
        else:
            payload["subdomains"].append(slice_subdomain(g, cells, owner))
    payload["global_num_cells"] = [g.num_cells for g in part.grids]
    return payload


# ---------------------------------------------------------------------------------------
# Local mdg (every rank)
# ---------------------------------------------------------------------------------------
GEOMETRY = [
    "cell_centers",
    "cell_volumes",
    "face_centers",
    "face_normals",
    "face_areas",
]


def build_local_mdg(payload: dict) -> pp.MixedDimensionalGrid:
    """Build the local mdg of one rank from its payload.

    Grids are created in global order, so their ids (and hence porepy's sorting of
    subdomains and interfaces) follow the global order. Tags are taken from the
    payload, never recomputed from topology.

    """
    subdomains = []
    for p in payload["subdomains"]:
        tags = {k: v.copy() for k, v in p["tags"].items()}
        if p["dim"] == 0:
            sd = pp.PointGrid(p["cell_centers"], name=p["name"])
            sd.tags = tags
            sd._check_tags()
        else:
            sd = pp.Grid(
                p["dim"],
                p["nodes"],
                p["face_nodes"],
                p["cell_faces"],
                p["name"],
                history=p["history"],
                external_tags=tags,
            )
        for key in GEOMETRY:
            setattr(sd, key, p[key])
        sd.frac_num, sd.well_num = p["frac_num"], p["well_num"]
        for key in ["cell_l2g", "face_l2g", "node_l2g", "cell_owner"]:
            setattr(sd, key, p[key])
        subdomains.append(sd)

    mdg = pp.MixedDimensionalGrid()
    mdg.add_subdomains(subdomains)

    for p in payload["interfaces"]:
        sd_p, sd_s = subdomains[p["primary"]], subdomains[p["secondary"]]
        sides = [MortarSides.LEFT_SIDE, MortarSides.RIGHT_SIDE][: p["num_sides"]]
        intf = pp.MortarGrid(
            p["dim"],
            {side: sd_s.copy() for side in sides},
            p["face_cells"],
            codim=p["codim"],
            name=p["name"],
        )
        intf.cell_l2g, intf.cell_owner = p["cell_l2g"], p["cell_owner"]
        mdg.add_interface(intf, (sd_p, sd_s), p["face_cells"])

    # The rest of what set_geometry does to an existing mdg.
    mdg.set_boundary_grid_projections()
    pp.set_local_coordinate_projections(mdg)
    return mdg


def check_local_mdg(mdg: pp.MixedDimensionalGrid, payload: dict) -> dict:
    """Consistency checks of a local mdg. Returns per-rank counts for the report."""
    rank = payload["rank"]
    sds, intfs = mdg.subdomains(), mdg.interfaces()
    # Same order as globally.
    assert [sd.name for sd in sds] == [p["name"] for p in payload["subdomains"]]
    assert [sd.frac_num for sd in sds] == [p["frac_num"] for p in payload["subdomains"]]
    assert len(intfs) == len(payload["interfaces"])

    stats: dict = {"subdomains": [], "interfaces": []}
    for sd in sds:
        owned = sd.cell_owner == rank
        part = sd.tags["partition_faces"]
        # No owned cell touches the edge of the local part: the ghost layer is enough
        # for face stencils (TPFA). For node stencils (MPFA/MPSA), no owned cell
        # touches a node of a partition face.
        cf = abs(sd.cell_faces).tocsc()
        assert not np.any(cf[part][:, owned].toarray()), "owned cell at partition face"
        if sd.dim > 0:
            part_nodes = np.unique(sd.face_nodes.tocsc()[:, part].indices)
            cn = sd.cell_nodes().tocsc()
            assert not np.any(cn[part_nodes][:, owned].toarray()), (
                "owned cell at edge node"
            )
        for key in ["domain_boundary_faces", "fracture_faces", "tip_faces"]:
            assert not np.any(sd.tags[key] & part), f"partition face tagged {key}"
        # Sliced geometry agrees with recomputed geometry (normals up to sign, since
        # split faces get their orientation from the parent grid).
        if sd.dim > 0 and sd.num_cells > 0:
            ref = sd.copy()
            ref.compute_geometry()
            assert np.allclose(ref.cell_volumes, sd.cell_volumes)
            assert np.allclose(ref.face_areas, sd.face_areas)
            assert np.allclose(ref.face_centers, sd.face_centers)
            cos = np.sum(ref.face_normals * sd.face_normals, axis=0) / (
                ref.face_areas * sd.face_areas
            )
            assert np.allclose(np.abs(cos), 1)
        # Cut faces: faces between an owned cell and a cell owned by another rank, i.e.
        # md-graph edges cut by the partition. Couplings are never cut (checked below).
        cf_r = abs(sd.cell_faces).tocsr()
        start = cf_r.indptr[:-1][np.diff(cf_r.indptr) == 2]
        c0, c1 = cf_r.indices[start], cf_r.indices[start + 1]
        n_cut = int(np.sum(owned[c0] != owned[c1]))
        stats["subdomains"].append(
            dict(
                dim=sd.dim,
                cells=sd.num_cells,
                owned=int(owned.sum()),
                cut_faces=n_cut,
                faces=sd.num_faces,
                partition_faces=int(part.sum()),
                boundary_cells=mdg.subdomain_to_boundary_grid(sd).num_cells
                if sd.dim > 0
                else 0,
            )
        )

    for intf, p in zip(intfs, payload["interfaces"]):
        sd_p, sd_s = mdg.interface_to_subdomain_pair(intf)
        assert sd_p is sds[p["primary"]] and sd_s is sds[p["secondary"]]
        # Local mortar cell i corresponds to global mortar cell cell_l2g[i]: its
        # primary face and secondary cell, mapped to global, match the global mdg.
        to_p = intf.primary_to_mortar_int().tocsr()
        to_s = intf.secondary_to_mortar_int().tocsr()
        prim_l2g = sd_p.cell_l2g if intf.codim == 2 else sd_p.face_l2g
        assert np.array_equal(prim_l2g[to_p.indices], p["expect_primary_l2g"])
        assert np.array_equal(sd_s.cell_l2g[to_s.indices], p["expect_secondary_l2g"])
        # A mortar cell is owned with its primary and secondary cells.
        if intf.codim < 2:
            pc = (to_p @ abs(sd_p.cell_faces)).tocsr().indices
        else:
            pc = to_p.indices
        assert np.array_equal(intf.cell_owner, sd_p.cell_owner[pc])
        assert np.array_equal(intf.cell_owner, sd_s.cell_owner[to_s.indices])
        stats["interfaces"].append(
            dict(
                dim=intf.dim,
                cells=intf.num_cells,
                owned=int((intf.cell_owner == rank).sum()),
            )
        )
    return stats


# ---------------------------------------------------------------------------------------
# Plot data (only arrays, gathered on rank 0)
# ---------------------------------------------------------------------------------------
def _chains(edges: list[tuple[int, int]]) -> list[list[int]]:
    """Join node-pair edges into node chains (open or closed polylines)."""
    nbrs: dict[int, list[int]] = {}
    for a, b in edges:
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)
    unused = {frozenset(e) for e in edges}
    chains = []
    # Start at chain ends (degree != 2) first, then at any node of closed loops.
    starts = [v for v in nbrs if len(nbrs[v]) != 2] + list(nbrs)
    for s in starts:
        while any(frozenset((s, t)) in unused for t in nbrs[s]):
            chain, v = [s], s
            while True:
                nxt = [t for t in nbrs[v] if frozenset((v, t)) in unused]
                if not nxt:
                    break
                unused.discard(frozenset((v, nxt[0])))
                v = nxt[0]
                chain.append(v)
            chains.append(chain)
    return chains


def plot_data(mdg: pp.MixedDimensionalGrid, rank: int | None) -> dict:
    """Cell polygons of the 2D grid, 1D segments, 0D points, with owner ranks."""
    data: dict = {
        "polys": [],
        "poly_owner": [],
        "segs": [],
        "seg_owner": [],
        "points": [],
        "point_owner": [],
        "partition_segs": [],
        "boundary_segs": [],
    }
    for sd in mdg.subdomains():
        own = getattr(sd, "cell_owner", None)
        if sd.dim == 2:
            fn, cf = sd.face_nodes.tocsc(), sd.cell_faces.tocsc()
            for c in range(sd.num_cells):
                nodes = np.unique(
                    np.concatenate([fn[:, f].indices for f in cf[:, c].indices])
                )
                xy = sd.nodes[:2, nodes]
                ang = np.arctan2(*(xy - xy.mean(axis=1, keepdims=True))[::-1])
                data["polys"].append(xy[:, np.argsort(ang)].T)
            data["poly_owner"] += list(own)
            bf = np.flatnonzero(sd.tags["domain_boundary_faces"])
            edges = [tuple(fn[:, f].indices) for f in bf]
            data["boundary_segs"] += [sd.nodes[:2, chain].T for chain in _chains(edges)]
            if "partition_faces" in sd.tags:
                for f in np.flatnonzero(sd.tags["partition_faces"]):
                    data["partition_segs"].append(sd.nodes[:2, fn[:, f].indices].T)
        elif sd.dim == 1:
            fn, cf = sd.face_nodes.tocsc(), sd.cell_faces.tocsc()
            for c in range(sd.num_cells):
                fs = cf[:, c].indices
                data["segs"].append(
                    np.array([sd.nodes[:2, fn[:, f].indices[0]] for f in fs])
                )
            data["seg_owner"] += list(own)
        else:
            data["points"] += list(sd.cell_centers[:2].T)
            data["point_owner"] += list(own)
    return data


def plot(
    global_data: dict, local_data: list, stats: list, nparts: int, fname: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import to_rgba

    colors = [
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#6a4ce2",
        "#ec4647",
        "#666666",
        "#9c9c9c",
    ]
    ncol = nparts + 1
    fig, axes = plt.subplots(1, ncol, figsize=(4.6 * ncol, 5.2))
    axes = np.atleast_1d(axes)
    for k, (ax, d) in enumerate(zip(axes, [global_data] + local_data)):
        rank = None if k == 0 else k - 1

        def face(o):
            return colors[o % len(colors)]

        def fill(o):
            return to_rgba(face(o), 0.55 if rank is None or o == rank else 0.15)

        ax.add_collection(
            PolyCollection(
                d["polys"],
                facecolor=[fill(o) for o in d["poly_owner"]],
                edgecolor="#ffffff",
                lw=0.4,
            )
        )
        ax.add_collection(
            LineCollection(d["segs"], colors=[face(o) for o in d["seg_owner"]], lw=3.5)
        )
        ax.add_collection(LineCollection(d["segs"], colors="#191919", lw=0.6))
        if d["points"]:
            pts = np.array(d["points"])
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=60,
                marker="D",
                zorder=5,
                c=[face(o) for o in d["point_owner"]],
                edgecolors="#191919",
            )
        # Every panel shows the full domain boundary, taken from the global mdg.
        if global_data["boundary_segs"]:
            ax.add_collection(
                LineCollection(
                    global_data["boundary_segs"],
                    colors="#191919",
                    lw=2.2,
                    capstyle="butt",
                    joinstyle="miter",
                )
            )
        if d["partition_segs"]:
            ax.add_collection(
                LineCollection(
                    d["partition_segs"], colors="#191919", lw=1.6, linestyles="--"
                )
            )
        ax.set_aspect("equal")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        # Counts over md-graph vertices: cells of all dimensions and mortar cells.
        if rank is None:
            n_vert = sum(
                s["owned"] for st in stats for s in st["subdomains"] + st["interfaces"]
            )
            n_cut = sum(s["cut_faces"] for st in stats for s in st["subdomains"]) // 2
            title = (
                f"Global mdg, {nparts} parts (colour = owner)\n"
                f"DoFs: {n_vert}\n"
                f"cut faces: {n_cut}"
            )
        else:
            st = stats[rank]
            items = st["subdomains"] + st["interfaces"]
            n_own = sum(s["owned"] for s in items)
            n_ghost = sum(s["cells"] - s["owned"] for s in items)
            n_cut = sum(s["cut_faces"] for s in st["subdomains"])
            title = (
                f"Local mdg of rank {rank}\n"
                f"owned DoFs: {n_own}, ghost: {n_ghost}\n"
                f"cut faces: {n_cut}"
            )
        ax.set_title(title, loc="left", fontsize=10, color="#191919")
    axes[-1].plot([], [], color="#191919", lw=2.2, label="domain boundary face")
    axes[-1].plot([], [], color="#191919", lw=1.6, ls="--", label="partition face")
    axes[-1].legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(fname, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------
def main() -> None:
    comm = MPI.COMM_WORLD
    rank, nparts = comm.Get_rank(), comm.Get_size()
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell-size", type=float, default=0.1)
    parser.add_argument("--fractures", choices=["interior", "full"], default="interior")
    parser.add_argument(
        "--strategy", choices=["coupling", "cluster"], default="coupling"
    )
    parser.add_argument("--halo", type=int, default=1, help="cluster strategy only")
    parser.add_argument(
        "--metis",
        choices=["recursive", "kway"],
        default=None,
        help="default: pymetis's choice (recursive for <= 8 parts)",
    )
    parser.add_argument(
        "--ufactor", type=int, default=None, help="METIS imbalance tolerance in 1/1000"
    )
    args = parser.parse_args()
    extent = (0.0, 1.0) if args.fractures == "full" else (0.2, 0.8)

    payloads = global_plot = None
    if rank == 0:
        t0 = time.time()
        model = MyModel(
            params={
                "grid_type": "simplex",
                "meshing_arguments": {"cell_size": args.cell_size},
                "gmsh_file_name": f"gmsh_mdg_distribute_{args.fractures}",
                "fracture_extent": extent,
            }
        )
        model.set_materials()
        model.set_geometry()
        mdg = model.mdg
        print(f"global mdg built in {time.time() - t0:.2f} s:", flush=True)
        for g in md_cell_offsets(mdg)[0]:
            kind = "intf" if isinstance(g, pp.MortarGrid) else "sd"
            print(f"  {kind} dim={g.dim} cells={g.num_cells}", flush=True)

        part = partition_mdg(
            mdg,
            nparts,
            strategy=args.strategy,
            halo=args.halo,
            recursive=None if args.metis is None else args.metis == "recursive",
            ufactor=args.ufactor,
        )
        print(
            f"strategy {args.strategy}: {part.super_vertex.max() + 1} super-vertices, "
            f"largest {np.bincount(part.super_vertex).max()} md cells; load per rank "
            f"{np.bincount(part.owner, minlength=nparts).tolist()}",
            flush=True,
        )
        payloads = [slice_mdg(mdg, part, r) for r in range(nparts)]
        for sd in mdg.subdomains():  # global owner per cell, for the plot only
            start = part.offsets[part.grids.index(sd)]
            sd.cell_owner = part.owner[start : start + sd.num_cells]
        global_plot = plot_data(mdg, None)
        # The global mdg is not needed from here on.
        del model, mdg, part

    payload = comm.scatter(payloads, root=0)
    del payloads
    mdg_local = build_local_mdg(payload)
    stats = check_local_mdg(mdg_local, payload)

    all_stats = comm.gather(stats, root=0)
    all_plot = comm.gather(plot_data(mdg_local, rank), root=0)
    if rank == 0:
        # Every global cell is owned by exactly one rank.
        n_glob = payload["global_num_cells"]
        owned = np.sum(
            [
                [s["owned"] for s in st["subdomains"] + st["interfaces"]]
                for st in all_stats
            ],
            axis=0,
        )
        assert np.array_equal(owned, n_glob), (owned, n_glob)
        for r, st in enumerate(all_stats):
            print(f"rank {r}: local mdg", flush=True)
            for s in st["subdomains"]:
                print(
                    f"  sd   dim={s['dim']} cells={s['cells']:4d} "
                    f"(owned {s['owned']:4d}) faces={s['faces']:4d} "
                    f"partition_faces={s['partition_faces']:3d} "
                    f"boundary_grid_cells={s['boundary_cells']}",
                    flush=True,
                )
            for s in st["interfaces"]:
                print(
                    f"  intf dim={s['dim']} cells={s['cells']:4d} "
                    f"(owned {s['owned']:4d})",
                    flush=True,
                )
        tag = f"cluster_halo{args.halo}" if args.strategy == "cluster" else "coupling"
        fname = f"mdg_distribute_{tag}_{args.fractures}_{nparts}.png"
        plot(global_plot, all_plot, all_stats, nparts, fname)
        print(f"all checks passed; saved {fname}", flush=True)


if __name__ == "__main__":
    main()
