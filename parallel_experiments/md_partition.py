"""Partition the contracted md-graph from md_graph.py with METIS (2 and 4 parts)."""

import numpy as np
from matplotlib import pyplot as plt
import pymetis
from matplotlib.collections import LineCollection, PolyCollection

import md_graph as mg  # builds G (fine graph), C (contracted graph), plotting helpers

G, C, pos, kinds = mg.G, mg.C, mg.pos, mg.kinds

# ---- CSR for METIS -------------------------------------------------------------------
cnodes = list(C.nodes)
cidx = {s: i for i, s in enumerate(cnodes)}
xadj, adjncy, eweights = [0], [], []
for s in cnodes:
    for t in C.neighbors(s):
        adjncy.append(cidx[t])
        eweights.append(C.edges[s, t]["weight"])
    xadj.append(len(adjncy))
vweights = [C.nodes[s]["weight"] for s in cnodes]

opts = pymetis.Options(seed=0)
RANK_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
CUT = "#ec4647"

fig, axes = plt.subplots(1, 2, figsize=(15, 7.8))
for ax_idx, (ax, nparts) in enumerate(zip(axes, [2, 3])):
    ncut, membership = pymetis.part_graph(
        nparts,
        adjacency=pymetis.CSRAdjacency(adj_starts=xadj, adjacent=adjncy),
        vweights=vweights,
        eweights=eweights,
        options=opts,
    )
    rank = {v: membership[cidx[mg.sid[v]]] for v in G.nodes}

    # ---- report -------------------------------------------------------------------
    print(f"\n===== nparts={nparts}: METIS edge cut (contracted, weighted) = {ncut}")
    for r in range(nparts):
        vs = [v for v in G.nodes if rank[v] == r]
        comp = {}
        for v in vs:
            comp[kinds[v]] = comp.get(kinds[v], 0) + 1
        print(f"  rank {r}: load {len(vs)}  {dict(sorted(comp.items()))}")
    cut_by_kind = {}
    cut_edges = []
    for u, v, k in G.edges(data="kind"):
        if rank[u] != rank[v]:
            cut_by_kind[k] = cut_by_kind.get(k, 0) + 1
            cut_edges.append((u, v))
    print("  cut fine edges by kind:", cut_by_kind)
    # One-layer ghosts: foreign vertices adjacent to an owned vertex.
    for r in range(nparts):
        ghosts = {w for u, w in G.edges if rank[u] == r and rank[w] != r}
        ghosts |= {u for u, w in G.edges if rank[w] == r and rank[u] != r}
        comp = {}
        for v in ghosts:
            comp[kinds[v]] = comp.get(kinds[v], 0) + 1
        print(f"  rank {r}: 1-layer ghosts {len(ghosts)}  {dict(sorted(comp.items()))}")

    # ---- plot ---------------------------------------------------------------------
    sd2 = mg.mdg.subdomains(dim=2)[0]
    fill = [RANK_COLORS[rank[mg.vid[(sd2, c)]]] for c in range(sd2.num_cells)]
    ax.add_collection(
        PolyCollection(mg.tri, facecolor=fill, alpha=0.18, edgecolor="#d9d9d9", lw=0.8)
    )
    for sd in mg.mdg.subdomains(dim=1):
        ax.plot(*sd.nodes[:2], color="#191919", lw=1.5, zorder=1)
    seg_in = [(pos[u], pos[v]) for u, v in G.edges if rank[u] == rank[v]]
    ax.add_collection(LineCollection(seg_in, colors=mg.TEXT2, lw=0.8, zorder=3))
    ax.add_collection(
        LineCollection(
            [(pos[u], pos[v]) for u, v in cut_edges], colors=CUT, lw=2.5, zorder=3
        )
    )
    for k in ["2d", "1d", "0d", "mortar1d", "mortar0d"]:
        vs = [v for v in G.nodes if kinds[v] == k]
        ax.scatter(
            *np.array([pos[v] for v in vs]).T,
            s=mg.size[k],
            marker=mg.marker[k],
            c=[RANK_COLORS[rank[v]] for v in vs],
            edgecolors="white",
            linewidths=1,
            zorder=4,
        )
    for r in range(nparts):
        load = sum(1 for v in G.nodes if rank[v] == r)
        ax.scatter([], [], s=60, c=RANK_COLORS[r], label=f"rank {r} (load {load})")
    ax.scatter([], [], s=40, c="#9c9c9c", marker="o", label="2D cell")
    ax.scatter([], [], s=60, c="#9c9c9c", marker="s", label="1D cell")
    ax.scatter([], [], s=80, c="#9c9c9c", marker="D", label="0D cell")
    ax.scatter([], [], s=30, c="#9c9c9c", marker="^", label="mortar cell")
    ax.plot([], [], color=CUT, lw=2.5, label=f"cut edge ({len(cut_edges)})")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        f"{'AB'[ax_idx]}. METIS, {nparts} parts: {len(cut_edges)} cut edges, "
        + ", ".join(f"{k} {n}" for k, n in sorted(cut_by_kind.items())),
        loc="left",
        fontsize=12,
        color="#191919",
    )

fig.tight_layout()
fig.savefig("md_partition.png", dpi=150, bbox_inches="tight")
print("\nsaved md_partition.png")
