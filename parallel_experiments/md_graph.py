"""Build and plot the md partitioning graph for the two-fracture model.

Vertices: cells of all subdomains + mortar cells. Edges: cell-cell through internal
faces of each subdomain, and primary cell - mortar cell - secondary cell for each
mortar cell. Merging: union-find over all mortar couplings (mortar cell, its primary
cell and its secondary cell end up in one super-vertex).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import porepy as pp
from matplotlib.collections import LineCollection, PolyCollection
from porepy.applications.md_grids import fracture_sets
from porepy.applications.md_grids.model_geometries import (
    SquareDomainOrthogonalFractures,
)


class TwoFracGeometry(SquareDomainOrthogonalFractures):
    def set_fractures(self):
        self._fractures = fracture_sets.orthogonal_fractures_2d(
            self.domain_size, [np.array([0.2, 0.8]), np.array([0.2, 0.8])]
        )


class MyModel(TwoFracGeometry, pp.SinglePhaseFlow):
    pass


model = MyModel(params={"grid_type": "simplex", "gmsh_file_name": "gmsh_md_graph"})
model.set_materials()
model.set_geometry()
mdg = model.mdg

# ---- vertices -----------------------------------------------------------------------
G = nx.Graph()
vid = {}  # (grid, local cell) -> vertex id


def add_vertex(key, kind, pos):
    vid[key] = len(vid)
    G.add_node(vid[key], kind=kind, pos=pos[:2])


for sd in mdg.subdomains():
    for c in range(sd.num_cells):
        add_vertex((sd, c), f"{sd.dim}d", sd.cell_centers[:, c])

# ---- intra-grid edges -----------------------------------------------------------------
for sd in mdg.subdomains():
    if sd.dim == 0:
        continue
    cf = sd.cell_faces.tocsr()
    for f in range(sd.num_faces):
        cells = cf[f].indices
        if cells.size == 2:
            G.add_edge(vid[(sd, cells[0])], vid[(sd, cells[1])], kind=f"in{sd.dim}d")

# ---- coupling edges through mortar cells ----------------------------------------------
for intf in mdg.interfaces():
    sd_p, sd_s = mdg.interface_to_subdomain_pair(intf)
    P = intf.primary_to_mortar_int().tocsr()
    S = intf.secondary_to_mortar_int().tocsr()
    cf_p = sd_p.cell_faces.tocsr()
    for m in range(intf.num_cells):
        f = P[m].indices[0]
        c_p = cf_p[f].indices[0]
        c_s = S[m].indices[0]
        # Place the mortar vertex between the primary face and the primary cell, so
        # left/right mortar cells of a 2D-1D interface are visually separated.
        pos = 0.75 * sd_p.face_centers[:, f] + 0.25 * sd_p.cell_centers[:, c_p]
        add_vertex((intf, m), f"mortar{intf.dim}d", pos)
        G.add_edge(vid[(sd_p, c_p)], vid[(intf, m)], kind="couple")
        G.add_edge(vid[(intf, m)], vid[(sd_s, c_s)], kind="couple")

# ---- merging (transitive closure over coupling edges) ---------------------------------
H = nx.Graph()
H.add_nodes_from(G.nodes)
H.add_edges_from((u, v) for u, v, k in G.edges(data="kind") if k == "couple")
groups = [g for g in nx.connected_components(H) if len(g) > 1]
group_of = {v: i for i, g in enumerate(groups) for v in g}
n_free = G.number_of_nodes() - sum(len(g) for g in groups)

# Contracted graph: one super-vertex per group, singletons kept.
C = nx.Graph()
sid = {}
for v in G.nodes:
    sid[v] = ("g", group_of[v]) if v in group_of else ("v", v)
for v in G.nodes:
    s = sid[v]
    if s not in C:
        C.add_node(s, weight=0, members=[])
    C.nodes[s]["weight"] += 1
    C.nodes[s]["members"].append(v)
for u, v in G.edges:
    a, b = sid[u], sid[v]
    if a == b:
        continue
    w = C.edges[a, b]["weight"] + 1 if C.has_edge(a, b) else 1
    C.add_edge(a, b, weight=w)

# ---- report ---------------------------------------------------------------------------
kinds = nx.get_node_attributes(G, "kind")
print(
    "vertices by kind:",
    {k: list(kinds.values()).count(k) for k in sorted(set(kinds.values()))},
)
print(
    "edges by kind:",
    {
        k: sum(1 for *_, kk in G.edges(data="kind") if kk == k)
        for k in sorted(set(nx.get_edge_attributes(G, "kind").values()))
    },
)
print(f"merged groups: {len(groups)}, unmerged vertices: {n_free}")
for i, g in enumerate(groups):
    comp = {}
    for v in g:
        comp[kinds[v]] = comp.get(kinds[v], 0) + 1
    print(f"  group {i}: size {len(g)}  {dict(sorted(comp.items()))}")
print(
    "contracted graph:", C.number_of_nodes(), "vertices,", C.number_of_edges(), "edges"
)

# ---- plot -----------------------------------------------------------------------------
BLUE, ORANGE, AQUA, VIOLET, TEXT2 = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#6a4ce2",
    "#666666",
)
color = {"2d": BLUE, "1d": ORANGE, "0d": AQUA, "mortar1d": VIOLET, "mortar0d": VIOLET}
marker = {"2d": "o", "1d": "s", "0d": "D", "mortar1d": "^", "mortar0d": "^"}
size = {"2d": 40, "1d": 60, "0d": 80, "mortar1d": 30, "mortar0d": 30}
pos = nx.get_node_attributes(G, "pos")

sd2 = mdg.subdomains(dim=2)[0]
fn = sd2.face_nodes.tocsc()
cf2 = sd2.cell_faces.tocsc()
tri = []
for c in range(sd2.num_cells):
    faces = cf2[:, c].indices
    nodes = np.unique(np.concatenate([fn[:, f].indices for f in faces]))
    xy = sd2.nodes[:2, nodes]
    ang = np.arctan2(*(xy - xy.mean(axis=1, keepdims=True))[::-1])
    tri.append(xy[:, np.argsort(ang)].T)


def draw_mesh(ax):
    ax.add_collection(
        PolyCollection(tri, facecolor="none", edgecolor="#d9d9d9", lw=0.8)
    )
    for sd in mdg.subdomains(dim=1):
        ax.plot(*sd.nodes[:2], color="#191919", lw=1.5, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot(save: bool):

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.8))
    group_colors = [
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#ec4647",
        "#6a4ce2",
        "#00b894",
        "#257de0",
        "#f47230",
    ]

    # Panel A: full graph with merged groups highlighted.
    ax = axes[0]
    draw_mesh(ax)
    for i, g in enumerate(groups):
        gc = group_colors[i % len(group_colors)]
        sub_edges = [(pos[u], pos[v]) for u, v in G.subgraph(g).edges]
        ax.add_collection(
            LineCollection(sub_edges, colors=gc, lw=7, alpha=0.35, zorder=2)
        )
    seg = {k: [] for k in ["in2d", "in1d", "couple"]}
    for u, v, k in G.edges(data="kind"):
        seg[k].append((pos[u], pos[v]))
    ax.add_collection(LineCollection(seg["in2d"], colors=TEXT2, lw=0.8, zorder=3))
    ax.add_collection(LineCollection(seg["in1d"], colors=ORANGE, lw=2, zorder=3))
    ax.add_collection(
        LineCollection(seg["couple"], colors=VIOLET, lw=1.2, linestyles="--", zorder=3)
    )
    labels = {
        "2d": "2D cell",
        "1d": "1D fracture cell",
        "0d": "0D intersection cell",
        "mortar1d": "mortar cell",
    }
    for k in ["2d", "1d", "0d", "mortar1d", "mortar0d"]:
        vs = [v for v in G.nodes if kinds[v] == k]
        xy = np.array([pos[v] for v in vs])
        ax.scatter(
            *xy.T,
            s=size[k],
            c=color[k],
            marker=marker[k],
            edgecolors="white",
            linewidths=1,
            zorder=4,
            label=labels.get(k),
        )
    ax.plot([], [], color=TEXT2, lw=0.8, label="cell-cell (internal face)")
    ax.plot([], [], color=ORANGE, lw=2, label="fracture cell-cell")
    ax.plot([], [], color=VIOLET, lw=1.2, ls="--", label="mortar coupling")
    ax.plot(
        [], [], color="#f2a600", lw=7, alpha=0.35, label="merged group (one per color)"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    ax.set_title(
        f"A. Full md-graph: {G.number_of_nodes()} vertices, {G.number_of_edges()} edges",
        loc="left",
        fontsize=12,
        color="#191919",
    )

    # Panel B: contracted graph, as the partitioner would see it.
    ax = axes[1]
    draw_mesh(ax)
    cpos = {
        s: np.mean([pos[v] for v in d["members"]], axis=0)
        for s, d in C.nodes(data=True)
    }
    ew = np.array([C.edges[e]["weight"] for e in C.edges])
    ax.add_collection(
        LineCollection(
            [(cpos[a], cpos[b]) for a, b in C.edges],
            colors=TEXT2,
            lw=0.8 + 1.2 * (ew - 1),
            zorder=3,
        )
    )
    for s, d in C.nodes(data=True):
        if s[0] == "g":
            gc = group_colors[s[1] % len(group_colors)]
            ax.scatter(
                *cpos[s],
                s=60 + 25 * d["weight"],
                c=gc,
                edgecolors="white",
                linewidths=2,
                zorder=4,
            )
            ax.annotate(
                str(d["weight"]),
                cpos[s],
                ha="center",
                va="center",
                fontsize=9,
                color="#191919",
                zorder=5,
                fontweight="bold",
            )
        else:
            ax.scatter(
                *cpos[s], s=40, c=BLUE, edgecolors="white", linewidths=1, zorder=4
            )
    ax.scatter([], [], s=40, c=BLUE, label="single 2D cell (weight 1)")
    ax.scatter(
        [],
        [],
        s=160,
        c="#f2a600",
        label="merged super-vertex (label = weight = #cells + #mortar cells)",
    )
    ax.plot([], [], color=TEXT2, lw=2, label="edge (width = number of fine edges)")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=1,
        frameon=False,
        fontsize=9,
    )
    ax.set_title(
        f"B. Contracted graph for METIS: {C.number_of_nodes()} vertices, {C.number_of_edges()} edges",
        loc="left",
        fontsize=12,
        color="#191919",
    )

    fig.tight_layout()
    fig.savefig("md_graph.png", dpi=150, bbox_inches="tight")
    print("saved md_graph.png")
