import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ---------------------- Loading ----------------------
def load_dolphins() -> nx.Graph:
    """
    Load Datasets/dolphins.gml.
    Some GMLs use 'label' (not 'id'), so try that first; fall back to default.
    Enforce simple undirected graph (no self-loops).
    """
    gml_path = Path(__file__).parent / "Datasets" / "dolphins.gml"
    if not gml_path.exists():
        raise FileNotFoundError(f"Couldn't find dolphins.gml at: {gml_path}")

    try:
        G = nx.read_gml(gml_path, label="label")
    except Exception:
        G = nx.read_gml(gml_path)

    # Simple undirected for these stats
    if G.is_directed():
        G = G.to_undirected()
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


# ---------------------- Stats/printing ----------------------
def degree_distribution(G: nx.Graph):
    """Return the degree array and a dict {degree: count}."""
    degs = np.array([d for _, d in G.degree()])
    vals, counts = np.unique(degs, return_counts=True)
    return degs, dict(zip(vals.tolist(), counts.tolist()))


def print_report(G: nx.Graph):
    # Basic
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)
    avg_clust = nx.average_clustering(G)

    # Dolphins is undirected: SCC == WCC == largest CC
    cc_nodes = max(nx.connected_components(G), key=len)
    G_SCC = G.subgraph(cc_nodes).copy()
    scc_size = G_SCC.number_of_nodes()
    wcc_size = scc_size
    avg_path_len = nx.average_shortest_path_length(G_SCC)
    diameter = nx.diameter(G_SCC)

    # Degree distribution
    degs, hist = degree_distribution(G)

    # Centralities
    deg_cent = dict(G.degree())
    btw_cent = nx.betweenness_centrality(G, normalized=True)

    top2_degree = sorted(deg_cent.items(), key=lambda x: x[1], reverse=True)[:2]
    top2_betw = sorted(btw_cent.items(), key=lambda x: x[1], reverse=True)[:2]

    # ---- Print all requested fields ----
    print(f"Node: {n}")
    print(f"Edges: {m}")
    print(f"Edge Density: {density:.3f}")

    print("Degree distribution:")
    for k in sorted(hist):
        print(f"  degree {k}: {hist[k]} node(s)")

    print(f"Average clustering coefficient: {avg_clust:.3f}")
    print(f"Number of nodes in strongly connected component (SCC): {scc_size}")
    print(f"Number of nodes in weakly connected component (WCC): {wcc_size}")
    print(f"Average path length in SCC: {avg_path_len:.3f}")
    print(f"Diameter of SCC: {diameter}")

    print("\nNotion of centrality by degree (top 2):")
    for u, v in top2_degree:
        print(f"  node {u}: degree = {v}")

    print("\nNotion of centrality by betweenness (top 2):")
    for u, v in top2_betw:
        print(f"  node {u}: betweenness = {v:.6f}")

    return degs, deg_cent, btw_cent


# ---------------------- Plots ----------------------
def plot_network(G: nx.Graph, betweenness: dict, out_png="dolphins_network.png"):
    """Plot the network; node size by degree, color by betweenness."""
    pos = nx.spring_layout(G, seed=42)
    degs = np.array([d for _, d in G.degree()])
    sizes = 150 + 25 * degs
    colors = [betweenness[n] for n in G.nodes()]

    plt.figure(figsize=(8, 6))
    nodes = nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors, cmap="viridis")
    nx.draw_networkx_edges(G, pos, alpha=0.3)
    nx.draw_networkx_labels(G, pos, font_size=8)
    cbar = plt.colorbar(nodes, shrink=0.8)
    cbar.set_label("Betweenness centrality")
    plt.title("Dolphins Network — size=degree, color=betweenness")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.show()


def plot_degree_distribution(degrees: np.ndarray, out_prefix="dolphins_degree"):
    """Plot degree histogram and a log–log CCDF for the tail."""
    # Linear histogram
    plt.figure(figsize=(6, 4))
    bins = range(int(degrees.min()), int(degrees.max()) + 2)
    plt.hist(degrees, bins=bins, edgecolor="k")
    plt.xlabel("Degree")
    plt.ylabel("Frequency")
    plt.title("Degree Distribution (linear)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_linear.png", dpi=300)
    plt.show()

    # Log–log CCDF
    vals, counts = np.unique(degrees, return_counts=True)
    ccdf = 1 - np.cumsum(counts) / counts.sum()
    plt.figure(figsize=(6, 4))
    plt.loglog(vals, ccdf, marker="o", linestyle="none")
    plt.xlabel("Degree (log)")
    plt.ylabel("CCDF (log)")
    plt.title("Degree Distribution (log–log CCDF)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_loglog.png", dpi=300)
    plt.show()


# ----------------------  communities (for the assignment) ----------------------
def plot_louvain_communities(G: nx.Graph, out_png="dolphins_communities.png"):
    try:
        from community import community_louvain
    except Exception:
        print("Install community-louvain to plot communities:  pip install python-louvain")
        return

    part = community_louvain.best_partition(G, random_state=42)
    pos = nx.spring_layout(G, seed=42)
    colors = [part[n] for n in G.nodes()]

    plt.figure(figsize=(9, 7))
    nx.draw_networkx(
        G, pos,
        node_color=colors, cmap="tab10",
        with_labels=True, font_size=8,
        node_size=450, edge_color="#cccccc"
    )
    plt.title("Dolphins — Louvain communities")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.show()


# ---------------------- Main ----------------------
def main():
    G = load_dolphins()
    degrees, deg_cent, btw_cent = print_report(G)

    # Plots
    plot_network(G, btw_cent, out_png="dolphins_network.png")
    plot_degree_distribution(degrees, out_prefix="dolphins_degree")

    # Optional (recommended for the report)
    plot_louvain_communities(G, out_png="dolphins_communities.png")


if __name__ == "__main__":
    main()