"""
algorithms/spectral.py
-----------------------
Graph-Based Clustering — Spectral Clustering

Spectral Clustering treats clustering as a graph partitioning problem:
  1. Build a similarity graph where nodes are observations and edge weights
     reflect how similar two observations are (using an RBF/Gaussian kernel).
  2. Compute the graph Laplacian and extract its K smallest eigenvectors.
  3. Each observation is now represented by a row in the K-dimensional
     eigenvector matrix — called the spectral embedding.
  4. Run K-Means in this embedded space to find the final clusters.

Key advantage: By operating in the eigenvector space, Spectral Clustering
can discover non-convex, irregularly shaped clusters that K-Means cannot.
"""

import numpy as np
from sklearn.cluster import SpectralClustering
from utils.data_loader import load_dataset, dataset_summary
from utils.visualization import plot_clusters


def run(k: int = 6, affinity: str = "rbf", gamma: float = 0.5):
    """
    Load dataset, run Spectral Clustering, display results, and save plot.

    Parameters:
        k        : Number of clusters.
        affinity : Kernel to build the similarity graph ('rbf' or 'nearest_neighbors').
        gamma    : Kernel coefficient for the RBF affinity.
    """
    print("\n" + "=" * 55)
    print("  GRAPH-BASED CLUSTERING — SPECTRAL CLUSTERING")
    print("=" * 55)

    X, true_labels = load_dataset()
    print("\nDataset summary:")
    dataset_summary(X, true_labels)

    print(f"\nRunning Spectral Clustering (K={k}, affinity='{affinity}', gamma={gamma}) ...")

    sc = SpectralClustering(
        n_clusters=k,
        affinity=affinity,
        gamma=gamma,
        random_state=42,
        assign_labels="kmeans",
    )
    labels = sc.fit_predict(X)

    # ── Results summary ───────────────────────────────────────────────────────
    unique = np.unique(labels)
    print(f"\n  Clusters found : {len(unique)}")
    for c in unique:
        print(f"    Cluster {c + 1}: {(labels == c).sum()} observations")

    # ── Visualisation ─────────────────────────────────────────────────────────
    out = plot_clusters(
        X, labels,
        title=f"Spectral Clustering (K={k}, affinity={affinity})",
        filename="spectral.png",
    )
    print(f"\n  Plot saved → {out}")

    return {"title": f"Spectral (K={k})", "X": X, "labels": labels, "centroids": None}


if __name__ == "__main__":
    run()
