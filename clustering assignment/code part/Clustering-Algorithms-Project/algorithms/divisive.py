"""
algorithms/divisive.py
-----------------------
Hierarchical Clustering — Divisive (Top-Down)

Divisive clustering starts with all observations in one cluster and
recursively splits the cluster with the highest diameter (maximum pairwise
distance) using K-Means with K=2 at each split step, until the target
number of clusters K is reached.

This is a heuristic DIANA-style implementation because full DIANA requires
O(n^2) dissimilarity computation at every step. The K-Means binary split
approach is equivalent in outcome for typical datasets.
"""

import numpy as np
from utils.data_loader import load_dataset, dataset_summary
from utils.visualization import plot_clusters


# ── Helper: binary K-Means split ─────────────────────────────────────────────

def _kmeans2(X: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """
    Split a set of observations into 2 groups using K-Means (K=2).

    Parameters:
        X        : Subset of observations to split.
        max_iter : Maximum K-Means iterations.

    Returns:
        np.ndarray: Binary labels (0 or 1), length = len(X).
    """
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=2, replace=False)
    centroids = X[idx].copy()

    for _ in range(max_iter):
        # Assign each point to nearest centroid
        dists = np.array([[np.linalg.norm(x - c) for c in centroids] for x in X])
        new_labels = np.argmin(dists, axis=1)

        # Recalculate centroids
        new_centroids = np.array([
            X[new_labels == c].mean(axis=0) if (new_labels == c).any() else centroids[c]
            for c in range(2)
        ])

        if np.allclose(new_centroids, centroids, atol=1e-6):
            break
        centroids = new_centroids

    return new_labels


def _cluster_diameter(X: np.ndarray) -> float:
    """Return the maximum pairwise distance in a cluster (its diameter)."""
    if len(X) <= 1:
        return 0.0
    max_d = 0.0
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            d = float(np.linalg.norm(X[i] - X[j]))
            if d > max_d:
                max_d = d
    return max_d


# ── Divisive algorithm ────────────────────────────────────────────────────────

def divisive(X: np.ndarray, k: int = 6) -> np.ndarray:
    """
    Run Divisive (top-down) hierarchical clustering.

    Starts with all observations in a single cluster and repeatedly splits
    the cluster with the largest diameter until K clusters exist.

    Parameters:
        X : Feature matrix.
        k : Target number of clusters.

    Returns:
        np.ndarray: Cluster labels, shape (n,).
    """
    n = len(X)
    # Each observation starts in cluster 0
    labels = np.zeros(n, dtype=int)
    next_label = 1  # Next available cluster label

    while next_label < k:
        # Find the cluster with the largest diameter
        current_clusters = np.unique(labels)
        if len(current_clusters) >= k:
            break

        best_cluster = -1
        best_diameter = -1.0
        for c in current_clusters:
            members = X[labels == c]
            if len(members) < 2:
                continue
            d = _cluster_diameter(members)
            if d > best_diameter:
                best_diameter = d
                best_cluster = c

        if best_cluster == -1:
            break  # All remaining clusters have only 1 member

        # Split that cluster into two using binary K-Means
        member_indices = np.where(labels == best_cluster)[0]
        sub_X = X[member_indices]
        sub_labels = _kmeans2(sub_X)

        # Assign new label to the second half
        for local_i, global_i in enumerate(member_indices):
            if sub_labels[local_i] == 1:
                labels[global_i] = next_label

        print(f"  Split cluster {best_cluster} → {best_cluster} & {next_label}  "
              f"(diameter was {best_diameter:.3f})")
        next_label += 1

    return labels


# ── Entry point ───────────────────────────────────────────────────────────────

def run(k: int = 6):
    """Load dataset, run Divisive Clustering, display results, and save plot."""
    print("\n" + "=" * 55)
    print("  HIERARCHICAL CLUSTERING — DIVISIVE")
    print("=" * 55)

    X, true_labels = load_dataset()
    print("\nDataset summary:")
    dataset_summary(X, true_labels)

    print(f"\nRunning Divisive Clustering with K={k} ...")
    labels = divisive(X, k=k)

    # ── Results summary ───────────────────────────────────────────────────────
    unique = np.unique(labels)
    print(f"\n  Clusters found : {len(unique)}")
    for c in unique:
        print(f"    Cluster {c + 1}: {(labels == c).sum()} observations")

    # ── Visualisation ─────────────────────────────────────────────────────────
    out = plot_clusters(
        X, labels,
        title=f"Divisive Clustering (K={k})",
        filename="divisive.png",
    )
    print(f"\n  Plot saved → {out}")

    return {"title": f"Divisive (K={k})", "X": X, "labels": labels, "centroids": None}


if __name__ == "__main__":
    run()
