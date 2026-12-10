"""
algorithms/kmedoids.py
----------------------
Centroid-Based Clustering — K-Medoids (PAM)

K-Medoids is similar to K-Means but uses actual observations (medoids) as
cluster representatives instead of computed means. This makes it more robust
to outliers because the centroid is always a real data point.

Algorithm (PAM — Partitioning Around Medoids):
  1. Randomly select K observations as initial medoids.
  2. Assign every observation to its nearest medoid.
  3. For each cluster, find the observation that minimises the total distance
     to all other members — this becomes the new medoid.
  4. Repeat steps 2-3 until medoids stop changing.
"""

import numpy as np
from utils.data_loader import load_dataset, dataset_summary
from utils.visualization import plot_clusters


# ── Distance matrix ───────────────────────────────────────────────────────────

def compute_distance_matrix(X: np.ndarray) -> np.ndarray:
    """
    Pre-compute the full pairwise Euclidean distance matrix for efficiency.

    Parameters:
        X : Feature matrix, shape (n, features).

    Returns:
        np.ndarray: Symmetric distance matrix, shape (n, n).
    """
    n = len(X)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.sqrt(np.sum((X[i] - X[j]) ** 2)))
            D[i, j] = d
            D[j, i] = d
    return D


# ── Assignment ────────────────────────────────────────────────────────────────

def assign_to_medoids(D: np.ndarray, medoid_indices: list[int]) -> np.ndarray:
    """
    Assign each observation to its nearest medoid using the precomputed
    distance matrix.

    Parameters:
        D              : Full pairwise distance matrix.
        medoid_indices : List of current medoid row indices.

    Returns:
        np.ndarray: Cluster label (index into medoid_indices) for each observation.
    """
    labels = np.empty(len(D), dtype=int)
    for i in range(len(D)):
        distances_to_medoids = [D[i, m] for m in medoid_indices]
        labels[i] = int(np.argmin(distances_to_medoids))
    return labels


# ── Medoid update ─────────────────────────────────────────────────────────────

def update_medoids(D: np.ndarray, labels: np.ndarray, k: int) -> list[int]:
    """
    For each cluster, select the observation that minimises the total distance
    to all other members of the same cluster — this is the new medoid.

    Parameters:
        D      : Pairwise distance matrix.
        labels : Current cluster assignments.
        k      : Number of clusters.

    Returns:
        list[int]: New medoid indices.
    """
    new_medoids = []
    for c in range(k):
        members = np.where(labels == c)[0]
        if len(members) == 0:
            # Empty cluster: pick a random point as fallback
            new_medoids.append(int(np.random.randint(0, len(D))))
            continue
        # Sum of distances to all other cluster members
        intra_distances = D[np.ix_(members, members)].sum(axis=1)
        best_local = int(np.argmin(intra_distances))
        new_medoids.append(int(members[best_local]))
    return new_medoids


# ── Full K-Medoids algorithm ──────────────────────────────────────────────────

def kmedoids(X: np.ndarray, k: int = 3, max_iter: int = 100) -> tuple:
    """
    Run the K-Medoids (PAM) clustering algorithm.

    Parameters:
        X        : Feature matrix.
        k        : Number of clusters.
        max_iter : Maximum iterations.

    Returns:
        labels         (np.ndarray): Cluster label for each observation.
        medoid_indices (list[int]) : Final medoid row indices.
        n_iter         (int)       : Iterations performed.
    """
    rng = np.random.default_rng(42)
    n = len(X)

    # Initialise: pick K random observations as medoids
    medoid_indices = list(rng.choice(n, size=k, replace=False))

    print("  Pre-computing distance matrix ...")
    D = compute_distance_matrix(X)

    labels = np.zeros(n, dtype=int)

    for iteration in range(1, max_iter + 1):
        # Assign each observation to its nearest medoid
        labels = assign_to_medoids(D, medoid_indices)

        # Update medoids
        new_medoids = update_medoids(D, labels, k)

        if new_medoids == medoid_indices:
            print(f"  Converged after {iteration} iterations.")
            return labels, new_medoids, iteration

        medoid_indices = new_medoids

    print(f"  Reached max iterations ({max_iter}).")
    return labels, medoid_indices, max_iter


# ── Entry point ───────────────────────────────────────────────────────────────

def run(k: int = 3):
    """Load dataset, run K-Medoids, display results, and save plot."""
    print("\n" + "=" * 55)
    print("  CENTROID-BASED CLUSTERING — K-MEDOIDS")
    print("=" * 55)

    X, true_labels = load_dataset()
    print("\nDataset summary:")
    dataset_summary(X, true_labels)

    print(f"\nRunning K-Medoids with K={k} ...")
    labels, medoid_indices, n_iter = kmedoids(X, k=k)

    medoid_coords = X[medoid_indices]

    # ── Results summary ───────────────────────────────────────────────────────
    unique = np.unique(labels)
    print(f"\n  Clusters found : {len(unique)}")
    print(f"  Iterations     : {n_iter}")
    for c in unique:
        mi = medoid_indices[c]
        print(f"    Cluster {c + 1}: {(labels == c).sum()} observations  |  "
              f"Medoid index: {mi}  ({X[mi, 0]:.3f}, {X[mi, 1]:.3f})")

    # ── Visualisation ─────────────────────────────────────────────────────────
    out = plot_clusters(
        X, labels,
        title=f"K-Medoids Clustering (K={k})",
        filename="kmedoids.png",
        centroids=medoid_coords,
    )
    print(f"\n  Plot saved → {out}")

    return {"title": f"K-Medoids (K={k})", "X": X, "labels": labels, "centroids": medoid_coords}


if __name__ == "__main__":
    run()
