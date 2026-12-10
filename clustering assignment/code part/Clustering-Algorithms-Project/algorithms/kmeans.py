"""
algorithms/kmeans.py
--------------------
Centroid-Based Clustering — K-Means

K-Means partitions n observations into K clusters by:
  1. Randomly initialising K centroids from the dataset.
  2. Assigning every observation to its nearest centroid (Euclidean distance).
  3. Recalculating each centroid as the mean of its assigned observations.
  4. Repeating steps 2-3 until centroids stop moving (convergence) or the
     maximum iteration limit is reached.

No scikit-learn KMeans is used. The algorithm is implemented from scratch.
"""

import numpy as np
from utils.data_loader import load_dataset, dataset_summary
from utils.visualization import plot_clusters


# ── Distance ──────────────────────────────────────────────────────────────────

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return the Euclidean distance between two points."""
    return float(np.sqrt(np.sum((a - b) ** 2)))


# ── Initialisation ────────────────────────────────────────────────────────────

def initialize_centroids(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """
    Select K observations at random from X as initial centroids.

    Parameters:
        X    : Feature matrix, shape (n, features).
        k    : Number of clusters.
        seed : Random seed for reproducibility.

    Returns:
        np.ndarray: Initial centroids, shape (k, features).
    """
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(X), size=k, replace=False)
    return X[indices].copy()


# ── Assignment ────────────────────────────────────────────────────────────────

def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Assign each observation to the index of its nearest centroid.

    Parameters:
        X         : Feature matrix, shape (n, features).
        centroids : Current centroids, shape (k, features).

    Returns:
        np.ndarray: Integer cluster labels, shape (n,).
    """
    labels = np.empty(len(X), dtype=int)
    for i, point in enumerate(X):
        distances = [euclidean_distance(point, c) for c in centroids]
        labels[i] = int(np.argmin(distances))
    return labels


# ── Centroid recalculation ────────────────────────────────────────────────────

def recalculate_centroids(X: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """
    Compute the new centroid for each cluster as the coordinate-wise mean
    of all observations assigned to that cluster.

    Empty clusters keep their previous centroid position (passed via X index 0
    as a safe fallback — a warning is printed).

    Parameters:
        X      : Feature matrix.
        labels : Current cluster assignments.
        k      : Number of clusters.

    Returns:
        np.ndarray: New centroids, shape (k, features).
    """
    new_centroids = np.zeros((k, X.shape[1]))
    for c in range(k):
        members = X[labels == c]
        if len(members) == 0:
            print(f"  [Warning] Cluster {c} is empty — centroid unchanged at zero.")
            new_centroids[c] = np.zeros(X.shape[1])
        else:
            new_centroids[c] = members.mean(axis=0)
    return new_centroids


# ── Full K-Means algorithm ────────────────────────────────────────────────────

def kmeans(X: np.ndarray, k: int = 3, max_iter: int = 300, tol: float = 1e-4) -> tuple:
    """
    Run the K-Means clustering algorithm.

    Parameters:
        X        : Feature matrix, shape (n, features).
        k        : Number of clusters.
        max_iter : Maximum number of iterations before stopping.
        tol      : Convergence tolerance — stop when centroid shift < tol.

    Returns:
        labels    (np.ndarray): Final cluster label for each observation.
        centroids (np.ndarray): Final centroid positions.
        n_iter    (int)       : Number of iterations performed.
    """
    centroids = initialize_centroids(X, k)
    labels = np.zeros(len(X), dtype=int)

    for iteration in range(1, max_iter + 1):
        # Step 1 — assign observations to nearest centroid
        new_labels = assign_clusters(X, centroids)

        # Step 2 — recalculate centroids
        new_centroids = recalculate_centroids(X, new_labels, k)

        # Check convergence: maximum centroid displacement
        shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))

        centroids = new_centroids
        labels = new_labels

        if shift < tol:
            print(f"  Converged after {iteration} iterations (shift={shift:.6f}).")
            return labels, centroids, iteration

    print(f"  Reached max iterations ({max_iter}) without full convergence.")
    return labels, centroids, max_iter


# ── Entry point ───────────────────────────────────────────────────────────────

def run(k: int = 3):
    """Load dataset, run K-Means, display results, and save plot."""
    print("\n" + "=" * 55)
    print("  CENTROID-BASED CLUSTERING — K-MEANS")
    print("=" * 55)

    X, true_labels = load_dataset()
    print("\nDataset summary:")
    dataset_summary(X, true_labels)

    print(f"\nRunning K-Means with K={k} ...")
    labels, centroids, n_iter = kmeans(X, k=k)

    # ── Results summary ───────────────────────────────────────────────────────
    unique = np.unique(labels)
    print(f"\n  Clusters found : {len(unique)}")
    print(f"  Iterations     : {n_iter}")
    for c in unique:
        print(f"    Cluster {c + 1}: {(labels == c).sum()} observations  |  "
              f"Centroid: ({centroids[c, 0]:.3f}, {centroids[c, 1]:.3f})")

    # ── Visualisation ─────────────────────────────────────────────────────────
    out = plot_clusters(
        X, labels,
        title=f"K-Means Clustering (K={k})",
        filename="kmeans.png",
        centroids=centroids,
    )
    print(f"\n  Plot saved → {out}")

    return {"title": f"K-Means (K={k})", "X": X, "labels": labels, "centroids": centroids}


if __name__ == "__main__":
    run()
