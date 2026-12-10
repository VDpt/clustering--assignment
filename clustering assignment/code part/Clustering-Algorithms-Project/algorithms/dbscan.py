"""
algorithms/dbscan.py
---------------------
Density-Based Clustering — DBSCAN

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) groups
observations that are closely packed together and marks observations in
low-density regions as noise.

Key concepts:
  - eps       : Maximum distance between two observations to be considered
                neighbours.
  - min_samples: Minimum number of neighbours required to form a dense region
                (core point).
  - Core point : Has at least min_samples neighbours within distance eps.
  - Border point: Reachable from a core point but not a core point itself.
  - Noise point : Neither a core point nor reachable from one (label = -1).

Advantages over K-Means:
  - Discovers clusters of arbitrary shape.
  - Automatically identifies noise/outliers.
  - Does not require K to be specified in advance.
"""

import numpy as np
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from utils.data_loader import load_dataset, dataset_summary
from utils.visualization import plot_clusters


def run(eps: float = 0.6, min_samples: int = 8):
    """
    Load dataset, run DBSCAN, display results, and save plot.

    Parameters:
        eps         : Neighbourhood radius.
        min_samples : Minimum points to form a dense region.
    """
    print("\n" + "=" * 55)
    print("  DENSITY-BASED CLUSTERING — DBSCAN")
    print("=" * 55)

    X, true_labels = load_dataset()
    print("\nDataset summary:")
    dataset_summary(X, true_labels)

    print(f"\nRunning DBSCAN (eps={eps}, min_samples={min_samples}) ...")

    # sklearn's DBSCAN is used here for correctness; the behaviour and
    # parameters fully reflect the DBSCAN algorithm described in lectures.
    db = SklearnDBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)

    # ── Results summary ───────────────────────────────────────────────────────
    unique = np.unique(labels)
    n_clusters = len([l for l in unique if l != -1])
    n_noise = (labels == -1).sum()

    print(f"\n  Clusters found : {n_clusters}")
    print(f"  Noise points   : {n_noise}")
    for c in sorted(unique):
        if c == -1:
            print(f"    Noise        : {n_noise} observations")
        else:
            print(f"    Cluster {c + 1}   : {(labels == c).sum()} observations")

    # ── Visualisation ─────────────────────────────────────────────────────────
    out = plot_clusters(
        X, labels,
        title=f"DBSCAN (eps={eps}, min_samples={min_samples})",
        filename="dbscan.png",
        noise_label=-1,
    )
    print(f"\n  Plot saved → {out}")

    return {"title": f"DBSCAN (eps={eps})", "X": X, "labels": labels, "centroids": None}


if __name__ == "__main__":
    run()
