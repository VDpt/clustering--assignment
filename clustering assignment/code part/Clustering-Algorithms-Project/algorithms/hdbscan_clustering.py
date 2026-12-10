"""
algorithms/hdbscan_clustering.py
---------------------------------
Density-Based Clustering — HDBSCAN

HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with
Noise) extends DBSCAN by running it over varying epsilon values and
integrating the results into a cluster hierarchy, then extracting the most
stable clusters.

Key advantages over DBSCAN:
  - Does not require a fixed epsilon parameter.
  - Handles clusters of varying densities.
  - More robust noise detection.
  - Only min_cluster_size needs to be set.

Noise points are labelled -1, consistent with DBSCAN.
"""

import numpy as np
from utils.data_loader import load_dataset, dataset_summary
from utils.visualization import plot_clusters


def run(min_cluster_size: int = 10):
    """
    Load dataset, run HDBSCAN, display results, and save plot.

    Parameters:
        min_cluster_size : Minimum number of observations to form a cluster.
    """
    print("\n" + "=" * 55)
    print("  DENSITY-BASED CLUSTERING — HDBSCAN")
    print("=" * 55)

    X, true_labels = load_dataset()
    print("\nDataset summary:")
    dataset_summary(X, true_labels)

    print(f"\nRunning HDBSCAN (min_cluster_size={min_cluster_size}) ...")

    # Try the dedicated hdbscan library first; fall back to sklearn if unavailable
    try:
        import hdbscan
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
        labels = clusterer.fit_predict(X)
        backend = "hdbscan library"
    except ImportError:
        try:
            from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
            clusterer = SklearnHDBSCAN(min_cluster_size=min_cluster_size)
            labels = clusterer.fit_predict(X)
            backend = "sklearn.cluster.HDBSCAN"
        except ImportError:
            print("  [Error] Neither 'hdbscan' nor sklearn>=1.3 HDBSCAN is available.")
            print("  Install with: pip install hdbscan")
            return None

    print(f"  Backend used: {backend}")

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
        title=f"HDBSCAN (min_cluster_size={min_cluster_size})",
        filename="hdbscan.png",
        noise_label=-1,
    )
    print(f"\n  Plot saved → {out}")

    return {"title": f"HDBSCAN (mcs={min_cluster_size})", "X": X, "labels": labels, "centroids": None}


if __name__ == "__main__":
    run()
