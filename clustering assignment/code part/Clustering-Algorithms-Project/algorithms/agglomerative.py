"""
algorithms/agglomerative.py
----------------------------
Hierarchical Clustering — Agglomerative (Bottom-Up)

Agglomerative clustering starts with every observation as its own cluster
and progressively merges the two closest clusters until a stopping criterion
is met (target number of clusters K).

Linkage criterion used: Ward's method via scipy.
  - Ward minimises the total within-cluster variance after each merge.
  - Other options available: 'complete', 'average', 'single'.
"""

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
import matplotlib.pyplot as plt
from pathlib import Path

from utils.data_loader import load_dataset, dataset_summary
from utils.visualization import plot_clusters, PLOTS_DIR


def run(k: int = 6, linkage_method: str = "ward"):
    """
    Load dataset, run Agglomerative Clustering, display results, save plot.

    Parameters:
        k              : Target number of clusters.
        linkage_method : Linkage criterion ('ward', 'complete', 'average', 'single').
    """
    print("\n" + "=" * 55)
    print("  HIERARCHICAL CLUSTERING — AGGLOMERATIVE")
    print("=" * 55)

    X, true_labels = load_dataset()
    print("\nDataset summary:")
    dataset_summary(X, true_labels)

    print(f"\nRunning Agglomerative Clustering (linkage='{linkage_method}', K={k}) ...")

    # Build the linkage matrix — encodes the merge history of all clusters
    Z = linkage(X, method=linkage_method)

    # Cut the dendrogram at a level that produces exactly K clusters
    labels = fcluster(Z, t=k, criterion="maxclust") - 1  # 0-indexed

    # ── Results summary ───────────────────────────────────────────────────────
    unique = np.unique(labels)
    print(f"\n  Clusters found : {len(unique)}")
    for c in unique:
        print(f"    Cluster {c + 1}: {(labels == c).sum()} observations")

    # ── Scatter plot ──────────────────────────────────────────────────────────
    out = plot_clusters(
        X, labels,
        title=f"Agglomerative Clustering (linkage={linkage_method}, K={k})",
        filename="agglomerative.png",
    )
    print(f"\n  Scatter plot saved → {out}")

    # ── Dendrogram (truncated to last 30 merges for readability) ──────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(Z, ax=ax, truncate_mode="lastp", p=30,
               leaf_rotation=90, leaf_font_size=8)
    ax.set_title("Agglomerative Clustering — Dendrogram (last 30 merges)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Cluster / Observation index")
    ax.set_ylabel("Distance")
    plt.tight_layout()
    dendro_path = PLOTS_DIR / "agglomerative_dendrogram.png"
    plt.savefig(dendro_path, dpi=150)
    plt.close()
    print(f"  Dendrogram saved → {dendro_path}")

    return {"title": f"Agglomerative (K={k})", "X": X, "labels": labels, "centroids": None}


if __name__ == "__main__":
    run()
