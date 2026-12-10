"""
utils/visualization.py
-----------------------
Shared plotting utilities used by all eight algorithm modules.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# Directory where all individual plots are saved
PLOTS_DIR = Path(__file__).parent.parent / "results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Consistent colour palette (up to 12 clusters + 1 noise colour)
CLUSTER_COLOURS = [
    "#2196F3",  # blue
    "#F44336",  # red
    "#4CAF50",  # green
    "#FF9800",  # orange
    "#9C27B0",  # purple
    "#00BCD4",  # cyan
    "#E91E63",  # pink
    "#8BC34A",  # light green
    "#FF5722",  # deep orange
    "#607D8B",  # blue-grey
    "#795548",  # brown
    "#FFC107",  # amber
]
NOISE_COLOUR = "#AAAAAA"  # grey for noise / unclustered points


def get_colour(cluster_index: int) -> str:
    """Return a colour for a given cluster index (cycles if > palette size)."""
    return CLUSTER_COLOURS[cluster_index % len(CLUSTER_COLOURS)]


def plot_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    title: str,
    filename: str,
    centroids: np.ndarray = None,
    noise_label: int = -1,
    xlabel: str = "Feature X",
    ylabel: str = "Feature Y",
) -> str:
    """
    Generate and save a scatter plot of clustering results.

    Parameters:
        X          : Feature matrix, shape (n, 2).
        labels     : Cluster label for each observation (noise = noise_label).
        title      : Plot title.
        filename   : Output filename (e.g. 'kmeans.png'). Saved inside results/plots/.
        centroids  : Optional centroid array, shape (k, 2). Plotted as black X markers.
        noise_label: The label value used for noise/outlier points (default -1).
        xlabel     : X-axis label.
        ylabel     : Y-axis label.

    Returns:
        str: Full path to the saved PNG file.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    unique_labels = sorted(set(labels))

    for lbl in unique_labels:
        mask = labels == lbl
        if lbl == noise_label:
            ax.scatter(
                X[mask, 0], X[mask, 1],
                c=NOISE_COLOUR,
                s=30,
                marker="x",
                linewidths=0.8,
                label="Noise",
                zorder=2,
            )
        else:
            ax.scatter(
                X[mask, 0], X[mask, 1],
                c=get_colour(lbl),
                s=50,
                edgecolors="white",
                linewidths=0.4,
                label=f"Cluster {lbl + 1}" if lbl >= 0 else f"Cluster {lbl}",
                zorder=2,
            )

    # Plot centroids if provided
    if centroids is not None:
        ax.scatter(
            centroids[:, 0], centroids[:, 1],
            c="black",
            marker="X",
            s=200,
            zorder=4,
            label="Centroids",
        )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend(fontsize=9, loc="best", framealpha=0.7)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()

    out_path = PLOTS_DIR / filename
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def plot_comparison(
    results: list[dict],
    filename: str = "comparison.png",
) -> str:
    """
    Generate a 2×4 grid comparing all eight algorithm results side by side.

    Parameters:
        results  : List of dicts, each with keys:
                     'title'    (str)        — subplot title
                     'X'        (np.ndarray) — feature matrix
                     'labels'   (np.ndarray) — cluster labels
                     'centroids'(np.ndarray or None)
        filename : Output filename saved inside results/plots/.

    Returns:
        str: Full path to the saved PNG file.
    """
    n = len(results)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 5))
    axes = axes.flatten()

    for i, res in enumerate(results):
        ax = axes[i]
        X = res["X"]
        labels = res["labels"]
        unique_labels = sorted(set(labels))

        for lbl in unique_labels:
            mask = labels == lbl
            if lbl == -1:
                ax.scatter(X[mask, 0], X[mask, 1], c=NOISE_COLOUR, s=15, marker="x", linewidths=0.6)
            else:
                ax.scatter(X[mask, 0], X[mask, 1], c=get_colour(lbl), s=20,
                           edgecolors="white", linewidths=0.2)

        centroids = res.get("centroids")
        if centroids is not None:
            ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X", s=100, zorder=4)

        ax.set_title(res["title"], fontsize=11, fontweight="bold")
        ax.set_xlabel("X", fontsize=9)
        ax.set_ylabel("Y", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.25)

    # Hide unused subplots
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Clustering Algorithms — Side-by-Side Comparison", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    out_path = PLOTS_DIR / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(out_path)
