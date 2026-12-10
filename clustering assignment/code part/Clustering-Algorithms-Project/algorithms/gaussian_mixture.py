"""
algorithms/gaussian_mixture.py
--------------------------------
Model/Distribution-Based Clustering — Gaussian Mixture Models (GMM)

A GMM models the dataset as a mixture of K Gaussian (normal) distributions.
Each observation is assigned a probability of belonging to each component,
and the final hard assignment is made to the most probable component.

Training uses the Expectation-Maximisation (EM) algorithm:
  E-step: Compute the probability (responsibility) that each Gaussian
          generated each observation.
  M-step: Update each Gaussian's mean, covariance, and mixing weight to
          maximise the likelihood of the data.

Key difference from K-Means:
  - Soft assignments: each observation has a probability for every cluster.
  - Captures elliptical cluster shapes through covariance matrices.
  - Better models overlapping clusters.
"""

import numpy as np
from sklearn.mixture import GaussianMixture
from utils.data_loader import load_dataset, dataset_summary
from utils.visualization import plot_clusters
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Ellipse
from pathlib import Path
from utils.visualization import PLOTS_DIR, get_colour


def _draw_ellipse(ax, mean, cov, colour, n_std=2.0):
    """Draw a confidence ellipse representing one Gaussian component."""
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)
    ellipse = Ellipse(xy=mean, width=width, height=height, angle=theta,
                      edgecolor=colour, fc="none", lw=1.5, linestyle="--", zorder=3)
    ax.add_patch(ellipse)


def run(k: int = 6, covariance_type: str = "full"):
    """
    Load dataset, run GMM, display results, and save plot.

    Parameters:
        k               : Number of Gaussian components.
        covariance_type : 'full', 'tied', 'diag', or 'spherical'.
    """
    print("\n" + "=" * 55)
    print("  MODEL-BASED CLUSTERING — GAUSSIAN MIXTURE MODELS")
    print("=" * 55)

    X, true_labels = load_dataset()
    print("\nDataset summary:")
    dataset_summary(X, true_labels)

    print(f"\nRunning GMM (K={k}, covariance_type='{covariance_type}') ...")

    gmm = GaussianMixture(n_components=k, covariance_type=covariance_type,
                          random_state=42, max_iter=200)
    gmm.fit(X)
    labels = gmm.predict(X)
    probs = gmm.predict_proba(X)  # Soft assignments — probability per component

    # ── Results summary ───────────────────────────────────────────────────────
    unique = np.unique(labels)
    print(f"\n  Components (clusters) : {k}")
    print(f"  Converged             : {gmm.converged_}")
    print(f"  Log-likelihood        : {gmm.lower_bound_:.4f}")
    for c in unique:
        mean = gmm.means_[c]
        print(f"    Component {c + 1}: {(labels == c).sum()} observations  |  "
              f"Mean: ({mean[0]:.3f}, {mean[1]:.3f})")

    # ── Scatter plot with Gaussian ellipses ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in unique:
        mask = labels == c
        ax.scatter(X[mask, 0], X[mask, 1],
                   c=get_colour(c), s=50, edgecolors="white",
                   linewidths=0.4, label=f"Cluster {c + 1}", zorder=2)
        # Draw 2-sigma confidence ellipse for each component
        if covariance_type == "full":
            _draw_ellipse(ax, gmm.means_[c], gmm.covariances_[c], get_colour(c))
        elif covariance_type == "diag":
            _draw_ellipse(ax, gmm.means_[c], np.diag(gmm.covariances_[c]), get_colour(c))

    ax.scatter(gmm.means_[:, 0], gmm.means_[:, 1],
               c="black", marker="X", s=200, zorder=4, label="Means")
    ax.set_title(f"Gaussian Mixture Models (K={k}, {covariance_type} covariance)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature X", fontsize=11)
    ax.set_ylabel("Feature Y", fontsize=11)
    ax.legend(fontsize=9, framealpha=0.7)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    out = PLOTS_DIR / "gaussian_mixture.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\n  Plot saved → {out}")

    return {"title": f"GMM (K={k})", "X": X, "labels": labels, "centroids": gmm.means_}


if __name__ == "__main__":
    run()
