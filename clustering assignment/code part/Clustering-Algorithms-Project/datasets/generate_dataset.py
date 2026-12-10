"""
generate_dataset.py
-------------------
Generates clustering_dataset.csv used by all eight algorithms.

The dataset contains:
  - 3 well-separated Gaussian blobs (good for K-Means, GMM, Spectral)
  - 2 interleaved half-moon shapes (good for DBSCAN, HDBSCAN, Spectral)
  - 1 ring / concentric circle (good for density-based methods)
  - ~15 random noise/outlier points scattered across the space

All groups are merged, shuffled, and saved with columns: x, y, true_label
(true_label is for reference only — algorithms must NOT use it).
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

points = []
labels = []

# ── Group 0: Blob bottom-left ─────────────────────────────────────────────────
n = 80
x = np.random.normal(-6, 0.8, n)
y = np.random.normal(-6, 0.8, n)
points.append(np.column_stack([x, y]))
labels.extend([0] * n)

# ── Group 1: Blob top-right ───────────────────────────────────────────────────
n = 80
x = np.random.normal(6, 0.8, n)
y = np.random.normal(6, 0.8, n)
points.append(np.column_stack([x, y]))
labels.extend([1] * n)

# ── Group 2: Blob top-left ────────────────────────────────────────────────────
n = 80
x = np.random.normal(-6, 0.8, n)
y = np.random.normal(6, 0.8, n)
points.append(np.column_stack([x, y]))
labels.extend([2] * n)

# ── Group 3 & 4: Two interleaved half-moons centred near origin ───────────────
n = 60
theta = np.linspace(0, np.pi, n)
# Upper moon
x3 = np.cos(theta) * 3 + np.random.normal(0, 0.15, n)
y3 = np.sin(theta) * 3 + np.random.normal(0, 0.15, n)
points.append(np.column_stack([x3, y3]))
labels.extend([3] * n)
# Lower moon (flipped + offset)
x4 = np.cos(theta) * 3 + 1.5 + np.random.normal(0, 0.15, n)
y4 = -np.sin(theta) * 3 - 0.5 + np.random.normal(0, 0.15, n)
points.append(np.column_stack([x4, y4]))
labels.extend([4] * n)

# ── Group 5: Concentric ring ──────────────────────────────────────────────────
n = 60
theta = np.random.uniform(0, 2 * np.pi, n)
r = 4.5 + np.random.normal(0, 0.2, n)
x5 = r * np.cos(theta) + 6
y5 = r * np.sin(theta) - 6
points.append(np.column_stack([x5, y5]))
labels.extend([5] * n)

# ── Noise / outliers ──────────────────────────────────────────────────────────
n_noise = 20
x_noise = np.random.uniform(-10, 12, n_noise)
y_noise = np.random.uniform(-12, 10, n_noise)
points.append(np.column_stack([x_noise, y_noise]))
labels.extend([-1] * n_noise)

# ── Combine and shuffle ───────────────────────────────────────────────────────
all_points = np.vstack(points)
all_labels = np.array(labels)

idx = np.random.permutation(len(all_labels))
all_points = all_points[idx]
all_labels = all_labels[idx]

df = pd.DataFrame({
    "x": np.round(all_points[:, 0], 4),
    "y": np.round(all_points[:, 1], 4),
    "true_label": all_labels,
})

out = Path(__file__).parent / "clustering_dataset.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} observations to {out}")
print(df["true_label"].value_counts().sort_index())
