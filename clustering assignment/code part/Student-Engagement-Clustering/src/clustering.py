"""
clustering.py
=============
Student Engagement Profiles Using K-Means Clustering
-----------------------------------------------------
This script:
  1. Loads the student_engagement.csv dataset.
  2. Cleans and validates the data.
  3. Standardises the features.
  4. Applies K-Means clustering (K=3).
  5. Interprets and names the resulting clusters.
  6. Produces four visualisation charts.
  7. Saves the clustered dataset to results/clustered_students.csv.

Usage:
    Run from the project root directory:
        python src/clustering.py
"""

# ══════════════════════════════════════════════════════════════════════════════
# 1. IMPORT REQUIRED LIBRARIES
# ══════════════════════════════════════════════════════════════════════════════
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend – safe for all systems
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# ── Resolve paths relative to the project root ────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(PROJECT_ROOT, "dataset", "student_engagement.csv")
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "output")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

os.makedirs(OUTPUT_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Colour palette used consistently across all charts ────────────────────────
PALETTE = ["#2196F3", "#FF9800", "#4CAF50"]   # blue, orange, green


# ══════════════════════════════════════════════════════════════════════════════
# 2. LOAD THE CSV DATASET
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  STUDENT ENGAGEMENT PROFILES – K-MEANS CLUSTERING")
print("=" * 65)

print("\n[1] Loading dataset ...")
df = pd.read_csv(DATASET_PATH)

# ── First five records ────────────────────────────────────────────────────────
print("\n── First five records ──────────────────────────────────────────")
print(df.head().to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# 3. DATA QUALITY CHECK
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2] Data Quality Check ...")
missing = df.isnull().sum()
duplicates = df.duplicated().sum()

print(f"   Missing values per column:\n{missing.to_string()}")
print(f"   Duplicate rows : {duplicates}")

if missing.sum() > 0:
    print("   ⚠  Dropping rows with missing values.")
    df.dropna(inplace=True)

if duplicates > 0:
    print("   ⚠  Dropping duplicate rows.")
    df.drop_duplicates(inplace=True)

print(f"   ✔  Dataset shape after cleaning: {df.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. FEATURE SELECTION
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3] Selecting features for clustering ...")

FEATURES = [
    "attendance_rate",
    "assignment_submission_rate",
    "platform_sessions_per_week",
    "assessment_average",
]

X = df[FEATURES].copy()
print(f"   Features selected: {FEATURES}")
print(f"\n── Descriptive statistics ──────────────────────────────────────")
print(X.describe().round(2).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 5. FEATURE STANDARDISATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n[4] Standardising features using StandardScaler ...")
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("   ✔  Standardisation complete (mean≈0, std≈1 per feature).")


# ══════════════════════════════════════════════════════════════════════════════
# 6. ELBOW METHOD – DETERMINE OPTIMAL K
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5] Running Elbow Method (K = 1 to 10) ...")

inertias = []
k_range  = range(1, 11)

for k in k_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# ── Plot Elbow Method ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(k_range, inertias, marker="o", color="#2196F3", linewidth=2.5,
        markersize=8, markerfacecolor="white", markeredgewidth=2)
ax.axvline(x=3, color="#E53935", linestyle="--", linewidth=1.8,
           label="Selected K = 3")
ax.set_title("Elbow Method – Optimal Number of Clusters",
             fontsize=14, fontweight="bold", pad=14)
ax.set_xlabel("Number of Clusters (K)", fontsize=12)
ax.set_ylabel("Within-Cluster Sum of Squares (Inertia)", fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
elbow_path = os.path.join(OUTPUT_DIR, "elbow_method.png")
plt.savefig(elbow_path, dpi=150)
plt.close()
print(f"   ✔  Elbow chart saved → {elbow_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. K-MEANS CLUSTERING  (K = 3)
# ══════════════════════════════════════════════════════════════════════════════
K = 3
print(f"\n[6] Applying K-Means clustering with K = {K} ...")

kmeans = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=42)
kmeans.fit(X_scaled)

df["cluster"] = kmeans.labels_
print("   ✔  Cluster labels assigned to every student.")


# ══════════════════════════════════════════════════════════════════════════════
# 8. CLUSTER CENTROIDS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[7] Cluster centroids (standardised feature space):")
centroids_df = pd.DataFrame(kmeans.cluster_centers_,
                             columns=FEATURES,
                             index=[f"Cluster {i}" for i in range(K)])
print(centroids_df.round(3).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 9. CLUSTER SUMMARIES
# ══════════════════════════════════════════════════════════════════════════════
print("\n[8] Cluster summaries (original scale) ...")

summary = df.groupby("cluster")[FEATURES].mean().round(2)
summary["count"] = df.groupby("cluster")["student_id"].count()
print(summary.to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 10. NAME THE CLUSTERS  (based on actual summary values)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[9] Interpreting and naming clusters ...")

# Sort clusters by combined engagement proxy:
# high attendance + high submission + high sessions → Consistently Engaged
engagement_score = (
    summary["attendance_rate"] * 0.3
    + summary["assignment_submission_rate"] * 0.3
    + summary["platform_sessions_per_week"] * 20   # scale sessions to ~100
    + summary["assessment_average"] * 0.2
)

ranked = engagement_score.sort_values(ascending=False).index.tolist()

# ranked[0] → highest engagement  → "Consistently Engaged"
# ranked[2] → lowest overall       → decide between Irregular or Low Platform

# Distinguish Irregular vs Low Platform by platform_sessions_per_week
# Cluster with VERY LOW sessions but decent attendance → "Low Platform Activity"
mid_cluster = ranked[1]
low_cluster = ranked[2]

sessions_mid = summary.loc[mid_cluster, "platform_sessions_per_week"]
sessions_low = summary.loc[low_cluster, "platform_sessions_per_week"]
att_mid      = summary.loc[mid_cluster, "attendance_rate"]
att_low      = summary.loc[low_cluster, "attendance_rate"]

# If the "low" cluster has lower sessions than the mid one, it is the
# "Low Platform Activity but Steady Attendance" group
if sessions_low < sessions_mid and att_low >= att_mid - 5:
    name_map = {
        ranked[0]: "Consistently Engaged",
        ranked[1]: "Irregular Participation",
        ranked[2]: "Low Platform Activity but Steady Attendance",
    }
else:
    name_map = {
        ranked[0]: "Consistently Engaged",
        ranked[1]: "Low Platform Activity but Steady Attendance",
        ranked[2]: "Irregular Participation",
    }

df["cluster_name"] = df["cluster"].map(name_map)

# ── Print final profile summary ───────────────────────────────────────────────
print("\n" + "=" * 65)
print("  FINAL CLUSTER PROFILES")
print("=" * 65)

for cluster_id, name in name_map.items():
    group = df[df["cluster"] == cluster_id]
    print(f"\n  Cluster {cluster_id} → {name}")
    print(f"  {'─' * 55}")
    print(f"  Number of students      : {len(group)}")
    print(f"  Avg attendance rate     : {group['attendance_rate'].mean():.1f}%")
    print(f"  Avg submission rate     : {group['assignment_submission_rate'].mean():.1f}%")
    print(f"  Avg platform sessions   : {group['platform_sessions_per_week'].mean():.1f} / week")
    print(f"  Avg assessment average  : {group['assessment_average'].mean():.1f}%")


# ── Overall statistics ─────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  OVERALL RESULTS")
print("=" * 65)
print(f"  Total students   : {len(df)}")
print(f"  Number of clusters: {K}")
for name in name_map.values():
    n = (df["cluster_name"] == name).sum()
    print(f"  {name:45s}: {n} students")


# ══════════════════════════════════════════════════════════════════════════════
# 11. VISUALISATION 2 – SCATTER PLOT  (PCA reduced to 2D)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[10] Generating scatter plot of student clusters ...")

pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_scaled)

df["pca1"] = X_2d[:, 0]
df["pca2"] = X_2d[:, 1]

fig, ax = plt.subplots(figsize=(10, 6))

for idx, (cluster_id, name) in enumerate(name_map.items()):
    subset = df[df["cluster"] == cluster_id]
    ax.scatter(subset["pca1"], subset["pca2"],
               label=f"Cluster {cluster_id}: {name}",
               color=PALETTE[idx], alpha=0.75, edgecolors="white",
               linewidths=0.5, s=70)

# Mark centroids
centroids_2d = pca.transform(kmeans.cluster_centers_)
ax.scatter(centroids_2d[:, 0], centroids_2d[:, 1],
           marker="X", s=200, color="black", zorder=5,
           label="Centroids")

ax.set_title("Student Engagement Clusters (PCA Projection)",
             fontsize=14, fontweight="bold", pad=14)
ax.set_xlabel(f"PCA Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)",
              fontsize=11)
ax.set_ylabel(f"PCA Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)",
              fontsize=11)
ax.legend(fontsize=9, loc="best")
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
scatter_path = os.path.join(OUTPUT_DIR, "student_clusters.png")
plt.savefig(scatter_path, dpi=150)
plt.close()
print(f"   ✔  Scatter plot saved → {scatter_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 12. VISUALISATION 3 – BAR CHART – STUDENTS PER CLUSTER
# ══════════════════════════════════════════════════════════════════════════════
print("\n[11] Generating cluster distribution bar chart ...")

cluster_counts = (
    df.groupby("cluster")["cluster_name"]
    .first()
    .reset_index()
    .merge(df["cluster"].value_counts().reset_index(), on="cluster")
)
cluster_counts.columns = ["cluster", "cluster_name", "count"]
cluster_counts = cluster_counts.sort_values("cluster")

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(cluster_counts["cluster_name"],
              cluster_counts["count"],
              color=PALETTE[:len(cluster_counts)],
              edgecolor="white", linewidth=1.2, width=0.5)

for bar, count in zip(bars, cluster_counts["count"]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(count), ha="center", va="bottom",
            fontsize=12, fontweight="bold")

ax.set_title("Number of Students in Each Engagement Cluster",
             fontsize=14, fontweight="bold", pad=14)
ax.set_xlabel("Cluster Profile", fontsize=12)
ax.set_ylabel("Number of Students", fontsize=12)
ax.set_ylim(0, cluster_counts["count"].max() + 8)

# Wrap long x-axis labels
labels = [t.get_text() for t in ax.get_xticklabels()]
wrapped = [lbl.replace(" but ", "\nbut ") for lbl in labels]
ax.set_xticklabels(wrapped, fontsize=10)

ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
bar_path = os.path.join(OUTPUT_DIR, "cluster_distribution.png")
plt.savefig(bar_path, dpi=150)
plt.close()
print(f"   ✔  Distribution bar chart saved → {bar_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 13. VISUALISATION 4 – CLUSTER PROFILE COMPARISON (Grouped Bar Chart)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[12] Generating cluster profile comparison chart ...")

profile_summary = (
    df.groupby("cluster_name")[FEATURES].mean().round(2)
)

# Normalise platform_sessions to 0–100 scale for fair visual comparison
profile_display = profile_summary.copy()
max_sessions = df["platform_sessions_per_week"].max()
profile_display["platform_sessions_per_week"] = (
    profile_display["platform_sessions_per_week"] / max_sessions * 100
)

metrics = [
    "attendance_rate",
    "assignment_submission_rate",
    "platform_sessions_per_week",   # displayed as 0–100 normalised
    "assessment_average",
]
metric_labels = [
    "Attendance Rate (%)",
    "Submission Rate (%)",
    "Platform Sessions\n(normalised 0–100)",
    "Assessment\nAverage (%)",
]

x      = np.arange(len(metrics))
width  = 0.25
names  = profile_display.index.tolist()

fig, ax = plt.subplots(figsize=(12, 6))

for i, (name, colour) in enumerate(zip(names, PALETTE)):
    values = [profile_display.loc[name, m] for m in metrics]
    rects = ax.bar(x + i * width, values, width,
                   label=name, color=colour,
                   edgecolor="white", linewidth=0.8)
    for rect, val in zip(rects, values):
        ax.text(rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.8,
                f"{val:.0f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold")

ax.set_title("Cluster Profile Comparison – Average Feature Values",
             fontsize=14, fontweight="bold", pad=14)
ax.set_ylabel("Score / Value", fontsize=12)
ax.set_xticks(x + width)
ax.set_xticklabels(metric_labels, fontsize=10)
ax.set_ylim(0, 115)
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
profile_path = os.path.join(OUTPUT_DIR, "cluster_profiles.png")
plt.savefig(profile_path, dpi=150)
plt.close()
print(f"   ✔  Profile comparison chart saved → {profile_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 14. SAVE CLUSTERED DATASET
# ══════════════════════════════════════════════════════════════════════════════
print("\n[13] Saving clustered dataset ...")

# Drop helper PCA columns from saved file
save_cols = [
    "student_id",
    "attendance_rate",
    "assignment_submission_rate",
    "platform_sessions_per_week",
    "assessment_average",
    "cluster",
    "cluster_name",
]
clustered_path = os.path.join(RESULTS_DIR, "clustered_students.csv")
df[save_cols].to_csv(clustered_path, index=False)
print(f"   ✔  Clustered dataset saved → {clustered_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 15. FINAL SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  FINAL SUMMARY REPORT")
print("=" * 65)
print(f"  Total students analysed  : {len(df)}")
print(f"  Number of clusters       : {K}")
print(f"  Features used            : {', '.join(FEATURES)}")
print(f"  Output folder            : {OUTPUT_DIR}")
print(f"  Results folder           : {RESULTS_DIR}")

print("\n  Cluster Profiles:")
print("  " + "-" * 60)
descriptions = {
    "Consistently Engaged":
        "High attendance, high submission rate, frequent platform usage.\n"
        "    Strong academic performance. These students are actively\n"
        "    involved in all learning activities.",

    "Irregular Participation":
        "Inconsistent attendance and submission. Variable platform\n"
        "    activity. These students may benefit from additional\n"
        "    support and re-engagement strategies.",

    "Low Platform Activity but Steady Attendance":
        "Regular class attendance but minimal use of the digital\n"
        "    learning platform. Submission rates are moderate.\n"
        "    May prefer face-to-face learning; online resources\n"
        "    could be better introduced to this group.",
}

for name, desc in descriptions.items():
    n = (df["cluster_name"] == name).sum()
    print(f"\n  ► {name}  ({n} students)")
    print(f"    {desc}")

print("\n" + "=" * 65)
print("  All tasks completed successfully.")
print("=" * 65 + "\n")
