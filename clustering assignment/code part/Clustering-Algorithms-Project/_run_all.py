"""
_run_all.py
-----------
Non-interactive script that runs all 8 algorithms and generates the
comparison plot. Used for testing and verification.

Run from the project root:
    python _run_all.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from algorithms.kmeans import run as kmeans_run
from algorithms.kmedoids import run as kmedoids_run
from algorithms.agglomerative import run as agglomerative_run
from algorithms.divisive import run as divisive_run
from algorithms.dbscan import run as dbscan_run
from algorithms.hdbscan_clustering import run as hdbscan_run
from algorithms.gaussian_mixture import run as gmm_run
from algorithms.spectral import run as spectral_run
from utils.visualization import plot_comparison

results = []

print("\n========================================")
print("  Running all 8 clustering algorithms")
print("========================================")

runners = [
    ("K-Means",          lambda: kmeans_run(k=3)),
    ("K-Medoids",        lambda: kmedoids_run(k=3)),
    ("Agglomerative",    lambda: agglomerative_run(k=6)),
    ("Divisive",         lambda: divisive_run(k=6)),
    ("DBSCAN",           lambda: dbscan_run(eps=0.6, min_samples=8)),
    ("HDBSCAN",          lambda: hdbscan_run(min_cluster_size=10)),
    ("GMM",              lambda: gmm_run(k=6)),
    ("Spectral",         lambda: spectral_run(k=6)),
]

for name, fn in runners:
    try:
        r = fn()
        results.append(r)
    except Exception as e:
        print(f"\n[ERROR] {name} failed: {e}")
        import traceback; traceback.print_exc()
        results.append(None)

valid = [r for r in results if r is not None]
if valid:
    out = plot_comparison(valid, filename="comparison.png")
    print(f"\nComparison plot saved → {out}")

print("\nAll done.")
