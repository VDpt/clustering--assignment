"""
main.py
-------
Entry point for the Clustering Algorithms Project.

Provides an interactive menu to run any of the eight clustering algorithms
individually or all at once, with a final side-by-side comparison plot.

Run from the project root:
    python main.py
"""

import sys
from pathlib import Path

# Ensure the project root is on the Python path so all imports resolve correctly
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Algorithm registry ────────────────────────────────────────────────────────
# Lazy imports — only load a module when the user selects it

def _run_kmeans():
    from algorithms.kmeans import run
    return run(k=3)

def _run_kmedoids():
    from algorithms.kmedoids import run
    return run(k=3)

def _run_agglomerative():
    from algorithms.agglomerative import run
    return run(k=6)

def _run_divisive():
    from algorithms.divisive import run
    return run(k=6)

def _run_dbscan():
    from algorithms.dbscan import run
    return run(eps=0.6, min_samples=8)

def _run_hdbscan():
    from algorithms.hdbscan_clustering import run
    return run(min_cluster_size=10)

def _run_gmm():
    from algorithms.gaussian_mixture import run
    return run(k=6)

def _run_spectral():
    from algorithms.spectral import run
    return run(k=6)


MENU = {
    "1": ("K-Means                  [Centroid-Based]",       _run_kmeans),
    "2": ("K-Medoids                [Centroid-Based]",       _run_kmedoids),
    "3": ("Agglomerative Clustering [Hierarchical]",         _run_agglomerative),
    "4": ("Divisive Clustering      [Hierarchical]",         _run_divisive),
    "5": ("DBSCAN                   [Density-Based]",        _run_dbscan),
    "6": ("HDBSCAN                  [Density-Based]",        _run_hdbscan),
    "7": ("Gaussian Mixture Models  [Model-Based]",          _run_gmm),
    "8": ("Spectral Clustering      [Graph-Based]",          _run_spectral),
    "9": ("Run All Algorithms",                              None),
    "0": ("Exit",                                           None),
}


# ── Comparison plot ───────────────────────────────────────────────────────────

def _save_comparison(results: list):
    """Generate and save the 2×4 comparison grid."""
    # Filter out any None results (algorithms that failed)
    valid = [r for r in results if r is not None]
    if not valid:
        print("  No results to compare.")
        return
    from utils.visualization import plot_comparison
    out = plot_comparison(valid, filename="comparison.png")
    print(f"\n  Comparison plot saved → {out}")


# ── Menu display ──────────────────────────────────────────────────────────────

def _print_menu():
    print("\n" + "╔" + "═" * 57 + "╗")
    print("║      CLUSTERING ALGORITHMS — MAIN MENU               ║")
    print("╠" + "═" * 57 + "╣")
    for key, (label, _) in MENU.items():
        print(f"║  [{key}]  {label:<49}║")
    print("╚" + "═" * 57 + "╝")


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    print("\n  Welcome to the Clustering Algorithms Project")
    print("  ─────────────────────────────────────────────")
    print("  Dataset: datasets/clustering_dataset.csv")
    print("  Plots  : results/plots/")

    while True:
        _print_menu()
        choice = input("\n  Enter your choice: ").strip()

        if choice not in MENU:
            print("  [!] Invalid choice. Please enter a number from the menu.")
            continue

        label, func = MENU[choice]

        if choice == "0":
            print("\n  Goodbye.\n")
            break

        elif choice == "9":
            # Run all algorithms and collect results for comparison
            print("\n  Running all 8 algorithms...\n")
            all_results = []
            for key in ["1", "2", "3", "4", "5", "6", "7", "8"]:
                _, fn = MENU[key]
                try:
                    result = fn()
                    all_results.append(result)
                except Exception as e:
                    print(f"  [Error] {MENU[key][0].strip()} failed: {e}")
                    all_results.append(None)

            print("\n  Generating comparison plot ...")
            _save_comparison(all_results)
            print("\n  All algorithms complete.")

        else:
            try:
                func()
            except Exception as e:
                print(f"\n  [Error] {label.strip()} failed: {e}")
                import traceback
                traceback.print_exc()

        input("\n  Press Enter to return to the menu...")


if __name__ == "__main__":
    main()
