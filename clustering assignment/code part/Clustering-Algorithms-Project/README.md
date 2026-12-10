# Clustering Algorithms Project

A complete Python implementation of eight clustering algorithms across five
algorithm families, built for a university assignment.

## Algorithms Covered

| # | Algorithm | Family |
|---|-----------|--------|
| 1 | K-Means | Centroid-Based |
| 2 | K-Medoids | Centroid-Based |
| 3 | Agglomerative Clustering | Hierarchical |
| 4 | Divisive Clustering | Hierarchical |
| 5 | DBSCAN | Density-Based |
| 6 | HDBSCAN | Density-Based |
| 7 | Gaussian Mixture Models | Model/Distribution-Based |
| 8 | Spectral Clustering | Graph-Based |

## Project Structure

```
Clustering-Algorithms-Project/
├── main.py                        # Interactive menu
├── _run_all.py                    # Non-interactive: runs all 8 algorithms
├── requirements.txt
├── README.md
├── algorithms/
│   ├── kmeans.py
│   ├── kmedoids.py
│   ├── agglomerative.py
│   ├── divisive.py
│   ├── dbscan.py
│   ├── hdbscan_clustering.py
│   ├── gaussian_mixture.py
│   └── spectral.py
├── datasets/
│   └── clustering_dataset.csv     # 440 observations, 2 features
├── results/
│   ├── plots/                     # All generated PNG visualizations
│   └── outputs/
└── utils/
    ├── data_loader.py
    └── visualization.py
```

## Setup

```bash
pip install -r requirements.txt
```

## Running the Project

**Interactive menu:**
```bash
python main.py
```

**Run all algorithms non-interactively:**
```bash
python _run_all.py
```

**Run a single algorithm directly:**
```bash
python algorithms/kmeans.py
python algorithms/dbscan.py
# etc.
```

## Dataset

`datasets/clustering_dataset.csv` contains 440 observations with two features
(`x`, `y`) and a reference `true_label` column (not used by any algorithm).

The data includes:
- Three well-separated Gaussian blobs (labels 0, 1, 2)
- Two interleaved half-moon shapes (labels 3, 4)
- One concentric ring (label 5)
- 20 random noise/outlier points (label -1)

## Output

All plots are saved to `results/plots/`:

| File | Description |
|------|-------------|
| `kmeans.png` | K-Means scatter plot |
| `kmedoids.png` | K-Medoids scatter plot |
| `agglomerative.png` | Agglomerative scatter plot |
| `agglomerative_dendrogram.png` | Merge hierarchy dendrogram |
| `divisive.png` | Divisive scatter plot |
| `dbscan.png` | DBSCAN with noise points |
| `hdbscan.png` | HDBSCAN with noise points |
| `gaussian_mixture.png` | GMM with confidence ellipses |
| `spectral.png` | Spectral clustering |
| `comparison.png` | 2×4 side-by-side comparison grid |
