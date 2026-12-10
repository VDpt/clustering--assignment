"""
kmeans_clustering.py
--------------------
K-Means Clustering implemented from scratch in Python.

Dataset: Illustrative student engagement data with two features:
         - Mathematics Score
         - Programming Score

This implementation follows the three core K-Means operations:
  1. Assign each observation to its nearest centroid.
  2. Recalculate each centroid as the mean of its assigned observations.
  3. Repeat until assignments stop changing or max iterations is reached.

NOTE: This dataset is illustrative. No scikit-learn KMeans is used.
"""

import numpy as np
import matplotlib.pyplot as plt
import random


# =============================================================================
# 1. EUCLIDEAN DISTANCE
# =============================================================================

def euclidean_distance(point1, point2):
    """
    Calculate the Euclidean distance between two observations.

    Parameters:
        point1 (array-like): First observation (e.g. [math_score, prog_score]).
        point2 (array-like): Second observation.

    Returns:
        float: The straight-line distance between the two points.
    """
    point1 = np.array(point1, dtype=float)
    point2 = np.array(point2, dtype=float)
    return np.sqrt(np.sum((point1 - point2) ** 2))


# =============================================================================
# 2. INITIALIZE CENTROIDS
# =============================================================================

def initialize_centroids(data, k):
    """
    Randomly select K observations from the dataset as initial centroids.

    Parameters:
        data (np.ndarray): Dataset of shape (n_samples, n_features).
        k (int): Number of clusters.

    Returns:
        np.ndarray: Array of K initial centroids, shape (k, n_features).

    Raises:
        ValueError: If k is less than 1 or greater than the number of samples.
    """
    n_samples = data.shape[0]

    if k < 1:
        raise ValueError("K must be at least 1.")
    if k > n_samples:
        raise ValueError(
            f"K ({k}) cannot exceed the number of observations ({n_samples})."
        )

    # Pick K unique random indices without replacement
    random_indices = random.sample(range(n_samples), k)
    centroids = data[random_indices].copy()
    return centroids


# =============================================================================
# 3. ASSIGN CLUSTERS
# =============================================================================

def assign_clusters(data, centroids):
    """
    Assign each observation to the index of its nearest centroid.

    For every observation, calculate its distance to all centroids and
    assign it to the centroid with the smallest distance.

    Parameters:
        data (np.ndarray): Dataset of shape (n_samples, n_features).
        centroids (np.ndarray): Current centroids, shape (k, n_features).

    Returns:
        np.ndarray: Integer array of cluster assignments, shape (n_samples,).
    """
    assignments = []

    for observation in data:
        # Calculate distance from this observation to every centroid
        distances = [euclidean_distance(observation, c) for c in centroids]
        # Assign to the nearest centroid (index of minimum distance)
        nearest = int(np.argmin(distances))
        assignments.append(nearest)

    return np.array(assignments)


# =============================================================================
# 4. CALCULATE CENTROIDS
# =============================================================================

def calculate_centroids(data, assignments, k):
    """
    Recalculate each centroid as the coordinate-wise mean of its assigned
    observations.

    If a cluster is empty, its centroid is kept at zero (safe fallback).

    Parameters:
        data (np.ndarray): Dataset of shape (n_samples, n_features).
        assignments (np.ndarray): Cluster assignments, shape (n_samples,).
        k (int): Number of clusters.

    Returns:
        np.ndarray: Updated centroids, shape (k, n_features).
    """
    n_features = data.shape[1]
    new_centroids = np.zeros((k, n_features))

    for cluster_index in range(k):
        # Select all observations assigned to this cluster
        cluster_points = data[assignments == cluster_index]

        if len(cluster_points) == 0:
            # Empty cluster: keep centroid at zero
            print(f"  Warning: Cluster {cluster_index + 1} is empty.")
            new_centroids[cluster_index] = np.zeros(n_features)
        else:
            # New centroid = mean of all observations in this cluster
            new_centroids[cluster_index] = np.mean(cluster_points, axis=0)

    return new_centroids


# =============================================================================
# 5. K-MEANS ALGORITHM
# =============================================================================

def kmeans(data, k=2, max_iterations=100, tolerance=1e-4):
    """
    Execute the complete K-Means algorithm.

    Steps:
      1. Initialize K centroids randomly.
      2. Assign every observation to its nearest centroid.
      3. Recalculate centroids as the mean of assigned observations.
      4. Repeat steps 2-3 until centroids move less than `tolerance`
         or `max_iterations` is reached.

    Parameters:
        data (np.ndarray): Dataset of shape (n_samples, n_features).
        k (int): Number of clusters. Default is 2.
        max_iterations (int): Maximum number of iterations. Default is 100.
        tolerance (float): Convergence threshold for centroid movement.

    Returns:
        assignments (np.ndarray): Final cluster label for each observation.
        centroids (np.ndarray): Final centroid coordinates.
        iteration (int): Number of iterations completed.
    """
    if not isinstance(data, np.ndarray):
        data = np.array(data, dtype=float)

    print(f"\nStarting K-Means: K={k}, max_iterations={max_iterations}, tolerance={tolerance}")
    print(f"Dataset: {data.shape[0]} observations, {data.shape[1]} features\n")

    # Step 1: Initialize centroids
    centroids = initialize_centroids(data, k)
    print("Initial centroids:")
    for i, c in enumerate(centroids):
        print(f"  Centroid {i + 1}: {c}")
    print()

    assignments = np.zeros(data.shape[0], dtype=int)

    for iteration in range(1, max_iterations + 1):
        # Step 2: Assign each observation to its nearest centroid
        new_assignments = assign_clusters(data, centroids)

        # Step 3: Recalculate centroids
        new_centroids = calculate_centroids(data, new_assignments, k)

        # Measure how much the centroids moved
        centroid_shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))

        assignments = new_assignments
        centroids = new_centroids

        print(f"  Iteration {iteration:3d}  |  Centroid shift: {centroid_shift:.6f}")

        # Step 4: Stop if centroids have stabilised
        if centroid_shift < tolerance:
            print(
                f"\nConverged after {iteration} iteration(s). "
                f"Shift ({centroid_shift:.6f}) < tolerance ({tolerance})."
            )
            break
    else:
        print(f"\nReached max iterations ({max_iterations}).")

    return assignments, centroids, iteration


# =============================================================================
# 6. DISPLAY RESULTS
# =============================================================================

def display_results(data, assignments, centroids, feature_names, student_names):
    """
    Display the final clustering results in the console.

    Parameters:
        data (np.ndarray): Dataset of shape (n_samples, n_features).
        assignments (np.ndarray): Final cluster label for each observation.
        centroids (np.ndarray): Final centroid coordinates.
        feature_names (list): Names of the features (columns).
        student_names (list): Identifier for each observation.
    """
    k = centroids.shape[0]

    print("\n" + "=" * 58)
    print("              FINAL CLUSTERING RESULTS")
    print("=" * 58)

    for cluster_index in range(k):
        print(f"\n  Cluster {cluster_index + 1}:")
        header = f"  {'Student':<14}" + "".join(f"  {n:>18}" for n in feature_names)
        print(header)
        print("  " + "-" * 54)

        members = np.where(assignments == cluster_index)[0]
        for idx in members:
            row = f"  {student_names[idx]:<14}" + "".join(f"  {data[idx, j]:>18.1f}" for j in range(len(feature_names)))
            print(row)

    print("\n" + "=" * 58)
    print("              FINAL CENTROID COORDINATES")
    print("=" * 58)
    for i, centroid in enumerate(centroids):
        coords = ",  ".join(f"{feature_names[j]}: {centroid[j]:.2f}" for j in range(len(feature_names)))
        print(f"  Centroid {i + 1}: {coords}")
    print("=" * 58)


# =============================================================================
# 7. VISUALIZATION
# =============================================================================

def visualize_clusters(data, assignments, centroids, feature_names, output_path="kmeans_result.png"):
    """
    Generate a scatter plot of the clustering result and save it as a PNG.

    Parameters:
        data (np.ndarray): Dataset of shape (n_samples, n_features).
        assignments (np.ndarray): Final cluster label for each observation.
        centroids (np.ndarray): Final centroid coordinates.
        feature_names (list): [x_axis_name, y_axis_name].
        output_path (str): File path for the saved PNG.
    """
    k = centroids.shape[0]
    colours = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]

    fig, ax = plt.subplots(figsize=(8, 6))

    for cluster_index in range(k):
        mask = assignments == cluster_index
        ax.scatter(
            data[mask, 0],
            data[mask, 1],
            color=colours[cluster_index % len(colours)],
            label=f"Cluster {cluster_index + 1}",
            s=100,
            edgecolors="white",
            linewidths=0.6,
            zorder=2,
        )

    # Mark final centroid positions
    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        color="black",
        marker="X",
        s=220,
        zorder=3,
        label="Centroids",
    )

    ax.set_xlabel(feature_names[0], fontsize=12)
    ax.set_ylabel(feature_names[1], fontsize=12)
    ax.set_title("K-Means Clustering — Student Engagement", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"\nVisualization saved to '{output_path}'")


# =============================================================================
# 8. DATASET
# =============================================================================

def load_dataset():
    """
    Define an illustrative student engagement dataset.

    NOTE: This is an illustrative dataset created for demonstration purposes
    because no lecturer-provided dataset was supplied. It contains 14 students
    with two numerical features: Mathematics Score and Programming Score.

    Returns:
        data (np.ndarray): Shape (14, 2).
        student_names (list): Student identifiers.
        feature_names (list): ['Mathematics Score', 'Programming Score'].
    """
    student_names = [
        "Student 01", "Student 02", "Student 03", "Student 04",
        "Student 05", "Student 06", "Student 07", "Student 08",
        "Student 09", "Student 10", "Student 11", "Student 12",
        "Student 13", "Student 14",
    ]

    # [Mathematics Score, Programming Score]
    # Group A: High performers
    # Group B: Lower performers
    raw_data = [
        [85, 90],
        [88, 85],
        [90, 92],
        [82, 88],
        [87, 84],
        [91, 95],
        [84, 89],
        [30, 35],
        [28, 40],
        [35, 30],
        [40, 38],
        [32, 33],
        [29, 36],
        [38, 42],
    ]

    data = np.array(raw_data, dtype=float)
    feature_names = ["Mathematics Score", "Programming Score"]
    return data, student_names, feature_names


# =============================================================================
# 9. MAIN
# =============================================================================

def main():
    data, student_names, feature_names = load_dataset()

    print("=" * 58)
    print("   K-MEANS CLUSTERING — STUDENT ENGAGEMENT EXAMPLE")
    print("=" * 58)
    print("\nNOTE: Illustrative dataset (no lecturer-provided data available).\n")
    print(f"{'Student':<14}  {feature_names[0]:>18}  {feature_names[1]:>18}")
    print("-" * 56)
    for i, name in enumerate(student_names):
        print(f"{name:<14}  {data[i, 0]:>18.1f}  {data[i, 1]:>18.1f}")

    # Allow the user to choose K; default is 2
    try:
        k_input = input("\nEnter the number of clusters K (default = 2): ").strip()
        k = int(k_input) if k_input else 2
        if k < 1:
            raise ValueError
    except ValueError:
        print("Invalid input. Using K = 2.")
        k = 2

    # Fix seed for reproducibility
    random.seed(42)
    np.random.seed(42)

    # Run K-Means
    assignments, centroids, iterations_done = kmeans(data, k=k, max_iterations=100, tolerance=1e-4)

    # Show results
    display_results(data, assignments, centroids, feature_names, student_names)

    # Save plot
    visualize_clusters(data, assignments, centroids, feature_names, output_path="kmeans_result.png")

    print(f"\nDone. Total iterations completed: {iterations_done}")


if __name__ == "__main__":
    main()
