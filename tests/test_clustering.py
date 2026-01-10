import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.clustering import (
    run_kmeans, run_agglomerative, run_dbscan, sweep_dbscan_eps,
    multi_stage_agglomerative, find_optimal_k_elbow,
)


def _make_blobs(n_per_cluster=50, n_clusters=4, dim=8, spacing=8, seed=0):
    rng = np.random.RandomState(seed)
    blocks = [rng.randn(n_per_cluster, dim) + i * spacing for i in range(n_clusters)]
    X = np.vstack(blocks)
    true_labels = np.repeat(np.arange(n_clusters), n_per_cluster)
    return X, true_labels


def test_kmeans_recovers_blobs():
    X, true_labels = _make_blobs()
    labels = run_kmeans(X, k=4)
    assert adjusted_rand_score(true_labels, labels) > 0.9


def test_agglomerative_recovers_blobs():
    X, true_labels = _make_blobs()
    labels = run_agglomerative(X, k=4)
    assert adjusted_rand_score(true_labels, labels) > 0.9


def test_dbscan_sweep_finds_clusters():
    X, true_labels = _make_blobs()
    labels, eps = sweep_dbscan_eps(X, np.linspace(0.5, 5, 15))
    assert labels is not None
    assert len(set(labels)) - (1 if -1 in labels else 0) >= 2


def test_multi_stage_agglomerative_recovers_blobs():
    """Lerato & Niesler (2015) MAHC should match standard agglomerative
    clustering quality on well-separated data."""
    X, true_labels = _make_blobs(n_per_cluster=100, n_clusters=5, spacing=8)
    labels = multi_stage_agglomerative(X, k=5, n_subsets=4)
    assert (labels != -1).all(), "every point should be assigned to a final cluster"
    assert adjusted_rand_score(true_labels, labels) > 0.8


def test_multi_stage_agglomerative_falls_back_on_small_data():
    """When n_samples is too small for the divide-and-conquer split to be
    worthwhile, it should fall back to standard agglomerative clustering
    rather than erroring out."""
    X, true_labels = _make_blobs(n_per_cluster=5, n_clusters=3, spacing=10)
    labels = multi_stage_agglomerative(X, k=3, n_subsets=8)
    assert len(labels) == len(X)
    assert (labels != -1).all()


def test_find_optimal_k_elbow_recovers_true_k():
    """Herdiana et al. (2025) elbow method should find the true number of
    well-separated clusters."""
    X, true_labels = _make_blobs(n_per_cluster=100, n_clusters=5, spacing=8)
    result = find_optimal_k_elbow(X, k_range=range(2, 10))
    assert result["best_k"] == 5
    assert len(result["inertias"]) == len(result["k_values"])


def test_find_optimal_k_elbow_returns_valid_structure():
    X, _ = _make_blobs(n_per_cluster=30, n_clusters=3, spacing=6)
    result = find_optimal_k_elbow(X, k_range=range(2, 6))
    assert "best_k" in result
    assert result["best_k"] in range(2, 6)
    assert isinstance(result["bend_angles"], dict)
