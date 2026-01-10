import numpy as np
from src.evaluation import evaluate_clustering, cluster_purity


def test_evaluate_clustering_basic():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 10)
    labels = rng.randint(0, 4, 100)
    result = evaluate_clustering(X, labels)
    assert result["n_clusters"] == len(set(labels))
    assert -1.0 <= result["silhouette"] <= 1.0
    assert result["davies_bouldin"] >= 0


def test_evaluate_clustering_with_true_labels():
    rng = np.random.RandomState(0)
    X = rng.randn(60, 5)
    labels = rng.randint(0, 3, 60)
    true_labels = rng.randint(0, 3, 60)
    result = evaluate_clustering(X, labels, true_labels)
    assert "ari" in result and "nmi" in result and "purity" in result
    assert 0.0 <= result["purity"] <= 1.0


def test_evaluate_clustering_excludes_dbscan_noise():
    rng = np.random.RandomState(0)
    X = rng.randn(50, 5)
    labels = rng.randint(0, 3, 50)
    labels[:5] = -1  # simulate DBSCAN noise points
    result = evaluate_clustering(X, labels)
    assert result["n_noise_points"] == 5
    assert result["frac_assigned"] == 0.9
    # internal metrics must be computed only on the 45 non-noise points
    assert result["n_clusters"] == len(set(labels[labels != -1]))


def test_evaluate_clustering_single_cluster_returns_none_metrics():
    rng = np.random.RandomState(0)
    X = rng.randn(20, 5)
    labels = np.zeros(20, dtype=int)
    result = evaluate_clustering(X, labels)
    assert result["silhouette"] is None
    assert result["calinski_harabasz"] is None


def test_cluster_purity_perfect_match():
    labels_pred = np.array([0, 0, 1, 1])
    labels_true = np.array([0, 0, 1, 1])
    assert cluster_purity(labels_pred, labels_true) == 1.0


def test_cluster_purity_worst_case():
    # every predicted cluster is a 50/50 split of true classes
    labels_pred = np.array([0, 0, 0, 0])
    labels_true = np.array([0, 0, 1, 1])
    assert cluster_purity(labels_pred, labels_true) == 0.5
