import numpy as np
from src.dimensionality import (
    select_pca_dimension, select_pca_dimension_mle, select_pca_dimension_variance_elbow,
)


def test_minka_mle_recovers_true_low_rank_structure():
    rng = np.random.RandomState(0)
    # 300 samples, ambient dim 200, but constructed from a rank-50 signal
    true_rank = 50
    X = rng.randn(300, true_rank) @ rng.randn(true_rank, 200)
    result = select_pca_dimension(X)
    assert result["method"] == "minka_mle"
    # Should be close to the true rank (exact recovery isn't guaranteed on
    # noisy/finite data, but it should be in the right ballpark)
    assert abs(result["n_components"] - true_rank) <= 10


def test_falls_back_to_variance_elbow_when_d_exceeds_n():
    rng = np.random.RandomState(0)
    X = rng.randn(20, 384)  # far fewer samples than dimensions
    result = select_pca_dimension(X)
    assert "variance_elbow_fallback" in result["method"]
    assert result["n_components"] > 0
    assert result["n_components"] < 20


def test_variance_elbow_respects_threshold():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 20)
    n_components = select_pca_dimension_variance_elbow(X, variance_threshold=0.90)
    assert 1 <= n_components <= 19


def test_falls_back_gracefully_on_sklearn_mle_numerical_instability():
    """Regression test: scikit-learn's PCA(n_components='mle') can raise
    ValueError('math domain error') on some higher-dimensional spectra
    (observed on real 458-dim fused audio+lyrics features). This must be
    caught and fall back to the variance-elbow method, not crash the
    pipeline."""
    import src.dimensionality as dim_module
    from sklearn.decomposition import PCA as RealPCA

    rng = np.random.RandomState(0)
    X = rng.randn(500, 100)

    class FakePCA:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        def fit(self, X):
            if self.kwargs.get("n_components") == "mle":
                raise ValueError("math domain error")
            real = RealPCA(**self.kwargs)
            real.fit(X)
            self.explained_variance_ratio_ = real.explained_variance_ratio_
            self.n_components_ = real.n_components_
            return self

    original_pca = dim_module.PCA
    try:
        dim_module.PCA = FakePCA
        result = dim_module.select_pca_dimension(X)
    finally:
        dim_module.PCA = original_pca  # always restore, even if the test fails

    assert "variance_elbow_fallback" in result["method"]
    assert "math domain error" in result["method"]
    assert result["n_components"] > 0
