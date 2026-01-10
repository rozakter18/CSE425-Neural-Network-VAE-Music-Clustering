"""
Automatic PCA dimension selection.

Grounded in: Hoyle, D. C. (2008). "Automatic PCA Dimension Selection for
High Dimensional Data and Small Sample Sizes." JMLR 9(92):2733-2759.

WHAT HOYLE (2008) ACTUALLY DOES: it starts from Minka's (2000) Bayesian
model-selection criterion for PCA dimensionality — a Laplace approximation
to the model evidence — and shows that this approximation degrades as the
data dimensionality d grows relative to the sample size N. Hoyle derives
additional correction terms in the asymptotic expansion of the evidence
to fix this bias specifically in the high-d / small-N regime.

WHAT THIS MODULE IMPLEMENTS: Minka's original Laplace-approximation MLE
(the method Hoyle's paper builds on and corrects), via scikit-learn's
PCA(n_components='mle'). This is an honest simplification, not a full
reimplementation of Hoyle's finite-sample correction terms — that
derivation is a substantial numerical undertaking on its own and is out
of scope here. The practical effect of skipping Hoyle's correction is
that dimension selection may be *somewhat* less accurate specifically
when d is large relative to N (e.g. the 384-dim raw lyric embeddings
before PCA reduction, if your dataset has only a few hundred tracks).

If you want the full Hoyle correction for the report/thesis, that's a
legitimate "future work" note rather than something silently glossed
over — see NOTES.md.
"""
import numpy as np
from sklearn.decomposition import PCA


def _select_pca_dimension_mle_with_status(X: np.ndarray, random_state: int = 42):
    """Internal: does the actual work, also reports whether it had to
    fall back due to sklearn's numerical instability, so the public
    select_pca_dimension() wrapper can report the TRUE method used
    rather than always labeling it 'minka_mle' even when a fallback
    silently happened underneath."""
    try:
        pca = PCA(n_components="mle", svd_solver="full", random_state=random_state)
        pca.fit(X)
        return pca.n_components_, True, None
    except ValueError as e:
        return select_pca_dimension_variance_elbow(X), False, str(e)


def select_pca_dimension_mle(X: np.ndarray, random_state: int = 42) -> int:
    """Minka's MLE for automatic PCA dimensionality (Hoyle 2008's
    starting point). Returns the selected number of components.

    scikit-learn's implementation of this (PCA(n_components='mle')) has
    a known numerical instability: on some spectra — particularly higher
    dimensional data where eigenvalues can end up very close together or
    near-zero in floating point — its internal likelihood calculation
    hits log(0) or log(negative) and raises ValueError('math domain
    error'). This is a bug in sklearn's implementation, not a property
    of your data. We catch it and fall back to the variance-elbow method
    rather than let one numerically unlucky feature space crash the
    whole pipeline.
    """
    n_samples, n_features = X.shape
    if n_samples <= n_features:
        # Minka's MLE requires n_samples > n_features to be well-defined;
        # fall back to explained-variance elbow in the high-d/small-N
        # regime Hoyle's paper specifically addresses.
        return select_pca_dimension_variance_elbow(X)

    n_components, used_mle, error = _select_pca_dimension_mle_with_status(X, random_state)
    if not used_mle:
        print(f"[dimensionality] Minka MLE hit a numerical instability ({error}); "
              f"falling back to variance-elbow method for this feature space.")
    return n_components


def select_pca_dimension_variance_elbow(X: np.ndarray, variance_threshold: float = 0.90) -> int:
    """Fallback for the d >= N regime where Minka's MLE is undefined:
    smallest number of components explaining >= variance_threshold of
    total variance."""
    pca = PCA(n_components=min(X.shape) - 1)
    pca.fit(X)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative, variance_threshold) + 1)
    return max(1, n_components)


def select_pca_dimension(X: np.ndarray, random_state: int = 42) -> dict:
    """Convenience wrapper: picks the appropriate method based on the
    d vs. N regime and returns both the choice and which method was used,
    so this is traceable in your report/notebook rather than a silent
    black box."""
    n_samples, n_features = X.shape
    if n_samples > n_features:
        n_components, used_mle, error = _select_pca_dimension_mle_with_status(X, random_state)
        if used_mle:
            method = "minka_mle"
        else:
            method = (f"variance_elbow_fallback (Minka MLE raised a numerical "
                      f"instability in sklearn's implementation: {error}; this is a "
                      f"known sklearn issue on some spectra, not a property of the "
                      f"data — see src/dimensionality.py docstring)")
    else:
        n_components = select_pca_dimension_variance_elbow(X)
        method = "variance_elbow_fallback (Minka MLE undefined when d >= N; "
        method += "this is precisely the regime Hoyle 2008 addresses with a "
        method += "corrected Laplace approximation, not reimplemented here)"

    return {
        "n_components": n_components,
        "method": method,
        "n_samples": n_samples,
        "n_features": n_features,
    }
