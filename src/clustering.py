"""Clustering algorithms.

Includes standard K-Means / Agglomerative / DBSCAN wrappers, plus two
methods grounded in specific papers (see docstrings below):

  multi_stage_agglomerative()  -- Lerato, L. & Niesler, T. (2015).
      "Clustering Acoustic Segments Using Multi-Stage Agglomerative
      Hierarchical Clustering." PLoS ONE, 10(10):e0141756.

  find_optimal_k_elbow()       -- Herdiana, I., Kamal, M. A., Triyani,
      Estri, M. N. & Renny. (2025). "A More Precise Elbow Method for
      Optimum K-means Clustering." arXiv:2502.00851.
"""
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN


def run_kmeans(X: np.ndarray, k: int, random_state: int = 42) -> np.ndarray:
    return KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(X)


def run_agglomerative(X: np.ndarray, k: int, linkage: str = "ward") -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)


def run_dbscan(X: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def sweep_dbscan_eps(X: np.ndarray, eps_values, min_samples: int = 5):
    """Try several eps values, return the one that maximizes the fraction
    of points assigned to a non-noise cluster while keeping >=2 clusters.
    DBSCAN is eps-sensitive; a blind default eps=0.5 is meaningless once
    features are standardized/high-dimensional."""
    best_eps, best_labels, best_score = None, None, -1
    for eps in eps_values:
        labels = run_dbscan(X, eps=eps, min_samples=min_samples)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters < 2:
            continue
        frac_assigned = (labels != -1).mean()
        if frac_assigned > best_score:
            best_score = frac_assigned
            best_eps = eps
            best_labels = labels
    return best_labels, best_eps


def multi_stage_agglomerative(X: np.ndarray, k: int, n_subsets: int = 4,
                               linkage: str = "ward", random_state: int = 42) -> np.ndarray:
    """Multi-stage agglomerative hierarchical clustering (MAHC), following
    the divide-and-conquer strategy in:

        Lerato, L. & Niesler, T. (2015). "Clustering Acoustic Segments
        Using Multi-Stage Agglomerative Hierarchical Clustering."
        PLoS ONE, 10(10):e0141756.

    Standard agglomerative clustering has O(N^2) memory/time cost, which
    becomes impractical for large N. The paper's fix: split the dataset
    into independent subsets, cluster each subset separately, then merge
    and re-cluster the resulting cluster representatives. This is a
    single-pass, fixed-subset-count simplification of the paper's fully
    iterative procedure (which re-divides and repeats over several
    rounds) — appropriate for a dataset of a few thousand tracks where
    one divide/merge pass already keeps every sub-problem small, while
    remaining faithful to the paper's core divide-and-conquer mechanism.

    Returns a label array of length N (final merged cluster assignment
    for every original point).
    """
    n_samples = X.shape[0]
    if n_samples < n_subsets * k:
        # Not enough points to make the divide-and-conquer step worthwhile;
        # falls back to a single standard agglomerative pass.
        return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)

    rng = np.random.RandomState(random_state)
    subset_assignment = rng.randint(0, n_subsets, size=n_samples)

    # Stage 1: cluster each subset independently.
    # We ask each subset for more clusters than the final target (k), so
    # stage 2 has enough distinct representatives to meaningfully re-merge.
    per_subset_k = max(k, min(2 * k, n_samples // n_subsets // 2))
    representative_points = []
    representative_subset_idx = []   # which original indices each representative summarizes
    representative_source = []       # (subset_id, local_cluster_id) for bookkeeping

    for subset_id in range(n_subsets):
        idx = np.where(subset_assignment == subset_id)[0]
        if len(idx) < per_subset_k:
            continue
        sub_labels = AgglomerativeClustering(n_clusters=per_subset_k, linkage=linkage).fit_predict(X[idx])
        for local_cluster in range(per_subset_k):
            members = idx[sub_labels == local_cluster]
            if len(members) == 0:
                continue
            centroid = X[members].mean(axis=0)
            representative_points.append(centroid)
            representative_subset_idx.append(members)
            representative_source.append((subset_id, local_cluster))

    representative_points = np.vstack(representative_points)

    # Stage 2: merge — re-cluster the representative centroids into the
    # final k clusters.
    final_rep_labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(representative_points)

    # Propagate final cluster assignment back to every original point via
    # the representative it belonged to in stage 1.
    labels = np.full(n_samples, -1, dtype=int)
    for rep_idx, member_indices in enumerate(representative_subset_idx):
        labels[member_indices] = final_rep_labels[rep_idx]

    return labels


def find_optimal_k_elbow(X: np.ndarray, k_range=range(2, 15), random_state: int = 42) -> dict:
    """Objective elbow-point detection, following:

        Herdiana, I., Kamal, M. A., Triyani, Estri, M. N. & Renny. (2025).
        "A More Precise Elbow Method for Optimum K-means Clustering."
        arXiv:2502.00851.

    Standard elbow-method practice eyeballs a plot of inertia (WCSS) vs. k
    and picks the "bend" by hand. This implements the paper's objective
    alternative: at each interior candidate k, compute the geometric angle
    between the line segment arriving at that point and the one leaving
    it (using the analytic angle-between-vectors formula), and select the
    k whose angle is closest to 90 degrees — the sharpest, most
    elbow-like bend.

    Returns a dict with the chosen k, the full inertia curve, and the
    angle at each interior candidate (so you can plot/verify it, not just
    trust a single number).
    """
    k_values = list(k_range)
    inertias = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    inertias = np.array(inertias)

    angles = {}
    for i in range(1, len(k_values) - 1):
        p_prev = np.array([k_values[i - 1], inertias[i - 1]])
        p_curr = np.array([k_values[i], inertias[i]])
        p_next = np.array([k_values[i + 1], inertias[i + 1]])

        # Normalize the k-axis and inertia-axis to comparable scales before
        # computing the angle, otherwise the vastly different units (k is
        # O(1), inertia can be O(1e4)+) make every angle look ~180 degrees.
        scale = np.array([1.0, max(inertias.max() - inertias.min(), 1e-9) / (max(k_values) - min(k_values))])
        v1 = (p_curr - p_prev) / scale
        v2 = (p_next - p_curr) / scale

        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_angle))
        # angle_deg here is the angle BETWEEN the two segment directions;
        # the "bend" angle (interior angle of the curve at this point) is
        # 180 - angle_deg. We want the bend closest to 90 degrees.
        bend_angle = 180.0 - angle_deg
        angles[k_values[i]] = bend_angle

    if not angles:
        best_k = k_values[len(k_values) // 2]
    else:
        best_k = min(angles, key=lambda k: abs(angles[k] - 90.0))

    return {
        "best_k": best_k,
        "k_values": k_values,
        "inertias": inertias.tolist(),
        "bend_angles": angles,
    }
