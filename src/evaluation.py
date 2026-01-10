"""
The single source of truth for clustering metrics.

KEY FIX vs. the original project: every metric for a given result is
computed inside ONE function call, from the SAME (X, labels) pair. In the
original report, Table 2 showed VAE beating PCA on Silhouette/CH but
losing badly on Davies-Bouldin — the kind of contradiction that typically
comes from computing different metrics on different label arrays or
different feature spaces in separate notebook cells, not from a genuine
property of the clusters. Routing every metric through evaluate_clustering()
makes that class of bug structurally impossible.

Noise points from DBSCAN (label == -1) are excluded from the internal
metrics (Silhouette/CH/DB), since those metrics aren't defined for
"non-cluster" points, but are reported separately so you know how much of
the data DBSCAN actually explained.
"""
import numpy as np
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score,
)


def cluster_purity(labels_pred, labels_true) -> float:
    labels_pred = np.asarray(labels_pred)
    labels_true = np.asarray(labels_true)
    total = len(labels_true)
    purity_sum = 0
    for cluster_id in set(labels_pred):
        mask = labels_pred == cluster_id
        if mask.sum() == 0:
            continue
        true_in_cluster = labels_true[mask]
        _, counts = np.unique(true_in_cluster, return_counts=True)
        purity_sum += counts.max()
    return purity_sum / total


def evaluate_clustering(X: np.ndarray, labels: np.ndarray, true_labels: np.ndarray = None) -> dict:
    """Compute every clustering metric from one (X, labels) pair.

    Returns a dict; ARI/NMI/Purity keys are only present if true_labels is
    given (i.e. you have at least partial ground-truth labels).
    """
    labels = np.asarray(labels)
    mask = labels != -1  # exclude DBSCAN noise points from internal metrics
    n_noise = int((~mask).sum())
    n_clusters = len(set(labels[mask]))

    result = {
        "n_clusters": n_clusters,
        "n_noise_points": n_noise,
        "frac_assigned": float(mask.mean()),
    }

    if n_clusters < 2:
        result.update({"silhouette": None, "calinski_harabasz": None, "davies_bouldin": None})
    else:
        Xm, lm = X[mask], labels[mask]
        result["silhouette"] = float(silhouette_score(Xm, lm))
        result["calinski_harabasz"] = float(calinski_harabasz_score(Xm, lm))
        result["davies_bouldin"] = float(davies_bouldin_score(Xm, lm))

    if true_labels is not None:
        true_labels = np.asarray(true_labels)
        result["ari"] = float(adjusted_rand_score(true_labels[mask], labels[mask]))
        result["nmi"] = float(normalized_mutual_info_score(true_labels[mask], labels[mask]))
        result["purity"] = float(cluster_purity(labels[mask], true_labels[mask]))

    return result


def cluster_label_crosstab(labels: np.ndarray, true_labels: np.ndarray):
    """Cluster ID x true-label (e.g. language) cross-tabulation.

    More informative than a single Purity number under class imbalance:
    shows WHERE minority-class tracks actually ended up, not just an
    aggregate score that a large majority class can dominate.

    Returns a pandas DataFrame (rows=cluster, cols=label, values=count),
    plus the same table normalized by row (cluster composition %) and by
    column (where each label's tracks went).
    """
    import pandas as pd
    labels = np.asarray(labels)
    true_labels = np.asarray(true_labels)
    mask = labels != -1  # exclude DBSCAN noise

    df = pd.DataFrame({"cluster": labels[mask], "label": true_labels[mask]})
    counts = pd.crosstab(df["cluster"], df["label"])
    row_pct = counts.div(counts.sum(axis=1), axis=0) * 100   # % composition within each cluster
    col_pct = counts.div(counts.sum(axis=0), axis=1) * 100   # % of each label's tracks in each cluster

    return {"counts": counts, "row_pct": row_pct, "col_pct": col_pct}


def cluster_size_summary(labels: np.ndarray) -> dict:
    """Cluster size breakdown — diagnostic for cases where a method shows
    good geometric metrics (Silhouette, DB) but poor label-alignment
    metrics (ARI, NMI, Purity). A common cause: one dominant cluster plus
    small remainders (near-degenerate clustering), which can still look
    geometrically tight while carrying no real signal."""
    labels = np.asarray(labels)
    mask = labels != -1
    unique, counts = np.unique(labels[mask], return_counts=True)
    order = np.argsort(-counts)
    unique, counts = unique[order], counts[order]

    total = mask.sum()
    return {
        "n_clusters": len(unique),
        "cluster_sizes": dict(zip(unique.tolist(), counts.tolist())),
        "largest_cluster_fraction": float(counts[0] / total) if len(counts) > 0 else None,
        "size_std": float(counts.std()) if len(counts) > 1 else 0.0,
    }


def evaluate_clustering_multi(X: np.ndarray, labels: np.ndarray, label_sets: dict = None) -> dict:
    """Like evaluate_clustering(), but evaluates label-alignment (ARI/NMI/
    Purity) against MULTIPLE label sets at once — e.g. both language and
    genre — without recomputing geometric metrics redundantly in the
    returned dict.

    label_sets: {"language": languages_array, "genre": genres_array, ...}
    A None value for any entry is skipped (e.g. genre unavailable).

    Returns geometric metrics unprefixed (silhouette, calinski_harabasz,
    davies_bouldin, n_clusters, etc.) plus ari_<name>/nmi_<name>/
    purity_<name> for each provided label set. This matters specifically
    for models conditioned on one label (e.g. CVAE conditioned on genre):
    judging them only against a DIFFERENT label (e.g. language) isn't a
    fair test of what they were built to organize their latent space
    around.
    """
    result = evaluate_clustering(X, labels, true_labels=None)
    if label_sets:
        for name, true_labels in label_sets.items():
            if true_labels is None:
                continue
            sub = evaluate_clustering(X, labels, true_labels=true_labels)
            result[f"ari_{name}"] = sub.get("ari")
            result[f"nmi_{name}"] = sub.get("nmi")
            result[f"purity_{name}"] = sub.get("purity")
    return result


def cluster_label_crosstab_top_n(labels: np.ndarray, true_labels: np.ndarray, top_n: int = 10):
    """Like cluster_label_crosstab(), but for label sets with many classes
    (e.g. 163 genres) — buckets everything outside the top_n most frequent
    classes into 'Other' so the resulting table/heatmap stays readable.
    """
    import pandas as pd
    true_labels = np.asarray(true_labels)
    top_classes = pd.Series(true_labels).value_counts().nlargest(top_n).index.tolist()
    bucketed = np.where(np.isin(true_labels, top_classes), true_labels, "Other")
    return cluster_label_crosstab(labels, bucketed)
