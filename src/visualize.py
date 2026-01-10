"""t-SNE / UMAP plotting helpers for latent space + cluster visualizations."""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


def plot_clusters(X: np.ndarray, labels: np.ndarray, title: str, save_path: str,
                   method: str = "tsne", random_state: int = 42):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if method == "tsne":
        # perplexity must be < n_samples; auto-shrink for small datasets
        # (e.g. smoke tests) instead of crashing on sklearn's assertion
        safe_perplexity = min(30, max(5, X.shape[0] // 4))
        reducer = TSNE(n_components=2, random_state=random_state, init="pca",
                        perplexity=safe_perplexity)
        coords = reducer.fit_transform(X)
    elif method == "umap" and HAS_UMAP:
        reducer = umap.UMAP(n_components=2, random_state=random_state)
        coords = reducer.fit_transform(X)
    else:
        raise ValueError(f"Unknown or unavailable method: {method}")

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=10, alpha=0.8)
    plt.title(title)
    plt.xlabel(f"{method.upper()}-1")
    plt.ylabel(f"{method.upper()}-2")
    plt.colorbar(scatter, label="Cluster ID")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[visualize] saved {save_path}")


def plot_elbow_curve(elbow_result: dict, title: str, save_path: str):
    """Plots the k vs. inertia (WCSS) curve from find_optimal_k_elbow(),
    marking the selected k and annotating the bend angle at each
    interior candidate — makes it visually obvious whether the elbow
    method found a sharp, confident knee or a flat curve with no strong
    natural cluster count (both are legitimate, reportable findings)."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    k_values = elbow_result["k_values"]
    inertias = elbow_result["inertias"]
    best_k = elbow_result["best_k"]
    bend_angles = elbow_result["bend_angles"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(k_values, inertias, marker="o", color="steelblue")
    ax1.axvline(best_k, color="red", linestyle="--", label=f"selected k={best_k}")
    ax1.set_ylabel("Inertia (WCSS)")
    ax1.set_title(title)
    ax1.legend()

    angle_ks = list(bend_angles.keys())
    angle_vals = [bend_angles[k] for k in angle_ks]
    colors = ["red" if k == best_k else "gray" for k in angle_ks]
    ax2.bar(angle_ks, angle_vals, color=colors)
    ax2.axhline(90, color="black", linestyle=":", alpha=0.5, label="90° (ideal elbow)")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Bend angle (°)")
    ax2.set_ylim(0, 190)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[visualize] saved {save_path}")


def plot_cluster_label_crosstab(counts_df, title: str, save_path: str):
    """Heatmap of cluster x label counts — shows composition per cluster,
    critical under class imbalance where a single Purity score can hide
    where minority-class points actually ended up."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(max(6, counts_df.shape[1] * 1.2), max(4, counts_df.shape[0] * 0.6)))
    im = ax.imshow(counts_df.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(counts_df.columns)))
    ax.set_xticklabels(counts_df.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(counts_df.index)))
    ax.set_yticklabels([f"Cluster {c}" for c in counts_df.index])
    for i in range(counts_df.shape[0]):
        for j in range(counts_df.shape[1]):
            val = counts_df.values[i, j]
            if val > 0:
                ax.text(j, i, int(val), ha="center", va="center",
                        color="white" if val > counts_df.values.max() / 2 else "black", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Track count")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[visualize] saved {save_path}")


def plot_metric_comparison(metrics_by_method: dict, metric_name: str, save_path: str,
                            higher_is_better: bool = True):
    """metrics_by_method: {method_name: metric_value}"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    names = list(metrics_by_method.keys())
    values = [metrics_by_method[n] for n in names]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(names, values, color="steelblue")
    plt.ylabel(metric_name)
    direction = "Higher = Better" if higher_is_better else "Lower = Better"
    plt.title(f"{metric_name} Comparison ({direction})")
    plt.xticks(rotation=20, ha="right")
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.3f}",
                  ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[visualize] saved {save_path}")
