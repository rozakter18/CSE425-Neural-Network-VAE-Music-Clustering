"""
Medium Task: hybrid audio+lyrics features, EnhancedVAE (residual
architecture), compared against PCA, across K-Means / Agglomerative /
DBSCAN / Multi-Stage Agglomerative.

Paper-grounded methodology used here:
  - Lerato & Niesler (2015): multi_stage_agglomerative() as an additional
    clustering method (divide-and-conquer agglomerative clustering)
  - Herdiana et al. (2025): objective elbow-point k selection
  - Hoyle (2008) / Minka (2000): automatic PCA dimensionality for the
    baseline PCA space (src/dimensionality.py), instead of a fixed
    hand-picked component count
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.dataset import build_dataset
from src.fusion import fuse_features
from src.vae import EnhancedVAE
from src.train import train_vae, get_latents, set_seed
from src.clustering import (run_kmeans, run_agglomerative, sweep_dbscan_eps,
                             multi_stage_agglomerative, find_optimal_k_elbow)
from src.evaluation import evaluate_clustering, cluster_label_crosstab, cluster_size_summary
from src.visualize import plot_clusters, plot_metric_comparison, plot_cluster_label_crosstab, plot_elbow_curve
from src.dimensionality import select_pca_dimension
from src.balancing import compute_sample_weights, summarize_balance
from src.results_io import append_results

CONFIG = {
    "latent_dim": 64,
    "hidden_dim": 256,
    "n_blocks": 2,
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "beta": 1.0,
    "patience": 5,
    "k_search_range": range(2, 15),
    "random_state": 42,
    "mahc_n_subsets": 4,
}

VIZ_DIR = "results/latent_visualization"


def main():
    set_seed(CONFIG["random_state"])
    data = build_dataset()
    X_audio, X_lyrics = data["audio_features"], data["lyric_features"]
    languages = data["languages"]
    true_labels = languages if (languages != "unknown").any() else None

    X_fused, _, _ = fuse_features(X_audio, X_lyrics)  # equal weighting; see fusion.py
    print(f"[medium] {X_fused.shape[0]} tracks, {X_fused.shape[1]}-dim fused features "
          f"({X_audio.shape[1]} audio + {X_lyrics.shape[1]} lyrics)")

    print("[medium] training EnhancedVAE...")
    sample_weights = None
    if true_labels is not None:
        balance_info = summarize_balance(true_labels, min_class_size=20)
        print(f"[medium] language balance: {balance_info['class_counts']}")
        if balance_info["n_classes"] > 1:
            sample_weights = compute_sample_weights(true_labels)
            print("[medium] using weighted sampling to correct for class imbalance during training")

    model = EnhancedVAE(input_dim=X_fused.shape[1], latent_dim=CONFIG["latent_dim"],
                         hidden_dim=CONFIG["hidden_dim"], n_blocks=CONFIG["n_blocks"])
    model, history = train_vae(
        model, X_fused, sample_weights=sample_weights,
        epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], beta=CONFIG["beta"],
        patience=CONFIG["patience"],
    )
    Z_vae = get_latents(model, X_fused)

    print("[medium] selecting PCA baseline dimensionality (Minka MLE / Hoyle 2008)...")
    pca_dim_info = select_pca_dimension(X_fused, random_state=CONFIG["random_state"])
    print(f"[medium] {pca_dim_info}")
    pca = PCA(n_components=pca_dim_info["n_components"], random_state=CONFIG["random_state"])
    Z_pca = pca.fit_transform(X_fused)

    print("[medium] selecting k via precise elbow method (Herdiana et al. 2025)...")
    elbow_result = find_optimal_k_elbow(Z_vae, k_range=CONFIG["k_search_range"],
                                         random_state=CONFIG["random_state"])
    k = elbow_result["best_k"]
    print(f"[medium] selected k={k}")
    plot_elbow_curve(elbow_result, "Medium Task: Elbow Curve (VAE latent space)",
                      f"{VIZ_DIR}/medium_task_elbow_curve.png")

    rows = []
    cluster_outputs = {}
    for space_name, Z in [("VAE", Z_vae), ("PCA", Z_pca)]:
        labels_km = run_kmeans(Z, k, CONFIG["random_state"])
        rows.append({"method": f"{space_name}+K-Means", "k": k,
                      **evaluate_clustering(Z, labels_km, true_labels)})
        cluster_outputs[f"{space_name}+K-Means"] = (Z, labels_km)

        labels_agg = run_agglomerative(Z, k)
        rows.append({"method": f"{space_name}+Agglomerative", "k": k,
                      **evaluate_clustering(Z, labels_agg, true_labels)})
        cluster_outputs[f"{space_name}+Agglomerative"] = (Z, labels_agg)

        labels_mahc = multi_stage_agglomerative(Z, k, n_subsets=CONFIG["mahc_n_subsets"],
                                                 random_state=CONFIG["random_state"])
        rows.append({"method": f"{space_name}+MultiStageAgglomerative", "k": k,
                      **evaluate_clustering(Z, labels_mahc, true_labels)})
        cluster_outputs[f"{space_name}+MultiStageAgglomerative"] = (Z, labels_mahc)

        eps_range = np.linspace(0.3, 3.0, 15)
        labels_db, best_eps = sweep_dbscan_eps(Z, eps_range)
        if labels_db is not None:
            rows.append({"method": f"{space_name}+DBSCAN", "k": f"eps={best_eps:.2f}",
                         **evaluate_clustering(Z, labels_db, true_labels)})
            cluster_outputs[f"{space_name}+DBSCAN"] = (Z, labels_db)
        else:
            print(f"[medium] DBSCAN found <2 clusters for all tested eps in {space_name} space, skipping")

    results = pd.DataFrame(rows)
    print("\n=== Cluster size diagnostics (checks for degenerate clustering) ===")
    for method_name, (Z, labels) in cluster_outputs.items():
        size_info = cluster_size_summary(labels)
        flag = " <-- likely degenerate (one dominant cluster)" if size_info["largest_cluster_fraction"] and size_info["largest_cluster_fraction"] > 0.7 else ""
        print(f"  {method_name}: sizes={size_info['cluster_sizes']}, "
              f"largest_fraction={size_info['largest_cluster_fraction']:.2f}{flag}")

    print("\n=== Medium Task Results ===")
    print(results.to_string(index=False))
    results.to_csv("results/medium_task_metrics.csv", index=False)
    append_results(results, task="medium")

    plot_metric_comparison(
        {row["method"]: row["silhouette"] for row in rows if row["silhouette"] is not None},
        "Silhouette Score", f"{VIZ_DIR}/medium_task_silhouette.png",
    )
    plot_clusters(*cluster_outputs["VAE+K-Means"], "VAE+K-Means Clusters (t-SNE)",
                  f"{VIZ_DIR}/medium_task_vae_tsne.png")
    plot_clusters(*cluster_outputs["PCA+K-Means"], "PCA+K-Means Clusters (t-SNE)",
                  f"{VIZ_DIR}/medium_task_pca_tsne.png")
    plot_clusters(*cluster_outputs["VAE+MultiStageAgglomerative"],
                  "VAE+MultiStageAgglomerative Clusters (t-SNE)",
                  f"{VIZ_DIR}/medium_task_vae_mahc_tsne.png")

    if true_labels is not None:
        best_labels = cluster_outputs["VAE+K-Means"][1]
        crosstab = cluster_label_crosstab(best_labels, true_labels)
        crosstab["counts"].to_csv("results/medium_task_language_crosstab.csv")
        plot_cluster_label_crosstab(
            crosstab["counts"], "VAE+K-Means: Cluster vs. Language composition",
            f"{VIZ_DIR}/medium_task_language_crosstab.png",
        )
        print("\n=== Cluster x Language crosstab (VAE+K-Means) ===")
        print(crosstab["counts"].to_string())


if __name__ == "__main__":
    main()
