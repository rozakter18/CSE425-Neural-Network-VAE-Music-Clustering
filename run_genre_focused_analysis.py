"""
Genre-Focused Analysis: mirrors run_language_focused_analysis.py, but for
genre instead of language.

Why this is a cleaner problem than the language case: your top genres
already have solid sample sizes (99-672 tracks each), unlike language's
minority classes (49-52 tracks). This lets us build a class-balanced
subset from the TOP N most frequent genres (rather than needing to
throw away almost everything, as the 163-class long tail would force if
we tried to include every genre) — much more statistically comfortable
ground for evaluating genre-clustering quality specifically, without the
163-class long-tail problem that likely hurt CVAE's genre-conditioning
in run_hard_task.py.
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
from src.visualize import (plot_clusters, plot_metric_comparison, plot_elbow_curve,
                            plot_cluster_label_crosstab)
from src.dimensionality import select_pca_dimension
from src.balancing import stratified_balanced_subset
from src.results_io import append_results

CONFIG = {
    "top_n_genres": 8,      # only the N most frequent genres are included
    "latent_dim": 32,
    "hidden_dim": 128,
    "n_blocks": 2,
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "beta": 1.0,
    "patience": 8,
    "k_search_range": range(2, 15),
    "random_state": 42,
    "mahc_n_subsets": 4,
}

VIZ_DIR = "results/latent_visualization"


def main():
    set_seed(CONFIG["random_state"])
    data = build_dataset()
    genres = data["genres"]

    genre_counts = pd.Series(genres).value_counts()
    top_genre_names = genre_counts.head(CONFIG["top_n_genres"]).index.tolist()
    print(f"[genre_focused] top {CONFIG['top_n_genres']} genres by frequency:\n"
          f"{genre_counts.head(CONFIG['top_n_genres']).to_string()}")

    mask = np.isin(genres, top_genre_names)
    filtered_genres = genres[mask]
    global_indices = np.where(mask)[0]

    # Balance within the pre-filtered top-N genres (reuses the same
    # tested utility as the language-focused analysis; min_class_size=1
    # here since we've already restricted to genres we deliberately chose)
    local_subset_idx = stratified_balanced_subset(
        filtered_genres, min_class_size=1, random_state=CONFIG["random_state"]
    )
    subset_idx = global_indices[local_subset_idx]
    sub_genres = genres[subset_idx]

    n_classes = len(top_genre_names)
    print(f"[genre_focused] balanced subset: {len(subset_idx)} tracks "
          f"({len(subset_idx) // n_classes} per genre, {n_classes} genres)")

    X_audio = data["audio_features"][subset_idx]
    X_lyrics = data["lyric_features"][subset_idx]
    X_fused, _, _ = fuse_features(X_audio, X_lyrics)
    print(f"[genre_focused] {X_fused.shape[0]} tracks, {X_fused.shape[1]}-dim fused features")

    print("[genre_focused] training EnhancedVAE (already balanced, no weighting needed)...")
    model = EnhancedVAE(input_dim=X_fused.shape[1], latent_dim=CONFIG["latent_dim"],
                         hidden_dim=CONFIG["hidden_dim"], n_blocks=CONFIG["n_blocks"])
    model, _ = train_vae(
        model, X_fused, epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], beta=CONFIG["beta"],
        patience=CONFIG["patience"],
    )
    Z_vae = get_latents(model, X_fused)

    print("[genre_focused] PCA baseline (automatic dimension selection)...")
    pca_dim_info = select_pca_dimension(X_fused, random_state=CONFIG["random_state"])
    print(f"[genre_focused] {pca_dim_info}")
    pca = PCA(n_components=pca_dim_info["n_components"], random_state=CONFIG["random_state"])
    Z_pca = pca.fit_transform(X_fused)

    print(f"[genre_focused] using k={n_classes} (= number of genres in the balanced subset) "
          f"as the primary comparison, plus the elbow-selected k for reference...")
    elbow_result = find_optimal_k_elbow(Z_vae, k_range=CONFIG["k_search_range"],
                                         random_state=CONFIG["random_state"])
    plot_elbow_curve(elbow_result, "Genre-Focused: Elbow Curve (VAE latent space)",
                      f"{VIZ_DIR}/genre_focused_elbow_curve.png")
    print(f"[genre_focused] elbow-selected k={elbow_result['best_k']} "
          f"(reported for reference; primary analysis uses k={n_classes})")

    rows = []
    cluster_outputs = {}
    for space_name, Z in [("VAE", Z_vae), ("PCA", Z_pca)]:
        labels_km = run_kmeans(Z, n_classes, CONFIG["random_state"])
        rows.append({"method": f"{space_name}+K-Means", "k": n_classes,
                      **evaluate_clustering(Z, labels_km, sub_genres)})
        cluster_outputs[f"{space_name}+K-Means"] = (Z, labels_km)

        labels_agg = run_agglomerative(Z, n_classes)
        rows.append({"method": f"{space_name}+Agglomerative", "k": n_classes,
                      **evaluate_clustering(Z, labels_agg, sub_genres)})
        cluster_outputs[f"{space_name}+Agglomerative"] = (Z, labels_agg)

        labels_mahc = multi_stage_agglomerative(Z, n_classes, n_subsets=CONFIG["mahc_n_subsets"],
                                                 random_state=CONFIG["random_state"])
        rows.append({"method": f"{space_name}+MultiStageAgglomerative", "k": n_classes,
                      **evaluate_clustering(Z, labels_mahc, sub_genres)})
        cluster_outputs[f"{space_name}+MultiStageAgglomerative"] = (Z, labels_mahc)

        eps_range = np.linspace(0.3, 3.0, 15)
        labels_db, best_eps = sweep_dbscan_eps(Z, eps_range)
        if labels_db is not None:
            rows.append({"method": f"{space_name}+DBSCAN", "k": f"eps={best_eps:.2f}",
                         **evaluate_clustering(Z, labels_db, sub_genres)})
            cluster_outputs[f"{space_name}+DBSCAN"] = (Z, labels_db)
        else:
            print(f"[genre_focused] DBSCAN found <2 clusters for all tested eps in {space_name} space, skipping")

    print("\n=== Cluster size diagnostics (checks for degenerate clustering) ===")
    for method_name, (Z, labels) in cluster_outputs.items():
        size_info = cluster_size_summary(labels)
        flag = " <-- likely degenerate (one dominant cluster)" if size_info["largest_cluster_fraction"] and size_info["largest_cluster_fraction"] > 0.7 else ""
        print(f"  {method_name}: sizes={size_info['cluster_sizes']}, "
              f"largest_fraction={size_info['largest_cluster_fraction']:.2f}{flag}")

    results = pd.DataFrame(rows)
    print("\n=== Genre-Focused Analysis Results ===")
    print(results.to_string(index=False))
    results.to_csv("results/genre_focused_metrics.csv", index=False)
    append_results(results, task="genre_focused")

    plot_metric_comparison(
        {row["method"]: row["ari"] for row in rows if row.get("ari") is not None},
        "Adjusted Rand Index (vs. genre)", f"{VIZ_DIR}/genre_focused_ari.png",
    )
    plot_clusters(*cluster_outputs["VAE+K-Means"], "VAE+K-Means Clusters (t-SNE, balanced genre subset)",
                  f"{VIZ_DIR}/genre_focused_vae_tsne.png")
    plot_clusters(*cluster_outputs["VAE+MultiStageAgglomerative"],
                  "VAE+MultiStageAgglomerative Clusters (t-SNE, balanced genre subset)",
                  f"{VIZ_DIR}/genre_focused_vae_mahc_tsne.png")

    best_row = max((r for r in rows if r.get("ari") is not None), key=lambda r: r["ari"])
    best_Z, best_labels = cluster_outputs[best_row["method"]]
    crosstab = cluster_label_crosstab(best_labels, sub_genres)
    crosstab["counts"].to_csv("results/genre_focused_crosstab.csv")
    plot_cluster_label_crosstab(
        crosstab["counts"], f"{best_row['method']}: Cluster vs. Genre (balanced subset, best ARI)",
        f"{VIZ_DIR}/genre_focused_crosstab.png",
    )
    print(f"\n=== Cluster x Genre crosstab ({best_row['method']}, best ARI={best_row['ari']:.3f}) ===")
    print(crosstab["counts"].to_string())


if __name__ == "__main__":
    main()