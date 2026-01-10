"""
Hard Task: Beta-VAE (disentangled) and CVAE (conditioned on genre) on fully
fused multi-modal features, compared against Autoencoder and PCA baselines,
with the full metric suite (Silhouette, CH, DB, ARI, NMI, Purity) evaluated
against BOTH language and genre labels.

Paper-grounded methodology used here:
  - Herdiana et al. (2025): objective elbow-point k selection
  - Hoyle (2008) / Minka (2000): automatic PCA dimensionality for the
    PCA baseline
  - Lerato & Niesler (2015): multi_stage_agglomerative() included as an
    additional clustering method on the best-performing latent space

Evaluated against both language AND genre: CVAE is conditioned on genre,
not language, so judging it only against language alignment isn't a fair
test of what it was actually built to organize its latent space around.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from src.dataset import build_dataset
from src.fusion import fuse_features
from src.vae import EnhancedVAE, BetaVAE, CVAE
from src.train import train_vae, get_latents, set_seed
from src.clustering import run_kmeans, find_optimal_k_elbow, multi_stage_agglomerative
from src.evaluation import (evaluate_clustering_multi, cluster_label_crosstab,
                             cluster_label_crosstab_top_n, cluster_size_summary)
from src.visualize import plot_clusters, plot_metric_comparison, plot_cluster_label_crosstab, plot_elbow_curve
from src.dimensionality import select_pca_dimension
from src.balancing import compute_sample_weights, summarize_balance
from src.results_io import append_results

CONFIG = {
    "latent_dim": 128,
    "hidden_dim": 256,
    "n_blocks": 3,
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "beta_vae_beta": 4.0,
    "patience": 5,
    "k_search_range": range(2, 15),
    "random_state": 42,
    "mahc_n_subsets": 4,
    "top_n_genres_for_crosstab": 10,
}

VIZ_DIR = "results/latent_visualization"


def main():
    set_seed(CONFIG["random_state"])
    data = build_dataset()
    X_audio, X_lyrics = data["audio_features"], data["lyric_features"]
    languages, genres = data["languages"], data["genres"]
    true_labels = languages if (languages != "unknown").any() else None
    genre_labels = genres if (genres != "unknown").any() else None

    X_fused, _, _ = fuse_features(X_audio, X_lyrics)
    print(f"[hard] {X_fused.shape[0]} tracks, {X_fused.shape[1]}-dim fused features")

    if genre_labels is not None:
        top_genres = pd.Series(genre_labels).value_counts().head(10)
        print(f"[hard] top 10 genres by frequency:\n{top_genres.to_string()}")

    has_genre = (genres != "unknown").any()
    if has_genre:
        le = LabelEncoder()
        genre_ids = le.fit_transform(genres)
        try:
            ohe = OneHotEncoder(sparse_output=False)  # sklearn >= 1.2
        except TypeError:
            ohe = OneHotEncoder(sparse=False)          # sklearn < 1.2
        C = ohe.fit_transform(genre_ids.reshape(-1, 1)).astype(np.float32)
        print(f"[hard] {C.shape[1]} genre classes available for CVAE conditioning")
    else:
        C = None
        print("[hard] no genre metadata found — CVAE will be skipped "
              "(add data/metadata.csv with a 'genre' column to enable it)")

    label_sets = {"language": true_labels, "genre": genre_labels}

    rows = []
    cluster_outputs = {}

    def select_k(Z, model_name):
        result = find_optimal_k_elbow(Z, k_range=CONFIG["k_search_range"],
                                       random_state=CONFIG["random_state"])
        plot_elbow_curve(result, f"Hard Task ({model_name}): Elbow Curve",
                          f"{VIZ_DIR}/hard_task_{model_name.lower().replace(' ', '_')}_elbow_curve.png")
        return result["best_k"]

    sample_weights = None
    if true_labels is not None:
        balance_info = summarize_balance(true_labels, min_class_size=20)
        print(f"[hard] language balance: {balance_info['class_counts']}")
        if balance_info["n_classes"] > 1:
            sample_weights = compute_sample_weights(true_labels)
            print("[hard] using weighted sampling to correct for class imbalance during training")

    # --- Beta-VAE ---
    print("[hard] training Beta-VAE...")
    beta_model = BetaVAE(input_dim=X_fused.shape[1], latent_dim=CONFIG["latent_dim"],
                          hidden_dim=CONFIG["hidden_dim"], n_blocks=CONFIG["n_blocks"])
    beta_model, _ = train_vae(
        beta_model, X_fused, sample_weights=sample_weights,
        epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], beta=CONFIG["beta_vae_beta"],
        patience=CONFIG["patience"],
    )
    Z_beta = get_latents(beta_model, X_fused)
    k_beta = select_k(Z_beta, "Beta-VAE")
    labels_beta = run_kmeans(Z_beta, k_beta, CONFIG["random_state"])
    rows.append({"model": "Beta-VAE", "k": k_beta,
                 **evaluate_clustering_multi(Z_beta, labels_beta, label_sets)})
    cluster_outputs["Beta-VAE"] = (Z_beta, labels_beta)

    # Multi-stage agglomerative on the Beta-VAE latent space (Lerato & Niesler 2015)
    labels_beta_mahc = multi_stage_agglomerative(Z_beta, k_beta, n_subsets=CONFIG["mahc_n_subsets"],
                                                  random_state=CONFIG["random_state"])
    rows.append({"model": "Beta-VAE+MultiStageAgglomerative", "k": k_beta,
                 **evaluate_clustering_multi(Z_beta, labels_beta_mahc, label_sets)})
    cluster_outputs["Beta-VAE+MultiStageAgglomerative"] = (Z_beta, labels_beta_mahc)

    # --- CVAE (only if genre labels exist) ---
    if C is not None:
        print("[hard] training CVAE...")
        cvae_model = CVAE(input_dim=X_fused.shape[1], condition_dim=C.shape[1],
                           latent_dim=CONFIG["latent_dim"], hidden_dim=CONFIG["hidden_dim"],
                           n_blocks=CONFIG["n_blocks"])
        cvae_model, _ = train_vae(
            cvae_model, X_fused, C=C, sample_weights=sample_weights,
            epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
            lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], beta=1.0,
            kl_anneal=True, patience=CONFIG["patience"],
        )
        Z_cvae = get_latents(cvae_model, X_fused, C=C)
        k_cvae = select_k(Z_cvae, "CVAE")
        labels_cvae = run_kmeans(Z_cvae, k_cvae, CONFIG["random_state"])
        rows.append({"model": "CVAE", "k": k_cvae,
                     **evaluate_clustering_multi(Z_cvae, labels_cvae, label_sets)})
        cluster_outputs["CVAE"] = (Z_cvae, labels_cvae)

    # --- Plain Autoencoder baseline (beta=0 -> no KL term -> deterministic AE) ---
    print("[hard] training Autoencoder baseline (beta=0)...")
    ae_model = EnhancedVAE(input_dim=X_fused.shape[1], latent_dim=CONFIG["latent_dim"],
                            hidden_dim=CONFIG["hidden_dim"], n_blocks=CONFIG["n_blocks"])
    ae_model, _ = train_vae(
        ae_model, X_fused, sample_weights=sample_weights,
        epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], beta=0.0,
        patience=CONFIG["patience"],
    )
    Z_ae = get_latents(ae_model, X_fused)
    k_ae = select_k(Z_ae, "Autoencoder")
    labels_ae = run_kmeans(Z_ae, k_ae, CONFIG["random_state"])
    rows.append({"model": "Autoencoder", "k": k_ae,
                 **evaluate_clustering_multi(Z_ae, labels_ae, label_sets)})
    cluster_outputs["Autoencoder"] = (Z_ae, labels_ae)

    # --- PCA baseline (automatic dimensionality, Minka MLE / Hoyle 2008 discussion) ---
    print("[hard] running PCA baseline with automatic dimension selection...")
    pca_dim_info = select_pca_dimension(X_fused, random_state=CONFIG["random_state"])
    print(f"[hard] {pca_dim_info}")
    pca = PCA(n_components=pca_dim_info["n_components"], random_state=CONFIG["random_state"])
    Z_pca = pca.fit_transform(X_fused)
    k_pca = select_k(Z_pca, "PCA")
    labels_pca = run_kmeans(Z_pca, k_pca, CONFIG["random_state"])
    rows.append({"model": "PCA", "k": k_pca,
                 **evaluate_clustering_multi(Z_pca, labels_pca, label_sets)})
    cluster_outputs["PCA"] = (Z_pca, labels_pca)

    results = pd.DataFrame(rows)
    print("\n=== Cluster size diagnostics (checks for degenerate clustering) ===")
    for method_name, (Z, labels) in cluster_outputs.items():
        size_info = cluster_size_summary(labels)
        flag = " <-- likely degenerate (one dominant cluster)" if size_info["largest_cluster_fraction"] and size_info["largest_cluster_fraction"] > 0.7 else ""
        print(f"  {method_name}: sizes={size_info['cluster_sizes']}, "
              f"largest_fraction={size_info['largest_cluster_fraction']:.2f}{flag}")

    print("\n=== Hard Task Results (evaluated against BOTH language and genre) ===")
    print(results.to_string(index=False))
    results.to_csv("results/hard_task_metrics.csv", index=False)
    append_results(results.rename(columns={"model": "method"}), task="hard")

    plot_metric_comparison(
        {row["model"]: row["silhouette"] for row in rows if row["silhouette"] is not None},
        "Silhouette Score", f"{VIZ_DIR}/hard_task_silhouette.png",
    )
    if genre_labels is not None:
        plot_metric_comparison(
            {row["model"]: row["ari_genre"] for row in rows if row.get("ari_genre") is not None},
            "Adjusted Rand Index (vs. genre)", f"{VIZ_DIR}/hard_task_genre_ari.png",
        )
    for name, (Z, labels) in cluster_outputs.items():
        safe_name = name.lower().replace(" ", "_").replace("+", "_")
        plot_clusters(Z, labels, f"{name} Clusters (t-SNE)", f"{VIZ_DIR}/hard_task_{safe_name}_tsne.png")

    if true_labels is not None:
        best_row = max((r for r in rows if r["silhouette"] is not None), key=lambda r: r["silhouette"])
        best_model_name = best_row["model"]
        best_Z, best_labels = cluster_outputs[best_model_name]
        crosstab = cluster_label_crosstab(best_labels, true_labels)
        crosstab["counts"].to_csv("results/hard_task_language_crosstab.csv")
        plot_cluster_label_crosstab(
            crosstab["counts"], f"{best_model_name}: Cluster vs. Language composition",
            f"{VIZ_DIR}/hard_task_language_crosstab.png",
        )
        print(f"\n=== Cluster x Language crosstab ({best_model_name}, best silhouette) ===")
        print(crosstab["counts"].to_string())

    # Genre crosstab specifically for CVAE — it's the model actually
    # conditioned on genre, so this is the fair evaluation of what it
    # was built to do, independent of which model scored "best" overall.
    if genre_labels is not None and "CVAE" in cluster_outputs:
        cvae_Z, cvae_labels = cluster_outputs["CVAE"]
        genre_crosstab = cluster_label_crosstab_top_n(
            cvae_labels, genre_labels, top_n=CONFIG["top_n_genres_for_crosstab"]
        )
        genre_crosstab["counts"].to_csv("results/hard_task_cvae_genre_crosstab.csv")
        plot_cluster_label_crosstab(
            genre_crosstab["counts"], "CVAE: Cluster vs. Genre composition (top 10 genres)",
            f"{VIZ_DIR}/hard_task_cvae_genre_crosstab.png",
        )
        cvae_row = next(r for r in rows if r["model"] == "CVAE")
        print(f"\n=== CVAE vs. Genre (its actual conditioning target) ===")
        print(f"ARI={cvae_row.get('ari_genre'):.4f}  NMI={cvae_row.get('nmi_genre'):.4f}  "
              f"Purity={cvae_row.get('purity_genre'):.4f}")
        print(genre_crosstab["counts"].to_string())


if __name__ == "__main__":
    main()
