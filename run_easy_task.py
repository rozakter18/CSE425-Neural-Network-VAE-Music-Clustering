"""
Easy Task: audio-only feature extraction, Basic VAE vs. PCA+K-Means baseline.

Paper-grounded methodology used here:
  - Herdiana et al. (2025): objective elbow-point k selection instead of a
    hand-picked cluster count (src/clustering.py: find_optimal_k_elbow)
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.dataset import build_dataset
from src.vae import BasicVAE
from src.train import train_vae, get_latents, set_seed
from src.clustering import run_kmeans, find_optimal_k_elbow
from src.evaluation import evaluate_clustering
from src.visualize import plot_clusters, plot_metric_comparison, plot_elbow_curve
from src.results_io import append_results

CONFIG = {
    "latent_dim": 32,
    "hidden_dim": 128,
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "beta": 1.0,
    "patience": 5,
    "k_search_range": range(2, 15),
    "random_state": 42,
}

VIZ_DIR = "results/latent_visualization"


def main():
    set_seed(CONFIG["random_state"])
    data = build_dataset()
    X_audio = data["audio_features"]
    languages = data["languages"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_audio).astype(np.float32)

    print(f"[easy] {X_scaled.shape[0]} tracks, {X_scaled.shape[1]} audio features")

    # --- VAE + K-Means ---
    print("[easy] training BasicVAE...")
    model = BasicVAE(input_dim=X_scaled.shape[1], latent_dim=CONFIG["latent_dim"],
                      hidden_dim=CONFIG["hidden_dim"])
    model, history = train_vae(
        model, X_scaled, epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], beta=CONFIG["beta"],
        patience=CONFIG["patience"],
    )
    Z_vae = get_latents(model, X_scaled)

    print("[easy] selecting k via precise elbow method (Herdiana et al. 2025)...")
    elbow_result = find_optimal_k_elbow(Z_vae, k_range=CONFIG["k_search_range"],
                                         random_state=CONFIG["random_state"])
    k = elbow_result["best_k"]
    print(f"[easy] selected k={k} (bend angles: "
          f"{ {kk: round(v,1) for kk, v in elbow_result['bend_angles'].items()} })")
    plot_elbow_curve(elbow_result, "Easy Task: Elbow Curve (VAE latent space)",
                      f"{VIZ_DIR}/easy_task_elbow_curve.png")

    labels_vae = run_kmeans(Z_vae, k, CONFIG["random_state"])
    true_labels = languages if (languages != "unknown").any() else None
    metrics_vae = evaluate_clustering(Z_vae, labels_vae, true_labels)

    # --- PCA + K-Means baseline (same k, for a fair comparison) ---
    print("[easy] running PCA baseline...")
    pca = PCA(n_components=CONFIG["latent_dim"], random_state=CONFIG["random_state"])
    Z_pca = pca.fit_transform(X_scaled)
    labels_pca = run_kmeans(Z_pca, k, CONFIG["random_state"])
    metrics_pca = evaluate_clustering(Z_pca, labels_pca, true_labels)

    # --- results ---
    results = pd.DataFrame([
        {"method": "VAE+K-Means", "k": k, **metrics_vae},
        {"method": "PCA+K-Means", "k": k, **metrics_pca},
    ])
    print("\n=== Easy Task Results ===")
    print(results.to_string(index=False))
    results.to_csv("results/easy_task_metrics.csv", index=False)
    append_results(results, task="easy")

    plot_metric_comparison(
        {"VAE": metrics_vae["silhouette"], "PCA": metrics_pca["silhouette"]},
        "Silhouette Score", f"{VIZ_DIR}/easy_task_silhouette.png",
    )
    plot_clusters(Z_vae, labels_vae, "VAE Clusters (t-SNE)", f"{VIZ_DIR}/easy_task_vae_tsne.png")
    plot_clusters(Z_pca, labels_pca, "PCA Clusters (t-SNE)", f"{VIZ_DIR}/easy_task_pca_tsne.png")


if __name__ == "__main__":
    main()
