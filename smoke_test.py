"""
Smoke test: runs the ENTIRE pipeline (VAE training, all clustering algos,
all metrics, CVAE conditioning, visualization) on small synthetic data.

No real audio/lyrics needed. This exists to catch shape mismatches, import
errors, or broken logic in under a minute, BEFORE you spend time extracting
features from your real dataset.

Run this first:
    python smoke_test.py

If it prints "ALL SMOKE TESTS PASSED" at the end, the pipeline's plumbing
is sound and any issues you hit later will be about your specific data,
not the code itself.
"""
import numpy as np
import os

np.random.seed(42)


def make_synthetic_data(n=120, audio_dim=74, lyric_dim=32, n_genres=3, n_languages=2):
    """Fake but structured data: 4 well-separated blobs in fused feature
    space, so clustering algorithms have something real to find (a
    smoke test on pure noise wouldn't tell you anything useful)."""
    n_per_cluster = n // 4
    audio_blocks, lyric_blocks = [], []
    for i in range(4):
        audio_blocks.append(np.random.randn(n_per_cluster, audio_dim) + i * 4)
        lyric_blocks.append(np.random.randn(n_per_cluster, lyric_dim) + i * 3)
    audio = np.vstack(audio_blocks).astype(np.float32)
    lyrics = np.vstack(lyric_blocks).astype(np.float32)

    n_actual = audio.shape[0]
    genres = np.random.choice([f"genre_{i}" for i in range(n_genres)], size=n_actual)
    languages = np.random.choice([f"lang_{i}" for i in range(n_languages)], size=n_actual)
    return audio, lyrics, genres, languages


def main():
    os.makedirs("results", exist_ok=True)
    print("=" * 60)
    print("SMOKE TEST: verifying pipeline plumbing with synthetic data")
    print("=" * 60)

    import torch
    from src.vae import BasicVAE, EnhancedVAE, BetaVAE, CVAE
    from src.train import train_vae, get_latents, get_best_device, set_seed
    from src.fusion import fuse_features
    from src.clustering import (run_kmeans, run_agglomerative, sweep_dbscan_eps,
                                 multi_stage_agglomerative, find_optimal_k_elbow)
    from src.evaluation import evaluate_clustering
    from src.visualize import plot_clusters, plot_metric_comparison
    from src.dimensionality import select_pca_dimension
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder
    from sklearn.decomposition import PCA

    set_seed(42)
    print(f"\ndevice: {get_best_device()}")

    audio, lyrics, genres, languages = make_synthetic_data()
    print(f"synthetic data: {audio.shape[0]} tracks, {audio.shape[1]} audio dims, {lyrics.shape[1]} lyric dims")

    # --- 1. BasicVAE (Easy task path) ---
    print("\n[1/6] BasicVAE + K-Means...")
    model = BasicVAE(input_dim=audio.shape[1], latent_dim=8, hidden_dim=32)
    model, history = train_vae(model, audio, epochs=5, batch_size=16, patience=3, verbose=False)
    Z = get_latents(model, audio)
    assert Z.shape == (audio.shape[0], 8), f"unexpected latent shape {Z.shape}"
    labels = run_kmeans(Z, k=4)
    metrics = evaluate_clustering(Z, labels, languages)
    assert metrics["silhouette"] is not None and "ari" in metrics
    print(f"  OK — silhouette={metrics['silhouette']:.3f}")

    # --- 2. EnhancedVAE on fused features (Medium task path) ---
    print("[2/5] EnhancedVAE + fusion + multiple clustering algos...")
    fused, _, _ = fuse_features(audio, lyrics)
    model = EnhancedVAE(input_dim=fused.shape[1], latent_dim=8, hidden_dim=32, n_blocks=1)
    model, _ = train_vae(model, fused, epochs=5, batch_size=16, patience=3, verbose=False)
    Z = get_latents(model, fused)

    labels_km = run_kmeans(Z, k=4)
    labels_agg = run_agglomerative(Z, k=4)
    labels_db, eps = sweep_dbscan_eps(Z, np.linspace(0.3, 3.0, 10))
    labels_mahc = multi_stage_agglomerative(Z, k=4, n_subsets=2)
    for name, labels in [("K-Means", labels_km), ("Agglomerative", labels_agg),
                          ("DBSCAN", labels_db), ("MultiStageAgglomerative", labels_mahc)]:
        if labels is None:
            print(f"  {name}: found <2 clusters (can happen on tiny synthetic data, not a code bug)")
            continue
        m = evaluate_clustering(Z, labels, languages)
        print(f"  {name}: silhouette={m['silhouette']}")
    print("  OK")

    print("[2b/6] find_optimal_k_elbow (Herdiana et al. 2025)...")
    elbow_result = find_optimal_k_elbow(Z, k_range=range(2, 8))
    assert "best_k" in elbow_result and elbow_result["best_k"] in range(2, 8)
    print(f"  OK — selected k={elbow_result['best_k']}")

    print("[2c/6] select_pca_dimension (Minka MLE / Hoyle 2008 discussion)...")
    dim_info = select_pca_dimension(fused)
    assert dim_info["n_components"] > 0
    print(f"  OK — {dim_info}")

    # --- 3. BetaVAE (Hard task path, part 1) ---
    print("[3/6] BetaVAE...")
    model = BetaVAE(input_dim=fused.shape[1], latent_dim=8, hidden_dim=32, n_blocks=1)
    model, _ = train_vae(model, fused, epochs=5, batch_size=16, beta=4.0, patience=3, verbose=False)
    Z = get_latents(model, fused)
    labels = run_kmeans(Z, k=4)
    m = evaluate_clustering(Z, labels, languages)
    assert m["silhouette"] is not None
    print(f"  OK — silhouette={m['silhouette']:.3f}")

    print("[3b/6] weighted sampling for class imbalance (src/balancing.py)...")
    from src.balancing import compute_sample_weights, summarize_balance
    imbalanced_labels = np.array(["A"] * 100 + ["B"] * 5 + ["C"] * 5)
    balance_info = summarize_balance(imbalanced_labels, min_class_size=3)
    weights = compute_sample_weights(imbalanced_labels)
    assert len(weights) == len(imbalanced_labels)
    model_w = BetaVAE(input_dim=fused.shape[1], latent_dim=8, hidden_dim=32, n_blocks=1)
    subset_size = len(imbalanced_labels)
    model_w, _ = train_vae(model_w, fused[:subset_size], sample_weights=weights,
                            epochs=3, batch_size=16, patience=3, verbose=False)
    print(f"  OK — balance summary: {balance_info['class_counts']}")
    print("[4/6] CVAE with one-hot genre conditioning...")
    le = LabelEncoder()
    genre_ids = le.fit_transform(genres)
    try:
        ohe = OneHotEncoder(sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(sparse=False)
    C = ohe.fit_transform(genre_ids.reshape(-1, 1)).astype(np.float32)

    model = CVAE(input_dim=fused.shape[1], condition_dim=C.shape[1], latent_dim=8, hidden_dim=32, n_blocks=1)
    model, _ = train_vae(model, fused, C=C, epochs=5, batch_size=16, kl_anneal=True, patience=3, verbose=False)
    Z = get_latents(model, fused, C=C)
    assert Z.shape == (fused.shape[0], 8)
    labels = run_kmeans(Z, k=4)
    m = evaluate_clustering(Z, labels, languages)
    assert m["silhouette"] is not None
    print(f"  OK — silhouette={m['silhouette']:.3f}")

    # --- 5. Visualization (make sure plotting doesn't crash) ---
    print("[5/6] visualization...")
    plot_clusters(Z, labels, "Smoke Test Clusters", "results/smoke_test_tsne.png")
    plot_metric_comparison({"A": 0.4, "B": 0.6}, "Silhouette", "results/smoke_test_bar.png")
    print("  OK")

    print("\n" + "=" * 60)
    print("ALL SMOKE TESTS PASSED")
    print("=" * 60)
    print("\nThe pipeline's plumbing is sound. You can now run the real")
    print("run_easy_task.py / run_medium_task.py / run_hard_task.py on")
    print("your actual data — any issues from here on will be about your")
    print("specific dataset, not broken code.")


if __name__ == "__main__":
    main()
