"""
Language-Focused Analysis: a SEPARATE, dedicated experiment on a
class-balanced subset (equal English/Bangla/Korean representation),
rather than the full 96.6%-English dataset.

Why this exists: the Medium/Hard tasks' ARI/NMI/Purity on the full
dataset are dominated by the majority class (English at 96.6%) — a
cluster can score high Purity just by being mostly English, which tells
you little about whether the model separates languages meaningfully.
This script answers the actual "hybrid language clustering" question the
project is about, on a sample size where the answer is statistically
defensible: languages with fewer than min_class_size tracks are EXCLUDED
entirely (not just down-weighted) since there's no meaningful cluster
structure to find in a 1-2-track class.

See src/balancing.py for the full rationale and NOTES.md for how this
complements (not replaces) the full-dataset weighted-sampling approach
used in run_medium_task.py / run_hard_task.py.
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
from src.balancing import stratified_balanced_subset, summarize_balance
from src.results_io import append_results

CONFIG = {
    "min_class_size": 20,   # languages with fewer tracks than this are excluded
    "latent_dim": 16,       # smaller than Medium/Hard tasks — this subset is much smaller (n~150)
    "hidden_dim": 64,
    "n_blocks": 1,
    "epochs": 150,
    "batch_size": 16,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "beta": 1.0,
    "patience": 10,
    "k_search_range": range(2, 8),  # small n -> small k range makes sense
    "random_state": 42,
}

VIZ_DIR = "results/latent_visualization"


def main():
    set_seed(CONFIG["random_state"])
    data = build_dataset()
    languages = data["languages"]

    balance_info = summarize_balance(languages, min_class_size=CONFIG["min_class_size"])
    print(f"[language_focused] full dataset class counts: {balance_info['class_counts']}")
    print(f"[language_focused] eligible classes (>= {CONFIG['min_class_size']} tracks): "
          f"{balance_info['eligible_classes']}")
    print(f"[language_focused] excluded (too small to be meaningful): "
          f"{balance_info['excluded_classes_too_small']}")

    if balance_info["n_eligible_classes"] < 2:
        raise RuntimeError(
            f"Only {balance_info['n_eligible_classes']} language(s) have >= "
            f"{CONFIG['min_class_size']} tracks. Need at least 2 for a meaningful "
            f"language-clustering comparison. Lower min_class_size in CONFIG if you "
            f"want to include smaller classes, understanding the statistical caveats."
        )

    subset_idx = stratified_balanced_subset(
        languages, min_class_size=CONFIG["min_class_size"], random_state=CONFIG["random_state"]
    )
    print(f"[language_focused] balanced subset: {len(subset_idx)} tracks "
          f"({len(subset_idx) // balance_info['n_eligible_classes']} per class)")

    X_audio = data["audio_features"][subset_idx]
    X_lyrics = data["lyric_features"][subset_idx]
    sub_languages = languages[subset_idx]

    X_fused, _, _ = fuse_features(X_audio, X_lyrics)
    print(f"[language_focused] {X_fused.shape[0]} tracks, {X_fused.shape[1]}-dim fused features")

    print("[language_focused] training EnhancedVAE (no weighting needed — already balanced)...")
    model = EnhancedVAE(input_dim=X_fused.shape[1], latent_dim=CONFIG["latent_dim"],
                         hidden_dim=CONFIG["hidden_dim"], n_blocks=CONFIG["n_blocks"])
    model, _ = train_vae(
        model, X_fused, epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], beta=CONFIG["beta"],
        patience=CONFIG["patience"],
    )
    Z_vae = get_latents(model, X_fused)

    print("[language_focused] PCA baseline (automatic dimension selection)...")
    pca_dim_info = select_pca_dimension(X_fused, random_state=CONFIG["random_state"])
    print(f"[language_focused] {pca_dim_info}")
    pca = PCA(n_components=pca_dim_info["n_components"], random_state=CONFIG["random_state"])
    Z_pca = pca.fit_transform(X_fused)

    n_classes = balance_info["n_eligible_classes"]
    print(f"[language_focused] using k={n_classes} (= number of languages in the balanced subset) "
          f"as the primary comparison, plus the elbow-selected k for reference...")
    elbow_result = find_optimal_k_elbow(Z_vae, k_range=CONFIG["k_search_range"],
                                         random_state=CONFIG["random_state"])
    plot_elbow_curve(elbow_result, "Language-Focused: Elbow Curve (VAE latent space)",
                      f"{VIZ_DIR}/language_focused_elbow_curve.png")
    print(f"[language_focused] elbow-selected k={elbow_result['best_k']} "
          f"(reported for reference; primary analysis uses k={n_classes})")

    rows = []
    cluster_outputs = {}
    for space_name, Z in [("VAE", Z_vae), ("PCA", Z_pca)]:
        labels_km = run_kmeans(Z, n_classes, CONFIG["random_state"])
        rows.append({"method": f"{space_name}+K-Means", "k": n_classes,
                      **evaluate_clustering(Z, labels_km, sub_languages)})
        cluster_outputs[f"{space_name}+K-Means"] = (Z, labels_km)

        labels_agg = run_agglomerative(Z, n_classes)
        rows.append({"method": f"{space_name}+Agglomerative", "k": n_classes,
                      **evaluate_clustering(Z, labels_agg, sub_languages)})
        cluster_outputs[f"{space_name}+Agglomerative"] = (Z, labels_agg)

        labels_mahc = multi_stage_agglomerative(Z, n_classes, n_subsets=2,
                                                 random_state=CONFIG["random_state"])
        rows.append({"method": f"{space_name}+MultiStageAgglomerative", "k": n_classes,
                      **evaluate_clustering(Z, labels_mahc, sub_languages)})
        cluster_outputs[f"{space_name}+MultiStageAgglomerative"] = (Z, labels_mahc)

        eps_range = np.linspace(0.3, 3.0, 15)
        labels_db, best_eps = sweep_dbscan_eps(Z, eps_range)
        if labels_db is not None:
            rows.append({"method": f"{space_name}+DBSCAN", "k": f"eps={best_eps:.2f}",
                         **evaluate_clustering(Z, labels_db, sub_languages)})
            cluster_outputs[f"{space_name}+DBSCAN"] = (Z, labels_db)
        else:
            print(f"[language_focused] DBSCAN found <2 clusters for all tested eps in {space_name} space, skipping")

    print("\n=== Cluster size diagnostics (checks for degenerate clustering: one giant cluster + tiny remainders) ===")
    for method_name, (Z, labels) in cluster_outputs.items():
        size_info = cluster_size_summary(labels)
        flag = " <-- likely degenerate (one dominant cluster)" if size_info["largest_cluster_fraction"] and size_info["largest_cluster_fraction"] > 0.7 else ""
        print(f"  {method_name}: sizes={size_info['cluster_sizes']}, "
              f"largest_fraction={size_info['largest_cluster_fraction']:.2f}{flag}")

    results = pd.DataFrame(rows)
    print("\n=== Language-Focused Analysis Results ===")
    print(results.to_string(index=False))
    results.to_csv("results/language_focused_metrics.csv", index=False)
    append_results(results, task="language_focused")

    plot_metric_comparison(
        {row["method"]: row["ari"] for row in rows if row.get("ari") is not None},
        "Adjusted Rand Index (vs. language)", f"{VIZ_DIR}/language_focused_ari.png",
    )
    plot_clusters(*cluster_outputs["VAE+K-Means"], "VAE+K-Means Clusters (t-SNE, balanced subset)",
                  f"{VIZ_DIR}/language_focused_vae_tsne.png")
    plot_clusters(*cluster_outputs["VAE+MultiStageAgglomerative"],
                  "VAE+MultiStageAgglomerative Clusters (t-SNE, balanced subset)",
                  f"{VIZ_DIR}/language_focused_vae_mahc_tsne.png")

    best_row = max((r for r in rows if r.get("ari") is not None), key=lambda r: r["ari"])
    best_Z, best_labels = cluster_outputs[best_row["method"]]
    crosstab = cluster_label_crosstab(best_labels, sub_languages)
    crosstab["counts"].to_csv("results/language_focused_crosstab.csv")
    plot_cluster_label_crosstab(
        crosstab["counts"], f"{best_row['method']}: Cluster vs. Language (balanced subset, best ARI)",
        f"{VIZ_DIR}/language_focused_crosstab.png",
    )
    print(f"\n=== Cluster x Language crosstab ({best_row['method']}, best ARI={best_row['ari']:.3f}) ===")
    print(crosstab["counts"].to_string())


if __name__ == "__main__":
    main()
