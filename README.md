# CSE425 — VAE for Hybrid-Language Music Clustering

A reproducible neural-network pipeline for clustering multilingual and multi-genre music using audio features, lyric embeddings, Variational Autoencoders, and multiple clustering algorithms.

## Project Overview

This project studies unsupervised clustering of a hybrid-language, hybrid-genre music collection using both acoustic and lyric information.

The pipeline combines:

- handcrafted audio descriptors
- multilingual lyric embeddings
- Variational Autoencoders and related architectures
- traditional PCA baselines
- several clustering algorithms
- internal and label-based clustering metrics

The dataset contains **3,157 tracks** with matched audio and lyric information. Because the language and genre distributions are highly imbalanced, the project also includes weighted training and dedicated balanced analyses.

## Objectives

- Build compact latent representations from audio and lyric features
- Compare VAE-based representations with PCA
- Evaluate multiple clustering algorithms on the learned spaces
- Investigate minority-language separability
- Analyse the effect of class imbalance
- Ensure that every clustering metric is computed from the same feature-label pair
- Make the full experiment reproducible through fixed seeds, tests, and documented scripts

## Models

- Basic Variational Autoencoder
- Enhanced Variational Autoencoder
- Beta-VAE
- Conditional VAE
- Unconditioned Autoencoder
- Principal Component Analysis

## Clustering Methods

- K-Means
- Ward-linkage Agglomerative Clustering
- Multi-Stage Agglomerative Hierarchical Clustering
- DBSCAN

## Evaluation Metrics

- Silhouette Score
- Calinski-Harabasz Index
- Davies-Bouldin Index
- Adjusted Rand Index
- Normalized Mutual Information
- Cluster Purity

## Feature Pipeline

### Audio Features

The audio pipeline extracts statistical summaries of:

- MFCCs
- Chroma STFT
- Spectral centroid
- Spectral rolloff
- Spectral bandwidth
- Spectral contrast
- Zero-crossing rate
- RMS energy
- Track duration

### Lyric Features

Lyrics are represented using multilingual sentence embeddings so that English, Bangla, Korean, and other available languages can be processed within one shared feature space.

### Multimodal Representation

```text
Audio files ──► Audio feature extraction ──┐
                                           ├──► Feature fusion ──► Latent space
Lyrics ───────► Multilingual embeddings ──┘
                                                        │
                                                        ▼
                                             Clustering and evaluation
```

## Experiments

### 1. Easy Task

Audio-only clustering using a Basic VAE and PCA baseline with K-Means.

```bash
python run_easy_task.py
```

### 2. Medium Task

Audio and lyric features are fused and evaluated using an Enhanced VAE, PCA, and multiple clustering algorithms.

```bash
python run_medium_task.py
```

### 3. Hard Task

Beta-VAE, Conditional VAE, Autoencoder, and PCA are compared against both language and genre labels.

```bash
python run_hard_task.py
```

### 4. Language-Focused Analysis

A balanced subset of English, Bangla, and Korean tracks is used to evaluate minority-language separability without majority-class dominance.

```bash
python run_language_focused_analysis.py
```

### 5. Genre-Focused Analysis

The most frequent genres are balanced and evaluated using the same representation and clustering framework.

```bash
python run_genre_focused_analysis.py
```

## Key Findings

- VAE-based representations generally outperform PCA on the larger, imbalanced experiments.
- Multi-stage agglomerative clustering can isolate a strong minority-language cluster on the full dataset.
- PCA performs better on the smaller balanced subsets, suggesting that the VAE advantage depends on sample size.
- Genre conditioning through CVAE does not outperform the unconditioned Autoencoder on overall genre alignment.
- Severe language and genre imbalance strongly affects clustering behaviour.
- Multi-stage agglomerative clustering is useful in the large-sample regime but may collapse into a near-single cluster on very small subsets.

## Repository Structure

```text
MusicClusteringVAE/
│
├── README.md
├── NOTES.md
├── requirements.txt
├── .gitignore
│
├── build_metadata.py
├── check_lyrics_pca.py
├── inspect_old_csvs.py
├── smoke_test.py
│
├── run_easy_task.py
├── run_medium_task.py
├── run_hard_task.py
├── run_language_focused_analysis.py
├── run_genre_focused_analysis.py
│
├── csvs/
├── data/
├── notebooks/
├── results/
├── src/
└── tests/
```

The local `.venv/` directory is intentionally excluded from version control.

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Reproducibility

The repository includes:

- fixed random seeds
- a unified metric-evaluation path
- reusable experiment scripts
- a synthetic-data smoke test
- unit tests for core pipeline components
- documented bug fixes and implementation notes

Run the smoke test:

```bash
python smoke_test.py
```

Run the test suite:

```bash
pytest tests
```

## Data and Generated Outputs

Large raw audio files, lyric files, cached embeddings, model checkpoints, and generated experiment outputs may not be included in the repository because of storage limitations.

The included scripts and metadata utilities document how the processed inputs and experimental outputs are generated.

## Project Report

The completed project report will be added later under:

```text
docs/VAE_Hybrid_Language_Music_Clustering_Report.pdf
```

## Course Information

- **Course:** CSE425 — Neural Networks
- **Institution:** BRAC University
- **Author:** Roza Akter
- **Original project date:** 10 January 2026

## Academic Note

This repository is maintained as an academic project archive. The implementation, experiments, results, and later-added report should be reviewed together when assessing the complete project.
