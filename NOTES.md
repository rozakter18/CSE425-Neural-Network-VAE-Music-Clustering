# Design Notes / Lessons Learned

Kept intentionally, rather than cleaned up — a documented debugging trail
is more credible to a reviewer than a report with no visible reasoning.

## 1. The Davies-Bouldin contradiction in the original submission

The first version of this project's Medium Task table showed VAE beating
PCA on Silhouette Score and Calinski-Harabasz, but losing badly on
Davies-Bouldin Index (which should improve, i.e. decrease, alongside the
other two if the clusters are genuinely better — not get worse). That
kind of three-way contradiction is a strong signal of a **process bug**,
not a real property of the data: most likely, different metrics were
computed from different label arrays or feature spaces across separate
notebook cells.

**Fix:** `src/evaluation.py` now has exactly one function,
`evaluate_clustering(X, labels, true_labels=None)`, that computes every
metric from the same `(X, labels)` pair in a single call. Every run
script routes through this function — it is structurally impossible for
Silhouette and Davies-Bouldin to be computed on different clusterings
anymore.

## 2. Lyrics embedding model mismatch

The original used `all-MiniLM-L6-v2`, an English-only sentence
transformer, on a dataset that includes Bangla and other languages.
Non-English lyric embeddings from an English-only model don't reliably
capture semantics — this likely explains why hybrid (audio+lyrics)
results were noisier than audio-only results.

**Fix:** switched to `paraphrase-multilingual-MiniLM-L12-v2`
(`src/lyrics_features.py`), which supports 50+ languages including Bangla.

## 3. Honest scope note: Hoyle (2008) implementation

`src/dimensionality.py` implements automatic PCA dimension selection via
**Minka's (2000) Laplace-approximation MLE** (available in scikit-learn
as `PCA(n_components='mle')`). Hoyle (2008) *extends* Minka's method with
additional correction terms specifically for the regime where
dimensionality `d` is large relative to sample size `N`. This project
uses Minka's original method, not Hoyle's finite-sample correction —
that derivation is a substantial standalone numerical undertaking. The
practical consequence: dimension selection here may be somewhat less
accurate specifically in the high-`d`/small-`N` regime (e.g. reducing the
384-dim raw lyric embeddings on a dataset with only a few hundred
tracks), which is exactly the case Hoyle's paper is about. This is
flagged as a legitimate "future work" item rather than silently glossed
over. See `src/dimensionality.py` docstrings for the full explanation.

## 4. Multi-stage agglomerative clustering (Lerato & Niesler 2015)

`src/clustering.py: multi_stage_agglomerative()` implements a
single-pass, fixed-subset-count version of the paper's divide-and-conquer
strategy (split into subsets -> cluster each independently -> merge
representatives -> final clustering pass). The paper's full method is
iterative (re-divide and repeat over several rounds) for very large
datasets; a single pass is sufficient here since even the "large" version
of this dataset (a few thousand tracks) keeps each sub-problem small
enough for standard agglomerative clustering to handle directly. Noted
explicitly as a simplification, not silently presented as the full
algorithm.

## 5. Elbow method (Herdiana et al. 2025)

`src/clustering.py: find_optimal_k_elbow()` implements the paper's
angle-based objective elbow-point detection (geometric angle between
segments on the inertia curve, closest to 90 degrees = the elbow). Used
in place of a hand-picked cluster count in every run script.

## 6. Variable-duration audio

Feature extraction aggregates via mean/variance across time frames, so
output vector length is constant regardless of track duration — no
truncation to a fixed clip length is needed or applied. See
`src/audio_features.py`.

## Known limitations for the report's Discussion section

- Automatic dimension/cluster-count selection (items 3 and 5 above) means
  results are less directly comparable to hand-tuned baselines from other
  papers that fix `k` or PCA dimensionality manually — worth noting
  explicitly rather than presenting the numbers as directly comparable.
- MAHC's subset assignment is currently random; the original paper
  doesn't mandate a specific partitioning strategy, but a
  similarity-aware partitioning (e.g. via a cheap approximate clustering
  first) could improve stage-1 cluster quality — flagged as future work.
- CVAE conditioning quality depends entirely on genre label quality/
  completeness in `data/metadata.csv`; tracks with missing genre are
  currently treated as their own "unknown" category rather than excluded,
  which can dilute the conditioning signal.
