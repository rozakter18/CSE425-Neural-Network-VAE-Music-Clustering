"""
Lyrics feature extraction.

IMPORTANT FIX vs. the original project: uses a *multilingual* sentence
transformer by default, since the dataset mixes English, Bangla, and other
languages. Using an English-only model (e.g. all-MiniLM-L6-v2) on non-English
lyrics produces embeddings that don't meaningfully capture semantics, which
was likely a major contributor to the noisy hybrid-feature results.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def load_lyrics(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def embed_lyrics(texts: list[str], model_name: str = DEFAULT_MODEL, batch_size: int = 32) -> np.ndarray:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


def reduce_lyrics_embeddings(embeddings: np.ndarray, method: str = "auto",
                              variance_to_keep: float = 0.95, random_state: int = 42):
    """Reduce lyric embedding dimensionality.

    method="auto" (default) uses automatic PCA dimension selection
    (see src/dimensionality.py — Minka MLE / Hoyle 2008 discussion)
    instead of an arbitrary fixed variance threshold, so the number of
    retained dimensions is chosen objectively from the data rather than
    hand-picked.

    method="variance" reproduces the fixed-threshold behavior if you want
    it for comparison.

    Returns (reduced_embeddings, fitted_pca, selection_info).
    """
    if method == "auto":
        from .dimensionality import select_pca_dimension
        info = select_pca_dimension(embeddings, random_state=random_state)
        n_components = info["n_components"]
    else:
        info = {"method": "fixed_variance_threshold", "variance_to_keep": variance_to_keep}
        pca_probe = PCA(n_components=min(embeddings.shape) - 1)
        pca_probe.fit(embeddings)
        cumulative = np.cumsum(pca_probe.explained_variance_ratio_)
        n_components = int(np.searchsorted(cumulative, variance_to_keep) + 1)
        info["n_components"] = n_components

    pca = PCA(n_components=n_components, random_state=random_state)
    reduced = pca.fit_transform(embeddings)
    return reduced.astype(np.float32), pca, info
