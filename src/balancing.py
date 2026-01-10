"""
Handling for severe class imbalance in language labels (observed: ~96.6%
English, ~1.6% Bangla, ~1.6% Korean, remaining languages at 1-2 tracks
each in this dataset).

Two complementary tools, NOT interchangeable:

  compute_sample_weights()   -- for weighted sampling during VAE training,
      so minibatches aren't overwhelmingly English. Does not touch or
      duplicate the underlying data.

  stratified_balanced_subset() -- for a SEPARATE, dedicated
      language-focused analysis. With classes this small (e.g. 52 Bangla
      tracks), cluster-level metrics computed on the full imbalanced
      dataset are mostly noise for the minority languages. A balanced
      subsample lets you make a real, statistically defensible claim
      about hybrid-language clustering specifically, at the cost of a
      much smaller sample size.
"""
import numpy as np


def compute_sample_weights(labels: np.ndarray) -> np.ndarray:
    """Inverse-frequency sample weights, for use with
    torch.utils.data.WeightedRandomSampler. A track from a class with N
    members gets weight 1/N, so every class gets roughly equal expected
    representation per epoch regardless of its raw count."""
    labels = np.asarray(labels)
    unique, counts = np.unique(labels, return_counts=True)
    freq = dict(zip(unique, counts))
    weights = np.array([1.0 / freq[label] for label in labels], dtype=np.float64)
    return weights


def stratified_balanced_subset(labels: np.ndarray, min_class_size: int = 20,
                                target_per_class: int = None, random_state: int = 42) -> np.ndarray:
    """Returns indices for a class-balanced subsample.

    Classes with fewer than min_class_size members are EXCLUDED entirely
    (e.g. languages with only 1-2 tracks) — including them would just add
    noise, not signal; there's no meaningful "cluster structure" to find
    in a 1-track class.

    target_per_class: how many samples to take per remaining class.
    Defaults to the smallest remaining class's size (so every included
    class is represented equally, and nothing is duplicated).

    Returns indices into the original `labels` array.
    """
    labels = np.asarray(labels)
    rng = np.random.RandomState(random_state)

    unique, counts = np.unique(labels, return_counts=True)
    eligible_classes = unique[counts >= min_class_size]

    if len(eligible_classes) == 0:
        raise ValueError(f"No class has >= {min_class_size} members; lower min_class_size.")

    eligible_counts = {cls: (labels == cls).sum() for cls in eligible_classes}
    if target_per_class is None:
        target_per_class = min(eligible_counts.values())

    selected_indices = []
    for cls in eligible_classes:
        cls_indices = np.where(labels == cls)[0]
        n_take = min(target_per_class, len(cls_indices))
        chosen = rng.choice(cls_indices, size=n_take, replace=False)
        selected_indices.append(chosen)

    result = np.concatenate(selected_indices)
    rng.shuffle(result)
    return result


def summarize_balance(labels: np.ndarray, min_class_size: int = 20) -> dict:
    """Quick summary: what would a stratified_balanced_subset look like,
    without actually building it. Useful for deciding target_per_class
    and reporting the imbalance in your write-up."""
    labels = np.asarray(labels)
    unique, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    unique, counts = unique[order], counts[order]

    eligible = counts >= min_class_size
    return {
        "total_samples": len(labels),
        "n_classes": len(unique),
        "class_counts": dict(zip(unique.tolist(), counts.tolist())),
        "n_eligible_classes": int(eligible.sum()),
        "eligible_classes": unique[eligible].tolist(),
        "excluded_classes_too_small": unique[~eligible].tolist(),
        "balanced_subset_size_if_min": int(counts[eligible].min() * eligible.sum()) if eligible.any() else 0,
    }
