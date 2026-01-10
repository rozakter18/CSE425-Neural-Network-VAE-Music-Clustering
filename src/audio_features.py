"""
Audio feature extraction.

Extracts a fixed-length statistical summary (mean + variance) of standard
spectral/temporal descriptors from each audio file:
  - MFCC (13 coeffs)
  - Chroma STFT (12 bins)
  - Spectral Centroid
  - Spectral Rolloff
  - Spectral Bandwidth
  - Spectral Contrast (7 bands)
  - Zero-Crossing Rate
  - RMS Energy

mean+var of each -> a single fixed-length vector per track, regardless of
track duration.
"""
import numpy as np
import librosa
from tqdm import tqdm


def extract_audio_features(path: str, sr: int = 22050, duration: float = None,
                            include_duration: bool = True) -> np.ndarray:
    """Extract one feature vector from a single audio file.

    duration: cap on seconds loaded. Default None = load the FULL track.
    Since every feature below is aggregated via mean/variance across time
    frames, the output vector length is constant regardless of track
    length — variable-duration tracks are handled naturally, nothing else
    in the pipeline needs to change.

    include_duration: append the raw track length (seconds) as an extra
    feature. Useful signal if your dataset mixes full songs with much
    shorter clips/interludes; set False to exclude it if you'd rather
    duration not influence clustering directly.
    """
    y, sr = librosa.load(path, sr=sr, duration=duration, mono=True)
    if y.size == 0:
        raise ValueError(f"Empty audio signal: {path}")

    track_duration_sec = len(y) / sr
    feats = []

    def add(feature_matrix):
        # feature_matrix shape: (n_features, n_frames)
        feats.append(feature_matrix.mean(axis=1))
        feats.append(feature_matrix.var(axis=1))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    add(mfcc)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    add(chroma)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    add(centroid)

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    add(rolloff)

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    add(bandwidth)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    add(contrast)

    zcr = librosa.feature.zero_crossing_rate(y=y)
    add(zcr)

    rms = librosa.feature.rms(y=y)
    add(rms)

    if include_duration:
        feats.append(np.array([track_duration_sec]))

    return np.concatenate(feats).astype(np.float32)


def extract_audio_features_batch(paths: list[str], **kwargs) -> np.ndarray:
    """Extract features for a list of files, skipping (and warning about)
    any that fail to load, returning (features, valid_indices)."""
    out = []
    valid_idx = []
    for i, p in enumerate(tqdm(paths, desc="Extracting audio features")):
        try:
            out.append(extract_audio_features(p, **kwargs))
            valid_idx.append(i)
        except Exception as e:
            print(f"[audio_features] skipping {p}: {e}")
    return np.vstack(out), valid_idx
