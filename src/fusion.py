"""
Standardizes audio and lyrics feature blocks independently (so one
modality's raw scale doesn't dominate) and fuses them, optionally with
modality weights.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler


def fuse_features(audio_feats: np.ndarray, lyric_feats: np.ndarray,
                   w_audio: float = 1.0, w_lyrics: float = 1.0):
    """Z-score each modality separately, apply weights, concatenate.

    Weighting both at 1.0 by default: let the model learn relative
    importance rather than hand-picking a split. Pass w_audio/w_lyrics if
    you want to replicate a weighted-fusion ablation.
    """
    audio_scaler = StandardScaler()
    lyric_scaler = StandardScaler()

    audio_scaled = audio_scaler.fit_transform(audio_feats) * w_audio
    lyric_scaled = lyric_scaler.fit_transform(lyric_feats) * w_lyrics

    fused = np.concatenate([audio_scaled, lyric_scaled], axis=1).astype(np.float32)
    return fused, audio_scaler, lyric_scaler
