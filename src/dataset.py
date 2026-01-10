"""
Scans data/audio and data/lyrics, matches files by shared filename stem,
extracts audio + lyrics features, and caches everything to
data/features_cache.npz so downstream task scripts don't re-extract.

Optionally reads data/metadata.csv (columns: id,language,genre) to attach
partial labels used for ARI/NMI/Purity and the CVAE's conditioning input.
"""
import os
import numpy as np
import pandas as pd

from .audio_features import extract_audio_features_batch
from .lyrics_features import load_lyrics, embed_lyrics, reduce_lyrics_embeddings

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg")


def _stem(fname: str) -> str:
    return os.path.splitext(fname)[0]


def find_matched_pairs(audio_dir: str, lyrics_dir: str):
    audio_files = {_stem(f): os.path.join(audio_dir, f)
                   for f in os.listdir(audio_dir) if f.lower().endswith(AUDIO_EXTS)}
    lyric_files = {_stem(f): os.path.join(lyrics_dir, f)
                   for f in os.listdir(lyrics_dir) if f.lower().endswith(".txt")}

    common_ids = sorted(set(audio_files) & set(lyric_files))
    missing_lyrics = sorted(set(audio_files) - set(lyric_files))
    missing_audio = sorted(set(lyric_files) - set(audio_files))

    if missing_lyrics:
        print(f"[build_dataset] {len(missing_lyrics)} audio files have no matching lyrics, skipping them")
    if missing_audio:
        print(f"[build_dataset] {len(missing_audio)} lyric files have no matching audio, skipping them")

    return common_ids, audio_files, lyric_files


def attach_metadata(ids, metadata_csv: str = "data/metadata.csv"):
    """Looks up language/genre for each id from metadata_csv.

    Deliberately a SEPARATE step from feature extraction/caching: audio
    and lyrics feature extraction is expensive (tens of minutes) and its
    cache should be reused freely, but metadata.csv is cheap to read and
    you may reasonably create/update it AFTER already having a cached
    features_cache.npz (as happened in practice: metadata.csv was built
    from an old project's CSVs after extraction had already run). This
    function is called every time build_dataset() runs, cache hit or
    not, so an updated metadata.csv always takes effect without needing
    to re-extract audio/lyrics features.
    """
    languages = np.array(["unknown"] * len(ids), dtype=object)
    genres = np.array(["unknown"] * len(ids), dtype=object)

    if not os.path.exists(metadata_csv):
        print(f"[dataset] no metadata.csv found at {metadata_csv} — language/genre labels unavailable")
        return languages, genres

    meta = pd.read_csv(metadata_csv, dtype=str).set_index("id")
    id_list = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    for i, track_id in enumerate(id_list):
        if track_id in meta.index:
            row = meta.loc[track_id]
            if "language" in meta.columns and pd.notna(row.get("language")):
                languages[i] = row["language"]
            if "genre" in meta.columns and pd.notna(row.get("genre")):
                genres[i] = row["genre"]

    n_matched = (languages != "unknown").sum()
    print(f"[dataset] attached metadata for {n_matched} / {len(id_list)} tracks from {metadata_csv}")
    if n_matched == 0:
        print("[dataset] WARNING: metadata.csv exists but matched 0 tracks — "
              "check that its 'id' column values exactly match your audio/lyrics filename stems")
    return languages, genres


def build_dataset(
    audio_dir: str = "data/audio",
    lyrics_dir: str = "data/lyrics",
    metadata_csv: str = "data/metadata.csv",
    cache_path: str = "data/features_cache.npz",
    lyrics_reduction_method: str = "auto",  # "auto" (Minka MLE) or "variance"
    force_rebuild: bool = False,
):
    if os.path.exists(cache_path) and not force_rebuild:
        print(f"[build_dataset] loading cached features from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        result = {k: data[k] for k in data.files}
        # Always re-attach metadata, even on a cache hit — metadata.csv
        # may have been created/updated after the cache was built (this
        # is exactly what happened in practice, and silently using the
        # stale "unknown" labels baked into an old cache would quietly
        # disable weighted sampling, ARI/NMI/Purity, and CVAE conditioning
        # without any error).
        result["languages"], result["genres"] = attach_metadata(result["ids"], metadata_csv)
        return result

    ids, audio_files, lyric_files = find_matched_pairs(audio_dir, lyrics_dir)
    if len(ids) == 0:
        raise RuntimeError(
            "No matched audio/lyrics pairs found. Check that filenames share "
            "the same stem, e.g. song_0001.wav <-> song_0001.txt"
        )
    print(f"[build_dataset] {len(ids)} matched audio/lyrics pairs found")

    audio_paths = [audio_files[i] for i in ids]
    audio_feats, valid_idx = extract_audio_features_batch(audio_paths)
    ids = [ids[i] for i in valid_idx]

    lyric_texts = [load_lyrics(lyric_files[i]) for i in ids]
    lyric_embeddings = embed_lyrics(lyric_texts)
    lyric_feats, lyrics_pca, lyrics_dim_info = reduce_lyrics_embeddings(
        lyric_embeddings, method=lyrics_reduction_method)
    print(f"[dataset] lyrics PCA dimension selection: {lyrics_dim_info['n_components']} dims "
          f"(method: {lyrics_dim_info['method']})")

    ids_array = np.array(ids, dtype=object)
    languages, genres = attach_metadata(ids_array, metadata_csv)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(
        cache_path,
        ids=ids_array,
        audio_features=audio_feats,
        lyric_features=lyric_feats,
        languages=languages,
        genres=genres,
    )
    print(f"[build_dataset] cached features to {cache_path}")

    return {
        "ids": ids_array,
        "audio_features": audio_feats,
        "lyric_features": lyric_feats,
        "languages": languages,
        "genres": genres,
    }


if __name__ == "__main__":
    build_dataset()
