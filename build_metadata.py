"""
Builds data/metadata.csv (id, language, genre) from the old project's
metadata_cleaned.csv, which has 3157 rows -- matching this pipeline's
3157 extracted audio/lyrics pairs exactly.

Genre in metadata_cleaned.csv is multi-label (comma-separated tags, e.g.
"Jazz,Vocal Jazz,Traditional Pop,..."). This takes the FIRST tag as the
primary genre for a single-label column, since ARI/NMI/Purity and CVAE
conditioning need one label per track. This is a standard simplification
-- worth a one-line mention in your report's data section.

Run:
    python build_metadata.py "csvs/metadata_cleaned.csv"
"""
import sys
import os
import pandas as pd
import numpy as np

SOURCE_CSV = sys.argv[1] if len(sys.argv) > 1 else "csvs/metadata_cleaned.csv"
OUTPUT_CSV = "data/metadata.csv"


def primary_genre(genre_str: str) -> str:
    if pd.isna(genre_str) or not str(genre_str).strip():
        return "unknown"
    return str(genre_str).split(",")[0].strip()


def main():
    if not os.path.exists(SOURCE_CSV):
        print(f"Not found: {SOURCE_CSV}")
        return

    df = pd.read_csv(SOURCE_CSV)
    print(f"[build_metadata] loaded {len(df)} rows from {SOURCE_CSV}")
    print(f"[build_metadata] columns: {list(df.columns)}")

    id_col = "Audio_ID" if "Audio_ID" in df.columns else "TrackID"
    lang_col = "Language" if "Language" in df.columns else "language_eda"
    genre_col = "Genre" if "Genre" in df.columns else "genre_eda"

    metadata = pd.DataFrame({
        "id": df[id_col].astype(str),
        "language": df[lang_col].fillna("unknown").astype(str),
        "genre": df[genre_col].apply(primary_genre),
    })

    print(f"\n[build_metadata] language distribution:\n{metadata['language'].value_counts().to_string()}")
    print(f"\n[build_metadata] top 15 primary genres:\n{metadata['genre'].value_counts().head(15).to_string()}")

    # Cross-check against the current pipeline's actual extracted ids
    if os.path.exists("data/features_cache.npz"):
        cache = np.load("data/features_cache.npz", allow_pickle=True)
        current_ids = set(cache["ids"].tolist())
        metadata_ids = set(metadata["id"].tolist())
        overlap = current_ids & metadata_ids
        print(f"\n[build_metadata] current pipeline ids: {len(current_ids)}")
        print(f"[build_metadata] metadata ids: {len(metadata_ids)}")
        print(f"[build_metadata] overlap: {len(overlap)} "
              f"({100 * len(overlap) / max(len(current_ids), 1):.1f}% of current pipeline ids covered)")

        missing = current_ids - metadata_ids
        if missing:
            print(f"[build_metadata] {len(missing)} current pipeline ids have NO metadata match, "
                  f"first 10: {list(missing)[:10]}")
    else:
        print("\n[build_metadata] data/features_cache.npz not found — skipping overlap check")

    os.makedirs("data", exist_ok=True)
    metadata.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[build_metadata] wrote {OUTPUT_CSV} ({len(metadata)} rows)")


if __name__ == "__main__":
    main()