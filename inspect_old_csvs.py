"""
Inspects the old project's CSV files to figure out which one(s) contain
usable id/language/genre info for building the new pipeline's
data/metadata.csv.

Prints columns, shape, and a few sample rows for each CSV found — paste
this output back for a recommendation on which file(s) to use and how
the id column should be matched against the new track ids in
data/features_cache.npz.

Run:
    python inspect_old_csvs.py "C:\\path\\to\\your\\csvs\\folder"

If no path given, defaults to .\\csvs relative to wherever you run it.
"""
import sys
import os
import pandas as pd
import numpy as np

CSV_DIR = sys.argv[1] if len(sys.argv) > 1 else "csvs"


def main():
    if not os.path.isdir(CSV_DIR):
        print(f"Folder not found: {CSV_DIR}")
        print("Usage: python inspect_old_csvs.py \"C:\\path\\to\\csvs\"")
        return

    csv_files = [f for f in os.listdir(CSV_DIR) if f.lower().endswith(".csv")]
    if not csv_files:
        print(f"No CSV files found in {CSV_DIR}")
        return

    # Load current pipeline's track ids for cross-referencing, if available
    current_ids = None
    if os.path.exists("data/features_cache.npz"):
        cache = np.load("data/features_cache.npz", allow_pickle=True)
        current_ids = set(cache["ids"].tolist())
        print(f"[info] loaded {len(current_ids)} track ids from data/features_cache.npz for cross-reference\n")

    for fname in sorted(csv_files):
        path = os.path.join(CSV_DIR, fname)
        print("=" * 70)
        print(fname)
        print("=" * 70)
        try:
            df = pd.read_csv(path, nrows=5000)  # sample for speed on large files
        except Exception as e:
            print(f"  could not read: {e}")
            continue

        print(f"  shape (sampled up to 5000 rows): {df.shape}")
        print(f"  columns: {list(df.columns)}")
        print(f"  dtypes:\n{df.dtypes.to_string()}")
        print(f"\n  first 3 rows:")
        print(df.head(3).to_string())

        # Heuristic: flag columns that look like language/genre/id
        lang_cols = [c for c in df.columns if "lang" in c.lower()]
        genre_cols = [c for c in df.columns if "genre" in c.lower()]
        id_cols = [c for c in df.columns if c.lower() in ("id", "track_id", "filename", "file", "song_id", "name")]
        print(f"\n  possible language column(s): {lang_cols}")
        print(f"  possible genre column(s): {genre_cols}")
        print(f"  possible id column(s): {id_cols}")

        # If we have current ids and a plausible id column, check overlap
        if current_ids and id_cols:
            for id_col in id_cols:
                sample_values = set(df[id_col].astype(str).str.replace(r"\.(wav|mp3|txt)$", "", regex=True).head(5000))
                overlap = len(sample_values & current_ids)
                print(f"  overlap between '{id_col}' (sampled) and current pipeline ids: {overlap} / {len(sample_values)}")

        print()


if __name__ == "__main__":
    main()