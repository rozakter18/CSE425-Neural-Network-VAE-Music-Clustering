"""
Consolidates results from all three task scripts into the single
results/clustering_metrics.csv the instructor's suggested repo structure
calls for, tagged by task/phase so nothing is overwritten.
"""
import os
import pandas as pd

CONSOLIDATED_PATH = "results/clustering_metrics.csv"


def append_results(rows_df: pd.DataFrame, task: str, path: str = CONSOLIDATED_PATH) -> None:
    rows_df = rows_df.copy()
    rows_df.insert(0, "task", task)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        existing = pd.read_csv(path)
        # Replace any previous rows for this task (so re-running a task
        # script doesn't just keep appending duplicate rows).
        existing = existing[existing["task"] != task]
        combined = pd.concat([existing, rows_df], ignore_index=True)
    else:
        combined = rows_df

    combined.to_csv(path, index=False)
    print(f"[results_io] updated {path} ({len(rows_df)} rows for task='{task}')")
