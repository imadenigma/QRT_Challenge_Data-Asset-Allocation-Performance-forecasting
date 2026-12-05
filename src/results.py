from datetime import datetime
from os import mkdir
from pathlib import Path

import pandas as pd

RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "results.csv"

ALWAYS_1 = 0.5072  # percentage of positive targets in train

def log_result(name, features, scores, notes= "", path=RESULTS_PATH):
    row = pd.DataFrame([{
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "name": name,
        "n_features": len(features),
        "mean" : round(scores.mean(), 4),
        "std" : round(scores.std(), 4),
        "vs_always_1" : round(scores.mean() - ALWAYS_1, 4),
        "notes" : notes,
    }])

    path.parent.mkdir(exist_ok=True)
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    return row
