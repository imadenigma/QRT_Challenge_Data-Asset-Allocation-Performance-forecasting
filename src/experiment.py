import numpy as np
import pandas as pd
from src.cv import evaluate
from src.results import log_result

def paired_t(df, oof_a, oof_b):
    y = (df["target"] > 0).to_numpy()
    d = pd.Series((oof_a == y).astype(float) - (oof_b == y).astype(float), index=df.index).groupby(df["TS"]).mean()
    return d.mean(), d.mean() / d.sem() #standard error of the mean : sem and t stat: mean / sem if |t| > 2 then significant difference

def run_family(name, model, df, feats, folds, base_oof, notes = "", **kw):
    scores, oof = evaluate(model, df, feats, folds, **kw)
    diff, t = paired_t(df, oof, base_oof)
    print(f"{name}: vs baseline {diff:+.4f} | t {t:.1f}")
    log_result(name, feats, scores, notes=f"{notes} | vs baseline {diff:+.4f} | t {t:.1f}")
    return scores, oof