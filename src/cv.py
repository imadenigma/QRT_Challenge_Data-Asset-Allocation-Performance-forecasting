import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.dummy import DummyClassifier


def make_folds(df, n_folds=5, seed = 42):
    dates = df["TS"].unique()
    order = np.random.default_rng(seed).permutation(len(dates))
    fold_of_date = {dates[j]: i % n_folds for i, j in enumerate(order)}
    return df["TS"].map(fold_of_date).to_numpy()

def evaluate(model, df, features, folds, target="target", train_target=None, weight=None):
    y = (df[target].to_numpy() > 0).astype(int)
    t = df[train_target or target].to_numpy()
    w = None if weight is None else np.asarray(weight)
    X = df[features]
    oof = np.zeros(len(df), dtype=int)
    scores = []

    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        m = clone(model)
        y_fit = (t[tr] > 0).astype(int) if is_classifier(m) else t[tr]
        m.fit(X[tr], y_fit, **({} if w is None else {"sample_weight": w[tr]}))
        pred = m.predict(X[va])
        oof[va] = pred if is_classifier(m) else (pred > 0)
        scores.append((oof[va] == y[va]).mean())

    scores = np.array(scores)
    hit = pd.Series(oof == y, index=df.index)
    print(f"acc {scores.mean():.4f} +/- {scores.std():.4f} | vs always-1 {scores.mean() - y.mean():+.4f}")
    print("per group:", hit.groupby(df["GROUP"]).mean().round(4).to_dict())
    return scores, oof
