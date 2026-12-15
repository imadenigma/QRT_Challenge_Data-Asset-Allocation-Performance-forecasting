import numpy as np








RET_COLS = [f"RET_{i}" for i in range(1, 21)]  # RET_1 = most recent
VOL_COLS = [f"SIGNED_VOLUME_{i}" for i in range(1, 21)]
RAW_FEATURES = RET_COLS + VOL_COLS + ["MEDIAN_DAILY_TURNOVER"]


def benchmark_features(df):
    """Add QRT benchmark features in place; return the feature list."""
    feats = list(RAW_FEATURES)
    for k in [3, 5, 10, 15, 20]:
        df[f"AVERAGE_PERF_{k}"] = df[RET_COLS[:k]].mean(axis=1)
        df[f"ALLOCATIONS_AVERAGE_PERF_{k}"] = (
            df.groupby("TS")[f"AVERAGE_PERF_{k}"].transform("mean"))
        feats += [f"AVERAGE_PERF_{k}", f"ALLOCATIONS_AVERAGE_PERF_{k}"]
    df["STD_PERF_20"] = df[RET_COLS].std(axis=1)
    df["ALLOCATIONS_STD_PERF_20"] = df.groupby("TS")["STD_PERF_20"].transform("mean")
    return feats + ["STD_PERF_20", "ALLOCATIONS_STD_PERF_20"]

def ts_features(df, eps = 1e-8):
    R = df[RET_COLS].to_numpy(dtype="float64") # col 0 => most recent return
    V = df[VOL_COLS].to_numpy(dtype="float64")
    std20 = np.nanstd(R, axis=1) + eps
    new = {
        "Z_RET_1" : R[:, 0] / std20,
        "SHARPE_5" : np.nanmean(R[:, :5], axis=1) / std20,
        "SHARPE_20" : np.nanmean(R, axis=1) / std20,
        "VOL_RATIO_5_20" : (np.nanstd(R[:, :5], axis = 1) + eps) / std20,
        "TREND_5" : np.nansum(R[:, :5], axis=1) / (np.nansum(np.abs(R[:, :5]), axis=1)),
        "TREND_20" : np.nansum(R, axis=1) / (np.nansum(np.abs(R), axis=1)),
        "POS_FRAC_5" : (R[:, :5] > 0).mean(axis=1),
        "RV_AGREE_5" : np.nanmean(np.sign(R[:, :5]) * V[:, :5], axis=1)
    }
    for k,v in new.items():
        df[k] = v.astype("float32")
    return list(new)

F1_CORE = ["Z_RET_1", "SHARPE_5", "SHARPE_20"]  # kept after pruning (t 0.5 vs full f1)


def base_features(df):
    df["LOG_TURNOVER"] = np.log(df["MEDIAN_DAILY_TURNOVER"].clip(lower=1e-6)).astype("float32")
    return ["LOG_TURNOVER"]

CS_INPUTS = ["RET_1", "Z_RET_1", "SHARPE_5", "SHARPE_20"]

def cs_features(df, cols=CS_INPUTS):
    by_date = df.groupby("TS")
    by_group = df.groupby(["TS", "GROUP"])
    new = []
    for c in cols:
        df[f"{c}_DM"] = (df[c] - by_date[c].transform("mean")).astype("float32")
        df[f"{c}_RANK"] = by_date[c].rank(pct=True).astype("float32")
        df[f"{c}_GDM"] = (df[c] - by_group[c].transform("mean")).astype("float32")
        df[f"{c}_GRANK"] = by_group[c].rank(pct=True).astype("float32")
        new += [f"{c}_DM", f"{c}_RANK", f"{c}_GDM", f"{c}_GRANK"]
    return new


def market_features(df):
    by = [df["TS"], df["GROUP"]]
    vol20 = df[RET_COLS].std(axis=1, ddof=0)
    new = {
        "G_DISPERSION": df["RET_1"].groupby(by).transform("std"),     # do peers move apart?
        "G_BREADTH": (df["RET_1"] > 0).groupby(by).transform("mean"),  # share of peers up
        "G_VOL20": vol20.groupby(by).transform("mean"),               # volatility regime
    }
    for k, v in new.items():
        df[k] = v.astype("float32")
    return list(new)