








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