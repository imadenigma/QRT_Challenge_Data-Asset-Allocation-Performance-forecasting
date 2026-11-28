import pandas as pd
import numpy as np



def load_data(file_paths = ("../data/X_train.csv", "../data/y_train.csv", "../data/X_test.csv")):
    df = (pd.read_csv(file_paths[0], index_col='ROW_ID')
          .merge(pd.read_csv(file_paths[1], index_col='ROW_ID'), how='inner', on='ROW_ID', validate="one_to_one"))

    float_cols = df.select_dtypes(['float64']).columns
    df[float_cols] = df[float_cols].astype(np.float32)

    print(len(df))

    test_data = pd.read_csv(file_paths[2], index_col='ROW_ID')
    float_cols = test_data.select_dtypes(['float64']).columns
    test_data[float_cols] = test_data[float_cols].astype(np.float32)
    assert not df.duplicated(["TS", "ALLOCATION"]).any()

    return (df, pd.read_csv(file_paths[2], index_col='ROW_ID'))

