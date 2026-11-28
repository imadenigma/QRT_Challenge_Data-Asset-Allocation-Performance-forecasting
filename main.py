import pandas as pd

df = pd.read_csv('data/X_train.csv',index_col='ROW_ID')

# Not every allocation appears every day
def describe_every_allocation_appears_every_day():
    var = df.groupby(['TS'])["ALLOCATION"].nunique()
    print(var)

def count_nan_returns():
    for i in range(1, 20):
        print(f"RET_{i} NaN count: {df[f'RET_{i}'].isna().sum()}")


def X_train_count():
    print(f"X_train count: {len(df)}")





def main():
    describe_every_allocation_appears_every_day()
    count_nan_returns()
    X_train_count()










if __name__ == '__main__':
    main()