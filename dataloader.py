import pandas as pd


def load_data(path):
    df = pd.read_csv(path, sep=" ", header=None)
    df = df.dropna(axis=1)

    cols = ["unit", "cycle"] + \
           [f"op{i}" for i in range(1, 4)] + \
           [f"s{i}" for i in range(1, 22)]

    df.columns = cols

    return df