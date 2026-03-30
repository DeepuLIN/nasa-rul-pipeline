import numpy as np


def create_sequences(df, features, window=30):
    X, y = [], []

    df = df.sort_values(["unit", "cycle"])

    for unit, temp in df.groupby("unit"):
        values = temp[features].values
        targets = temp["RUL"].values

        for i in range(len(temp) - window):
            X.append(values[i:i+window])
            y.append(targets[i+window])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)