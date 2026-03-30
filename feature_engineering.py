def feature_engineering(df, window=5):
    df_feat = df.copy()

    feature_cols = [c for c in df.columns if c not in ["unit", "cycle", "RUL"]]

    for col in feature_cols:
        df_feat[f"{col}_mean"] = df_feat.groupby("unit")[col].transform(
            lambda x: x.rolling(window).mean()
        )

        df_feat[f"{col}_std"] = df_feat.groupby("unit")[col].transform(
            lambda x: x.rolling(window).std()
        )

        df_feat[f"{col}_diff"] = df_feat.groupby("unit")[col].diff()

    df_feat = df_feat.dropna()

    return df_feat