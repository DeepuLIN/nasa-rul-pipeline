def add_rul(df):
    df = df.copy()

    max_cycle = df.groupby("unit")["cycle"].max()
    df["RUL"] = df["unit"].map(max_cycle) - df["cycle"]

    return df


def cap_rul(df, max_rul=130):
    df = df.copy()
    df["RUL"] = df["RUL"].clip(upper=max_rul)
    return df


def select_sensors(df):
    useful_sensors = [
        "s2", "s3", "s4", "s7", "s8", "s9",
        "s11", "s12", "s13", "s14",
        "s15", "s17", "s20", "s21"
    ]

    cols = ["unit", "cycle"] + useful_sensors + ["RUL"]
    return df[cols].copy()