import numpy as np
import torch
import torch.nn as nn

from config import *
from dataloader import load_data
from preprocessing import add_rul, cap_rul, select_sensors
from feature_engineering import feature_engineering
from sequence import create_sequences
from model import get_model

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main():

    # ========================================================
    # LOAD
    # ========================================================
    df = load_data(DATA_PATH)

    # ========================================================
    # PREPROCESS
    # ========================================================
    df = add_rul(df)
    df = cap_rul(df)
    df = select_sensors(df)

    # ========================================================
    # FEATURE ENGINEERING
    # ========================================================
    df_feat = feature_engineering(df)

    # ========================================================
    # SPLIT (by unit → NO LEAKAGE)
    # ========================================================
    train_units, test_units = train_test_split(
        df_feat["unit"].unique(), test_size=0.2, random_state=42
    )

    train_df = df_feat[df_feat["unit"].isin(train_units)]
    test_df  = df_feat[df_feat["unit"].isin(test_units)]

    # ========================================================
    # NORMALIZE
    # ========================================================
    feature_cols = [c for c in train_df.columns if c not in ["unit", "cycle", "RUL"]]

    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols]  = scaler.transform(test_df[feature_cols])

    device = DEVICE if torch.cuda.is_available() else "cpu"

    # ========================================================
    # XGBOOST
    # ========================================================
    if MODEL_TYPE == "xgb":

        X_train = train_df[feature_cols]
        y_train = train_df["RUL"]

        X_test = test_df[feature_cols]
        y_test = test_df["RUL"]

        model = get_model("xgb")
        model.fit(X_train, y_train)

        pred = model.predict(X_test)

    # ========================================================
    # CNN / HYBRID
    # ========================================================
    else:

        X_train_seq, y_train_seq = create_sequences(train_df, feature_cols, WINDOW_SIZE)
        X_test_seq, y_test_seq   = create_sequences(test_df, feature_cols, WINDOW_SIZE)

        X_train_t = torch.tensor(X_train_seq).to(device)
        y_train_t = torch.tensor(y_train_seq).to(device)

        # ---------------- CNN ----------------
        if MODEL_TYPE == "cnn":

            model = get_model("cnn", input_dim=X_train_seq.shape[2]).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            loss_fn = nn.MSELoss()

            for epoch in range(EPOCHS):
                model.train()

                pred, _ = model(X_train_t)
                loss = loss_fn(pred.squeeze(), y_train_t)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                print(f"Epoch {epoch} Loss: {loss.item():.4f}")

            model.eval()
            with torch.no_grad():
                pred, _ = model(torch.tensor(X_test_seq).to(device))

            pred = pred.cpu().numpy().squeeze()
            y_test = y_test_seq

        # ---------------- HYBRID ----------------
        elif MODEL_TYPE == "hybrid":

            cnn, xgb = get_model("hybrid", input_dim=X_train_seq.shape[2])
            cnn = cnn.to(device)

            optimizer = torch.optim.Adam(cnn.parameters(), lr=LEARNING_RATE)
            loss_fn = nn.MSELoss()

            # ---- train CNN ----
            for epoch in range(EPOCHS):
                cnn.train()

                pred, _ = cnn(X_train_t)
                loss = loss_fn(pred.squeeze(), y_train_t)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                print(f"Epoch {epoch} Loss: {loss.item():.4f}")

            # ---- embeddings ----
            cnn.eval()
            with torch.no_grad():
                _, emb_train = cnn(X_train_t)
                _, emb_test  = cnn(torch.tensor(X_test_seq).to(device))

            emb_train = emb_train.cpu().numpy()
            emb_test  = emb_test.cpu().numpy()

            # ---- XGB ----
            xgb.fit(emb_train, y_train_seq)
            pred = xgb.predict(emb_test)

            y_test = y_test_seq

    # ========================================================
    # EVALUATION
    # ========================================================
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    print("\n=== TEST PERFORMANCE ===")
    print("R2   :", round(r2, 4))
    print("MAE  :", round(mae, 4))
    print("RMSE :", round(rmse, 4))


if __name__ == "__main__":
    main()