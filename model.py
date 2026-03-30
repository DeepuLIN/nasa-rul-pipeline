import torch.nn as nn
from xgboost import XGBRegressor
from config import XGB_PARAMS, HYBRID_XGB_PARAMS


# -----------------------------
# CNN MODEL
# -----------------------------
class CNNModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.embedding = nn.Linear(128, 64)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))

        x = self.pool(x).squeeze(-1)

        x = self.dropout(x)

        emb = self.embedding(x)
        out = self.fc(emb)

        return out, emb

# -----------------------------
# MODEL FACTORY
# -----------------------------
def get_model(model_type, input_dim=None):

    if model_type == "xgb":
        return XGBRegressor(**XGB_PARAMS)

    elif model_type == "cnn":
        return CNNModel(input_dim)

    elif model_type == "hybrid":
        cnn = CNNModel(input_dim)
        xgb = XGBRegressor(**HYBRID_XGB_PARAMS)
        return cnn, xgb

    else:
        raise ValueError("Invalid model type")