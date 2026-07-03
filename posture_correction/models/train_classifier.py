"""
ML Form Classifier — Phase 3 (run after collecting training data)

Two models:
  1. RandomForest on per-frame angle features (simple, fast to train)
  2. LSTM on sequences of frames (captures temporal patterns — thesis-worthy)

Usage:
    python models/train_classifier.py --data data/squat_*.csv --model rf
    python models/train_classifier.py --data data/squat_*.csv --model lstm
"""

import argparse
import glob
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from utils.logger import log


# Angle feature columns (used for RF and as LSTM features)
ANGLE_COLS = [
    "left_knee", "right_knee", "knee_avg",
    "left_hip", "right_hip",
    "left_elbow", "right_elbow",
    "spine_lean", "knee_symmetry", "hip_symmetry",
]


# ── Random Forest Classifier ─────────────────────────────────────────────────

def train_random_forest(df: pd.DataFrame, exercise: str):
    log.info("Training Random Forest classifier...")

    X = df[ANGLE_COLS].fillna(0).values
    y = (df["label"] == "good").astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\n── Random Forest Results ──")
    print(classification_report(y_test, y_pred, target_names=["bad", "good"]))

    # Feature importance
    importances = sorted(zip(ANGLE_COLS, model.feature_importances_), key=lambda x: -x[1])
    print("Top features:")
    for feat, imp in importances[:5]:
        print(f"  {feat:20s}  {imp:.3f}")

    # Save
    os.makedirs("models/saved", exist_ok=True)
    path = f"models/saved/{exercise}_rf.pkl"
    with open(path, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "features": ANGLE_COLS}, f)
    log.info(f"Saved → {path}")


# ── LSTM Sequence Classifier ─────────────────────────────────────────────────

def train_lstm(df: pd.DataFrame, exercise: str, seq_len: int = 30):
    """
    LSTM takes a sliding window of SEQ_LEN frames and predicts form quality.
    This captures temporal dynamics (e.g. rate of descent, wobble patterns).
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        log.error("PyTorch not installed. Run: pip install torch")
        return

    log.info(f"Training LSTM (seq_len={seq_len})...")

    X_raw = df[ANGLE_COLS].fillna(0).values
    y_raw = (df["label"] == "good").astype(int).values

    # Normalize
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X_raw)

    # Build sliding window sequences
    X_seq, y_seq = [], []
    for i in range(len(X_norm) - seq_len):
        X_seq.append(X_norm[i:i + seq_len])
        y_seq.append(y_raw[i + seq_len - 1])  # label of last frame in window

    X_seq = np.array(X_seq, dtype=np.float32)  # (N, seq_len, features)
    y_seq = np.array(y_seq, dtype=np.float32)

    split = int(len(X_seq) * 0.8)
    X_train, X_test = X_seq[:split], X_seq[split:]
    y_train, y_test = y_seq[:split], y_seq[split:]

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(y_test))
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

    # Simple LSTM model
    class FormLSTM(nn.Module):
        def __init__(self, input_size, hidden_size=64, num_layers=2):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
            self.fc   = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return torch.sigmoid(self.fc(out[:, -1, :])).squeeze()

    model    = FormLSTM(input_size=len(ANGLE_COLS))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    # Training loop
    for epoch in range(30):
        model.train()
        total_loss = 0
        for xb, yb in train_dl:
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            log.info(f"  Epoch {epoch+1}/30 — loss: {total_loss/len(train_dl):.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_test)
        preds = (model(X_t) > 0.5).int().numpy()
    print("\n── LSTM Results ──")
    print(classification_report(y_test.astype(int), preds, target_names=["bad", "good"]))

    # Save
    os.makedirs("models/saved", exist_ok=True)
    path = f"models/saved/{exercise}_lstm.pt"
    torch.save({"model_state": model.state_dict(), "scaler": scaler,
                "seq_len": seq_len, "input_size": len(ANGLE_COLS)}, path)
    log.info(f"Saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     required=True, help="Glob pattern for CSV files, e.g. 'data/squat_*.csv'")
    parser.add_argument("--exercise", default="squat")
    parser.add_argument("--model",    default="rf", choices=["rf", "lstm", "both"])
    args = parser.parse_args()

    files = glob.glob(args.data)
    if not files:
        log.error(f"No files found matching: {args.data}")
        return

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    log.info(f"Loaded {len(df)} frames from {len(files)} files")
    log.info(f"Label distribution:\n{df['label'].value_counts()}")

    if args.model in ("rf", "both"):
        train_random_forest(df, args.exercise)
    if args.model in ("lstm", "both"):
        train_lstm(df, args.exercise)


if __name__ == "__main__":
    main()
