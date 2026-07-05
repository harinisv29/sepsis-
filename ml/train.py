"""Train the GRU sepsis-risk model on the preprocessed PhysioNet dataset."""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FEATURE_COLUMNS,
    SAVED_MODELS_DIR,
    WINDOW_SIZE,
)
from ml.gru_model import SepsisGRU
from ml.preprocess import (
    build_master_table,
    clean_patient_frame,
    compute_feature_medians,
    create_sequences,
    impute_with_medians,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-patients-per-dir", type=int, default=None,
                    help="cap patients per raw dir, for quick smoke tests")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--rebuild-master", action="store_true",
                    help="rebuild the consolidated CSV even if it already exists")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)

    master_csv = os.path.join(DATA_PROCESSED_DIR, "master.csv")
    if args.rebuild_master or not os.path.exists(master_csv):
        print("Building consolidated table from raw PhysioNet files...")
        raw_dirs = [
            os.path.join(DATA_RAW_DIR, "training_setA"),
            os.path.join(DATA_RAW_DIR, "training_setB"),
        ]
        master = build_master_table(raw_dirs, master_csv, args.max_patients_per_dir)
    else:
        print(f"Loading existing consolidated table: {master_csv}")
        master = pd.read_csv(master_csv)

    print(f"Raw rows: {len(master)}, patients: {master['PatientID'].nunique()}")

    print("Cleaning per-patient timelines (forward/backward fill)...")
    # NOTE: pandas>=3.0 excludes the grouping column from groupby().apply(),
    # which would silently drop PatientID. Iterate groups manually instead.
    cleaned = pd.concat(
        [clean_patient_frame(g) for _, g in master.groupby("PatientID", sort=False)],
        ignore_index=True,
    )

    medians = compute_feature_medians(cleaned)
    cleaned = impute_with_medians(cleaned, medians)

    print("Building sliding-window sequences...")
    X, y = create_sequences(cleaned, window_size=WINDOW_SIZE)
    print(f"Sequences: {X.shape}, positive rate: {y.mean():.4f}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    n_train, w, f = X_train.shape
    scaler.fit(X_train.reshape(-1, f))
    X_train = scaler.transform(X_train.reshape(-1, f)).reshape(n_train, w, f).astype(np.float32)
    X_val = scaler.transform(X_val.reshape(-1, f)).reshape(X_val.shape).astype(np.float32)
    y_train = y_train.astype(np.float32)
    y_val = y_val.astype(np.float32)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SepsisGRU(input_size=len(FEATURE_COLUMNS), hidden_size=args.hidden_size,
                       num_layers=args.num_layers).to(device)

    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)], device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_auc = -1.0
    from sklearn.metrics import roc_auc_score

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        train_loss = total_loss / len(train_ds)

        model.eval()
        val_probs, val_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                probs = torch.sigmoid(model(xb)).cpu().numpy()
                val_probs.extend(probs.tolist())
                val_true.extend(yb.numpy().tolist())
        val_auc = roc_auc_score(val_true, val_probs)
        print(f"Epoch {epoch}/{args.epochs} - train_loss={train_loss:.4f} - val_auc={val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), os.path.join(SAVED_MODELS_DIR, "gru_sepsis.pt"))

    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_train), size=min(64, len(X_train)), replace=False)
    background = X_train[bg_idx]

    joblib.dump(scaler, os.path.join(SAVED_MODELS_DIR, "scaler.joblib"))
    joblib.dump(medians, os.path.join(SAVED_MODELS_DIR, "medians.joblib"))
    joblib.dump(background, os.path.join(SAVED_MODELS_DIR, "shap_background.joblib"))
    joblib.dump({
        "input_size": len(FEATURE_COLUMNS),
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "window_size": WINDOW_SIZE,
        "feature_columns": FEATURE_COLUMNS,
        "best_val_auc": best_val_auc,
    }, os.path.join(SAVED_MODELS_DIR, "model_meta.joblib"))

    print(f"Best val AUC: {best_val_auc:.4f}. Artifacts saved to {SAVED_MODELS_DIR}")


if __name__ == "__main__":
    main()
