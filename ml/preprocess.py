"""Data preprocessing: raw PhysioNet ingestion, cleaning, and sliding-window
sequence generation shared by training and live inference."""
import glob
import os

import numpy as np
import pandas as pd

from ml.config import FEATURE_COLUMNS, LABEL_COLUMN, PHYSIONET_COLUMN_MAP, WINDOW_SIZE


def read_raw_patient_file(path):
    """Read one PhysioNet Challenge 2019 .psv file and map it to our clinical schema."""
    df = pd.read_csv(path, sep="|")
    patient_id = os.path.splitext(os.path.basename(path))[0]

    out = pd.DataFrame()
    for our_name, physionet_name in PHYSIONET_COLUMN_MAP.items():
        out[our_name] = df[physionet_name] if physionet_name in df.columns else np.nan
    out[LABEL_COLUMN] = df[LABEL_COLUMN] if LABEL_COLUMN in df.columns else 0
    out["PatientID"] = patient_id
    out["Hour"] = np.arange(len(out))
    return out


def build_master_table(raw_dirs, out_csv, max_patients_per_dir=None):
    """Concatenate all per-patient files under raw_dirs into one long-format table."""
    frames = []
    for raw_dir in raw_dirs:
        files = sorted(glob.glob(os.path.join(raw_dir, "*.psv")))
        if max_patients_per_dir:
            files = files[:max_patients_per_dir]
        print(f"  reading {len(files)} files from {raw_dir}", flush=True)
        for i, fp in enumerate(files, 1):
            try:
                frames.append(read_raw_patient_file(fp))
            except Exception:
                continue
            if i % 500 == 0:
                print(f"    {i}/{len(files)} read", flush=True)
    master = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    master.to_csv(out_csv, index=False)
    return master


def clean_patient_frame(df):
    """Forward/backward fill within a single patient's timeline. Leaves genuinely
    unmeasured columns as NaN for later global-median imputation."""
    df = df.sort_values("Hour").copy()
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].replace({"M": 1, "Male": 1, "F": 0, "Female": 0})
        df["Gender"] = pd.to_numeric(df["Gender"], errors="coerce")
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].ffill().bfill()
    return df


def impute_with_medians(df, medians):
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(medians.get(col, 0.0))
    return df


def compute_feature_medians(df):
    return {col: float(df[col].median()) for col in FEATURE_COLUMNS if col in df.columns}


def create_sequences(df, window_size=WINDOW_SIZE, patient_col="PatientID", label_col=LABEL_COLUMN):
    """Build sliding-window sequences per patient. Returns X (N, window, F), y (N,)."""
    sequences, labels = [], []
    for _, group in df.groupby(patient_col, sort=False):
        group = group.sort_values("Hour")
        values = group[FEATURE_COLUMNS].values.astype(np.float32)
        target = group[label_col].values.astype(np.float32) if label_col in group.columns else None
        n = len(group)
        if n < window_size:
            continue
        for end in range(window_size, n + 1):
            window = values[end - window_size:end]
            sequences.append(window)
            if target is not None:
                labels.append(target[end - 1])
    X = np.stack(sequences) if sequences else np.empty((0, window_size, len(FEATURE_COLUMNS)))
    y = np.array(labels, dtype=np.float32) if labels else np.empty((0,))
    return X, y


def build_inference_sequence(df, medians, scaler, window_size=WINDOW_SIZE):
    """Prepare a single uploaded patient's timeline for prediction.

    Returns the scaled sliding-window sequences for every hour where a full
    window is available (used to plot risk over time), and the feature values
    for the most recent hour (used for SHAP explanation).
    """
    df = df.reset_index(drop=True).copy()
    if "Hour" not in df.columns:
        df["Hour"] = np.arange(len(df))
    df = clean_patient_frame(df)
    df = impute_with_medians(df, medians)

    original_hours = len(df)
    n = len(df)
    if n < window_size:
        pad_rows = window_size - n
        first_row = df.iloc[[0]] if n > 0 else None
        if first_row is None:
            raise ValueError("Uploaded file has no data rows")
        padding = pd.concat([first_row] * pad_rows, ignore_index=True)
        df = pd.concat([padding, df], ignore_index=True)
        df["Hour"] = np.arange(len(df))
        n = len(df)

    values = df[FEATURE_COLUMNS].values.astype(np.float32)
    windows = np.stack([values[i:i + window_size] for i in range(0, n - window_size + 1)])

    flat = windows.reshape(-1, windows.shape[-1])
    flat_scaled = scaler.transform(flat)
    windows_scaled = flat_scaled.reshape(windows.shape)

    latest_raw = df[FEATURE_COLUMNS].iloc[-1]
    return windows_scaled, latest_raw, df, original_hours
