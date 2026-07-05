"""Generate a sample_patient.csv (real de-identified PhysioNet patient, mapped
to our clinical schema) so users have something to upload immediately."""
import glob
import os
import sys

import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.config import DATA_RAW_DIR, FEATURE_COLUMNS, BASE_DIR, SAVED_MODELS_DIR
from ml.preprocess import clean_patient_frame, compute_feature_medians, impute_with_medians, read_raw_patient_file


def pick_patient_with_sepsis(raw_dir, min_hours=20):
    for fp in sorted(glob.glob(os.path.join(raw_dir, "*.psv"))):
        df = read_raw_patient_file(fp)
        if len(df) >= min_hours and df["SepsisLabel"].sum() > 0:
            return df
    return None


def main():
    df = pick_patient_with_sepsis(os.path.join(DATA_RAW_DIR, "training_setA"))
    if df is None:
        df = pick_patient_with_sepsis(os.path.join(DATA_RAW_DIR, "training_setB"))
    if df is None:
        raise SystemExit("No suitable patient found in downloaded data yet.")

    df = clean_patient_frame(df)
    medians_path = os.path.join(SAVED_MODELS_DIR, "medians.joblib")
    if os.path.exists(medians_path):
        medians = joblib.load(medians_path)
    else:
        medians = compute_feature_medians(df)
    df = impute_with_medians(df, medians)

    out = df[FEATURE_COLUMNS].round(2)
    out_path = os.path.join(BASE_DIR, "sample_patient.csv")
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out)} hours, patient {df['PatientID'].iloc[0]})")


if __name__ == "__main__":
    main()
