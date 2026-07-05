import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
DB_PATH = os.path.join(BASE_DIR, "sepsis.db")

# Maps our clinical feature names to the raw PhysioNet Challenge 2019 psv columns
PHYSIONET_COLUMN_MAP = {
    "Age": "Age",
    "Gender": "Gender",
    "ICULOS": "ICULOS",
    "HeartRate": "HR",
    "Temp": "Temp",
    "RespRate": "Resp",
    "SBP": "SBP",
    "DBP": "DBP",
    "MAP": "MAP",
    "SpO2": "O2Sat",
    "WBC": "WBC",
    "Platelets": "Platelets",
    "Lactate": "Lactate",
    "Creatinine": "Creatinine",
    "Bilirubin": "Bilirubin_total",
    "Glucose": "Glucose",
    "Hemoglobin": "Hgb",
}

FEATURE_COLUMNS = list(PHYSIONET_COLUMN_MAP.keys())
LABEL_COLUMN = "SepsisLabel"

WINDOW_SIZE = 8          # hours of history fed to the GRU
MIN_SEQUENCE_HOURS = WINDOW_SIZE

RISK_THRESHOLDS = {
    "low": 0.30,
    "medium": 0.60,
    # >= medium threshold -> high
}
