import os

import joblib
import numpy as np
import torch

from ml.config import RISK_THRESHOLDS, SAVED_MODELS_DIR
from ml.explain import build_explainer, explain_sequence
from ml.gru_model import SepsisGRU
from ml.preprocess import build_inference_sequence


def risk_category(prob):
    if prob < RISK_THRESHOLDS["low"]:
        return "Low"
    if prob < RISK_THRESHOLDS["medium"]:
        return "Medium"
    return "High"


class SepsisPredictor:
    def __init__(self, models_dir=SAVED_MODELS_DIR):
        meta_path = os.path.join(models_dir, "model_meta.joblib")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                "No trained model found. Run `python ml/train.py` first."
            )
        self.meta = joblib.load(meta_path)
        self.scaler = joblib.load(os.path.join(models_dir, "scaler.joblib"))
        self.medians = joblib.load(os.path.join(models_dir, "medians.joblib"))
        self.background = joblib.load(os.path.join(models_dir, "shap_background.joblib"))

        self.model = SepsisGRU(
            input_size=self.meta["input_size"],
            hidden_size=self.meta["hidden_size"],
            num_layers=self.meta["num_layers"],
        )
        self.model.load_state_dict(torch.load(
            os.path.join(models_dir, "gru_sepsis.pt"), map_location="cpu"
        ))
        self.model.eval()
        self.explainer = build_explainer(self.model, self.background)
        self.window_size = self.meta["window_size"]

    def predict(self, df):
        windows_scaled, latest_raw, cleaned_df, original_hours = build_inference_sequence(
            df, self.medians, self.scaler, self.window_size
        )

        x = torch.tensor(windows_scaled, dtype=torch.float32)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x)).numpy()

        latest_prob = float(probs[-1])
        category = risk_category(latest_prob)
        factors = explain_sequence(self.explainer, windows_scaled[-1])

        return {
            "risk_probability": latest_prob,
            "risk_percent": round(latest_prob * 100, 1),
            "risk_category": category,
            "risk_timeline": [round(float(p), 4) for p in probs],
            "top_factors": factors[:5],
            "latest_vitals": {k: float(v) for k, v in latest_raw.to_dict().items()},
            "hours_of_data": original_hours,
        }
