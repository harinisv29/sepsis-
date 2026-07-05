"""SHAP-based explainability for the GRU sepsis model."""
import numpy as np
import shap
import torch
import torch.nn as nn

from ml.config import FEATURE_COLUMNS


class _UnsqueezedOutput(nn.Module):
    """Wraps a (batch,) logit model as (batch, 1) — the shape GradientExplainer expects."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).unsqueeze(-1)


def build_explainer(model, background):
    background_t = torch.tensor(background, dtype=torch.float32)
    wrapped = _UnsqueezedOutput(model)
    wrapped.eval()
    return shap.GradientExplainer(wrapped, background_t)


def explain_sequence(explainer, sequence, nsamples=500, rseed=42):
    """sequence: np.array shape (window, num_features), already scaled.

    Returns top contributing factors ranked by |contribution|, aggregated
    across the time window into one value per clinical feature.

    GradientExplainer estimates contributions via random interpolation
    against the background sample, so calls are non-deterministic unless
    seeded — the same patient could otherwise get a different explanation
    on every request. `rseed` fixes that; `nsamples` is raised from SHAP's
    default (200) to reduce estimation variance between features whose
    contributions are close in magnitude.
    """
    seq_t = torch.tensor(sequence[np.newaxis, ...], dtype=torch.float32)
    shap_values = explainer.shap_values(seq_t, nsamples=nsamples, rseed=rseed)

    values = np.array(shap_values)
    while values.ndim > 3:
        values = values[0]
    values = values.reshape(sequence.shape)  # (window, num_features)

    # The model's output is the risk *right now* (the window's last hour), so
    # weight each hour's contribution by recency instead of summing the raw
    # window flat. A flat sum lets features that are merely off-baseline for
    # the whole window (e.g. a chronically abnormal lab value, or ICULOS's
    # absolute magnitude) drown out features whose deviation is concentrated
    # in the most recent hours (e.g. a vital sign that's just started
    # trending up) — even though the latter is what's actually driving the
    # current prediction. Exponential weights (each hour 2x the previous)
    # fix this while still keeping earlier hours' context in the total.
    window = values.shape[0]
    weights = (2.0 ** np.arange(window))
    weights = weights / weights.sum()
    per_feature = (values * weights[:, np.newaxis]).sum(axis=0)
    order = np.argsort(-np.abs(per_feature))

    contributions = []
    for idx in order:
        contributions.append({
            "feature": FEATURE_COLUMNS[idx],
            "contribution": float(per_feature[idx]),
            "direction": "increases risk" if per_feature[idx] > 0 else "decreases risk",
        })
    return contributions
