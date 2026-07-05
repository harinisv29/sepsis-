# Early Sepsis Detection AI using GRU

Clinical decision support system that predicts a patient's risk of developing
sepsis 6-12 hours before clinical onset, by analyzing sequential ICU patient
data (vitals, labs, demographics) with a GRU deep learning model.

## Project Description

Early Sepsis Detection AI is an intelligent clinical decision support system
designed to predict the risk of a patient developing sepsis 6-12 hours before
its clinical onset. The system analyzes sequential ICU patient data,
including vital signs, laboratory test results, and demographic information,
to identify subtle patterns that indicate the early stages of sepsis.

The application uses a Gated Recurrent Unit (GRU) deep learning model, which
is specifically designed for time-series data. Unlike traditional machine
learning models that analyze only a single patient record, the GRU learns
from changes in a patient's condition over multiple hours, enabling accurate
early prediction of sepsis.

Healthcare professionals can upload ICU patient data in CSV format through a
simple web interface. The system preprocesses the data, generates
time-series sequences using a sliding window approach, predicts the
patient's sepsis risk, and explains the prediction using SHAP (SHapley
Additive exPlanations). Results are displayed through an interactive
dashboard that helps clinicians understand the prediction and make informed
decisions.

The primary objective of this project is to assist healthcare professionals
by providing an early warning system that enables timely medical
intervention, helping reduce complications, ICU mortality, and healthcare
costs.

## Key Features

- Early prediction of sepsis (6-12 hours before onset)
- GRU-based deep learning model for sequential healthcare data
- Sliding window sequence generation
- CSV or PDF patient data upload
- Automated data preprocessing
- Explainable AI using SHAP
- Risk classification (Low, Medium, High)
- Interactive dashboard with charts
- Prediction history storage
- Downloadable prediction reports

## Tech Stack

**Frontend**: HTML5, CSS3, Bootstrap 5, JavaScript
**Backend**: Flask, Python
**Machine Learning**: PyTorch, GRU (Gated Recurrent Unit)
**Data Processing**: Pandas, NumPy, Scikit-learn
**Explainable AI**: SHAP
**PDF Ingestion**: pdfplumber
**Database**: SQLite
**Visualization**: Chart.js
**Report Generation**: ReportLab

## Dataset

**PhysioNet Sepsis Challenge Dataset** (Challenge 2019) — a publicly
available ICU time-series dataset created specifically for early sepsis
prediction research, containing hourly clinical measurements from ICU
patients (both septic and non-septic cases), sourced directly from
`physionet.org` (`training_setA` + `training_setB`, one `.psv` file per
patient, ~22,600 patients total).

Input features used (mapped from the full PhysioNet column set):

- **Demographics**: Age, Gender, ICU Length of Stay (ICULOS)
- **Vitals**: Heart Rate, Temperature, Respiratory Rate, Systolic BP,
  Diastolic BP, MAP, SpO2
- **Labs**: WBC, Platelets, Lactate, Creatinine, Bilirubin, Glucose,
  Hemoglobin

**Target**: `SepsisLabel` (0 = no sepsis, 1 = sepsis) — PhysioNet's label
definition already encodes the 6-hour early-warning semantics, so the model
is trained to predict this label directly from each 8-hour window.

## Project Workflow

```
ICU Patient Data (CSV)
        |
        v
Data Preprocessing (forward/backward fill, median imputation, scaling)
        |
        v
Sequence Generation (8-hour sliding window)
        |
        v
GRU Deep Learning Model
        |
        v
Sepsis Risk Prediction (probability + Low/Medium/High category)
        |
        v
SHAP Explainability (top contributing clinical factors)
        |
        v
Interactive Dashboard (Chart.js risk trend + factor chart)
        |
        v
Prediction Report (PDF via ReportLab)
```

## Expected Output

- Sepsis Risk Probability (e.g. 91%)
- Risk Category (Low, Medium, High)
- Estimated Early Warning Window (6-12 hours)
- Top Contributing Clinical Factors (SHAP)
- Interactive Graphs and Charts
- Downloadable Clinical PDF Report

---

## Implementation Status

_Last updated: 2026-07-04, ~10:36_

**Overall: DONE. All code written, model trained on real PhysioNet data, validated against a clinical test protocol, and the full app verified end-to-end (upload → predict → dashboard → SHAP factors → PDF report → history).**

| Component | Status | Notes |
|---|---|---|
| Project structure & requirements | ✅ Done | `sepsis/` scaffold, `requirements.txt`, `.gitignore` |
| PhysioNet dataset download | ✅ Complete | Full download finished: 12,001 setA + 10,589 setB patient files |
| Data preprocessing (`ml/preprocess.py`) | ✅ Done | Raw `.psv` -> clinical schema mapping, per-patient forward/backward fill, global median imputation, 8-hour sliding-window sequence generation, inference-time sequence builder (with padding for short uploads) |
| GRU model (`ml/gru_model.py`) | ✅ Done | 2-layer GRU (hidden=64) + FC head, binary logit output |
| Training script (`ml/train.py`) | ✅ Done | Builds consolidated table, cleans/imputes, generates sequences, trains with class-weighted BCE loss, saves model + scaler + medians + SHAP background + metadata |
| **Model training run** | ✅ **Done — val AUC 0.973** | Retrained on 12,000 patients / 376,278 sequences (1.89% positive rate), 14 epochs, best: `val_auc=0.9733` (epoch 13). Artifacts in `saved_models/`. (First pass: 4,825 patients / 6 epochs / val_auc 0.927 — upgraded after clinical test validation, see below) |
| **Clinical test protocol validation** | ✅ **Both scenarios pass** | Built from a test protocol PDF: Scenario A (deteriorating sepsis patient, 8h) → **66.2% High risk**, Lactate/Temp/ICULOS correctly SHAP-positive; Scenario B (stable patient, 8h) → **0.1% Low risk**. First-pass model scored A as only 54.6% Medium with an inverted (negative) Lactate SHAP value — fixed by retraining on ~2.5x more data and more epochs, not by adjusting thresholds. Test files in `test_data/`. |
| SHAP explainability (`ml/explain.py`) | ✅ Done, verified | `GradientExplainer` wrapped around the GRU; produces top-5 ranked clinical factors with direction (verified on a real patient: ICULOS, Platelets, Age, Gender increased risk; DBP decreased it) |
| Inference wrapper (`ml/predict.py`) | ✅ Done, verified | Loads all trained artifacts; tested directly — returns 90.5% risk / "High" category for a real septic patient |
| Flask backend (`app.py`) | ✅ Done, verified | All routes tested live: `/` (200), `/predict` (302 → dashboard), `/dashboard/<id>` (200), `/history` (200), `/report/<id>` (200, valid 2-page PDF), `/sample-csv` (200) |
| SQLite database (`database.py`) | ✅ Done, verified | Prediction #1 saved and read back correctly through the full request cycle |
| PDF report generation (`ml/report.py`) | ✅ Done, verified | Confirmed valid PDF (`file` reports "PDF document, version 1.4, 2 pages") |
| Frontend (`templates/`, `static/`) | ✅ Done, verified | Dashboard renders risk badge, Chart.js risk trend, SHAP factor chart; history table lists past predictions |
| Sample CSV generator (`scripts/make_sample_csv.py`) | ✅ Done, verified | Generates a real septic patient (p000009, 258 hours) mapped to the app's CSV schema, imputed with the trained model's global medians (no blank cells) |
| Python dependency install | ✅ Done | `torch`, `numpy`, `pandas`, `sklearn`, `joblib`, `flask`, `reportlab`, `matplotlib`, `shap`, `pdfplumber` all installed and verified importable together |
| End-to-end test | ✅ Done | Full flow exercised via `curl` against a running instance: upload sample CSV → 90.5%/High risk → dashboard → history → downloadable PDF report |
| **PDF upload support** (`ml/pdf_ingest.py`) | ✅ Done, verified | `/predict` now accepts `.pdf` in addition to `.csv`. Extracts a comma-separated data block or structured table matching the app's 17-column schema (handles a header row split/clipped across pages by falling back to canonical column order). Verified live: uploaded the actual `Sepsis_Detection_AI_Test_Protocol.pdf` through the running Flask app → correctly extracted 8×17 rows → 66.2% High risk, identical to the hand-built CSV version. Rejects unsupported file types and unparsable PDFs with a clear flash message rather than guessing. |

### Bugs found and fixed during build

- `build_inference_sequence` referenced an `Hour` column that uploaded CSVs
  don't have — fixed by auto-generating it from row order.
- SHAP values / `latest_vitals` were numpy `float32`, which isn't
  JSON-serializable for SQLite storage — fixed by casting to Python `float`
  before saving.
- `train.py` didn't force `float32` after `StandardScaler.transform` (which
  can return `float64`), which would have crashed the GRU forward pass with
  a dtype mismatch — fixed with explicit `.astype(np.float32)`.
- First training run appeared to hang building the master table; confirmed
  via `/proc/<pid>/stat` (CPU time not advancing) it was genuinely stuck
  (contention with the concurrent dataset download), not just slow — fixed
  by adding progress logging and restarting with `PYTHONUNBUFFERED=1`.
- **pandas 3.0 breaking change**: `master.groupby("PatientID").apply(fn)`
  now excludes the grouping column from what's passed to `fn` by default,
  which silently dropped `PatientID` and crashed sequence generation with
  `KeyError: 'PatientID'`. Fixed by iterating groups manually
  (`pd.concat([fn(g) for _, g in df.groupby(...)])`) instead of using
  `.apply()`.
- `scripts/make_sample_csv.py` computed imputation medians from a single
  patient's own timeline, so labs that patient never had measured (e.g.
  Bilirubin) stayed blank in the sample CSV. Fixed to reuse the trained
  model's global `medians.joblib` instead.
- The previous Claude Code session ended mid-build; all background jobs
  (downloads, installs, training) were killed with it. Recovered by
  checking `ps aux` / log files for real state (not trusting stale
  "completed" notifications from the harness, which fire when a
  `nohup ... &` wrapper shell returns even though the detached process
  is still running) and restarting only what had actually died.
- **Undertrained model gave a clinically wrong SHAP direction**: the
  first-pass model (4,825 patients, 6 epochs) scored a textbook
  deteriorating-sepsis test case as only 54.6% (Medium) and — worse —
  attributed rising Lactate as *decreasing* risk, which contradicts basic
  sepsis physiology. Root cause was insufficient training signal (limited
  data + epochs), not a code bug. Fixed by retraining on the full
  downloaded dataset subset (12,000 patients, 14 epochs) rather than by
  adjusting risk thresholds to paper over it; the retrained model correctly
  scores the same case as 66.2% High with a positive Lactate contribution.

### Environment note

This sandbox's outbound network is heavily bandwidth-capped (roughly
70-100KB/s shared across connections), which made both the PyPI package
installs and the PhysioNet per-file downloads much slower than normal. To
work around it:
- `torch` is being fetched as a direct wheel download via `curl` rather than
  through pip's resolver (which stalled for 15+ minutes with no output).
- Remaining packages are installed one at a time (`pip install <pkg> -q`
  in a loop) instead of one combined `pip install -r requirements.txt`,
  since the combined resolve also stalled.
- The PhysioNet dataset (~22,600 patient files) downloads with 16-way
  parallel `curl` requests; given per-request latency (~2s to physionet.org)
  this is throughput-limited to a few files/second.

## Project Layout

```
sepsis/
  ml/
    config.py       feature schema, paths, risk thresholds
    preprocess.py    cleaning + sliding-window sequence generation
    gru_model.py     PyTorch GRU architecture
    train.py         training entrypoint
    predict.py       inference wrapper (loads trained artifacts)
    explain.py       SHAP explanations
    report.py        PDF report generation
    pdf_ingest.py    extracts patient data tables from uploaded PDFs
  scripts/
    make_sample_csv.py   generates a real sample patient CSV for demo upload
  test_data/           clinical test scenarios (from testing protocol PDF)
  data/
    raw/             PhysioNet .psv files (training_setA, training_setB) + download.sh
    processed/       consolidated master.csv (built by train.py)
  saved_models/       trained model + preprocessing artifacts (created after training)
  templates/           Flask/Jinja frontend (base, index, dashboard, history)
  static/              CSS
  app.py               Flask entrypoint
  database.py           SQLite prediction history
  requirements.txt
  README.md             setup/run instructions
  PROJECT.md             this file
```

## How to Run

```bash
cd sepsis
# Git Bash:
source venv/Scripts/activate
# PowerShell:
.\venv\Scripts\Activate.ps1

python app.py
```

Then open `http://localhost:5000`, click "Download Sample CSV" (a real
septic PhysioNet patient), upload it back, and view the risk dashboard,
SHAP factors, history, and PDF report. Or upload the clinical test files in
`test_data/` (`sepsis_deterioration_test.csv` → High risk,
`sepsis_stable_test.csv` → Low risk) built from the testing protocol PDF —
or upload that testing protocol PDF itself directly, since the app now
accepts `.pdf` input too (see PDF upload support below).

## Optional Next Steps

- **Retrain on the full dataset**: the download is complete (12,001 setA +
  10,589 setB = ~22,600 patients), but the current model was trained on a
  12,000-patient subset (`--max-patients-per-dir 6000`). Re-run
  `python ml/train.py --rebuild-master --epochs 14` without the cap to use
  every downloaded patient.
- **Tune the model**: `ml/train.py` accepts `--epochs`, `--hidden-size`,
  `--num-layers`, `--lr`, `--batch-size` for further experimentation.
