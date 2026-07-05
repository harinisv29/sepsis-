# Early Sepsis Detection AI (GRU)

Clinical decision-support tool that predicts a patient's risk of developing
sepsis 6-12 hours before clinical onset, using hourly ICU time-series data
and a GRU deep learning model, with SHAP explainability and a web dashboard.

> **Build status**: see [PROJECT.md](PROJECT.md) for the full spec, an
> up-to-date implementation status table, and the list of bugs found/fixed
> during the build.

## Stack

- **Model**: PyTorch GRU trained on the [PhysioNet Challenge 2019 Sepsis dataset](https://physionet.org/content/challenge-2019/1.0.0/)
- **Backend**: Flask + SQLite
- **Explainability**: SHAP (GradientExplainer)
- **Frontend**: Bootstrap 5 + Chart.js
- **Reports**: ReportLab PDF generation

## Setup

```bash
cd sepsis
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash; use venv\Scripts\activate.bat on cmd
pip install -r requirements.txt
```

## 1. Get the data

Raw PhysioNet Challenge 2019 per-patient files go in `data/raw/training_setA`
and `data/raw/training_setB` (one `.psv` file per patient). See
`data/raw/download.sh` for the download script used to fetch them directly
from PhysioNet.

## 2. Train the model

```bash
python ml/train.py
```

This builds a consolidated table from the raw files, cleans/imputes each
patient's timeline, generates sliding-window sequences (8-hour windows),
trains the GRU, and saves artifacts to `saved_models/`:

- `gru_sepsis.pt` — trained weights (best validation AUC checkpoint)
- `scaler.joblib` — feature StandardScaler
- `medians.joblib` — global medians for imputing unmeasured labs
- `shap_background.joblib` — background sample for SHAP
- `model_meta.joblib` — architecture/config metadata

Useful flags: `--epochs`, `--hidden-size`, `--max-patients-per-dir` (for a
quick smoke-test run), `--rebuild-master` (force-rebuild the consolidated CSV).

## 3. Run the app

```bash
python app.py
```

Visit `http://localhost:5000`, upload an hourly ICU CSV or PDF (columns: Age,
Gender, ICULOS, HeartRate, Temp, RespRate, SBP, DBP, MAP, SpO2, WBC,
Platelets, Lactate, Creatinine, Bilirubin, Glucose, Hemoglobin — one row per
hour), and view the risk dashboard, SHAP-based contributing factors, and
downloadable PDF report. Past predictions are listed under History.

PDF uploads are parsed by `ml/pdf_ingest.py`, which looks for a
comma-separated data block or a table matching the column schema above —
it's not a general clinical-document parser (no OCR/free-text extraction),
so scanned reports or narrative notes should be converted to CSV instead.

## Project layout

```
sepsis/
  ml/
    config.py       feature schema, paths, thresholds
    preprocess.py    cleaning + sliding-window sequence generation
    gru_model.py     PyTorch GRU architecture
    train.py         training entrypoint
    predict.py       inference wrapper (loads trained artifacts)
    explain.py       SHAP explanations
    report.py        PDF report generation
    pdf_ingest.py    extracts patient data tables from uploaded PDFs
  data/
    raw/             PhysioNet .psv files (training_setA, training_setB)
    processed/       consolidated master.csv
  saved_models/       trained model + preprocessing artifacts
  templates/, static/ Flask frontend
  app.py               Flask entrypoint
  database.py           SQLite prediction history
```
