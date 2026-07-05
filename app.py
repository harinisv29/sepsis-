import os
import uuid

import pandas as pd
from flask import (
    Flask, flash, redirect, render_template, request, send_file, url_for,
)
from werkzeug.utils import secure_filename

import database
from ml.config import FEATURE_COLUMNS, UPLOADS_DIR
from ml.pdf_ingest import extract_dataframe_from_pdf
from ml.report import generate_report

ALLOWED_EXTENSIONS = {".csv", ".pdf"}

app = Flask(__name__)
app.secret_key = os.environ.get("SEPSIS_APP_SECRET", "dev-secret-key-change-in-production")

os.makedirs(UPLOADS_DIR, exist_ok=True)
database.init_db()

_predictor = None
_predictor_error = None


def get_predictor():
    global _predictor, _predictor_error
    if _predictor is None:
        try:
            from ml.predict import SepsisPredictor
            _predictor = SepsisPredictor()
            _predictor_error = None
        except Exception as exc:
            _predictor_error = str(exc)
    return _predictor, _predictor_error


@app.route("/")
def index():
    _, error = get_predictor()
    return render_template("index.html", model_error=error, feature_columns=FEATURE_COLUMNS)


@app.route("/predict", methods=["POST"])
def predict():
    predictor, error = get_predictor()
    if predictor is None:
        flash(f"Model not available: {error}")
        return redirect(url_for("index"))

    file = request.files.get("patient_file")
    if not file or file.filename == "":
        flash("Please choose a CSV or PDF file to upload.")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        flash("Unsupported file type. Please upload a .csv or .pdf file.")
        return redirect(url_for("index"))

    save_path = os.path.join(UPLOADS_DIR, f"{uuid.uuid4().hex}_{filename}")
    file.save(save_path)

    try:
        if ext == ".pdf":
            df = extract_dataframe_from_pdf(save_path)
        else:
            df = pd.read_csv(save_path)
            missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
            if missing:
                flash(f"CSV is missing required columns: {', '.join(missing)}")
                return redirect(url_for("index"))

        result = predictor.predict(df)
        patient_label = request.form.get("patient_label") or filename
        prediction_id = database.save_prediction(patient_label, result)
    except Exception as exc:
        flash(f"Could not process file: {exc}")
        return redirect(url_for("index"))
    finally:
        if os.path.exists(save_path):
            os.remove(save_path)

    return redirect(url_for("dashboard", prediction_id=prediction_id))


@app.route("/dashboard/<int:prediction_id>")
def dashboard(prediction_id):
    record = database.get_prediction(prediction_id)
    if record is None:
        flash("Prediction not found.")
        return redirect(url_for("index"))
    return render_template("dashboard.html", record=record)


@app.route("/history")
def history():
    records = database.list_predictions()
    return render_template("history.html", records=records)


@app.route("/report/<int:prediction_id>")
def report(prediction_id):
    record = database.get_prediction(prediction_id)
    if record is None:
        flash("Prediction not found.")
        return redirect(url_for("index"))
    pdf_path = generate_report(record["patient_label"], record)
    return send_file(pdf_path, as_attachment=True,
                      download_name=f"sepsis_report_{prediction_id}.pdf")


@app.route("/sample-csv")
def sample_csv():
    sample_path = os.path.join(UPLOADS_DIR, "..", "sample_patient.csv")
    sample_path = os.path.abspath(sample_path)
    if not os.path.exists(sample_path):
        flash("Sample CSV not generated yet.")
        return redirect(url_for("index"))
    return send_file(sample_path, as_attachment=True, download_name="sample_patient.csv")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
