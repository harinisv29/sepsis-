"""Best-effort extraction of a patient hourly time-series table from an
uploaded PDF.

Supports two layouts:
  1. A raw comma-separated data block embedded as text (e.g. a "copy this
     CSV" code block in a test protocol document).
  2. A structured table (grid lines / cells) whose header matches our
     clinical schema, e.g. a spreadsheet exported to PDF.

This is intentionally narrow: it looks for data already shaped like our
FEATURE_COLUMNS schema. It is not a general clinical-document parser (no
OCR, no free-text vitals extraction) — PDFs that don't contain a
recognizable table are rejected with a clear error rather than guessed at.
"""
import io

import pandas as pd
import pdfplumber

from ml.config import FEATURE_COLUMNS

_N_COLS = len(FEATURE_COLUMNS)
_HEADER_LOWER = {c.lower() for c in FEATURE_COLUMNS}


def _numeric_ratio(tokens):
    count = 0
    for t in tokens:
        try:
            float(t)
            count += 1
        except ValueError:
            pass
    return count / len(tokens) if tokens else 0.0


def _repair_overflow_row(tokens, n_cols):
    """Try to repair a row with exactly one extra token, caused by an
    accidentally double-typed value (e.g. "...,1.8,1.2, 1.2,200,...").

    Only repairs when there's exactly one adjacent duplicate pair in the
    row — if there's none, or more than one, which value was duplicated is
    ambiguous, so the row is left alone rather than guessing wrong.
    """
    if len(tokens) != n_cols + 1:
        return None
    candidates = [i for i in range(len(tokens) - 1) if tokens[i] == tokens[i + 1]]
    if len(candidates) != 1:
        return None
    i = candidates[0]
    return tokens[:i] + tokens[i + 1:]


def _parse_csv_text_block(text, min_numeric_ratio=0.7):
    """Find comma-separated rows shaped like our schema anywhere in the PDF text.

    Tries to find an explicit header row matching our column names first
    (case-insensitive, any order). If no such header is found — e.g. it got
    visually clipped by a narrow layout box in the source PDF — falls back
    to assuming any run of {_N_COLS}-token, mostly-numeric rows follows our
    canonical column order, since that's how this app's own sample/test
    files are generated.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    header_row = None
    for line in lines:
        tokens = [t.strip() for t in line.split(",")]
        if len(tokens) == _N_COLS and {t.lower() for t in tokens} == _HEADER_LOWER:
            header_row = tokens
            break

    data_rows = []
    for line in lines:
        tokens = [t.strip() for t in line.split(",")]
        if len(tokens) == _N_COLS and _numeric_ratio(tokens) >= min_numeric_ratio:
            data_rows.append(tokens)
            continue
        repaired = _repair_overflow_row(tokens, _N_COLS)
        if repaired is not None and _numeric_ratio(repaired) >= min_numeric_ratio:
            data_rows.append(repaired)

    if not data_rows:
        return None

    columns = header_row if header_row else FEATURE_COLUMNS
    df = pd.DataFrame(data_rows, columns=columns)
    df = df.rename(columns={c: fc for c in df.columns for fc in FEATURE_COLUMNS if c.lower() == fc.lower()})
    return df


def _parse_structured_tables(tables):
    """Pick the extracted table whose header best matches our schema."""
    best_table, best_score = None, 0
    for table in tables:
        if not table or len(table) < 2:
            continue
        header = [str(c).strip().lower() if c else "" for c in table[0]]
        score = len(_HEADER_LOWER.intersection(header))
        if score > best_score:
            best_score, best_table = score, table

    if best_table is None or best_score < _N_COLS - 2:
        return None

    header = [str(c).strip() for c in best_table[0]]
    df = pd.DataFrame(best_table[1:], columns=header)
    df = df.rename(columns={c: fc for c in df.columns for fc in FEATURE_COLUMNS if c.lower() == fc.lower()})
    return df


def extract_dataframe_from_pdf(file_path):
    """Extract a patient hourly vitals/labs table from a PDF.

    Raises ValueError with a user-facing message if no recognizable table
    is found.
    """
    full_text_parts = []
    tables = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            full_text_parts.append(page.extract_text() or "")
            tables.extend(page.extract_tables())

    df = _parse_csv_text_block("\n".join(full_text_parts))
    if df is None:
        df = _parse_structured_tables(tables)

    if df is None:
        raise ValueError(
            "Could not find a recognizable patient data table in this PDF. "
            "The system can read a comma-separated data block or a table "
            "with headers matching: " + ", ".join(FEATURE_COLUMNS) +
            ". Free-form clinical documents (scanned reports, narrative "
            "notes) aren't supported — please export/upload as CSV instead."
        )

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"PDF table is missing required columns: {', '.join(missing)}"
        )

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[FEATURE_COLUMNS].reset_index(drop=True)
