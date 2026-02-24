"""
utils/data_loader.py
Handles file reading, column detection, and data cleaning.
"""

import pandas as pd
import numpy as np
import re
from io import BytesIO


# ── Keywords for heuristic column detection ──────────────────
DATE_KEYWORDS   = ["date", "time", "day", "week", "month", "year",
                   "period", "timestamp", "dt", "datetime", "created", "order_date"]
SALES_KEYWORDS  = ["sale", "revenue", "amount", "price", "total",
                   "income", "profit", "value", "sales", "gmv", "turnover",
                   "quantity", "qty", "units", "count", "cost"]
CAT_KEYWORDS    = ["category", "product", "region", "segment", "department",
                   "brand", "type", "group", "name", "item", "store", "channel"]


def load_file(file_obj) -> tuple[pd.DataFrame | None, str | None]:
    """Read CSV or Excel. Returns (df, error_message)."""
    try:
        name = file_obj.name.lower()
        if name.endswith(".csv"):
            # Try multiple encodings
            for enc in ["utf-8", "latin-1", "cp1252"]:
                try:
                    file_obj.seek(0)
                    df = pd.read_csv(file_obj, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file_obj)
        else:
            return None, "Unsupported file format. Please upload CSV or Excel (.xlsx / .xls)."

        if df.empty:
            return None, "The uploaded file is empty."
        if df.shape[1] < 2:
            return None, "Dataset must have at least 2 columns (date + sales)."

        # Strip whitespace from column names
        df.columns = df.columns.str.strip().str.replace(r"\s+", "_", regex=True)
        return df, None

    except Exception as e:
        return None, (
            f"Could not read file: {str(e)}. "
            "Please ensure this is a valid sales dataset with headers in the first row."
        )


def _score_col(col_name: str, keywords: list[str]) -> int:
    """Return match score for a column name against keyword list."""
    col_lower = col_name.lower()
    for i, kw in enumerate(keywords):
        if kw in col_lower:
            return len(keywords) - i  # higher score for earlier match
    return 0


def detect_columns(df: pd.DataFrame) -> dict:
    """
    Heuristically detect date, sales, and category columns.
    Returns {"date": ..., "sales": ..., "category": ...}
    """
    result = {"date": None, "sales": None, "category": None}

    # ── Date detection ────────────────────────────────────────
    # 1. Check dtype
    date_cols = df.select_dtypes(include=["datetime64", "datetimetz"]).columns.tolist()

    # 2. Check object columns that parse as dates
    if not date_cols:
        for col in df.select_dtypes(include="object").columns:
            try:
                sample = df[col].dropna().head(10)
                pd.to_datetime(sample)
                date_cols.append(col)
            except Exception:
                pass

    # 3. Score by name
    if date_cols:
        date_cols.sort(key=lambda c: _score_col(c, DATE_KEYWORDS), reverse=True)
        result["date"] = date_cols[0]
    else:
        # Last resort: keyword match on all columns
        best = max(df.columns, key=lambda c: _score_col(c, DATE_KEYWORDS), default=None)
        if best and _score_col(best, DATE_KEYWORDS) > 0:
            result["date"] = best

    # ── Sales detection ───────────────────────────────────────
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        scored = sorted(numeric_cols, key=lambda c: _score_col(c, SALES_KEYWORDS), reverse=True)
        result["sales"] = scored[0]

    # ── Category detection ────────────────────────────────────
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    # Exclude the date column
    obj_cols = [c for c in obj_cols if c != result["date"]]
    if obj_cols:
        scored = sorted(obj_cols, key=lambda c: _score_col(c, CAT_KEYWORDS), reverse=True)
        top = scored[0] if scored else None
        # Only use if column has reasonable cardinality
        if top and df[top].nunique() < df.shape[0] * 0.5:
            result["category"] = top

    return result


def clean_data(
    df: pd.DataFrame,
    date_col: str,
    sales_col: str,
    freq: str = "D"
) -> tuple[pd.DataFrame, list[str]]:
    """
    Perform data cleaning and preprocessing.
    Returns (cleaned_df, log_messages).
    """
    log = []
    df = df.copy()

    # ── Parse date column ────────────────────────────────────
    try:
        df[date_col] = pd.to_datetime(df[date_col], infer_datetime_format=True)
        log.append(f"✅ Parsed '{date_col}' as datetime.")
    except Exception as e:
        log.append(f"⚠️ Could not parse date column: {e}")

    # ── Parse sales column ───────────────────────────────────
    if df[sales_col].dtype == object:
        df[sales_col] = (
            df[sales_col]
            .astype(str)
            .str.replace(r"[^\d.\-]", "", regex=True)
        )
        df[sales_col] = pd.to_numeric(df[sales_col], errors="coerce")
        log.append(f"✅ Converted '{sales_col}' to numeric.")

    # ── Handle missing values ────────────────────────────────
    n_missing_dates  = df[date_col].isna().sum()
    n_missing_sales  = df[sales_col].isna().sum()

    if n_missing_dates:
        df = df.dropna(subset=[date_col])
        log.append(f"⚠️ Dropped {n_missing_dates} rows with missing dates.")

    if n_missing_sales:
        df[sales_col] = df[sales_col].interpolate(method="linear")
        log.append(f"ℹ️ Interpolated {n_missing_sales} missing sales values.")

    # ── Remove negative sales ────────────────────────────────
    n_neg = (df[sales_col] < 0).sum()
    if n_neg:
        df = df[df[sales_col] >= 0]
        log.append(f"⚠️ Removed {n_neg} rows with negative sales values.")

    # ── Remove duplicates ────────────────────────────────────
    n_dups = df.duplicated().sum()
    if n_dups:
        df = df.drop_duplicates()
        log.append(f"⚠️ Removed {n_dups} duplicate rows.")

    # ── Outlier capping (IQR method) ─────────────────────────
    Q1, Q3 = df[sales_col].quantile(0.01), df[sales_col].quantile(0.99)
    IQR = Q3 - Q1
    lower, upper = Q1 - 3 * IQR, Q3 + 3 * IQR
    n_out = ((df[sales_col] < lower) | (df[sales_col] > upper)).sum()
    if n_out:
        df[sales_col] = df[sales_col].clip(lower, upper)
        log.append(f"ℹ️ Capped {n_out} outliers using IQR method.")

    # ── Aggregate by date ────────────────────────────────────
    df = df.sort_values(date_col)
    df_agg = df.groupby(date_col)[sales_col].sum().reset_index()

    # ── Resample to fill gaps ────────────────────────────────
    df_agg = df_agg.set_index(date_col).resample(freq)[sales_col].sum().reset_index()
    df_agg[sales_col] = df_agg[sales_col].fillna(0)

    log.append(f"✅ Resampled data to {freq!r} frequency → {len(df_agg):,} rows.")

    return df_agg, log
