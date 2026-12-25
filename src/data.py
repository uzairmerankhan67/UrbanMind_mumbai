"""Load and validate accident CSVs. Raw files are never modified."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Approximate Mumbai box (NOT the official boundary; includes some neighbouring areas)
BBOX = (18.89, 19.28, 72.77, 72.99)  # south, north, west, east
FEATURES = ["road_type", "weather", "lighting", "surface_condition", "hour", "weekday"]
ALIASES = {"lat": "latitude", "lon": "longitude", "lng": "longitude",
           "date": "accident_date", "accident_severity": "severity"}

def clean(df):
    df = df.rename(columns=lambda c: ALIASES.get(c.strip().lower(), c.strip().lower()))
    missing = {"latitude", "longitude", "severity"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    n = len(df)
    df = df.drop_duplicates().copy()
    dup = n - len(df)
    for c in ("latitude", "longitude"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    s, no, w, e = BBOX
    inside = df.latitude.between(s, no) & df.longitude.between(w, e)
    report = {"rows_in": n, "duplicates": dup, "outside_or_bad_coords": int((~inside).sum())}
    df = df[inside & df.severity.notna()].copy()
    df["severity"] = df.severity.astype(str).str.strip().str.lower()
    if "accident_date" in df:
        df["accident_date"] = pd.to_datetime(df.accident_date, errors="coerce")
        df["weekday"] = df.accident_date.dt.day_name()
    if "time_of_day" in df:
        df["hour"] = pd.to_datetime(df.time_of_day.astype(str), format="%H:%M", errors="coerce").dt.hour
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report

def load():
    """Real data (data/raw) wins; otherwise the labelled Kaggle demo (generated-looking data)."""
    path, synthetic = ROOT / "data/raw/accidents.csv", False
    if not path.exists():
        path, synthetic = ROOT / "data/demo/kaggle_mumbai.csv", True
    if not path.exists():
        raise FileNotFoundError("No accident data. Add data/raw/accidents.csv (latitude, longitude, severity).")
    df, report = clean(pd.read_csv(path))
    if not synthetic and "source" in df and df.source.astype(str).str.contains("synthetic", case=False).any():
        raise FileNotFoundError("accidents.csv is marked synthetic, so it was not loaded as real data.")
    if df.empty:
        raise FileNotFoundError("No valid rows inside the Mumbai box.")
    return df, {**report, "file": path.name, "synthetic": synthetic}
