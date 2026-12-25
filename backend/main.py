from functools import lru_cache
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from src import data, ml, analytics

app = FastAPI(title="UrbanMind API")

@app.exception_handler(FileNotFoundError)
def no_data(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=404)

@lru_cache(maxsize=1)
def bundle():
    if not ml.MODEL.exists():
        raise HTTPException(409, "No trained model. Run an experiment first.")
    return joblib.load(ml.MODEL)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/api/dashboard/summary")
def summary():
    df, rep = data.load()
    month = df.accident_date.dt.strftime("%Y-%m").value_counts().sort_index().to_dict() if "accident_date" in df else {}
    hour = df.hour.dropna().astype(int).value_counts().sort_index().to_dict() if "hour" in df else {}
    return {"total": len(df), "severity": df.severity.value_counts().to_dict(), "monthly": month, "hourly": hour,
            "hotspots": len(analytics.hotspots(df)), "report": rep}

@app.get("/api/datasets")
def datasets():
    df, rep = data.load()
    return {**rep, "columns": {c: str(t) for c, t in df.dtypes.items()},
            "missing": {c: int(v) for c, v in df.isna().sum().items()}}

@app.get("/api/hotspots")
def hotspots(radius_m: int = 200, min_points: int = 5, severity: str | None = None):
    if radius_m <= 0 or min_points < 1:
        raise HTTPException(422, "radius_m and min_points must be positive")
    df, _ = data.load()
    return analytics.hotspots(df[df.severity == severity] if severity else df, radius_m, min_points)

@app.post("/api/experiments/run")
def run():
    df, rep = data.load()
    try:
        runs = ml.train(df, rep["synthetic"])
    except ValueError as e:
        raise HTTPException(422, str(e))
    bundle.cache_clear()
    return runs

@app.get("/api/experiments")
def experiments():
    return ml.history()

@app.get("/api/models")
def models():
    b = bundle()
    return {k: b[k] for k in ("name", "features", "importance", "synthetic")}

class Accident(BaseModel):
    values: dict[str, str]

@app.post("/api/predict/severity")
def predict(a: Accident):
    b = bundle()
    X = pd.DataFrame([{c: a.values.get(c, "unknown") for c in b["features"]}])
    probs = b["pipe"].predict_proba(X)[0]
    return {"predicted": str(b["pipe"].predict(X)[0]), "model": b["name"], "synthetic": b["synthetic"],
            "uncalibrated_scores": dict(zip(b["pipe"].classes_, probs.tolist())),
            "global_importance": b["importance"]}

@app.get("/api/options")
def options():
    df, _ = data.load()
    return {c: sorted(df[c].dropna().astype(str).unique()) for c in bundle()["features"]}

@app.get("/api/city")
def city():
    folder = data.ROOT / "data/reference"
    out = {p.stem: pd.read_csv(p).fillna("").to_dict("records") for p in folder.glob("*.csv") if p.stem != "large_cities_2023"}
    big = pd.read_csv(folder / "large_cities_2023.csv", thousands=",", encoding="utf-8-sig")
    out["mumbai_2022_23"] = big[big.City == "Mumbai"].fillna("").to_dict("records")[0]
    return out

@app.get("/api/points")
def points():
    df, _ = data.load()
    return df[["latitude", "longitude"]].to_dict("records")
