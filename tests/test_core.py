"""Made-up rows below exist only inside a temporary folder, to test the software."""
import pandas as pd, pytest
from fastapi.testclient import TestClient
from backend.main import app
from src import data, ml

def test_cleaning_drops_outside_points():
    df, rep = data.clean(pd.DataFrame({"lat": [19.07, 20.93], "lon": [72.88, 77.75], "severity": ["Minor", "fatal"]}))
    assert len(df) == 1 and rep["outside_or_bad_coords"] == 1

def test_missing_data_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    assert TestClient(app).get("/api/dashboard/summary").status_code == 404

def test_train_and_predict(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(ml, "LOG", tmp_path / "experiments/history.json")
    monkeypatch.setattr(ml, "MODEL", tmp_path / "models/best.joblib")
    (tmp_path / "data/raw").mkdir(parents=True)
    pd.DataFrame({"latitude": [19.07] * 120, "longitude": [72.88 + i * 1e-5 for i in range(120)],
                  "severity": ["minor", "fatal"] * 60, "road_type": ["primary", "residential", "secondary"] * 40}
                 ).to_csv(tmp_path / "data/raw/accidents.csv", index=False)
    c = TestClient(app)
    assert c.post("/api/experiments/run").status_code == 200
    assert c.post("/api/predict/severity", json={"values": {}}).status_code == 200

def test_report_transcription_totals():
    c = TestClient(app).get("/api/city").json()
    u = c["road_users"][-1]
    assert sum(v for k, v in u.items() if k != "year") == 447 == sum(z["deaths"] for z in c["zones_2019"])
    assert sum(h["deaths_and_injuries"] for h in c["hourly_2019"]) == 447 + 2925
    assert c["mumbai_2022_23"]["2023 Accidents"] == 2533
