# UrbanMind (core build)

| Step (Windows, from this folder) | Command |
|---|---|
| Environment | `python -m venv .venv` then `.venv\Scripts\activate` |
| Install | `pip install -r requirements.txt` |
| Tests | `python -m pytest` |
| API (terminal 1) | `uvicorn backend.main:app` (docs at /docs) |
| Dashboard (terminal 2) | `streamlit run app/main.py` |
| OSM roads (optional) | `python scripts/fetch_osm.py` |

**Real data:** save it as `data/raw/accidents.csv`. Required: latitude, longitude, severity. Optional: accident_date, time_of_day (HH:MM), road_type, weather, lighting, surface_condition, source. Record its publisher, licence and collection date.

**Limits:** the Mumbai boundary is an approximate box. The app loads real data only; tests use temporary made-up rows.

**Not built yet:** traffic risk, urban analytics, NumPy and PyTorch networks, per-prediction explanations, CSV upload, SQLite, road/boundary map layers, Docker, full docs.
