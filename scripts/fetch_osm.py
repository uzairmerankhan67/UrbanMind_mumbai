"""Download major Mumbai-area roads from OpenStreetMap (ODbL) via Overpass. Run once."""
from pathlib import Path
import requests
q = '[out:json][timeout:90];way["highway"~"motorway|trunk|primary|secondary"](18.89,72.77,19.28,72.99);out geom;'
r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q},
                  headers={"User-Agent": "UrbanMind student project"}, timeout=120)
r.raise_for_status()
(Path(__file__).parents[1] / "data/raw/osm_roads.json").write_text(r.text)
