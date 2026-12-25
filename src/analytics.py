import numpy as np
from sklearn.cluster import DBSCAN

def hotspots(df, radius_m=200, min_points=5):
    if df.empty:
        return []
    labels = DBSCAN(eps=radius_m / 6_371_000, min_samples=min_points, metric="haversine",
                    algorithm="ball_tree").fit_predict(np.radians(df[["latitude", "longitude"]]))
    out = [{"latitude": float(g.latitude.mean()), "longitude": float(g.longitude.mean()),
            "accidents": len(g), "severity": g.severity.value_counts().to_dict()}
           for k, g in df.assign(c=labels).groupby("c") if k >= 0]
    return sorted(out, key=lambda x: -x["accidents"])
