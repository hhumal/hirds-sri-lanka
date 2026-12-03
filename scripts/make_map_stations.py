"""Build the map-ready station GeoJSON from the processed inventory.

Keeps only the fields the map symbology and legends need.
"""
import json
import os

import pandas as pd

ROOT = r"D:\My_Projects\High Intensity Rainfall Design System (HIRDS)"
SRC = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "map_layers", "stations.geojson")

df = pd.read_csv(SRC)

keep = {
    "station_id": "station_id",
    "station_name": "station_name",
    "longitude": "lon",
    "latitude": "lat",
    "complete_years": "complete_years",
    "mean_annual_mm": "mean_annual_mm",
    "elevation_dem_m": "elev_m",
    "basin": "basin",
    "first_date": "first_date",
    "last_date": "last_date",
}
df = df[list(keep)].rename(columns=keep)
df = df.dropna(subset=["lon", "lat"])

features = []
for row in df.itertuples(index=False):
    props = {}
    for name in ("station_id", "station_name", "basin", "first_date", "last_date"):
        value = getattr(row, name)
        props[name] = "" if pd.isna(value) else str(value)
    props["complete_years"] = int(row.complete_years) if pd.notna(row.complete_years) else None
    for name in ("mean_annual_mm", "elev_m"):
        value = getattr(row, name)
        props[name] = None if pd.isna(value) else round(float(value), 1)
    features.append({
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [round(float(row.lon), 5), round(float(row.lat), 5)]},
        "properties": props,
    })

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump({"type": "FeatureCollection", "features": features}, fh)

print(f"wrote {len(features)} stations -> {OUT}")
print("complete_years range:", df.complete_years.min(), "-", df.complete_years.max())
print("missing rainfall:", int(df.mean_annual_mm.isna().sum()))
