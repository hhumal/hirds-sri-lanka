"""Register what each gauge is missing, for the data request to the agency.

Our own files can only say what we hold. Anything about the instrument itself
(type, resolution, reading time, station history) was never supplied by MET or
IWMI, so it is missing for every gauge and is listed once, at the top.
"""
import os
import numpy as np
import pandas as pd
import geopandas as gpd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
FINDINGS = os.path.join(ROOT, "data", "04_derived", "station_metadata_findings.csv")
LINK = os.path.join(ROOT, "data", "04_derived", "hourly_station_link.csv")
DIST = os.path.join(ROOT, "GIS_Data", "admin_boundaries", "lka_admin2.shp")
OUT = os.path.join(ROOT, "data", "04_derived", "metadata_gaps.csv")

st = pd.read_csv(ST)
f = pd.read_csv(FINDINGS).set_index("station_id")
f = f.reindex(st.station_id)
link = pd.read_csv(LINK)
has_hourly = set(link.station_id.dropna())
dist = gpd.read_file(DIST)[["adm2_pcode", "geometry"]]
pts = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.longitude, st.latitude), crs="EPSG:4326")
st["district_pcode"] = gpd.sjoin(pts, dist, how="left", predicate="within")["adm2_pcode"].values

def blank(s):
    return s.isna() | s.astype(str).str.strip().isin(["", "nan", "None"])

g = pd.DataFrame({
    "station_id": st.station_id,
    "station_name": st.station_name,
    "district_pcode": st.district_pcode,
    "primary_source": st.primary_source,
    "in_kn_registry": st.in_kn_registry,
    "first_date": st.first_date,
    "last_date": st.last_date,
    "pct_complete": st.pct_complete,
    "complete_years": st.complete_years,
    "suitability": st.suitability,
})

g["instrument_type"] = f.instrument_type.to_numpy()
g["metadata_confidence"] = f.confidence.to_numpy()
g["need_instrument_type"] = f.instrument_type.astype(str).str.contains("Unknown").to_numpy()
g["need_resolution"] = (f.resolution_mm.astype(str) == "Unknown").to_numpy()
g["need_reading_time"] = f.reading_time.astype(str).str.contains("Unknown").to_numpy()
g["need_station_history"] = (f.changes.astype(str) == "Unknown").to_numpy()
g["need_elevation"] = blank(st.elevation_reported_m)
g["has_hourly_2026"] = st.station_id.isin(has_hourly).to_numpy()
g["need_sub_daily"] = ~g.has_hourly_2026
g["need_cross_source_check"] = blank(st.source_check)
g["no_kn_registry_entry"] = ~st.in_kn_registry.astype(bool)
g["needs_extension"] = (pd.to_datetime(st.last_date) < pd.Timestamp("2024-12-31")).values
g["qc_flags"] = st.qc_flags

g["n_missing"] = g[["need_elevation", "need_sub_daily", "need_cross_source_check",
                    "no_kn_registry_entry", "needs_extension"]].sum(axis=1)
g = g.sort_values(["n_missing", "station_name"], ascending=[False, True])
g.to_csv(OUT, index=False)

print(f"written: {OUT} ({len(g)} gauges)")
print("\nmissing, by item:")
for c in ["need_instrument_type", "need_resolution", "need_reading_time",
          "need_station_history", "need_elevation", "need_sub_daily",
          "need_cross_source_check", "no_kn_registry_entry", "needs_extension"]:
    print(f"  {c:24} {int(g[c].sum()):>3}/{len(g)}")
print("\nby primary source:")
print(g.groupby("primary_source")[["need_elevation", "no_kn_registry_entry", "needs_extension"]]
        .sum().astype(int).to_string())
print("\nby district (worst first):")
d = g.groupby("district_pcode").agg(gauges=("station_id", "size"),
                                    missing_elev=("need_elevation", "sum"),
                                    not_in_kn=("no_kn_registry_entry", "sum"),
                                    ends_before_2024=("needs_extension", "sum"))
print(d.sort_values("not_in_kn", ascending=False).to_string())
print("\nthe four northern targets:")
tgt = g[g.station_name.str.lower().isin(["jaffna", "mannar", "vavunia", "vavunikulam"])]
print(tgt[["station_id", "station_name", "first_date", "last_date", "complete_years",
           "in_kn_registry", "need_elevation", "needs_extension"]].to_string(index=False))
