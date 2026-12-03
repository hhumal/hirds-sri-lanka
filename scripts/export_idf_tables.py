"""Export per-station design tables: depth and intensity for every duration and return period."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DDF = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
UNC = os.path.join(ROOT, "data", "04_derived", "idf_uncertainty.csv")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "07_products")
os.makedirs(OUT, exist_ok=True)

ddf = pd.read_parquet(DDF)
unc = pd.read_csv(UNC)[["station_id", "duration_h", "return_period", "r_lower", "r_upper"]]
st = pd.read_csv(ST)[["station_id", "station_name", "longitude", "latitude",
                      "elevation_dem_m", "first_date", "last_date", "complete_years",
                      "suitability"]]

d = ddf.merge(unc, on=["station_id", "duration_h", "return_period"], how="left")
d["intensity_mm_h"] = d.depth_mm / d.duration_h
d["lower_mm"] = d.depth_mm * d.r_lower
d["upper_mm"] = d.depth_mm * d.r_upper
d = d.merge(st, on="station_id", how="left")
d = d.sort_values(["station_name", "duration_h", "return_period"])

long = d[["station_id", "station_name", "longitude", "latitude", "duration_h",
          "return_period", "depth_mm", "intensity_mm_h", "lower_mm", "upper_mm",
          "n_years"]].round(3)
long.to_csv(os.path.join(OUT, "idf_long.csv"), index=False)

wide = d.pivot_table(index=["station_id", "station_name", "longitude", "latitude"],
                     columns=["duration_h", "return_period"], values="depth_mm")
wide.columns = [f"d{dur}h_T{T}" for dur, T in wide.columns]
wide = wide.round(1).reset_index()
wide.to_csv(os.path.join(OUT, "idf_wide.csv"), index=False)

xlsx = os.path.join(OUT, "idf_tables.xlsx")
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    st.to_excel(xw, sheet_name="stations", index=False)
    wide.to_excel(xw, sheet_name="depth_mm", index=False)
    iw = d.pivot_table(index=["station_id", "station_name"], columns=["duration_h", "return_period"],
                       values="intensity_mm_h")
    iw.columns = [f"d{dur}h_T{T}" for dur, T in iw.columns]
    iw.round(2).reset_index().to_excel(xw, sheet_name="intensity_mm_per_h", index=False)
    long.to_excel(xw, sheet_name="long", index=False)

print(f"stations {long.station_id.nunique()} | rows {len(long)}")
print(f"written: {OUT}")
for f in ("idf_long.csv", "idf_wide.csv", "idf_tables.xlsx"):
    p = os.path.join(OUT, f)
    print(f"  {f:20} {os.path.getsize(p)/1e6:6.2f} MB")
print("\n100-yr depth by duration, national median:")
print(long[long.return_period == 100].groupby("duration_h").depth_mm.median().round(0).to_string())
