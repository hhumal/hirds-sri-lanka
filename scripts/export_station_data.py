"""Export one CSV per station plus a detailed index.

Reads the analysis-ready daily table and the inventory workbook, and writes a
self-contained package to data/08_station_export/.
"""
import os
import re

import openpyxl
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
INV = os.path.join(ROOT, "Sri_Lanka_Rainfall_Station_Inventory.xlsx")
PROC = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "08_station_export")

ROLE_ORDER = {"primary": 0, "extension": 1, "alternate": 2}


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_") or "station"


def main():
    os.makedirs(OUT, exist_ok=True)

    obs = pd.read_parquet(
        OBS,
        columns=["station_id", "date", "rainfall_mm", "source", "is_primary",
                 "qc_flag", "series_role"],
    )
    obs["date"] = pd.to_datetime(obs["date"])

    inv = {}
    ws = openpyxl.load_workbook(INV, read_only=True, data_only=True)["Station Inventory"]
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0]:
            inv[r[0]] = r

    proc = {r["station_name"]: r for r in pd.read_csv(PROC).to_dict("records")}

    index_rows = []
    for sid in sorted(inv):
        rec = inv[sid]
        name = rec[1]
        p = proc.get(name, {})
        sub = obs[obs.station_id == sid].copy()
        sub["_order"] = sub["series_role"].map(ROLE_ORDER).fillna(9)
        sub = sub.sort_values(["date", "_order", "source"])

        fname = f"{sid}_{slug(name)}.csv"
        fpath = os.path.join(OUT, fname)

        out = pd.DataFrame({
            "Station ID": sid,
            "Station Name": name,
            "Longitude": rec[3],
            "Latitude": rec[4],
            "Elevation DEM (m)": rec[5],
            "Elevation Reported (m)": p.get("elevation_reported_m"),
            "Date": sub["date"].dt.strftime("%Y-%m-%d"),
            "Rainfall (mm)": sub["rainfall_mm"],
            "Source": sub["source"],
            "Series Role": sub["series_role"],
            "Used in Analysis": sub["is_primary"].map({True: "Yes", False: "No"}),
            "QC Flag": sub["qc_flag"].fillna(""),
        })
        out.to_csv(fpath, index=False, encoding="utf-8-sig", float_format="%.2f")

        role = sub["series_role"].value_counts()
        index_rows.append(dict(
            station_id=sid,
            station_name=name,
            aliases=rec[2] or "",
            longitude=rec[3],
            latitude=rec[4],
            elevation_dem_m=rec[5],
            elevation_reported_m=p.get("elevation_reported_m"),
            basin=rec[7] or "",
            primary_source=rec[8] or "",
            sources=rec[9] or "",
            first_year=rec[10],
            last_year=rec[11],
            span_years=rec[12],
            observed_days=rec[13],
            missing_days=rec[14],
            pct_complete=rec[15],
            complete_years=rec[16],
            mean_annual_mm=rec[17],
            max_daily_mm=rec[18],
            rainy_day_pct=rec[19],
            resolution=rec[20],
            sub_daily_available=rec[21],
            qc_flags=rec[22],
            suitability=rec[23],
            primary_file=rec[24],
            source_files=p.get("source_files", ""),
            data_file=fname,
            file_rows=len(sub),
            primary_rows=int(role.get("primary", 0)),
            extension_rows=int(role.get("extension", 0)),
            alternate_rows=int(role.get("alternate", 0)),
            distinct_sources=sub["source"].nunique(),
            file_first_date=sub["date"].min().strftime("%Y-%m-%d") if len(sub) else "",
            file_last_date=sub["date"].max().strftime("%Y-%m-%d") if len(sub) else "",
            file_bytes=os.path.getsize(fpath),
        ))

    idx = pd.DataFrame(index_rows).sort_values("station_id")
    idx.to_csv(os.path.join(OUT, "_index.csv"), index=False, encoding="utf-8-sig")
    print(f"wrote {len(idx)} station files to {OUT}")
    print("total rows:", int(idx["file_rows"].sum()))
    print("index columns:", len(idx.columns))


if __name__ == "__main__":
    main()
