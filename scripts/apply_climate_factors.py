"""Apply the NEX-GDDP climate factors to the 24 h - 5 d products.

Present-day products stay untouched. Four scenario/epoch copies are written for
the 1 km grid, the national NetCDF and the station table. Durations below 24 h
are unchanged, because no sub-daily climate factors were derived.
"""
import json
import os

import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACTORS = os.path.join(ROOT, "data", "04_derived", "climate_factors.csv")
GRID = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")
NC = os.path.join(ROOT, "data", "04_derived", "national_ddf_1km.nc")
IDF = os.path.join(ROOT, "data", "07_products", "idf_long.csv")
OUT_DER = os.path.join(ROOT, "data", "04_derived", "climate")
OUT_PROD = os.path.join(ROOT, "data", "07_products", "climate")
DURS = [24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]
COMBOS = [("ssp245", "2041-2060"), ("ssp245", "2081-2100"),
          ("ssp585", "2041-2060"), ("ssp585", "2081-2100")]


def factors():
    d = pd.read_csv(FACTORS)
    return {(int(r.duration_h), int(r.return_period), r.scenario, r.epoch): float(r.factor)
            for r in d.itertuples()}


def apply_grid(fac):
    g = pd.read_parquet(GRID)
    for scen, epoch in COMBOS:
        x = g.copy()
        for dur in DURS:
            for T in RET:
                x[f"d{dur}h_T{T}"] *= fac[(dur, T, scen, epoch)]
        path = os.path.join(OUT_DER, f"grid_1km_idf_{scen}_{epoch}.parquet")
        x.to_parquet(path, index=False)
        print("wrote", path)


def apply_nc(fac):
    ds = xr.open_dataset(NC)
    for scen, epoch in COMBOS:
        x = ds.copy(deep=True)
        arr = x["depth_mm"].values
        for i, dur in enumerate(x.duration_h.values):
            if int(dur) not in DURS:
                continue
            for j, T in enumerate(x.return_period.values):
                arr[i, j] *= fac[(int(dur), int(T), scen, epoch)]
        x["depth_mm"] = (ds["depth_mm"].dims, arr)
        x.attrs["climate_scenario"] = scen
        x.attrs["climate_epoch"] = epoch
        x.attrs["climate_source"] = "NEX-GDDP-CMIP6 20-year window GEV factors"
        path = os.path.join(OUT_DER, f"national_ddf_1km_{scen}_{epoch}.nc")
        x.to_netcdf(path)
        print("wrote", path)
    ds.close()


def apply_idf(fac):
    base = pd.read_csv(IDF)
    parts = []
    for scen, epoch in COMBOS:
        x = base.copy()
        x["scenario"] = scen
        x["epoch"] = epoch
        for dur in DURS:
            m = x.duration_h == dur
            for T in RET:
                m2 = m & (x.return_period == T)
                f = fac[(dur, T, scen, epoch)]
                x.loc[m2, ["depth_mm", "intensity_mm_h", "lower_mm", "upper_mm"]] *= f
        parts.append(x)
    out = pd.concat(parts, ignore_index=True)
    path = os.path.join(OUT_PROD, "idf_climate_long.csv")
    out.to_csv(path, index=False)
    print("wrote", path, out.shape)


def main():
    os.makedirs(OUT_DER, exist_ok=True)
    os.makedirs(OUT_PROD, exist_ok=True)
    fac = factors()
    apply_grid(fac)
    apply_nc(fac)
    apply_idf(fac)
    meta = {"source": "climate_factors.csv", "combos": COMBOS,
            "durations_h": DURS, "return_periods": RET,
            "unchanged_durations_h": [1, 2, 3, 6, 12],
            "application": "multiplicative on depth, intensity and 95% band"}
    with open(os.path.join(OUT_DER, "climate_products_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
