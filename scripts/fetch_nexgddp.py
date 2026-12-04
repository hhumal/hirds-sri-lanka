"""Fetch NEX-GDDP-CMIP6 daily precipitation for Sri Lanka over OPeNDAP.

Writes one compressed NPZ per model/scenario containing the daily series for the
Sri Lanka window, so the climate-factor fit does not need the global files.
"""
import json
import os
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from netCDF4 import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "06_external", "climate_projections", "nexgddp")
BASE = "https://ds.nccs.nasa.gov/thredds/dodsC/AMES/NEX/GDDP-CMIP6"
CATALOG = "https://ds.nccs.nasa.gov/thredds/catalog/AMES/NEX/GDDP-CMIP6"

MODELS = ["ACCESS-CM2", "CanESM5", "EC-Earth3", "GFDL-ESM4",
          "MIROC6", "MPI-ESM1-2-HR", "IPSL-CM6A-LR"]
SCENARIOS = {
    "historical": list(range(1995, 2015)),
    "ssp245": list(range(2041, 2061)) + list(range(2081, 2101)),
    "ssp585": list(range(2041, 2061)) + list(range(2081, 2101)),
}
LAT0, LAT1, LON0, LON1 = 5.5, 10.0, 79.5, 82.0
WORKERS = 4
RETRIES = 3


def catalog(model, scenario):
    """Year -> exact filename, so grid labels (gn/gr) and versions are correct."""
    u = f"{CATALOG}/{model}/{scenario}/r1i1p1f1/pr/catalog.html"
    text = requests.get(u, timeout=60).text
    names = re.findall(r"<code>(pr_day_[^<]+?\.nc)</code>", text)
    out = {}
    for name in names:
        m = re.search(r"_(\d{4})(?:_v([\d.]+))?\.nc$", name)
        if not m:
            continue
        year = int(m.group(1))
        ver = tuple(int(x) for x in (m.group(2) or "0").split("."))
        if year not in out or ver > out[year][0]:
            out[year] = (ver, name)
    return {y: v[1] for y, v in out.items()}


def read_year(model, scenario, year, fname):
    last = None
    for attempt in range(RETRIES):
        try:
            ds = Dataset(f"{BASE}/{model}/{scenario}/r1i1p1f1/pr/{fname}")
            lat = ds["lat"][:]
            lon = ds["lon"][:]
            ji = np.where((lat >= LAT0) & (lat <= LAT1))[0]
            ii = np.where((lon >= LON0) & (lon <= LON1))[0]
            pr = ds["pr"][:, ji[0]:ji[-1] + 1, ii[0]:ii[-1] + 1]
            tv = ds["time"]
            days = np.asarray(tv[:], dtype="int64")
            units = tv.units
            ds.close()
            pr = np.ma.filled(pr, np.nan).astype("float32")
            pr = np.where(pr > 1e19, np.nan, pr) * 86400.0
            return dict(year=year, pr=pr.reshape(pr.shape[0], -1),
                        days=days, units=units,
                        lat=lat[ji], lon=lon[ii])
        except Exception as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{model} {scenario} {year}: {last}")


def main():
    os.makedirs(OUT, exist_ok=True)
    socket.setdefaulttimeout(180)
    failures = []
    t0 = time.time()
    for model in MODELS:
        for scenario, years in SCENARIOS.items():
            path = os.path.join(OUT, f"{model}_{scenario}.npz")
            if os.path.exists(path):
                print(f"skip {path}", flush=True)
                continue
            print(f"start {model} {scenario} ({len(years)} years)", flush=True)
            cat = catalog(model, scenario)
            rows = []
            have = [y for y in years if y in cat]
            failures.extend(f"{model} {scenario} {y}: no file in catalog"
                            for y in years if y not in cat)
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                futs = {ex.submit(read_year, model, scenario, y, cat[y]): y
                        for y in have}
                for n, fut in enumerate(as_completed(futs), 1):
                    y = futs[fut]
                    try:
                        rows.append(fut.result())
                    except Exception as exc:
                        failures.append(str(exc))
                        print(f"  FAIL {exc}", flush=True)
                    if n % 10 == 0:
                        print(f"  {n}/{len(futs)}  {round(time.time()-t0)}s", flush=True)
            if not rows:
                continue
            rows.sort(key=lambda r: r["year"])
            pr = np.concatenate([r["pr"] for r in rows], axis=0)
            days = np.concatenate([r["days"] for r in rows])
            np.savez_compressed(
                path, pr=pr, days=days, units=rows[0]["units"],
                lat=rows[0]["lat"], lon=rows[0]["lon"],
                years=np.array([r["year"] for r in rows]))
            print(f"wrote {path}  {pr.shape}  {round(time.time()-t0)}s", flush=True)
    with open(os.path.join(OUT, "fetch_failures.json"), "w", encoding="utf-8") as fh:
        json.dump(failures, fh, indent=2)
    print(f"done in {round(time.time()-t0)}s; failures {len(failures)}", flush=True)


if __name__ == "__main__":
    main()
