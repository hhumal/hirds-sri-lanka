"""Download MSWEP hourly files for a day range and store only the Sri Lanka subset.

Usage: python scripts/mswep_fetch.py 1979001 1979003 [workers]
Names are MSWEP day-of-year files: YYYYDDD.HH.nc
"""
import os, sys, time, threading
import requests
import numpy as np
import pandas as pd
import xarray as xr
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
from mswep_list import token

FOLDER = "1foHlAxnVkfNzAiRyENYddwVyLYsXAOBE"
OUT = os.path.join("data", "06_external", "mswep", "hourly")
BBOX = dict(lat=slice(10.0, 5.8), lon=slice(79.4, 82.0))
BASE = "https://www.googleapis.com/drive/v3/files"


class TokenBox:
    """Holds an access token and refreshes it when Google returns 401."""

    def __init__(self):
        self._lock = threading.Lock()
        self.value = token()

    def get(self):
        with self._lock:
            return self.value

    def refresh(self, stale):
        with self._lock:
            if self.value == stale:          # another thread already refreshed
                self.value = token()
                print("   token refreshed", flush=True)
            return self.value


def get_json(tb, params):
    for _ in range(3):
        tok = tb.get()
        r = requests.get(BASE, params=params,
                         headers={"Authorization": f"Bearer {tok}"}, timeout=90)
        if r.status_code == 401:
            tb.refresh(tok)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("repeated 401 from Drive API")


def list_year(tb, year):
    rows, page = [], None
    while True:
        p = {"q": f"'{FOLDER}' in parents and trashed=false and name contains '{year}'",
             "fields": "nextPageToken,files(id,name,size)", "pageSize": 1000,
             "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
        if page:
            p["pageToken"] = page
        js = get_json(tb, p)
        rows.extend(js.get("files", []))
        page = js.get("nextPageToken")
        if not page:
            break
    return rows


def fetch(tb, fid, path):
    for attempt in range(4):
        tok = tb.get()
        try:
            with requests.get(f"{BASE}/{fid}?alt=media",
                              headers={"Authorization": f"Bearer {tok}"},
                              stream=True, timeout=180) as r:
                if r.status_code == 401:
                    tb.refresh(tok)
                    time.sleep(1)
                    continue
                r.raise_for_status()
                with open(path, "wb") as fh:
                    for chunk in r.iter_content(1 << 16):
                        fh.write(chunk)
            return True
        except Exception as e:
            print(f"   retry {attempt + 1}: {e}", flush=True)
            time.sleep(2 * (attempt + 1))
    return False


def fetch_subset(tb, meta, hour, tmpdir):
    path = os.path.join(tmpdir, f"{hour:02d}.nc")
    if not fetch(tb, meta["id"], path):
        return None
    try:
        with xr.open_dataset(path) as ds:
            arr = ds["precipitation"].sel(**BBOX).squeeze("time", drop=True).load()
        return hour, arr
    finally:
        if os.path.exists(path):
            os.remove(path)


def main():
    start, end = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    days = list(pd.date_range(
        pd.to_datetime(start, format="%Y%j"), pd.to_datetime(end, format="%Y%j"), freq="D"))
    os.makedirs(OUT, exist_ok=True)
    tmpdir = os.path.join(OUT, "_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    tb = TokenBox()
    cache = {}
    empty_streak = 0
    for d in days:
        year = d.year
        if year not in cache:
            cache[year] = {x["name"]: x for x in list_year(tb, year)}
            print(f"listed {year}: {len(cache[year])} files", flush=True)
        doy = d.strftime("%Y") + d.strftime("%j")
        out_path = os.path.join(OUT, f"srilanka_hourly_{doy}.nc")
        if os.path.exists(out_path):
            continue
        jobs = {h: cache[year][f"{doy}.{h:02d}.nc"]
                for h in range(24) if f"{doy}.{h:02d}.nc" in cache[year]}
        if not jobs:
            print(f"{doy}: no files", flush=True)
            continue
        arrays = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_subset, tb, m, h, tmpdir) for h, m in jobs.items()]
            for f in as_completed(futs):
                r = f.result()
                if r:
                    arrays.append(r)
        if len(arrays) < 20:
            empty_streak += 1
            print(f"{doy}: only {len(arrays)} hours, skipped for retry", flush=True)
            if empty_streak >= 3:
                print("   3 empty days in a row - pausing 300 s (network?)", flush=True)
                time.sleep(300)
                empty_streak = 0
            continue
        empty_streak = 0
        arrays.sort(key=lambda x: x[0])
        cube = xr.concat([a for _, a in arrays], dim="hour")
        cube = cube.assign_coords(hour=[h for h, _ in arrays], time=d)
        cube.to_dataset(name="precipitation").to_netcdf(out_path)
        print(f"{doy}: {len(arrays)} hours -> {out_path}  max {float(cube.max()):.2f} mm/h", flush=True)
    try:
        os.rmdir(tmpdir)
    except OSError:
        pass


if __name__ == "__main__":
    main()
