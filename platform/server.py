"""Design rainfall platform: a small local web app over the 1 km surface.

    python -I platform/server.py [port]

Serves the map page and a JSON query endpoint. Standard library only, so it runs
wherever the analysis does.
"""
import json, os, sys, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import unary_union

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")
UNC = os.path.join(ROOT, "data", "04_derived", "national_ddf_1km_uncertainty.nc")
ARF = os.path.join(ROOT, "data", "04_derived", "arf_final.csv")
PATTERNS = os.path.join(ROOT, "data", "04_derived", "temporal_patterns.csv")
PATTERNS_MD = os.path.join(ROOT, "data", "04_derived", "temporal_patterns_multiday.csv")
CLIMATE = os.path.join(ROOT, "data", "04_derived", "climate_factors.csv")
ANNUAL = os.path.join(ROOT, "data", "04_derived", "map_annual_rainfall.tif")
BOUNDARY = os.path.join(ROOT, "data", "05_reference", "boundaries", "lka_admin0.geojson")
CLIMATE_DURS = [24, 48, 72, 96, 120]
DIST = os.path.join(ROOT, "GIS_Data", "admin_boundaries", "lka_admin2.shp")
STATIONS = os.path.join(ROOT, "data", "07_products", "stations_idf.geojson")
STATION_INDEX = os.path.join(ROOT, "data", "08_station_export", "_index.csv")
STATIC = os.path.join(ROOT, "platform", "static")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]
RES = 1000.0
SURFACE_RES = 0.004
SURFACE_COLORS = ["#f5f9ff", "#dbeafa", "#a8c8e8", "#6f9fc9", "#3b6f9e", "#1f4a73"]
ANNUAL_COLORS = ["#f7fcf0", "#ccebc5", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#081d58"]

_tr = Transformer.from_crs(4326, 5235, always_xy=True)
_s = {}

def state():
    if "grid" not in _s:
        g = pd.read_parquet(GRID)
        _s["grid"] = g
        _s["tree"] = cKDTree(g[["x", "y"]].to_numpy())
        _s["xmin"] = g.x.min() - RES / 2
        _s["ymax"] = g.y.max() + RES / 2
        _s["unc"] = xr.open_dataset(UNC)
        _s["arf"] = pd.read_csv(ARF)
        _s["boundary"] = unary_union(
            [shape(f["geometry"]) for f in boundary_json()["features"]])
    return _s

def boundary_json():
    if "bnd_json" not in _s:
        with open(BOUNDARY, encoding="utf-8") as fh:
            _s["bnd_json"] = json.load(fh)
    return _s["bnd_json"]

def stations_json():
    if "stations_json" not in _s:
        with open(STATIONS, encoding="utf-8") as fh:
            g = json.load(fh)
        if os.path.exists(STATION_INDEX):
            idx = pd.read_csv(STATION_INDEX).set_index("station_id")
            fields = ["basin", "primary_source", "sources", "first_year", "last_year",
                      "span_years", "complete_years", "pct_complete", "mean_annual_mm",
                      "max_daily_mm", "rainy_day_pct", "resolution",
                      "sub_daily_available", "suitability_detail"]
            idx = idx.rename(columns={"suitability": "suitability_detail"})
            for feat in g["features"]:
                sid = feat["properties"].get("id")
                if sid not in idx.index:
                    continue
                row = idx.loc[sid]
                for k in fields:
                    v = row.get(k)
                    if pd.isna(v):
                        continue
                    if isinstance(v, np.integer):
                        v = int(v)
                    elif isinstance(v, np.floating):
                        v = float(v)
                    elif isinstance(v, np.bool_):
                        v = bool(v)
                    feat["properties"][k] = v
        _s["stations_json"] = g
    return _s["stations_json"]

def pattern_table():
    if "pat" not in _s:
        a = pd.read_csv(PATTERNS)
        a["frac"] = a["fraction_corrected"]
        a["cum"] = a["cum_pct_corrected"]
        b = pd.read_csv(PATTERNS_MD)
        b["frac"] = b["fraction"]
        b["cum"] = b["cum_pct"]
        cols = ["season", "duration_h", "pattern", "hour", "frac", "cum",
                "peak_share", "n_events"]
        _s["pat"] = pd.concat([a[cols], b[cols]], ignore_index=True)
    return _s["pat"]

def pattern_meta():
    p = pattern_table()
    durations = {str(s): [int(x) for x in sorted(g.duration_h.unique())]
                 for s, g in p.groupby("season")}
    return {"seasons": sorted(durations), "durations": durations,
            "patterns": [int(x) for x in sorted(p.pattern.unique())],
            "min_h": 1, "max_h": {s: max(v) for s, v in durations.items()},
            "arbitrary": True}

def pattern_data(season, duration, pattern):
    p = pattern_table()
    sub = p[(p.season == season) & (p.pattern == pattern)]
    avail = sorted(int(v) for v in sub.duration_h.unique())
    if not avail or duration < 1 or duration > max(avail):
        return None
    near = min(avail, key=lambda a: abs(a - duration))
    row_near = sub[sub.duration_h == near].sort_values("hour")
    n_events = int(row_near.n_events.iloc[0])
    peak = float(row_near.peak_share.iloc[0])

    if duration == 1:
        return {"season": season, "duration_h": 1, "pattern": pattern,
                "hours": [1], "fraction": [1.0], "cum_pct": [100.0],
                "peak_share": round(peak, 4), "n_events": n_events,
                "basis": "single hourly interval", "interpolated": False}

    def curve(dur):
        x = sub[sub.duration_h == dur].sort_values("hour")
        return x.hour.to_numpy(float) / dur, x.cum.to_numpy(float)

    t = np.arange(1, duration + 1) / duration
    if duration in avail:
        _, c = curve(duration)
        basis, interp = "tabulated", False
    elif duration < min(avail):
        _, c = curve(min(avail))
        c = np.interp(t, np.arange(1, len(c) + 1) / min(avail), c)
        basis, interp = f"{min(avail)} h shape rescaled", True
    else:
        d1 = max(a for a in avail if a < duration)
        d2 = min(a for a in avail if a > duration)
        h1, c1 = curve(d1)
        h2, c2 = curve(d2)
        c1 = np.interp(t, h1, c1)
        c2 = np.interp(t, h2, c2)
        w = (np.log(duration) - np.log(d1)) / (np.log(d2) - np.log(d1))
        c = (1 - w) * c1 + w * c2
        basis, interp = f"interpolated {d1}-{d2} h", True

    c = np.maximum.accumulate(c)
    c = c / c[-1] * 100
    frac = np.maximum(np.diff(np.r_[0, c]) / 100, 0)
    frac = frac / frac.sum()
    return {"season": season, "duration_h": duration, "pattern": pattern,
            "hours": list(range(1, duration + 1)),
            "fraction": [round(float(v), 6) for v in frac],
            "cum_pct": [round(float(v), 3) for v in c],
            "peak_share": round(peak, 4), "n_events": n_events,
            "basis": basis, "interpolated": interp}

def arf_factors(arf, area):
    """ARF for every duration/return period, interpolated in log(area/duration/T)."""
    td = sorted(int(x) for x in arf.duration_h.unique())
    tt = sorted(int(x) for x in arf.return_period.unique())
    base = {}
    for t in tt:
        vals = []
        for dd in td:
            st = arf[(arf.duration_h == dd) & (arf.return_period == t)].sort_values("area_km2")
            vals.append(float(np.interp(np.log(max(area, st.area_km2.min())),
                                        np.log(st.area_km2), st.arf)))
        base[t] = vals
    out = {}
    for d in DUR:
        at_t = {t: float(np.interp(np.log(d), np.log(td), base[t])) for t in tt}
        out[d] = {T: float(np.interp(np.log(T), np.log(tt), [at_t[t] for t in tt]))
                  for T in RET}
    return out

def climate_table():
    if "clim" not in _s:
        d = pd.read_csv(CLIMATE)
        _s["clim"] = {(int(r.duration_h), int(r.return_period), r.scenario, r.epoch):
                      float(r.factor) for r in d.itertuples()}
        _s["clim_bounds"] = {(int(r.duration_h), int(r.return_period), r.scenario, r.epoch):
                             (float(r.factor), float(r.lower), float(r.upper))
                             for r in d.itertuples()}
    return _s["clim"]

def climate_meta():
    combos = sorted({(s, e) for (_, _, s, e) in climate_table()})
    return {"combos": [{"scenario": s, "epoch": e} for s, e in combos],
            "durations_h": CLIMATE_DURS}

def climate_ok(scenario, epoch):
    return (scenario, epoch) in {(s, e) for (_, _, s, e) in climate_table()}

def arf_curve(duration, T):
    key = (duration, T)
    cache = _s.setdefault("arf_curves", {})
    if key in cache:
        return cache[key]
    arf = state()["arf"]
    tab = [1, 3, 6, 12, 24, 48, 72, 120]
    near = min(tab, key=lambda d: abs(d - duration))
    areas = sorted(int(a) for a in arf[arf.duration_h == near].area_km2.unique())
    pts = []
    for a in areas:
        f = arf_factors(arf, a)
        if duration in f and T in f[duration]:
            pts.append({"area_km2": a, "factor": round(float(f[duration][T]), 4)})
    out = {"duration_h": duration, "return_period": T, "points": pts}
    cache[key] = out
    return out

def query(lon, lat, area=None, scenario=None, epoch=None):
    s = state()
    if not s["boundary"].covers(Point(lon, lat)):
        raise ValueError("point is outside Sri Lanka")
    g = s["grid"]
    x, y = _tr.transform(lon, lat)
    _, i = s["tree"].query([x, y])
    row = g.iloc[i]
    col = int((row.x - s["xmin"]) / RES)
    rw = int((s["ymax"] - row.y) / RES)
    out = {"lon": lon, "lat": lat, "elev_m": round(float(row.elev), 1),
           "cell": {"x": round(float(row.x), 0), "y": round(float(row.y), 0)},
           "durations": DUR, "returns": RET, "depth": [], "lower": [], "upper": []}
    fac_by = arf_factors(s["arf"], area) if area else None
    clim = climate_table() if scenario and epoch else {}
    bounds = _s.get("clim_bounds", {}) if clim else {}
    D = np.zeros((len(DUR), len(RET))); L = np.zeros_like(D); U = np.zeros_like(D)
    Fmat = np.ones_like(D)
    CFmat = np.ones_like(D)
    CLmat = np.ones_like(D); CUmat = np.ones_like(D)
    for a, d in enumerate(DUR):
        for b, T in enumerate(RET):
            v = float(row[f"d{d}h_T{T}"])
            lo = float(s["unc"].lower_ratio.sel(duration_h=d, return_period=T).values[rw, col])
            up = float(s["unc"].upper_ratio.sel(duration_h=d, return_period=T).values[rw, col])
            fac = fac_by[d][T] if fac_by else 1.0
            cf, cflo, cfhi = bounds.get((d, T, scenario, epoch), (1.0, 1.0, 1.0))
            Fmat[a, b] = fac
            CFmat[a, b] = cf
            CLmat[a, b] = cflo
            CUmat[a, b] = cfhi
            D[a, b], L[a, b], U[a, b] = v * fac * cf, v * lo * fac * cf, v * up * fac * cf
    acc = {}
    for key, M in (("depth", D), ("lower", L), ("upper", U)):
        A = M
        for _ in range(4):
            A = np.maximum.accumulate(np.maximum.accumulate(A, axis=0), axis=1)
        acc[key] = A
    out["depth"] = [[round(float(v), 1) for v in r] for r in acc["depth"]]
    out["lower"] = [[round(float(v), 1) for v in r] for r in acc["lower"]]
    out["upper"] = [[round(float(v), 1) for v in r] for r in acc["upper"]]
    out["intensity"] = [[round(float(v) / DUR[i], 2) for v in r]
                        for i, r in enumerate(acc["depth"])]
    out["lower_intensity"] = [[round(float(v) / DUR[i], 2) for v in r]
                              for i, r in enumerate(acc["lower"])]
    out["upper_intensity"] = [[round(float(v) / DUR[i], 2) for v in r]
                              for i, r in enumerate(acc["upper"])]
    out["area_km2"] = area
    if area:
        out["arf"] = [[round(float(v), 4) for v in r] for r in Fmat]
    if scenario and epoch:
        out["climate"] = {"scenario": scenario, "epoch": epoch}
        out["climate_factor"] = [[round(float(v), 4) for v in r] for r in CFmat]
        out["climate_lower"] = [[round(float(v), 4) for v in r] for r in CLmat]
        out["climate_upper"] = [[round(float(v), 4) for v in r] for r in CUmat]
    return out

def surface(duration, T, scenario=None, epoch=None):
    """PNG overlay of one depth field, reprojected to lon/lat and cached."""
    state()
    key = (duration, T, scenario, epoch)
    cache = _s.setdefault("surf", {})
    if key in cache:
        return cache[key]
    import io
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling, transform_bounds
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image

    g = _s["grid"]
    v = g[f"d{duration}h_T{T}"].to_numpy("float32")
    factor = climate_table().get((duration, T, scenario, epoch), 1.0) \
        if scenario and epoch else 1.0
    v = v * factor
    x0, x1 = float(g.x.min()), float(g.x.max())
    y0, y1 = float(g.y.min()), float(g.y.max())
    nx = int(round((x1 - x0) / RES)) + 1
    ny = int(round((y1 - y0) / RES)) + 1
    arr = np.full((ny, nx), np.nan, "float32")
    i = np.rint((g.x.to_numpy() - x0) / RES).astype(int)
    j = np.rint((g.y.to_numpy() - y0) / RES).astype(int)
    arr[j, i] = v
    src = np.flipud(arr)
    src_tr = from_origin(x0 - RES / 2, y1 + RES / 2, RES, RES)
    west, south, east, north = transform_bounds(
        "EPSG:5235", "EPSG:4326", x0 - RES / 2, y0 - RES / 2,
        x1 + RES / 2, y1 + RES / 2)
    w = int(np.ceil((east - west) / SURFACE_RES))
    h = int(np.ceil((north - south) / SURFACE_RES))
    dst = np.full((h, w), np.nan, "float32")
    reproject(src, dst, src_transform=src_tr, src_crs="EPSG:5235",
              dst_transform=from_origin(west, north, SURFACE_RES, SURFACE_RES),
              dst_crs="EPSG:4326", resampling=Resampling.bilinear,
              src_nodata=np.nan, dst_nodata=np.nan)
    vmin, vmax = float(np.nanmin(v)), float(np.nanmax(v))
    if vmax <= vmin:
        vmax = vmin + 1.0
    cmap = LinearSegmentedColormap.from_list("sl_depth", SURFACE_COLORS)
    t = np.clip((dst - vmin) / (vmax - vmin), 0, 1)
    rgba = cmap(t, bytes=True)
    rgba[..., 3] = np.where(np.isfinite(dst), 230, 0).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    colors = ["#%02x%02x%02x" % tuple(int(round(255 * c)) for c in cmap(q)[:3])
              for q in (0.0, .25, .5, .75, 1.0)]
    meta = {"duration_h": duration, "return_period": T,
            "png": f"/api/surface.png?duration={duration}&T={T}"
                   + (f"&scenario={scenario}&epoch={epoch}" if scenario and epoch else ""),
            "bounds": [[south, west], [north, east]],
            "vmin": round(vmin, 1), "vmax": round(vmax, 1),
            "colors": colors, "units": "mm", "factor": round(factor, 4)}
    if scenario and epoch:
        meta["scenario"] = scenario
        meta["epoch"] = epoch
    cache[key] = (buf.getvalue(), meta)
    return cache[key]

def districts():
    if "dist" not in _s:
        d = gpd.read_file(DIST)[["adm2_pcode", "adm2_name", "center_lat",
                                 "center_lon", "geometry"]].to_crs(4326)
        d["geometry"] = d.geometry.simplify(0.004, preserve_topology=True)
        _s["dist"] = json.loads(d.to_json())
    return _s["dist"]

def annual_surface():
    """PNG overlay of mean annual rainfall, reprojected to lon/lat and cached."""
    state()
    if "annual" in _s:
        return _s["annual"]
    import io
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling, transform_bounds
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image

    with rasterio.open(ANNUAL) as ds:
        src = ds.read(1).astype("float32")
        src_tr = ds.transform
        src_crs = ds.crs
        west, south, east, north = transform_bounds(
            src_crs, "EPSG:4326", *ds.bounds)
    w = int(np.ceil((east - west) / SURFACE_RES))
    h = int(np.ceil((north - south) / SURFACE_RES))
    dst = np.full((h, w), np.nan, "float32")
    reproject(src, dst, src_transform=src_tr, src_crs=src_crs,
              dst_transform=from_origin(west, north, SURFACE_RES, SURFACE_RES),
              dst_crs="EPSG:4326", resampling=Resampling.bilinear,
              src_nodata=np.nan, dst_nodata=np.nan)
    vmin, vmax = float(np.nanmin(dst)), float(np.nanmax(dst))
    if vmax <= vmin:
        vmax = vmin + 1.0
    cmap = LinearSegmentedColormap.from_list("sl_annual", ANNUAL_COLORS)
    t = np.clip((dst - vmin) / (vmax - vmin), 0, 1)
    rgba = cmap(t, bytes=True)
    rgba[..., 3] = np.where(np.isfinite(dst), 235, 0).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    colors = ["#%02x%02x%02x" % tuple(int(round(255 * c)) for c in cmap(q)[:3])
              for q in (0.0, .17, .33, .5, .67, .83, 1.0)]
    meta = {"kind": "annual", "png": "/api/annual.png",
            "bounds": [[south, west], [north, east]],
            "vmin": round(vmin), "vmax": round(vmax),
            "colors": colors, "units": "mm/year"}
    _s["annual"] = (buf.getvalue(), meta)
    return _s["annual"]

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(p.query)
        try:
            if p.path in ("/", "/index.html"):
                with open(os.path.join(STATIC, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif p.path == "/api/query":
                lon = float(q["lon"][0]); lat = float(q["lat"][0])
                area = float(q["area"][0]) if q.get("area") and float(q["area"][0]) > 0 else None
                scenario = (q.get("scenario", [""])[0] or None)
                epoch = (q.get("epoch", [""])[0] or None)
                if (scenario or epoch) and not (scenario and epoch and climate_ok(scenario, epoch)):
                    self._send(400, json.dumps({"error": "unknown climate scenario/epoch"}))
                else:
                    self._send(200, json.dumps(query(lon, lat, area, scenario, epoch)))
            elif p.path == "/api/districts":
                self._send(200, json.dumps(districts()))
            elif p.path == "/api/stations":
                self._send(200, json.dumps(stations_json()))
            elif p.path == "/api/patterns":
                if not q:
                    self._send(200, json.dumps(pattern_meta()))
                else:
                    data = pattern_data(q.get("season", [""])[0].upper(),
                                        int(q.get("duration", ["0"])[0]),
                                        int(q.get("pattern", ["0"])[0]))
                    if data is None:
                        self._send(404, json.dumps({"error": "no pattern for that combination"}))
                    else:
                        self._send(200, json.dumps(data))
            elif p.path == "/api/climate":
                self._send(200, json.dumps(climate_meta()))
            elif p.path == "/api/arf":
                self._send(200, json.dumps(arf_curve(int(q["duration"][0]), int(q["T"][0]))))
            elif p.path == "/api/boundary":
                self._send(200, json.dumps(boundary_json()))
            elif p.path == "/api/annual":
                self._send(200, json.dumps(annual_surface()[1]))
            elif p.path == "/api/annual.png":
                self._send(200, annual_surface()[0], "image/png")
            elif p.path == "/api/surface":
                scenario = (q.get("scenario", [""])[0] or None)
                epoch = (q.get("epoch", [""])[0] or None)
                if (scenario or epoch) and not (scenario and epoch and climate_ok(scenario, epoch)):
                    self._send(400, json.dumps({"error": "unknown climate scenario/epoch"}))
                else:
                    _, meta = surface(int(q["duration"][0]), int(q["T"][0]), scenario, epoch)
                    self._send(200, json.dumps(meta))
            elif p.path == "/api/surface.png":
                scenario = (q.get("scenario", [""])[0] or None)
                epoch = (q.get("epoch", [""])[0] or None)
                if (scenario or epoch) and not (scenario and epoch and climate_ok(scenario, epoch)):
                    self._send(400, json.dumps({"error": "unknown climate scenario/epoch"}))
                else:
                    png, _ = surface(int(q["duration"][0]), int(q["T"][0]), scenario, epoch)
                    self._send(200, png, "image/png")
            else:
                self._send(404, json.dumps({"error": "not found"}))
        except KeyError as e:
            self._send(400, json.dumps({"error": f"missing parameter {e}"}))
        except ValueError as e:
            self._send(400, json.dumps({"error": str(e)}))
        except Exception as e:                                   # keep the server up
            self._send(500, json.dumps({"error": str(e)}))

    def log_message(self, *a):
        pass

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    state()
    print(f"design rainfall platform on http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
