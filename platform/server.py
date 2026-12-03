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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")
UNC = os.path.join(ROOT, "data", "04_derived", "national_ddf_1km_uncertainty.nc")
ARF = os.path.join(ROOT, "data", "04_derived", "arf_final.csv")
DIST = os.path.join(ROOT, "GIS_Data", "admin_boundaries", "lka_admin2.shp")
STATIONS = os.path.join(ROOT, "data", "07_products", "stations_idf.geojson")
STATIC = os.path.join(ROOT, "platform", "static")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]
RES = 1000.0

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
    return _s

def query(lon, lat, area=None):
    s = state()
    g = s["grid"]
    x, y = _tr.transform(lon, lat)
    _, i = s["tree"].query([x, y])
    row = g.iloc[i]
    col = int((row.x - s["xmin"]) / RES)
    rw = int((s["ymax"] - row.y) / RES)
    out = {"lon": lon, "lat": lat, "elev_m": round(float(row.elev), 1),
           "cell": {"x": round(float(row.x), 0), "y": round(float(row.y), 0)},
           "durations": DUR, "returns": RET, "depth": [], "lower": [], "upper": []}
    D = np.zeros((len(DUR), len(RET))); L = np.zeros_like(D); U = np.zeros_like(D)
    for a, d in enumerate(DUR):
        for b, T in enumerate(RET):
            v = float(row[f"d{d}h_T{T}"])
            lo = float(s["unc"].lower_ratio.sel(duration_h=d, return_period=T).values[rw, col])
            up = float(s["unc"].upper_ratio.sel(duration_h=d, return_period=T).values[rw, col])
            fac = 1.0
            if area:
                # ARF is tabulated only at 25 and 100 years, so interpolate across
                # return period as well as area; otherwise most periods get no
                # reduction and the curve stops being monotone
                sd = s["arf"][s["arf"].duration_h == d]
                if len(sd):
                    Ts = np.array(sorted(sd.return_period.unique()), float)
                    vals = []
                    for t in Ts:
                        st_ = sd[sd.return_period == t].sort_values("area_km2")
                        vals.append(float(np.interp(np.log(max(area, st_.area_km2.min())),
                                                    np.log(st_.area_km2), st_.arf)))
                    fac = float(np.interp(np.log(T), np.log(Ts), vals))
            D[a, b], L[a, b], U[a, b] = v * fac, v * lo * fac, v * up * fac
    acc = {}
    for key, M in (("depth", D), ("lower", L), ("upper", U)):
        A = M
        for _ in range(4):
            A = np.maximum.accumulate(np.maximum.accumulate(A, axis=0), axis=1)
        acc[key] = A
    out["depth"] = [[round(float(v), 1) for v in r] for r in acc["depth"]]
    out["lower"] = [[round(float(v), 1) for v in r] for r in acc["lower"]]
    out["upper"] = [[round(float(v), 1) for v in r] for r in acc["upper"]]
    out["area_km2"] = area
    return out

def districts():
    if "dist" not in _s:
        d = gpd.read_file(DIST)[["adm2_pcode", "geometry"]].to_crs(4326)
        d["geometry"] = d.geometry.simplify(0.004, preserve_topology=True)
        _s["dist"] = json.loads(d.to_json())
    return _s["dist"]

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
                self._send(200, json.dumps(query(lon, lat, area)))
            elif p.path == "/api/districts":
                self._send(200, json.dumps(districts()))
            elif p.path == "/api/stations":
                with open(STATIONS, "rb") as f:
                    self._send(200, f.read(), "application/json")
            else:
                self._send(404, json.dumps({"error": "not found"}))
        except KeyError as e:
            self._send(400, json.dumps({"error": f"missing parameter {e}"}))
        except Exception as e:                                   # keep the server up
            self._send(500, json.dumps({"error": str(e)}))

    def log_message(self, *a):
        pass

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    state()
    print(f"design rainfall platform on http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
