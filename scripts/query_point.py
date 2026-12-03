"""Point query: design depths at any coordinate, optionally reduced to an area.

    python -I scripts/query_point.py 80.05 9.10 [area_km2]

Reads the 1 km surface, returns the nearest cell's depths and band, and applies an
areal reduction factor when an area is given.
"""
import os, sys
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")
UNC = os.path.join(ROOT, "data", "04_derived", "national_ddf_1km_uncertainty.nc")
ARF = os.path.join(ROOT, "data", "04_derived", "arf_final.csv")

RES = 1000.0
DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]

_grid = None
_tr = Transformer.from_crs(4326, 5235, always_xy=True)

def _load():
    global _grid
    if _grid is None:
        g = pd.read_parquet(GRID)
        _grid = (g, cKDTree(g[["x", "y"]].to_numpy()))
    return _grid

def query(lon, lat, area_km2=None):
    g, tree = _load()
    x, y = _tr.transform(lon, lat)
    _, i = tree.query([x, y])
    row = g.iloc[i]
    out = {"lon": float(lon), "lat": float(lat), "cell_x": float(row.x), "cell_y": float(row.y),
           "elev_m": float(row.elev), "depth_mm": {}}
    u = xr.open_dataset(UNC)
    xmin, ymax = g.x.min() - RES / 2, g.y.max() + RES / 2
    col = int((row.x - xmin) / RES); rw = int((ymax - row.y) / RES)
    arf = pd.read_csv(ARF) if area_km2 else None
    for d in DUR:
        for T in RET:
            v = float(row[f"d{d}h_T{T}"])
            lo = float(u.lower_ratio.sel(duration_h=d, return_period=T).values[rw, col])
            up = float(u.upper_ratio.sel(duration_h=d, return_period=T).values[rw, col])
            a = 1.0
            if area_km2 is not None:
                s = arf[(arf.duration_h == d) & (arf.return_period == T)].sort_values("area_km2")
                if len(s) and area_km2 >= s.area_km2.min():
                    a = float(np.interp(np.log(area_km2), np.log(s.area_km2), s.arf))
            out["depth_mm"][(d, T)] = dict(depth=v * a, lower=v * lo * a, upper=v * up * a, arf=a)
    # an area-reduced depth must still not fall as duration or return period rises
    for key in ("depth", "lower", "upper"):
        M = np.array([[out["depth_mm"][(d, T)][key] for T in RET] for d in DUR], float)
        for _ in range(4):
            M = np.maximum.accumulate(np.maximum.accumulate(M, axis=0), axis=1)
        for i, d in enumerate(DUR):
            for j, T in enumerate(RET):
                out["depth_mm"][(d, T)][key] = float(M[i, j])
    return out

def main():
    if len(sys.argv) < 3:
        print(__doc__); return
    lon, lat = float(sys.argv[1]), float(sys.argv[2])
    area = float(sys.argv[3]) if len(sys.argv) > 3 else None
    r = query(lon, lat, area)
    print(f"Point {r['lon']:.4f}, {r['lat']:.4f} | cell {r['cell_x']:.0f}, {r['cell_y']:.0f} | "
          f"elevation {r['elev_m']:.0f} m" + (f" | area {area:.0f} km2" if area else ""))
    print(f"{'duration':>9} " + " ".join(f"{T:>14}" for T in RET))
    print(f"{'(h)':>9} " + " ".join(f"{'T'+str(T):>14}" for T in RET))
    for d in DUR:
        cells = []
        for T in RET:
            v = r["depth_mm"][(d, T)]
            cells.append(f"{v['depth']:6.0f} ({v['lower']:.0f}-{v['upper']:.0f})")
        print(f"{d:>9} " + " ".join(f"{c:>14}" for c in cells))
    print("\ndepth in mm; brackets are the 95% band")

if __name__ == "__main__":
    main()
