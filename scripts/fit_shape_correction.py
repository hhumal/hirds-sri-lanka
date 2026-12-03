"""Fit a per-season sharpening transform so MSWEP shapes match point-gauge concentration."""
import os, json
import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NC = os.path.join(ROOT, "data", "06_external", "mswep", "srilanka_hourly_all.nc")
OBS = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_shapes.parquet")
OUT_JSON = os.path.join(ROOT, "data", "04_derived", "shape_correction.json")
OUT_VAL = os.path.join(ROOT, "data", "04_derived", "shape_correction_validation.csv")

FCOLS = [f"f{h:02d}" for h in range(24)]

def season(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

def metrics(F):
    c = np.cumsum(np.pad(F, ((0, 0), (1, 0)), constant_values=0), axis=1)
    return np.array([F.max(axis=1).mean(),
                     (c[:, 3:] - c[:, :-3]).max(axis=1).mean(),
                     (c[:, 6:] - c[:, :-6]).max(axis=1).mean(),
                     (F > 0.01).sum(axis=1).mean()])

def transform(F, tau, gamma):
    G = np.maximum(F - tau, 0.0) ** gamma
    s = G.sum(axis=1, keepdims=True)
    return np.divide(G, s, out=np.zeros_like(G), where=s > 0)

obs = pd.read_parquet(OBS)
obs["month"] = pd.to_datetime(obs.date).dt.month
obs["season"] = obs.month.map(season)
stations = obs.groupby("station")[["lon", "lat"]].first()

ds = xr.open_dataset(NC, engine="netcdf4")
lat, lon = ds.lat.values, ds.lon.values
times = pd.to_datetime(ds.time.values)
sel = np.where((times >= "2016-01-01") & (times < "2025-01-01"))[0]
a, b = int(sel[0]), int(sel[-1]) + 1
sl_times = times[a:b]
labels = (sl_times - pd.Timedelta(hours=3)).values.astype("datetime64[D]").astype(int)
uniq, first = np.unique(labels, return_index=True)
ends = np.append(first[1:], len(labels))
blocks = [(int(u), int(s), int(e)) for u, s, e in zip(uniq, first, ends) if e - s == 24]

ci, cj = [], []
for lo, la in stations[["lon", "lat"]].to_numpy():
    d2 = (lat[:, None] - la) ** 2 + (lon[None, :] - lo) ** 2
    i, j = np.unravel_index(np.argmin(d2), d2.shape)
    ci.append(i); cj.append(j)
ci, cj = np.array(ci), np.array(cj)

mat = np.empty((b - a, len(ci)), dtype="float32")
for s in range(a, b, 2000):
    e = min(s + 2000, b)
    mat[s - a:e - a, :] = ds.precipitation.values[s:e, :, :][:, ci, cj]
ds.close()

ncell = len(ci)
M = [[] for _ in range(ncell)]
Mseasons = [[] for _ in range(ncell)]
block_seasons = pd.Series(pd.to_datetime([u for u, _, _ in blocks], unit="D").month).map(season).to_numpy()
for n, (u, s, e) in enumerate(blocks):
    blk = mat[s:e, :]
    tot = blk.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = blk.T / tot[:, None]
    f[~np.isfinite(f)] = 0.0
    for k in range(ncell):
        if tot[k] > 0.5:
            M[k].append(f[k])
            Mseasons[k].append(block_seasons[n])

ids = stations.index.tolist()
Ms = [np.array(M[k], dtype="float32") for k in range(ncell)]

def fitset(sea):
    out = []
    for k, st in enumerate(ids):
        keep = np.array(Mseasons[k]) == sea
        if keep.sum() < 20:
            continue
        o = obs[(obs.station == st) & (obs.season == sea) & (obs.total_mm > 0.5)]
        if len(o) < 20:
            continue
        out.append((st, o[FCOLS].to_numpy("float32"), Ms[k][keep]))
    return out

WEIGHTS = np.array([5.0, 1.5, 1.0, 0.01])  # max1 dominates: it drives the 1-hour curves

def objective(pairs, tau, gamma, cap=400):
    errs = []
    for st, O, Mm in pairs:
        mm = Mm if len(Mm) <= cap else Mm[np.linspace(0, len(Mm) - 1, cap).astype(int)]
        oo = O if len(O) <= cap else O[np.linspace(0, len(O) - 1, cap).astype(int)]
        t = metrics(transform(mm, tau, gamma))
        r = metrics(oo)
        errs.append(float((((t - r) ** 2) * WEIGHTS).sum()))
    return float(np.mean(errs))

grid_tau = np.round(np.arange(0.0, 0.101, 0.02), 3)
grid_gam = np.round(np.arange(0.5, 6.01, 0.5), 2)

fits, val_rows = {}, []
for sea in ["FIM", "SWM", "SIM", "NEM"]:
    pairs = fitset(sea)
    if len(pairs) < 5:
        print(f"{sea}: too few stations ({len(pairs)}), skipped")
        continue
    best = min(((objective(pairs, t, g), t, g) for t in grid_tau for g in grid_gam))
    fits[sea] = dict(tau=float(best[1]), gamma=float(best[2]), obj=best[0], n_stations=len(pairs))
    print(f"{sea}: tau={best[1]:.2f} gamma={best[2]:.2f} obj={best[0]:.4f} (n={len(pairs)})", flush=True)

    # two-fold cross-validation across stations
    base_err, corr_err = [], []
    fold = np.arange(len(pairs)) % 2
    for f in (0, 1):
        train = [p for i, p in enumerate(pairs) if fold[i] != f]
        test = [p for i, p in enumerate(pairs) if fold[i] == f]
        if not test:
            continue
        b2 = min(((objective(train, t, g), t, g) for t in grid_tau for g in grid_gam))
        for st, O, Mm in test:
            t = metrics(transform(Mm, 0.0, 1.0)); r = metrics(O)
            base_err.append(float(np.abs(t - r).mean()))
            t2 = metrics(transform(Mm, b2[1], b2[2]))
            corr_err.append(float(np.abs(t2 - r).mean()))
    val_rows.append(dict(season=sea, n=len(pairs),
                         base_mae=float(np.mean(base_err)), cv_mae=float(np.mean(corr_err)),
                         improvement=float(1 - np.mean(corr_err) / np.mean(base_err))))

if "NEM" not in fits:
    pooled = []
    for sea in ["FIM", "SWM", "SIM"]:
        pooled.extend(fitset(sea))
    if pooled:
        b = min(((objective(pooled, t, g), t, g) for t in grid_tau for g in grid_gam))
        fits["NEM"] = dict(tau=float(b[1]), gamma=float(b[2]), obj=b[0],
                           n_stations=len(pooled), note="pooled all-season fallback")
        print(f"NEM: fallback tau={b[1]:.2f} gamma={b[2]:.2f} fitted on {len(pooled)} station-seasons")

json.dump(fits, open(OUT_JSON, "w"), indent=2)
pd.DataFrame(val_rows).to_csv(OUT_VAL, index=False)
print("\n=== leave-one-station-out (mean absolute error across max1/max3/max6/wet) ===")
print(pd.DataFrame(val_rows).round(4).to_string(index=False))
print(f"\nwritten: {OUT_JSON}")
