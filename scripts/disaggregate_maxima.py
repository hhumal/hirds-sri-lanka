"""Disaggregate gauge daily totals with MSWEP shapes and compute duration maxima.

Shape set per duration follows the same-day NRT validation:
  1h, 2h          -> corrected
  3h, 6h, 12h     -> corrected in FIM/SIM, raw in SWM/NEM
  24h             -> the gauge daily total itself
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "04_derived", "mswep_shapes.parquet")
COR = os.path.join(ROOT, "data", "04_derived", "mswep_shapes_corrected.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "subdaily_maxima.parquet")
FCOLS = [f"f{h:02d}" for h in range(24)]
START_YEAR = 1979
EPOCH_CUT = 2000

def season(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

def roll_max(F, w):
    c = np.cumsum(np.pad(F, ((0, 0), (1, 0)), constant_values=0), axis=1)
    return (c[:, w:] - c[:, :-w]).max(axis=1)

raw = pd.read_parquet(RAW)
cor = pd.read_parquet(COR)
assert len(raw) == len(cor)
assert (raw.station_id.values == cor.station_id.values).all()
assert (raw.date.values == cor.date.values).all()
print(f"gauge-days: {len(raw)}")

dates = pd.to_datetime(raw.date)
year = dates.dt.year.to_numpy()
seas = dates.dt.month.map(season)
raw["season"] = seas.values
cor["season"] = seas.values
fb = raw.fallback.to_numpy()
print(f"fallback days (no MSWEP rain): {int(fb.sum())} ({100*fb.mean():.1f}%)")

# substitute the station-season median corrected profile where MSWEP was dry
base = cor[~fb]
med = base.groupby(["station_id", "season"])[FCOLS].mean().reset_index()
glob = base.groupby("season")[FCOLS].mean().reset_index()
mm = cor[["station_id", "season"]].merge(med, on=["station_id", "season"], how="left")
mm = mm.merge(glob, on="season", how="left", suffixes=("", "_g"))
for c in FCOLS:
    mm[c] = mm[c].fillna(mm[c + "_g"])
med_np = mm[FCOLS].to_numpy("float32")
print(f"fallback profiles resolved: {int((~np.isnan(med_np)).all(axis=1).sum())}/{len(med_np)}")

Fr = raw[FCOLS].to_numpy("float32")
Fc = cor[FCOLS].to_numpy("float32")
Fc[fb] = med_np[fb]
total = raw.gauge_mm.to_numpy("float32")

# magnitude-conditioned concentration (fitted to the 2026 hourly gauges)
import json
_mt = json.load(open(os.path.join(ROOT, "data", "04_derived", "magnitude_transform.json")))
_edges = np.array([b["lo"] for b in _mt] + [_mt[-1]["hi"]], float)
_gams = np.array([b["gamma"] for b in _mt], float)
_gi = np.clip(np.searchsorted(_edges, total, side="right") - 1, 0, len(_gams) - 1)

# pre-2000 MSWEP shapes come from a reanalysis-only input era and stay 12-16% more
# concentrated after the modern transform; the epoch transform rescales them to the
# modern concentration at the same daily total (fit_epoch_transform.py)
_gam_vec = _gams[_gi].astype(float).copy()
_ep = json.load(open(os.path.join(ROOT, "data", "04_derived", "epoch_transform.json")))
assert np.allclose([b["lo"] for b in _ep] + [_ep[-1]["hi"]], _edges), "epoch bins differ"
_egams = np.array([b["gamma"] for b in _ep], float)
_pre = year < EPOCH_CUT
_gam_vec[_pre] = _egams[_gi[_pre]]
G = Fc ** _gam_vec[:, None]
_s = G.sum(axis=1, keepdims=True)
Fc = np.divide(G, _s, out=np.zeros_like(G), where=_s > 0).astype("float32")
print(f"concentration by magnitude applied; mean max1 {Fc.max(axis=1).mean():.3f}")

keep = year >= START_YEAR
print(f"kept (>= {START_YEAR}): {keep.sum()}")

maxima = {w: (roll_max(Fr, w), roll_max(Fc, w)) for w in (1, 2, 3, 6, 12)}

frames = []
for w in (1, 2, 3, 6, 12):
    mr, mc = maxima[w]
    # one shape set for every duration keeps the rolling maxima monotonic
    use_corr = np.ones(len(raw), bool)
    frac = np.where(use_corr, mc, mr)
    frames.append(pd.DataFrame(dict(
        station_id=raw.station_id.values[keep],
        date=dates.values[keep],
        duration_h=w,
        max_mm=(frac * total)[keep].astype("float32"),
        daily_mm=total[keep],
        season=seas[keep],
        method=np.where(use_corr, "corrected", "raw")[keep],
    )))
frames.append(pd.DataFrame(dict(
    station_id=raw.station_id.values[keep], date=dates.values[keep],
    duration_h=24, max_mm=total[keep], daily_mm=total[keep],
    season=seas[keep], method="observed_daily")))

out = pd.concat(frames, ignore_index=True)
out = out.sort_values(["station_id", "date", "duration_h"]).reset_index(drop=True)
out.to_parquet(OUT, index=False)
print(f"rows: {len(out)} -> {OUT}")
print(out.groupby("duration_h").agg(rows=("max_mm", "size"),
                                    mean=("max_mm", "mean"),
                                    p99=("max_mm", lambda x: x.quantile(0.99))).round(2).to_string())
