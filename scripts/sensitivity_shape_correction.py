"""Sensitivity: what happens to the sub-daily depths if the shapes are de-peaked.

The 2026 gauges show the calibrated MSWEP library is 2-14 points too peaked. Each
day's profile is blended toward uniform by the closed-form amount that brings its
peak share to the gauge-observed level; the rest of the pipeline (epoch transform,
magnitude transform, annual maxima, at-site GEV) is unchanged.

Nothing published is overwritten: outputs go to *_corrected files and the comparison
is written separately.
"""
import os, math, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "04_derived", "mswep_shapes.parquet")
COR = os.path.join(ROOT, "data", "04_derived", "mswep_shapes_corrected.parquet")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
CHECK = os.path.join(ROOT, "data", "04_derived", "temporal_patterns_check.csv")
AT = os.path.join(ROOT, "data", "04_derived", "idf_at_site.parquet")
SCALE = float(os.environ.get("SHAPE_SCALE", "1.0"))
SUFFIX = os.environ.get("SHAPE_SUFFIX", "")
OUT = os.path.join(ROOT, "data", "04_derived", f"sensitivity_shape_correction{SUFFIX}.csv")
OUT_MAX = os.path.join(ROOT, "data", "04_derived", f"subdaily_maxima_corrected{SUFFIX}.parquet")

FCOLS = [f"f{h:02d}" for h in range(24)]
DUR = [1, 2, 3, 6, 12]
EPOCH_CUT = 2000

def season_of(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

def lmoments(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - l1; l3 = 6 * b2 - 6 * b1 + l1
    return l1, l2, (l3 / l2 if l2 > 0 else np.nan)

def gev_q(l1, l2, t3, T):
    if not np.isfinite(t3) or l2 <= 0:
        return np.nan
    t3 = float(np.clip(t3, -0.6, 0.6))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    y = -math.log(1 - 1 / T)
    if abs(k) < 1e-6:
        a = l2 / math.log(2); xi = l1 - 0.5772156649 * a
        return xi - a * math.log(y)
    g = math.gamma(1 + k)
    a = l2 * k / (g * (1 - 2 ** (-k)))
    xi = l1 - a * (1 - g) / k
    return xi + a / k * (1 - y ** k)

chk = pd.read_csv(CHECK)
chk = chk[chk.duration_h == 24]
RATIO = dict(zip(chk.season, chk.peak_share_gauge / chk.peak_share_library))
print("peak-share ratios (gauge / library, 24 h):",
      {k: round(v, 3) for k, v in RATIO.items()})

raw = pd.read_parquet(RAW)
cor = pd.read_parquet(COR)
dates = pd.to_datetime(raw.date)
year = dates.dt.year.to_numpy()
seas = dates.dt.month.map(season_of).to_numpy()
fb = raw.fallback.to_numpy()

# fallback substitution, exactly as the production disaggregation does it
tmp = cor.copy(); tmp["season"] = seas
med = tmp[~fb].groupby(["station_id", "season"])[FCOLS].mean().reset_index()
glob = tmp[~fb].groupby("season")[FCOLS].mean().reset_index()
mm = tmp[["station_id", "season"]].merge(med, on=["station_id", "season"], how="left")
mm = mm.merge(glob, on="season", how="left", suffixes=("", "_g"))
for c in FCOLS:
    mm[c] = mm[c].fillna(mm[c + "_g"])
med_np = mm[FCOLS].to_numpy("float32")
F = cor[FCOLS].to_numpy("float32").copy()
F[fb] = med_np[fb]

# de-peak each day toward uniform, by the closed-form blend that hits the target peak
r = np.array([RATIO.get(s, 1.0) for s in seas], float)
r = 1.0 - SCALE * (1.0 - np.clip(r, 0.3, 1.0))   # SCALE=1 full correction, 0.5 half
pmax = F.max(axis=1)
target = pmax * r
lam = np.where(pmax > 1 / 24, (pmax - target) / (pmax - 1 / 24), 0.0)
lam = np.clip(lam, 0.0, 1.0)
F = (1 - lam[:, None]) * F + lam[:, None] * (1 / 24)
F = F / F.sum(axis=1, keepdims=True)
print(f"de-peaked: peak share {np.median(pmax):.3f} -> {np.median(F.max(axis=1)):.3f}")

# magnitude and epoch transforms, unchanged
_mt = json.load(open(os.path.join(ROOT, "data", "04_derived", "magnitude_transform.json")))
_edges = np.array([b["lo"] for b in _mt] + [_mt[-1]["hi"]], float)
_gams = np.array([b["gamma"] for b in _mt], float)
total = raw.gauge_mm.to_numpy("float32")
_gi = np.clip(np.searchsorted(_edges, total, side="right") - 1, 0, len(_gams) - 1)
_gam = _gams[_gi].astype(float).copy()
_ep = json.load(open(os.path.join(ROOT, "data", "04_derived", "epoch_transform.json")))
_eg = np.array([b["gamma"] for b in _ep], float)
_pre = year < EPOCH_CUT
_gam[_pre] = _eg[_gi[_pre]]
G = F ** _gam[:, None]
G = G / G.sum(axis=1, keepdims=True)

def roll_max(M, w):
    c = np.cumsum(np.pad(M, ((0, 0), (1, 0))), axis=1)
    return (c[:, w:] - c[:, :-w]).max(axis=1)

frames = []
for w in DUR:
    frames.append(pd.DataFrame(dict(station_id=raw.station_id.values, date=dates.values,
                                    duration_h=w, max_mm=(roll_max(G, w) * total).astype("float32"))))
sub = pd.concat(frames, ignore_index=True)
sub.to_parquet(OUT_MAX, index=False)
print(f"written: {OUT_MAX}")

obs = pd.read_parquet(OBS, columns=["station_id", "date", "is_primary"])
obs = obs[obs.is_primary]
obs["year"] = pd.to_datetime(obs.date).dt.year
ydays = obs.groupby(["station_id", "year"]).size().rename("days_year")
sub["year"] = pd.to_datetime(sub.date).dt.year
am = sub.groupby(["station_id", "year", "duration_h"]).max_mm.max().reset_index()
am = am.merge(ydays, on=["station_id", "year"], how="left")
am = am[am.days_year >= 330]

rows = []
for (sid, dur), g in am.groupby(["station_id", "duration_h"]):
    x = g.max_mm.to_numpy(float)
    if len(x) < 15:
        continue
    rows.append(dict(station_id=sid, duration_h=dur, n=len(x), q100=gev_q(*lmoments(x), 100)))
new = pd.DataFrame(rows)

old = pd.read_parquet(AT)
old = old[old.return_period == 100][["station_id", "duration_h", "depth_mm"]].rename(columns={"depth_mm": "q100_old"})
m = new.merge(old, on=["station_id", "duration_h"], how="inner")
m["change_pct"] = (m.q100 / m.q100_old - 1) * 100
m.to_csv(OUT, index=False)
print(f"written: {OUT} ({len(m)} station-duration pairs)")
print("\n100-year at-site depth, national mean before and after:")
print(m.groupby("duration_h")[["q100_old", "q100"]].mean().assign(
    change_pct=lambda d: (d.q100 / d.q100_old - 1) * 100).round(1).to_string())
print("\nstation change percentiles:")
print(m.groupby("duration_h").change_pct.agg(
    median="median", p10=lambda x: x.quantile(.1), p90=lambda x: x.quantile(.9)).round(1).to_string())
