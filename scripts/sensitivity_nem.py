"""How much does the NEM fallback matter?

NEM has no hourly calibration, so its shape parameters are the pooled all-season
values. This reruns the NEM days under the other seasons' parameters and reports the
spread in the NEM sub-daily design depth. The NEM-season maxima are used rather than
annual maxima so the effect is not diluted by the other three seasons.
"""
import os, math, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "04_derived", "mswep_shapes.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "sensitivity_nem.csv")

FCOLS = [f"f{h:02d}" for h in range(24)]
VARIANTS = {"SWM params (tau 0, g 2.0)": (0.0, 2.0),
            "NEM pooled (current)": (0.0, 2.5),
            "SIM params (tau 0, g 3.0)": (0.0, 3.0),
            "FIM params (tau .1, g 2.5)": (0.1, 2.5)}
FOCUS = ["SL-0129", "SL-0189", "SL-0028", "SL-0282"]   # Jaffna, Mannar, Batticaloa, Trincomalee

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

def transform(F, tau, gamma):
    G = np.maximum(F - tau, 0.0) ** gamma
    s = G.sum(axis=1, keepdims=True)
    out = np.divide(G, s, out=np.zeros_like(G), where=s > 0)
    dead = s[:, 0] <= 0
    if dead.any():
        raw = F[dead]; sm = raw.sum(axis=1, keepdims=True)
        out[dead] = np.divide(raw, sm, out=np.zeros_like(raw), where=sm > 0)
    return out.astype("float32")

raw = pd.read_parquet(RAW)
dates = pd.to_datetime(raw.date)
mon = dates.dt.month.to_numpy()
year = dates.dt.year.to_numpy()
nem = np.isin(mon, [12, 1, 2])
sub = raw[nem].copy()
print(f"NEM gauge-days: {len(sub)} | stations {sub.station_id.nunique()}")

_mt = json.load(open(os.path.join(ROOT, "data", "04_derived", "magnitude_transform.json")))
_edges = np.array([b["lo"] for b in _mt] + [_mt[-1]["hi"]], float)
_gams = np.array([b["gamma"] for b in _mt], float)
_ep = json.load(open(os.path.join(ROOT, "data", "04_derived", "epoch_transform.json")))
_eg = np.array([b["gamma"] for b in _ep], float)

F0 = sub[FCOLS].to_numpy("float32")
total = sub.gauge_mm.to_numpy("float32")
y = pd.to_datetime(sub.date).dt.year.to_numpy()
gi = np.clip(np.searchsorted(_edges, total, side="right") - 1, 0, len(_gams) - 1)
gam = _gams[gi].astype(float).copy()
pre = y < 2000
gam[pre] = _eg[gi[pre]]

rows = []
for name, (tau, gamma) in VARIANTS.items():
    Fc = transform(F0, tau, gamma)
    G = Fc ** gam[:, None]
    G = G / G.sum(axis=1, keepdims=True)
    for w in (1, 6):
        c = np.cumsum(np.pad(G, ((0, 0), (1, 0))), axis=1)
        mx = (c[:, w:] - c[:, :-w]).max(axis=1) * total
        df = pd.DataFrame(dict(station_id=sub.station_id.values, year=y, v=mx))
        am = df.groupby(["station_id", "year"]).v.max().reset_index()
        for sid, g in am.groupby("station_id"):
            if len(g) < 15:
                continue
            rows.append(dict(variant=name, duration_h=w, station_id=sid, n=len(g),
                             q100=gev_q(*lmoments(g.v.to_numpy()), 100)))
    print(f"  {name} done")

r = pd.DataFrame(rows)
r.to_csv(OUT, index=False)
print(f"written: {OUT}")
print("\nNEM-season 100-year depth by variant (mm):")
for w in (1, 6):
    t = r[r.duration_h == w].pivot_table(index="station_id", columns="variant", values="q100")
    t["spread_pct"] = (t.max(axis=1) / t.min(axis=1) - 1) * 100
    print(f"\n{w}-hour:")
    print(t.loc[[s for s in FOCUS if s in t.index]].round(0).to_string())
    print(f"  national median spread {t.spread_pct.median():.1f}% | max {t.spread_pct.max():.0f}%")
