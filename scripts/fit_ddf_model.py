"""Fit the HIRDS-style depth-duration-frequency model per station so durations agree.

ln R = a + b*u + c*u^2 + d*u^3 + e*t + f*t^2 + g*t^3
  u = Gumbel reduced variate = -ln(-ln(1 - 1/T))
  t = ln(duration in hours)
Weighted by record length; g constrained to (-0.0065, 0) as in HIRDS.
"""
import os, math
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "04_derived", "idf_at_site.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "idf_ddf.parquet")
COEF = os.path.join(ROOT, "data", "04_derived", "idf_ddf_coefficients.csv")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]

d = pd.read_parquet(SRC)
print(f"at-site rows: {len(d)} | stations: {d.station_id.nunique()}")

def features(us, ts):
    return np.column_stack([np.ones_like(us), us, us**2, us**3,
                            ts, ts**2, ts**3])

def u_of(T):
    p = 1 - 1 / np.asarray(T, float)
    return -np.log(-np.log(p))

rows, coefs = [], []
for sid, g in d.groupby("station_id"):
    g = g[g.duration_h.isin(DUR)]
    have = set(g.duration_h.unique())
    if len(have) < 8 or 1 not in have:
        continue
    y = np.log(g.depth_mm.to_numpy(float))
    A = features(u_of(g.return_period.to_numpy(float)),
                 np.log(g.duration_h.to_numpy(float)))
    w = np.sqrt(g.n_years.to_numpy(float))
    lb = np.full(7, -np.inf); ub = np.full(7, np.inf)
    lb[6], ub[6] = -0.0065, 0.0
    try:
        sol = lsq_linear(A * w[:, None], y * w, bounds=(lb, ub))
    except Exception:
        continue
    b = sol.x
    coefs.append(dict(station_id=sid, **{f"b{i}": v for i, v in enumerate(b)}))

    grid_T = np.repeat(RET, len(DUR))
    grid_D = np.tile(DUR, len(RET))
    pred = features(u_of(grid_T), np.log(grid_D)).dot(b)
    depth = np.exp(pred)
    fit = features(u_of(g.return_period.to_numpy(float)),
                   np.log(g.duration_h.to_numpy(float))).dot(b)
    rel = np.exp(fit) / g.depth_mm.to_numpy(float) - 1

    for T, D, v in zip(grid_T, grid_D, depth):
        rows.append(dict(station_id=sid, duration_h=D, return_period=T, depth_mm=float(v)))
    coefs[-1]["mean_abs_rel_resid"] = float(np.mean(np.abs(rel)))

out = pd.DataFrame(rows)

# enforce non-decreasing depth with duration (isotonic regression in log space)
def pava(y):
    vals, wts, ids = [], [], []
    for i, yi in enumerate(y):
        vals.append(yi); wts.append(1.0); ids.append([i])
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, i2 = vals.pop(), wts.pop(), ids.pop()
            v1, w1, i1 = vals.pop(), wts.pop(), ids.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2); ids.append(i1 + i2)
    res = np.zeros(len(y))
    for v, ii in zip(vals, ids):
        for i in ii:
            res[i] = v
    return res

adjusted = 0
for (sid, T), g in out.groupby(["station_id", "return_period"]):
    g = g.sort_values("duration_h")
    y = np.log(g.depth_mm.to_numpy(float))
    y2 = pava(y)
    if not np.allclose(y, y2):
        adjusted += 1
    out.loc[g.index, "depth_mm"] = np.exp(y2)
print(f"station-periods adjusted for monotonicity: {adjusted}")

out.to_parquet(OUT, index=False)
pd.DataFrame(coefs).to_csv(COEF, index=False)

print(f"stations fitted: {out.station_id.nunique()} | rows: {len(out)}")
piv = out.pivot_table(index=["station_id", "return_period"], columns="duration_h", values="depth_mm")
viol_d = (piv.diff(axis=1).iloc[:, 1:] < -1e-6).any(axis=1).sum()
pivT = out.pivot_table(index=["station_id", "duration_h"], columns="return_period", values="depth_mm")
viol_t = (pivT.diff(axis=1).iloc[:, 1:] < -1e-6).any(axis=1).sum()
print(f"monotonicity violations: with duration {int(viol_d)}, with return period {int(viol_t)}")
print("\nmean relative residual of the model against the at-site values: "
      f"{pd.DataFrame(coefs).mean_abs_rel_resid.mean()*100:.1f}%")
print("\n100-year model depths (mm):")
print(out[out.return_period == 100].groupby("duration_h").depth_mm.describe()[["mean", "50%", "max"]].round(1).to_string())
