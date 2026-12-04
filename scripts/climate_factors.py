"""Climate-change factors for 24 h - 5 d design rainfall.

Method: direct 20-year window delta. For each NEX-GDDP-CMIP6 model, annual maxima
are taken at 1-5 day durations; a GEV is fitted by L-moments to the 1995-2014
baseline and to each future window; the T-year quantile ratio is the factor.
Ensemble spread is the 5th-95th percentile across models. Daily NEX-GDDP data
cannot support sub-daily factors, so 1-12 h is deliberately excluded.

Caveats: 20-year windows give noisy 250-year quantiles (extrapolation); the
0.25 deg NEX-GDDP grid is coarser than the 1 km DDF surface; the method assumes
the model's daily change applies to the DDF surface multiplicatively.
"""
import datetime
import json
import os

import numpy as np
import pandas as pd
from netCDF4 import num2date
from scipy.special import gamma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "06_external", "climate_projections", "nexgddp")
OUT = os.path.join(ROOT, "data", "04_derived")

MODELS = ["ACCESS-CM2", "CanESM5", "EC-Earth3", "GFDL-ESM4",
          "MIROC6", "MPI-ESM1-2-HR", "IPSL-CM6A-LR"]
SCENARIOS = ["ssp245", "ssp585"]
EPOCHS = {"2041-2060": (2041, 2060), "2081-2100": (2081, 2100)}
BASE = (1995, 2014)
DURATIONS = [1, 2, 3, 4, 5]
RETURN = [2, 5, 10, 20, 25, 50, 100, 250]


def lm12(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    b0 = x.mean()
    b1 = np.sum((np.arange(1, n + 1) - 1) / (n - 1) * x) / n
    return b0, 2 * b1 - b0


def fit_fixed(x, k):
    """GEV location/scale with shape fixed to a regional estimate."""
    l1, l2 = lm12(x)
    if l2 <= 0:
        return None
    if abs(k) < 1e-6:
        alpha = l2 / np.log(2)
        return l1 - np.euler_gamma * alpha, alpha, 0.0
    alpha = l2 * k / ((1 - 2 ** (-k)) * gamma(1 + k))
    xi = l1 - alpha / k * (1 - gamma(1 + k))
    return xi, alpha, k


def fit_lmom(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    b0 = x.mean()
    b1 = np.sum((np.arange(1, n + 1) - 1) / (n - 1) * x) / n
    b2 = np.sum((np.arange(1, n + 1) - 1) * (np.arange(1, n + 1) - 2)
                / ((n - 1) * (n - 2)) * x) / n
    l1, l2 = b0, 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    if l2 <= 0:
        return None
    c = 2 / (3 + l3 / l2) - np.log(2) / np.log(3)
    k = 7.8590 * c + 2.9554 * c * c
    k = max(min(k, 0.9), -0.9)
    alpha = l2 * k / ((1 - 2 ** (-k)) * gamma(1 + k))
    xi = l1 - alpha / k * (1 - gamma(1 + k))
    return xi, alpha, k


def qgev(p, xi, alpha, k):
    y = -np.log(p)
    if abs(k) < 1e-6:
        return xi - alpha * np.log(y)
    return xi + alpha / k * (1 - y ** k)


def annual_maxima(pr, days, units, y0, y1):
    dates = num2date(np.asarray(days, int), units, only_use_cftime_datetimes=False)
    years = np.array([d.year for d in dates])
    m = (years >= y0) & (years <= y1)
    pr = pr[m]
    years = years[m]
    out = {}
    for dur in DURATIONS:
        rows = []
        for y in sorted(set(years)):
            block = pr[years == y]
            if len(block) < dur:
                continue
            c = np.cumsum(np.vstack([np.zeros((1, block.shape[1])), block]), axis=0)
            roll = c[dur:] - c[:-dur]
            with np.errstate(all="ignore"):
                rows.append(np.nanmax(roll, axis=0))
        out[dur] = np.asarray(rows)
    return out


def window_factors(base_max, fut_max):
    ncells = base_max[DURATIONS[0]].shape[1]
    fac = np.full((len(RETURN), len(DURATIONS), ncells), np.nan)
    for di, dur in enumerate(DURATIONS):
        for ci in range(ncells):
            b = base_max[dur][:, ci]
            f = fut_max[dur][:, ci]
            if not (np.isfinite(b).all() and np.isfinite(f).all()):
                continue
            pb, pf = fit_lmom(b), fit_lmom(f)
            if pb is None or pf is None:
                continue
            for ti, T in enumerate(RETURN):
                p = 1 - 1 / T
                qb = qgev(p, *pb)
                if qb > 0:
                    fac[ti, di, ci] = qgev(p, *pf) / qb
    return fac


def pooled_arrays(base, fut, dur):
    idx = np.nanmean(base[dur], axis=0)
    valid = np.isfinite(idx) & (idx > 0)
    if valid.sum() < 10:
        return None, None
    bn = (base[dur][:, valid] / idx[valid]).ravel()
    fn = (fut[dur][:, valid] / idx[valid]).ravel()
    return bn[np.isfinite(bn)], fn[np.isfinite(fn)]


def pooled_shape(base):
    out = {}
    for dur in DURATIONS:
        bn, _ = pooled_arrays(base, base, dur)
        p = fit_lmom(bn) if bn is not None and len(bn) > 20 else None
        out[dur] = p[2] if p else np.nan
    return out


def window_factors(base_max, fut_max, shapes):
    ncells = base_max[DURATIONS[0]].shape[1]
    fac = np.full((len(RETURN), len(DURATIONS), ncells), np.nan)
    for di, dur in enumerate(DURATIONS):
        k = shapes[dur]
        for ci in range(ncells):
            b = base_max[dur][:, ci]
            f = fut_max[dur][:, ci]
            if not (np.isfinite(b).all() and np.isfinite(f).all()):
                continue
            if np.isfinite(k):
                pb, pf = fit_fixed(b, k), fit_fixed(f, k)
            else:
                pb, pf = fit_lmom(b), fit_lmom(f)
            if pb is None or pf is None:
                continue
            for ti, T in enumerate(RETURN):
                p = 1 - 1 / T
                qb = qgev(p, *pb)
                if qb > 0:
                    fac[ti, di, ci] = qgev(p, *pf) / qb
    return fac


def regional_factor(base_max, fut_max, shapes):
    """Pooled index-flood GEV ratio: stable national factor per model."""
    out = np.full((len(RETURN), len(DURATIONS)), np.nan)
    for di, dur in enumerate(DURATIONS):
        bn, fn = pooled_arrays(base_max, fut_max, dur)
        if bn is None:
            continue
        k = shapes[dur]
        pb = fit_fixed(bn, k) if np.isfinite(k) else fit_lmom(bn)
        pf = fit_fixed(fn, k) if np.isfinite(k) else fit_lmom(fn)
        if pb is None or pf is None:
            continue
        for ti, T in enumerate(RETURN):
            p = 1 - 1 / T
            qb = qgev(p, *pb)
            if qb > 0:
                out[ti, di] = qgev(p, *pf) / qb
    return out


def load(model, scenario):
    z = np.load(os.path.join(SRC, f"{model}_{scenario}.npz"))
    return z["pr"], z["days"], str(z["units"]), z["lat"], z["lon"]


def main():
    lat = lon = None
    land = None
    ensemble = {}  # (scenario, epoch) -> [models, T, D, cells]
    national = {}  # (scenario, epoch) -> [models, T, D]
    used = []
    for model in MODELS:
        try:
            pr_h, day_h, unit_h, lat, lon = load(model, "historical")
        except FileNotFoundError:
            print(f"missing historical {model}; skipped")
            continue
        base = annual_maxima(pr_h, day_h, unit_h, *BASE)
        shapes = pooled_shape(base)
        used.append(model)
        for scen in SCENARIOS:
            try:
                pr_s, day_s, unit_s, _, _ = load(model, scen)
            except FileNotFoundError:
                continue
            for epoch, (y0, y1) in EPOCHS.items():
                fut = annual_maxima(pr_s, day_s, unit_s, y0, y1)
                fac = window_factors(base, fut, shapes)
                ensemble.setdefault((scen, epoch), []).append(fac)
                national.setdefault((scen, epoch), []).append(
                    regional_factor(base, fut, shapes))
        print(f"fitted {model}")

    if not used:
        raise SystemExit("no model files found")

    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    lat_flat, lon_flat = lat2.ravel(), lon2.ravel()
    rows, grid = [], []
    summary = {}
    for (scen, epoch), mats in ensemble.items():
        arr = np.stack(mats)                 # models x T x D x cells
        nat = np.stack(national[(scen, epoch)])  # models x T x D
        med = np.nanmedian(arr, axis=0)
        lo = np.nanpercentile(arr, 5, axis=0)
        hi = np.nanpercentile(arr, 95, axis=0)
        nat_med = np.nanmedian(nat, axis=0)
        nat_lo = np.nanpercentile(nat, 5, axis=0)
        nat_hi = np.nanpercentile(nat, 95, axis=0)
        for ti, T in enumerate(RETURN):
            for di, dur in enumerate(DURATIONS):
                rows.append(dict(duration_h=dur * 24, return_period=T,
                                 scenario=scen, epoch=epoch,
                                 factor=round(float(nat_med[ti, di]), 4),
                                 lower=round(float(nat_lo[ti, di]), 4),
                                 upper=round(float(nat_hi[ti, di]), 4),
                                 n_models=len(mats)))
                for ci in range(med.shape[2]):
                    if not np.isfinite(med[ti, di, ci]):
                        continue
                    grid.append(dict(lat=round(float(lat_flat[ci]), 4),
                                     lon=round(float(lon_flat[ci]), 4),
                                     duration_h=dur * 24, return_period=T,
                                     scenario=scen, epoch=epoch,
                                     factor=round(float(med[ti, di, ci]), 4),
                                     lower=round(float(lo[ti, di, ci]), 4),
                                     upper=round(float(hi[ti, di, ci]), 4)))
        summary[f"{scen} {epoch}"] = {
            "24h_100": round(float(nat_med[RETURN.index(100), DURATIONS.index(1)]), 3),
            "120h_100": round(float(nat_med[RETURN.index(100), DURATIONS.index(5)]), 3),
        }

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "climate_factors.csv"), index=False)
    pd.DataFrame(grid).to_parquet(os.path.join(OUT, "climate_factors_grid.parquet"),
                                  index=False)
    meta = dict(method="20-year window GEV delta, L-moments",
                source="NEX-GDDP-CMIP6 v2.0 daily pr",
                models=used, scenarios=SCENARIOS,
                epochs=list(EPOCHS), baseline="1995-2014",
                durations_h=[d * 24 for d in DURATIONS],
                return_periods=RETURN, summary=summary,
                caveats=["24 h - 5 d only; no sub-daily climate factors",
                         "20-year windows; 250-year factors are extrapolation",
                         "0.25 deg NEX-GDDP grid coarser than 1 km DDF surface",
                         "multiplicative application assumed"])
    with open(os.path.join(OUT, "climate_factors_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(df[df.return_period == 100].to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
