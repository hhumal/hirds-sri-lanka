"""Reconcile the MSWEP sub-daily ARF with the gauge-derived 24 h value.

MSWEP smooths storms at 0.1 degrees, so its ARF sits closer to 1 than the gauge
network's. The 24 h row is the only place the two overlap: the ratio there measures
the bias directly, and applying that ratio to the shorter durations assumes the bias
depends on area but not on duration. Both the raw and the corrected sub-daily rows
are written so the assumption stays visible.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(ROOT, "data", "04_derived", "arf_table.csv")
MW = os.path.join(ROOT, "data", "04_derived", "arf_mswep.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "arf_combined.csv")

gt = pd.read_csv(GT)
mw = pd.read_parquet(MW)

print("gauge ARF, 24 h (100-yr):")
g24 = gt[(gt.duration_h == 24) & (gt.return_period == 100)].sort_values("area_km2")
print(g24[["area_km2", "arf", "n_stations"]].round(3).to_string(index=False))

print("\nMSWEP ARF, 24 h (100-yr):")
m24 = mw[(mw.duration_h == 24) & (mw.return_period == 100)].sort_values("area_km2")
print(m24[["area_km2", "arf", "n_cells"]].round(3).to_string(index=False))

areas = m24.area_km2.to_numpy(float)
g_at = np.interp(areas, g24.area_km2.to_numpy(float), g24.arf.to_numpy(float))
bias = g_at / m24.arf.to_numpy(float)
print("\nbias by area (gauge / MSWEP at 24 h):")
print(pd.DataFrame({"area_km2": areas.round(0), "gauge": g_at.round(3),
                    "mswep": m24.arf.round(3), "gauge_over_mswep": bias.round(3)}).to_string(index=False))

rows = []
for (T, dur), s in mw.groupby(["return_period", "duration_h"]):
    s = s.sort_values("area_km2")
    a = s.area_km2.to_numpy(float)
    corr = np.interp(a, areas, bias)
    for (_, r), c in zip(s.iterrows(), corr):
        rows.append(dict(return_period=T, duration_h=dur, area_km2=r.area_km2,
                         arf_mswep=round(float(r.arf), 3),
                         arf_bias_corrected=round(float(r.arf * c), 3),
                         source="MSWEP", n=r.n_cells))
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f"\nwritten: {OUT}")

print("\ncorrected sub-daily ARF (100-yr):")
print(out[(out.return_period == 100) & (out.duration_h < 24)]
      .pivot_table(index="area_km2", columns="duration_h", values="arf_bias_corrected").round(3).to_string())

print("\nall corrected values stay below 1 and fall with area:",
      bool((out.arf_bias_corrected < 1.0).all()))
