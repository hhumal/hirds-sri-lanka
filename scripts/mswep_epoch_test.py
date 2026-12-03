"""Phase 3: are hourly shapes stable across 1979-1999, 2000-2015 and 2016-2024?"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "04_derived", "mswep_shapes.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "epoch_shape_test.csv")

df = pd.read_parquet(SRC)
print(f"rows: {len(df)}")

F = df[[f"f{h:02d}" for h in range(24)]].to_numpy("float32")
c = np.cumsum(np.pad(F, ((0, 0), (1, 0)), constant_values=0), axis=1)
max1 = F.max(axis=1)
max3 = (c[:, 3:] - c[:, :-3]).max(axis=1)
max6 = (c[:, 6:] - c[:, :-6]).max(axis=1)
wet_hours = (F > 0.01).sum(axis=1)
peak = F.argmax(axis=1)

df["max1"], df["max3"], df["max6"] = max1, max3, max6
df["wet_hours"] = wet_hours
df["peak_hour"] = peak
df["year"] = pd.to_datetime(df.date).dt.year
df["month"] = pd.to_datetime(df.date).dt.month

def epoch(y):
    if y <= 1999:
        return "1979-1999"
    if y <= 2015:
        return "2000-2015"
    return "2016-2024"

def season(m):
    if m in (3, 4):
        return "FIM"
    if m in (5, 6, 7, 8, 9):
        return "SWM"
    if m in (10, 11):
        return "SIM"
    return "NEM"

df["epoch"] = df.year.map(epoch)
df["season"] = df.month.map(season)

prof_cols = [f"f{h:02d}" for h in range(24)]
g = df.groupby(["season", "epoch"])
prof = g[prof_cols].mean()
met = g[["max1", "max3", "max6", "wet_hours"]].mean()
cnt = g.size().rename("days")
tab = met.join(prof).join(cnt).reset_index()
tab["mean_profile"] = tab[prof_cols].mean(axis=1)
tab.to_csv(OUT, index=False)

print("\n=== metrics by season and epoch ===")
show = tab[["season", "epoch", "days", "max1", "max3", "max6", "wet_hours"]]
print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n=== shape stability: max |profile difference| between epochs (share of daily total) ===")
for s in ["FIM", "SWM", "SIM", "NEM"]:
    sub = tab[tab.season == s].set_index("epoch")
    if len(sub) < 2:
        continue
    base = sub.loc["2016-2024", prof_cols].values if "2016-2024" in sub.index else None
    if base is None:
        continue
    for e in sub.index:
        if e == "2016-2024":
            continue
        d = np.abs(sub.loc[e, prof_cols].values - base).max()
        d1 = abs(sub.loc[e, "max1"] - sub.loc["2016-2024", "max1"])
        d6 = abs(sub.loc[e, "max6"] - sub.loc["2016-2024", "max6"])
        print(f"  {s:4} {e} vs 2016-2024: max profile diff {d:.4f} | max1 {d1:.4f} | max6 {d6:.4f}")
print(f"\nwritten: {OUT}")
