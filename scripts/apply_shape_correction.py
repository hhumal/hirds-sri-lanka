"""Apply the fitted per-season sharpening transform to the MSWEP shape library."""
import os, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "04_derived", "mswep_shapes.parquet")
PARAMS = os.path.join(ROOT, "data", "04_derived", "shape_correction.json")
OUT = os.path.join(ROOT, "data", "04_derived", "mswep_shapes_corrected.parquet")

FCOLS = [f"f{h:02d}" for h in range(24)]

def season(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

def transform(F, tau, gamma):
    G = np.maximum(F - tau, 0.0) ** gamma
    s = G.sum(axis=1, keepdims=True)
    out = np.divide(G, s, out=np.zeros_like(G), where=s > 0)
    # if the threshold removed everything, keep the original profile
    dead = s[:, 0] <= 0
    if dead.any():
        raw = F[dead]
        sm = raw.sum(axis=1, keepdims=True)
        out[dead] = np.divide(raw, sm, out=np.zeros_like(raw), where=sm > 0)
    return out.astype("float32")

df = pd.read_parquet(SRC)
params = json.load(open(PARAMS))
df["season"] = pd.to_datetime(df.date).dt.month.map(season)

for sea, p in params.items():
    m = df.season == sea
    F = df.loc[m, FCOLS].to_numpy("float32")
    df.loc[m, FCOLS] = transform(F, p["tau"], p["gamma"])
    print(f"{sea}: {int(m.sum())} rows, tau={p['tau']}, gamma={p['gamma']}")

df = df.drop(columns=["season"])
df.to_parquet(OUT, index=False)

F = df[FCOLS].to_numpy("float32")
c = np.cumsum(np.pad(F, ((0, 0), (1, 0)), constant_values=0), axis=1)
print("\nafter correction, all seasons:")
print(f"  mean wettest hour: {F.max(axis=1).mean():.3f}")
print(f"  mean wettest 3h  : {(c[:,3:]-c[:,:-3]).max(axis=1).mean():.3f}")
print(f"  mean wettest 6h  : {(c[:,6:]-c[:,:-6]).max(axis=1).mean():.3f}")
print(f"  mean wet hours   : {(F>0.01).sum(axis=1).mean():.3f}")
print(f"\nwritten: {OUT}")
