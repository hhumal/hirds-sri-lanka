"""Build the static Netlify bundle from the derived data.

Writes dist/ (website assets) and leaves the data out of git. Run after the
analysis pipeline and before `netlify deploy`.
"""
import io
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "platform"))
import server  # noqa: E402

OUT = os.path.join(ROOT, "dist")
DATA = os.path.join(OUT, "data")
GRID_DIR = os.path.join(DATA, "grid")
SURF_DIR = os.path.join(OUT, "surfaces")
CHUNK_RECORDS = 2048


def write_json(name, obj):
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, separators=(",", ":"), allow_nan=False)


def save_webp(png_bytes, name):
    from PIL import Image
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    path = os.path.join(SURF_DIR, name)
    im.save(path, "WEBP", quality=88, method=6)
    return "/surfaces/" + name


def build_surfaces():
    combos = server.climate_meta()["combos"]
    metas = {}
    cache = server._s.setdefault("surf", {})

    def save(d, T, scenario, epoch, name):
        png, meta = server.surface(d, T, scenario, epoch)
        meta = dict(meta)
        meta["png"] = save_webp(png, name)
        cache.pop((d, T, scenario, epoch), None)
        return meta

    for d in server.DUR:
        for T in server.RET:
            name = f"d{d}_t{T}.webp"
            metas[f"{d}|{T}||"] = save(d, T, None, None, name)

    for combo in combos:
        scenario, epoch = combo["scenario"], combo["epoch"]
        for d in server.CLIMATE_DURS:
            for T in server.RET:
                name = f"d{d}_t{T}_{scenario}_{epoch}.webp"
                metas[f"{d}|{T}|{scenario}|{epoch}"] = save(
                    d, T, scenario, epoch, name)
        for d in server.DUR:
            if d in server.CLIMATE_DURS:
                continue
            for T in server.RET:
                meta = dict(metas[f"{d}|{T}||"])
                meta["scenario"] = scenario
                meta["epoch"] = epoch
                meta["factor"] = 1.0
                metas[f"{d}|{T}|{scenario}|{epoch}"] = meta

    png, meta = server.annual_surface()
    meta = dict(meta)
    meta["png"] = save_webp(png, "annual.webp")
    metas["annual"] = meta
    write_json("annual.json", meta)
    write_json("surface_meta.json", metas)


def build_grid():
    state = server.state()
    g = state["grid"]
    res = server.RES
    xmin = float(g.x.min() - res / 2)
    ymax = float(g.y.max() + res / 2)
    nx = int(round((g.x.max() + res / 2 - xmin) / res))
    ny = int(round((ymax - (g.y.min() - res / 2)) / res))
    nrec = len(g)

    cols = [f"d{d}h_T{T}" for d in server.DUR for T in server.RET]
    depth = g[cols].to_numpy("float32")
    rows = ((ymax - g.y.to_numpy()) / res).astype(int)
    cols_idx = ((g.x.to_numpy() - xmin) / res).astype(int)
    if rows.min() < 0 or rows.max() >= ny or cols_idx.min() < 0 or cols_idx.max() >= nx:
        raise RuntimeError("grid cell outside the compiled index")

    index = np.full(nx * ny, -1, dtype="<i4")
    index[rows * nx + cols_idx] = np.arange(nrec, dtype="<i4")

    unc = state["unc"]
    lo = unc.lower_ratio.values[:, :, rows, cols_idx]
    up = unc.upper_ratio.values[:, :, rows, cols_idx]
    lo = lo.reshape(len(server.DUR) * len(server.RET), nrec).T
    up = up.reshape(len(server.DUR) * len(server.RET), nrec).T

    dep_f = depth.astype("<f4")
    lo_q = np.rint(lo * 25000.0).clip(0, 65535).astype("<u2")
    up_q = np.rint(up * 25000.0).clip(0, 65535).astype("<u2")
    elev = g.elev.to_numpy("float32")
    records = np.concatenate(
        [np.ascontiguousarray(dep_f).view("u1").reshape(nrec, -1),
         np.ascontiguousarray(lo_q).view("u1").reshape(nrec, -1),
         np.ascontiguousarray(up_q).view("u1").reshape(nrec, -1),
         np.ascontiguousarray(elev).view("u1").reshape(nrec, 4)], axis=1)

    os.makedirs(GRID_DIR, exist_ok=True)
    index.tofile(os.path.join(GRID_DIR, "index.bin"))
    for n, start in enumerate(range(0, nrec, CHUNK_RECORDS)):
        records[start:start + CHUNK_RECORDS].tofile(
            os.path.join(GRID_DIR, f"chunk_{n:02d}.bin"))

    write_json("grid_meta.json", {
        "xmin": xmin, "ymax": ymax, "res": res, "nx": nx, "ny": ny,
        "nrec": nrec, "chunk_records": CHUNK_RECORDS,
        "record_bytes": int(records.shape[1]),
        "ratio_scale": 25000.0,
        "elev_offset": 640,
        "durations": server.DUR, "returns": server.RET,
    })
    print(f"grid: {nrec} cells, {records.shape[1]} B/record, "
          f"{(records.nbytes + index.nbytes) / 1e6:.1f} MB")


def build_json():
    st = server.stations_json()
    write_json("stations.json", st)
    write_json("districts.json", server.districts())
    write_json("boundary.json", server.boundary_json())
    server.climate_table()
    clim = server.climate_meta()
    factors = {}
    for (d, T, s, e), (cf, lo, up) in server._s["clim_bounds"].items():
        factors[f"{d}|{T}|{s}|{e}"] = [cf, lo, up]
    write_json("climate.json", {**clim, "factors": factors})

    arf = server.state()["arf"]
    curves = {}
    for d in server.DUR:
        for T in server.RET:
            curves[f"{d}|{T}"] = server.arf_curve(d, T)
    write_json("arf.json", {
        "curves": curves,
        "rows": json.loads(arf.to_json(orient="records")),
        "durations": sorted(int(v) for v in arf.duration_h.unique()),
        "returns": sorted(int(v) for v in arf.return_period.unique()),
    })

    write_json("patterns.json", json.loads(
        server.pattern_table().to_json(orient="records")))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-surfaces", action="store_true",
                    help="reuse the existing surface images")
    args = ap.parse_args()

    if os.path.isdir(OUT) and not args.skip_surfaces:
        shutil.rmtree(OUT)
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(GRID_DIR, exist_ok=True)
    os.makedirs(SURF_DIR, exist_ok=True)

    if not args.skip_surfaces:
        shutil.copy2(os.path.join(ROOT, "platform", "static", "index.html"),
                     os.path.join(OUT, "index.html"))
    build_json()
    build_grid()
    if not args.skip_surfaces:
        build_surfaces()

    total = sum(os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk(OUT) for f in fs)
    files = sum(len(fs) for _, _, fs in os.walk(OUT))
    print(f"dist: {files} files, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
