"""Smoke-test the design-rainfall API and deployment.

    python -I scripts/smoke_api.py
    python -I scripts/smoke_api.py --base http://127.0.0.1:8888
    python -I scripts/smoke_api.py --base http://127.0.0.1:8765

Checks status codes, response shapes, a few golden values, image content and
basic latency. Exits nonzero on the first failed endpoint, after running all
checks.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

DEFAULT_BASE = "https://hirds-sri-lanka.netlify.app"
DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]


class CheckError(AssertionError):
    pass


def request(url, timeout, headers=None):
    req = urllib.request.Request(
        url, headers={"User-Agent": "hirds-smoke/1.0", **(headers or {})})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            body = res.read()
            return res.status, res.headers.get("Content-Type", ""), body, \
                time.perf_counter() - start
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read(), \
            time.perf_counter() - start


def expect(cond, msg):
    if not cond:
        raise CheckError(msg)


def approx(actual, wanted, tol, label):
    expect(isinstance(actual, (int, float)),
           f"{label}: expected a number, got {type(actual).__name__}")
    expect(abs(actual - wanted) <= tol,
           f"{label}: {actual} not within {tol} of {wanted}")


def json_get(base, path, timeout, status=200):
    code, ctype, body, elapsed = request(base + path, timeout)
    expect(code == status, f"{path}: HTTP {code}, wanted {status}")
    expect("json" in ctype.lower(), f"{path}: content type {ctype!r}")
    try:
        return json.loads(body), elapsed
    except json.JSONDecodeError as err:
        raise CheckError(f"{path}: invalid JSON: {err}") from err


def image_get(base, path, timeout):
    code, ctype, body, elapsed = request(base + path, timeout)
    expect(code == 200, f"{path}: HTTP {code}")
    expect(ctype.lower().startswith("image/"),
           f"{path}: content type {ctype!r}")
    expect(len(body) > 5_000, f"{path}: image only {len(body)} bytes")
    is_png = body.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = body[:4] == b"RIFF" and body[8:12] == b"WEBP"
    expect(is_png or is_webp, f"{path}: not a PNG or WebP image")
    return elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE,
                    help="site root (default: production)")
    ap.add_argument("--timeout", type=float, default=20.0,
                    help="seconds per request (default: 20)")
    ap.add_argument("--max-seconds", type=float, default=15.0,
                    help="warn if an endpoint takes longer than this")
    args = ap.parse_args()
    base = args.base.rstrip("/")
    failures = 0
    slow = []

    def run(name, fn):
        nonlocal failures
        try:
            elapsed = fn()
            if elapsed is not None and elapsed > args.max_seconds:
                slow.append((name, elapsed))
            print(f"PASS  {name}  ({elapsed:.2f}s)" if elapsed is not None
                  else f"PASS  {name}")
        except Exception as err:  # noqa: BLE001 - report any smoke failure
            failures += 1
            print(f"FAIL  {name}: {err}")

    def page():
        code, ctype, body, elapsed = request(base + "/", args.timeout)
        expect(code == 200, f"HTTP {code}")
        expect("html" in ctype.lower(), f"content type {ctype!r}")
        text = body.decode("utf-8", "replace")
        expect("Sri Lanka design rainfall" in text, "title text missing")
        expect("/api/query" in text, "query client missing")
        return elapsed

    def stations():
        data, elapsed = json_get(base, "/api/stations", args.timeout)
        feats = data.get("features", [])
        expect(len(feats) == 241, f"expected 241 stations, got {len(feats)}")
        props = feats[0].get("properties", {})
        for key in ("id", "name", "suitability"):
            expect(key in props, f"station property {key!r} missing")
        return elapsed

    def districts():
        data, elapsed = json_get(base, "/api/districts", args.timeout)
        feats = data.get("features", [])
        expect(len(feats) == 25, f"expected 25 districts, got {len(feats)}")
        expect("geometry" in feats[0], "district geometry missing")
        return elapsed

    def boundary():
        data, elapsed = json_get(base, "/api/boundary", args.timeout)
        expect(len(data.get("features", [])) >= 1, "no boundary features")
        return elapsed

    def climate():
        data, elapsed = json_get(base, "/api/climate", args.timeout)
        combos = data.get("combos", [])
        expect(len(combos) == 4, f"expected 4 climate combos, got {len(combos)}")
        expect(data.get("durations_h") == [24, 48, 72, 96, 120],
               "unexpected climate durations")
        return elapsed

    def query_colombo():
        data, elapsed = json_get(
            base, "/api/query?lon=79.87&lat=6.90", args.timeout)
        expect(data.get("durations") == DUR, "duration list changed")
        expect(data.get("returns") == RET, "return-period list changed")
        depth = data.get("depth", [])
        lower = data.get("lower", [])
        upper = data.get("upper", [])
        expect(len(depth) == 10 and all(len(r) == 8 for r in depth),
               "depth is not 10x8")
        expect(len(lower) == 10 and len(upper) == 10, "band arrays missing")
        approx(data.get("elev_m"), 9.4, 0.2, "Colombo elevation")
        approx(depth[3][4], 203.8, 0.05, "Colombo 6 h / 25 yr depth")
        approx(lower[3][4], 158.0, 0.15, "Colombo 6 h / 25 yr lower")
        approx(upper[3][4], 249.0, 0.15, "Colombo 6 h / 25 yr upper")
        approx(depth[0][0], 57.4, 0.2, "Colombo 1 h / 2 yr depth")
        cell = data.get("cell", {})
        expect((cell.get("x"), cell.get("y")) == (400500, 488500),
               f"unexpected Colombo cell {cell}")
        return elapsed

    def query_area_climate():
        path = ("/api/query?lon=80.6&lat=7.2&area=100"
                "&scenario=ssp245&epoch=2041-2060")
        data, elapsed = json_get(base, path, args.timeout)
        expect(data.get("area_km2") == 100, "area not echoed")
        expect(data.get("climate") == {
            "scenario": "ssp245", "epoch": "2041-2060",
        }, "climate echo wrong")
        approx(data["depth"][5][4], 182.3, 0.05,
               "area/climate 24 h / 25 yr depth")
        approx(data["arf"][5][4], 0.9021, 0.0002, "ARF at 24 h / 100 km²")
        approx(data["climate_factor"][5][4], 1.1628, 0.0002,
               "SSP2-4.5 mid-century factor")
        expect(len(data["arf"]) == 10 and len(data["climate_factor"]) == 10,
               "area/climate matrices missing")
        return elapsed

    def query_outside():
        code, ctype, body, elapsed = request(
            base + "/api/query?lon=80&lat=5", args.timeout)
        expect(code == 400, f"expected 400, got {code}")
        expect("json" in ctype.lower(), f"content type {ctype!r}")
        data = json.loads(body)
        expect("outside Sri Lanka" in data.get("error", ""),
               f"unexpected error {data.get('error')!r}")
        return elapsed

    def surface_depth():
        data, elapsed = json_get(
            base, "/api/surface?duration=6&T=25", args.timeout)
        expect(data.get("duration_h") == 6, "surface duration not echoed")
        expect(data.get("return_period") == 25, "surface return not echoed")
        for key in ("png", "bounds", "vmin", "vmax", "colors"):
            expect(key in data, f"surface field {key!r} missing")
        img_elapsed = image_get(base, data["png"], args.timeout)
        return elapsed + img_elapsed

    def surface_climate():
        path = ("/api/surface?duration=24&T=25"
                "&scenario=ssp245&epoch=2041-2060")
        data, elapsed = json_get(base, path, args.timeout)
        expect(data.get("scenario") == "ssp245", "scenario not echoed")
        expect(data.get("epoch") == "2041-2060", "epoch not echoed")
        approx(data.get("factor"), 1.1628, 0.0002, "surface climate factor")
        return elapsed

    def annual():
        data, elapsed = json_get(base, "/api/annual", args.timeout)
        expect(data.get("kind") == "annual", "annual kind missing")
        expect(data.get("units") == "mm/year", "annual units wrong")
        expect("png" in data, "annual image path missing")
        img_elapsed = image_get(base, data["png"], args.timeout)
        return elapsed + img_elapsed

    def arf():
        data, elapsed = json_get(
            base, "/api/arf?duration=6&T=25", args.timeout)
        expect(data.get("duration_h") == 6, "ARF duration not echoed")
        expect(data.get("return_period") == 25, "ARF return not echoed")
        points = data.get("points", [])
        expect(len(points) >= 3, f"only {len(points)} ARF points")
        expect(all("area_km2" in p and "factor" in p for p in points),
               "ARF point fields missing")
        return elapsed

    def patterns():
        meta, elapsed = json_get(base, "/api/patterns", args.timeout)
        expect(set(meta.get("seasons", [])) == {"FIM", "SWM", "SIM", "NEM"},
               "pattern seasons changed")
        data, elapsed2 = json_get(
            base, "/api/patterns?season=SWM&duration=24&pattern=0",
            args.timeout)
        expect(len(data.get("hours", [])) == 24, "pattern hours length wrong")
        frac = data.get("fraction", [])
        expect(len(frac) == 24, "pattern fractions length wrong")
        approx(sum(frac), 1.0, 0.001, "pattern fraction sum")
        approx(data["cum_pct"][-1], 100.0, 0.01, "pattern cumulative end")
        return elapsed + elapsed2

    run("page", page)
    run("stations", stations)
    run("districts", districts)
    run("boundary", boundary)
    run("climate metadata", climate)
    run("query: Colombo", query_colombo)
    run("query: area + climate", query_area_climate)
    run("query: outside Sri Lanka", query_outside)
    run("surface: 6 h / 25 yr", surface_depth)
    run("surface: climate", surface_climate)
    run("annual rainfall", annual)
    run("ARF curve", arf)
    run("temporal patterns", patterns)

    if slow:
        print("\nSlow endpoints:")
        for name, elapsed in slow:
            print(f"  {name}: {elapsed:.2f}s")
    print(f"\n{13 - failures}/13 checks passed against {base}")
    if failures:
        print("Smoke test failed.")
        return 1
    print("Smoke test passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
