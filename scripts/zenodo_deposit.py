"""Create a Zenodo draft deposition for the code release and upload the archive.

The deposition is left as a draft: publishing requires a licence choice and is not
reversible, so it stays for the author to review and publish in the web interface.

The token is read from a file and never printed or written anywhere else.
"""
import os
import sys
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN_FILE = os.path.join(ROOT, "zenodo personal access token.txt")
ARCHIVE = os.path.join(ROOT, "release", "hirds-srilanka-v1.0.0.zip")
API = "https://zenodo.org/api"

DESCRIPTION = (
    "<p>Analysis pipeline for a national depth-duration-frequency (DDF) product for "
    "Sri Lanka, built from 316 daily rain gauges, a calibrated MSWEP V3.16 hourly shape "
    "library and 37 hourly telemetry gauges.</p>"
    "<p>Sub-daily design depths are produced by disaggregating gauge daily totals with the "
    "shape library rather than by interpolation, so magnitudes remain observed. Frequency "
    "analysis uses L-moments with regions of influence selected by Mahalanobis similarity "
    "in (L-CV, L-skew), at-site and regional blending weighted by record length and a "
    "three-element gauge quality score, and a seven-parameter DDF model per station. "
    "Surfaces are interpolated to a 1 km grid and made monotone in duration by isotonic "
    "pooling. Uncertainty is estimated by bootstrapping the full estimation chain. The "
    "pipeline also produces areal reduction factors and seasonal temporal patterns.</p>"
    "<p>The code reproduces every figure and table of the accompanying manuscript from the "
    "derived data, in dependency order; the README lists the stages.</p>"
    "<p>The daily gauge records are owned by the Department of Meteorology, the Irrigation "
    "Department and the National Building Research Institute and are not included. MSWEP "
    "V3.16 is used under CC BY-NC 4.0.</p>"
)

META = {
    "metadata": {
        "title": "Sri Lanka design-rainfall platform: analysis pipeline",
        "upload_type": "software",
        "description": DESCRIPTION,
        "version": "1.0.0",
        "language": "eng",
        "access_right": "open",
        "keywords": ["design rainfall", "intensity-duration-frequency", "L-moments",
                     "regional frequency analysis", "rainfall disaggregation", "Sri Lanka"],
        "creators": [
            {"name": "Manjitha, Umal",
             "affiliation": "Department of Civil Engineering, University of Moratuwa, "
                            "Moratuwa 10400, Sri Lanka"},
            {"name": "Chamika, Thushan",
             "affiliation": "Department of Civil Engineering, University of Moratuwa; "
                            "UNESCO Madanjeet Singh Centre for South Asia Water Management, "
                            "University of Moratuwa, Moratuwa 10400, Sri Lanka"},
            {"name": "Senarathna, Wenusha",
             "affiliation": "Department of Civil Engineering, University of Moratuwa; "
                            "UNESCO Madanjeet Singh Centre for South Asia Water Management, "
                            "University of Moratuwa, Moratuwa 10400, Sri Lanka"},
        ],
    }
}

def main():
    token = open(TOKEN_FILE, encoding="utf-8").read().strip()
    h = {"Authorization": f"Bearer {token}"}
    r = requests.post(f"{API}/deposit/depositions", json=META, headers=h, timeout=60)
    if r.status_code not in (200, 201):
        print("create failed:", r.status_code, r.text[:400]); sys.exit(1)
    dep = r.json()
    dep_id = dep["id"]
    print(f"draft created: id {dep_id}")
    print("  edit page:", dep["links"]["html"])

    bucket = dep["links"].get("bucket")
    name = os.path.basename(ARCHIVE)
    if bucket:
        with open(ARCHIVE, "rb") as f:
            up = requests.put(f"{bucket}/{name}", data=f, headers=h, timeout=300)
        ok = up.status_code in (200, 201)
        detail = up.status_code
    else:
        with open(ARCHIVE, "rb") as f:
            up = requests.post(dep["links"]["files"], headers=h,
                               data={"name": name}, files={"file": f}, timeout=300)
        ok = up.status_code in (200, 201)
        detail = up.status_code
    print(f"  upload {name}: {'ok' if ok else 'FAILED'} ({detail})")
    if not ok:
        print(up.text[:400]); sys.exit(1)

    chk = requests.get(f"{API}/deposit/depositions/{dep_id}", headers=h, timeout=60).json()
    print("  files on record:", [f.get("filename") for f in chk.get("files", [])])
    print("  state:", chk.get("state"), "| submitted:", chk.get("submitted"))
    print(f"\nreview and publish at: {dep['links']['html']}")

if __name__ == "__main__":
    main()
