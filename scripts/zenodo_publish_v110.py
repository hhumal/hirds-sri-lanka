"""Publish v1.1.0 of the Zenodo code record.

    python -I scripts/zenodo_publish_v110.py            # create/update draft
    python -I scripts/zenodo_publish_v110.py --publish  # publish it

The token is read from ZENODO_TOKEN or "zenodo personal access token.txt" in
the project root and is never printed. The archive is
release/hirds-srilanka-v1.1.0.zip.
"""
import argparse
import datetime
import os
import sys

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN_FILE = os.path.join(ROOT, "zenodo personal access token.txt")
ARCHIVE = os.path.join(ROOT, "release", "hirds-srilanka-v1.1.0.zip")
API = "https://zenodo.org/api"
RECORD = 24680162
VERSION = "1.1.0"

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
    "pipeline also produces areal reduction factors, seasonal temporal patterns and CMIP6 "
    "climate-change factors for 24 h - 5 d under SSP2-4.5 and SSP5-8.5.</p>"
    "<p>This release also includes the static web platform (Netlify deployment, API "
    "functions and smoke tests) that serves the 1 km design depths, annual rainfall, ARF "
    "and temporal patterns.</p>"
    "<p>The code reproduces every figure and table of the analysis from the derived data, "
    "in dependency order; the README lists the stages.</p>"
    "<p>The daily gauge records are owned by the Department of Meteorology, the Irrigation "
    "Department and the National Building Research Institute and are not included. MSWEP "
    "V3.16 is used under CC BY-NC 4.0.</p>"
)

KEYWORDS = [
    "design rainfall", "intensity-duration-frequency", "L-moments",
    "regional frequency analysis", "rainfall disaggregation", "climate change",
    "Sri Lanka",
]


def token():
    value = os.environ.get("ZENODO_TOKEN", "").strip()
    if value:
        return value
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, encoding="utf-8") as fh:
            value = fh.read().strip()
        if value:
            return value
    sys.exit(
        "Zenodo token missing. Set ZENODO_TOKEN or create "
        f"{TOKEN_FILE!r} with a deposit:write token.")


def fail(message, response=None):
    print(message, file=sys.stderr)
    if response is not None:
        print(response.text[:600], file=sys.stderr)
    sys.exit(1)


def publish_draft(draft_id, headers, publish):
    check = requests.get(
        f"{API}/deposit/depositions/{draft_id}", headers=headers, timeout=60)
    if check.status_code != 200:
        fail("could not read the draft", check)
    check = check.json()
    print("files:", [f.get("filename") for f in check.get("files", [])])
    print("version:", check["metadata"].get("version"))
    print("state:", check.get("state"), "submitted:", check.get("submitted"))
    if not publish:
        print("draft is ready; rerun with --publish to publish")
        print("edit page:", check["links"].get("html"))
        return
    publish = requests.post(
        f"{API}/deposit/depositions/{draft_id}/actions/publish",
        headers=headers, timeout=120)
    if publish.status_code not in (200, 201, 202):
        fail("publish failed", publish)
    result = publish.json()
    print("version DOI:", result.get("doi"))
    print("concept DOI:", result.get("conceptdoi"))
    print("record:", result["links"].get("html") or result["links"].get("self_html"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true",
                    help="publish the draft (irreversible)")
    ap.add_argument("--record", type=int, default=RECORD,
                    help="current published record id")
    ap.add_argument("--draft-id", type=int,
                    help="publish an existing draft instead of creating a version")
    args = ap.parse_args()

    if not os.path.exists(ARCHIVE):
        fail(f"archive missing: {ARCHIVE}")
    headers = {"Authorization": f"Bearer {token()}"}

    if args.draft_id:
        publish_draft(args.draft_id, headers, args.publish)
        return

    created = requests.post(
        f"{API}/deposit/depositions/{args.record}/actions/newversion",
        headers=headers, timeout=60)
    if created.status_code not in (200, 201):
        fail("could not create a new version", created)
    draft_url = created.json()["links"]["latest_draft"]
    draft_id = int(draft_url.rstrip("/").split("/")[-1])
    print(f"draft: {draft_url}")

    dep = requests.get(
        f"{API}/deposit/depositions/{draft_id}", headers=headers, timeout=60)
    if dep.status_code != 200:
        fail("could not read the draft", dep)
    dep = dep.json()

    for item in dep.get("files", []):
        removed = requests.delete(
            item["links"]["self"], headers=headers, timeout=60)
        print(f"removed {item['filename']}: {removed.status_code}")

    bucket = dep["links"].get("bucket")
    if not bucket:
        fail("draft has no upload bucket")
    name = os.path.basename(ARCHIVE)
    with open(ARCHIVE, "rb") as fh:
        upload = requests.put(
            f"{bucket}/{name}", data=fh, headers=headers, timeout=300)
    if upload.status_code not in (200, 201):
        fail(f"upload failed for {name}", upload)
    print(f"uploaded {name}")

    metadata = dep["metadata"]
    metadata.update({
        "version": VERSION,
        "publication_date": datetime.date.today().isoformat(),
        "description": DESCRIPTION,
        "keywords": KEYWORDS,
        "title": "Sri Lanka design-rainfall platform: analysis pipeline",
        "upload_type": "software",
        "access_right": "open",
    })
    updated = requests.put(
        f"{API}/deposit/depositions/{draft_id}",
        json={"metadata": metadata}, headers=headers, timeout=60)
    if updated.status_code not in (200, 201):
        fail("metadata update failed", updated)

    check = requests.get(
        f"{API}/deposit/depositions/{draft_id}", headers=headers, timeout=60)
    if check.status_code != 200:
        fail("could not verify the draft", check)
    check = check.json()
    print("files:", [f.get("filename") for f in check.get("files", [])])
    print("version:", check["metadata"].get("version"))
    print("state:", check.get("state"), "submitted:", check.get("submitted"))

    if not args.publish:
        print("draft is ready; rerun with --publish after review")
        print("edit page:", check["links"].get("html"))
        return

    publish = requests.post(
        f"{API}/deposit/depositions/{draft_id}/actions/publish",
        headers=headers, timeout=120)
    if publish.status_code not in (200, 201, 202):
        fail("publish failed", publish)
    result = publish.json()
    print("version DOI:", result.get("doi"))
    print("concept DOI:", result.get("conceptdoi"))
    print("record:", result["links"].get("html") or result["links"].get("self_html"))


if __name__ == "__main__":
    main()
