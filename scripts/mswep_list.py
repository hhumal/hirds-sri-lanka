"""List a Google Drive folder via the authenticated API, using the rclone OAuth token."""
import configparser, json, csv, os, sys, time
import requests

CONF = os.path.expanduser(r"C:\Users\hhuma\AppData\Roaming\rclone\rclone.conf")

def token():
    last = None
    for attempt in range(3):
        try:
            cp = configparser.ConfigParser(interpolation=None)
            cp.read(CONF, encoding="utf-8")
            names = [s for s in cp.sections()
                     if cp[s].get("type") == "drive" and cp[s].get("token")]
            if not names:
                raise RuntimeError(f"no usable drive section in {CONF}: {cp.sections()}")
            name = "gloh2o-new" if "gloh2o-new" in names else names[0]
            s = cp[name]
            t = json.loads(s["token"])
            r = requests.post("https://oauth2.googleapis.com/token", data={
                "client_id": s["client_id"],
                "client_secret": s["client_secret"],
                "refresh_token": t["refresh_token"],
                "grant_type": "refresh_token",
            }, timeout=30)
            r.raise_for_status()
            return r.json()["access_token"]
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not obtain Drive token ({CONF}): {last}")

def main():
    folder, out = sys.argv[1], sys.argv[2]
    tok = token()
    rows, page = [], None
    while True:
        params = {
            "q": f"'{folder}' in parents and trashed=false",
            "fields": "nextPageToken,files(id,name,size,mimeType)",
            "pageSize": 1000,
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if page:
            params["pageToken"] = page
        r = requests.get("https://www.googleapis.com/drive/v3/files",
                         params=params, headers={"Authorization": f"Bearer {tok}"}, timeout=60)
        r.raise_for_status()
        js = r.json()
        rows.extend(js.get("files", []))
        page = js.get("nextPageToken")
        if not page:
            break
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "size"])
        for x in rows:
            w.writerow([x["id"], x["name"], x.get("size", "")])
    total = sum(int(x["size"]) for x in rows if x.get("size"))
    print(f"{len(rows)} files, {total/1e9:.2f} GB -> {out}")

if __name__ == "__main__":
    main()
