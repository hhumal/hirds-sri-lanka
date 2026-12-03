import sys, os, glob, json, datetime, collections
import openpyxl

ROOT = r"D:\My_Projects\High Intensity Rainfall Design System (HIRDS)\Rainfall_Data"

def audit_met():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "MET Data", "*.xlsx"))):
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        ws = wb.worksheets[0]
        rows = ws.iter_rows(values_only=True)
        header = next(rows)
        sid = sname = lon = lat = elev = None
        years = []
        counts = collections.Counter()
        dates = set()
        dup = 0
        n = 0
        vals = []
        neg = 0
        blanks = 0
        for r in rows:
            n += 1
            if r[0] is not None: sid = r[0]
            if r[1] is not None: sname = r[1]
            if r[2] is not None: lon = r[2]
            if r[3] is not None: lat = r[3]
            if r[4] is not None: elev = r[4]
            y, m, d, v = r[5], r[6], r[7], r[8]
            if isinstance(y, datetime.datetime): y = y.year
            try:
                y = int(y); m = int(m); d = int(d)
            except Exception:
                continue
            years.append(y)
            key = (y, m, d)
            if key in dates: dup += 1
            dates.add(key)
            if v is None:
                blanks += 1
            else:
                try:
                    v = float(v)
                except Exception:
                    blanks += 1; continue
                if v < 0: neg += 1
                counts["zero" if v == 0 else "pos"] += 1
                if v >= 100: counts["ge100"] += 1
                if v >= 300: counts["ge300"] += 1
                vals.append(v)
        wb.close()
        out.append(dict(file=os.path.basename(p), id=sid, name=sname, lon=lon, lat=lat,
                        elev=elev, rows=n, y0=min(years) if years else None,
                        y1=max(years) if years else None, dupdates=dup, blanks=blanks,
                        neg=neg, zero=counts["zero"], maxval=max(vals) if vals else None,
                        ge100=counts["ge100"], ge300=counts["ge300"]))
    return out

def audit_iwmi():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "IWMI Collected Data", "*.xls*"))):
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        info = dict(file=os.path.basename(p), sheets=[])
        for ws in wb.worksheets:
            rows = list(ws.iter_rows(values_only=True))
            # find header row: first row with >= 3 non-null and col0 ~ 'Year'
            hdr_i = None
            for i, r in enumerate(rows[:20]):
                if r and r[0] is not None and str(r[0]).strip().lower().startswith("year"):
                    hdr_i = i; break
            if hdr_i is None:
                info["sheets"].append(dict(name=ws.title, note="no header found", rows=len(rows)))
                continue
            header = rows[hdr_i]
            stn_cols = [j for j in range(2, len(header)) if header[j] not in (None, "")]
            data = rows[hdr_i+1:]
            dates = 0
            ymin = ymax = None
            missing = collections.Counter()
            nonnull = collections.Counter()
            for r in data:
                y = r[0]
                if isinstance(y, datetime.datetime): y = y.year
                try: y = int(y)
                except Exception: continue
                dates += 1
                ymin = y if ymin is None else min(ymin, y)
                ymax = y if ymax is None else max(ymax, y)
                for j in stn_cols:
                    v = r[j] if j < len(r) else None
                    if v is None: missing[j] += 1
                    else: nonnull[j] += 1
            stns = [header[j] for j in stn_cols]
            info["sheets"].append(dict(name=ws.title, stations=len(stns), rows=dates,
                                       y0=ymin, y1=ymax,
                                       station_names=stns,
                                       pct_missing=round(100*sum(missing.values())/max(1,(sum(missing.values())+sum(nonnull.values()))),1)))
        wb.close()
        out.append(info)
    return out

def audit_kn():
    p = os.path.join(ROOT, "KN rainfall stations_Locations.xlsx")
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    names = []
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0: continue
        if r[0] is None: continue
        names.append((r[0], r[1], r[2]))
    wb.close()
    return names

if __name__ == "__main__":
    print("=" * 70)
    print("MET DATA")
    met = audit_met()
    print(f"files: {len(met)}")
    print(f"{'file':38} {'id':>6} {'y0':>5}-{'y1':<5} {'rows':>6} {'dup':>4} {'blank':>6} {'neg':>4} {'zero%':>6} {'max':>7} {'>=100':>6}")
    for d in met:
        zr = round(100*d['zero']/max(1,d['zero']+d['ge100']+1),1)
        print(f"{d['file'][:38]:38} {str(d['id']):>6} {d['y0']}-{d['y1']:<5} {d['rows']:>6} {d['dupdates']:>4} {d['blanks']:>6} {d['neg']:>4} {zr:>6} {str(d['maxval']):>7} {d['ge100']:>6}")
    print("\n" + "=" * 70)
    print("IWMI DATA")
    iw = audit_iwmi()
    for b in iw:
        print(f"\n## {b['file']}")
        for s in b['sheets']:
            if 'note' in s:
                print(f"  sheet {s['name']!r}: {s['note']} ({s['rows']} rows)")
            else:
                print(f"  sheet {s['name']!r}: {s['stations']} stations, {s['rows']} days, {s['y0']}-{s['y1']}, missing {s['pct_missing']}%")
    print("\n" + "=" * 70)
    print("KN LOCATIONS")
    kn = audit_kn()
    print(f"stations: {len(kn)}")
    print("first 5:", kn[:5])
    print("last 5:", kn[-5:])
    print("\nJSON dump:")
    print(json.dumps(dict(met=met, iwmi=iw, kn=kn), default=str))
