"""Run the MSWEP hourly fetch across one or more year ranges, resuming where it left off.

Usage: python -I scripts/mswep_run.py 1979-1999,2016-2024 [workers]
"""
import subprocess, sys, os

spec = sys.argv[1]
workers = sys.argv[2] if len(sys.argv) > 2 else "24"

years = []
for part in spec.split(","):
    part = part.strip()
    if "-" in part:
        a, b = part.split("-")
        years.extend(range(int(a), int(b) + 1))
    elif part:
        years.append(int(part))

here = os.path.dirname(os.path.abspath(__file__))
fetch = os.path.join(here, "mswep_fetch.py")

for year in years:
    print(f"=== {year} ===", flush=True)
    subprocess.run([sys.executable, "-I", fetch, f"{year}001", f"{year}366", workers],
                   check=False)
print("ALL YEARS DONE", flush=True)
