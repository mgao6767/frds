"""Builds an SEC EDGAR pack: every filer's name, its former names with
dates, and its tickers, keyed by CIK.

python edgar.py SUBMISSIONS_ZIP OUT_DIR
python edgar.py --contact "Your Name you@example.org" OUT_DIR

SUBMISSIONS_ZIP is EDGAR's bulk submissions.zip
(https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip).
The SEC asks automated clients to say who they are, so the second form
downloads it only with your own contact line. Writes OUT_DIR/edgar/ with
manifest.toml and edgar_names.csv (cik, name, years, ticker). Match attaches
it when a table has CIKs.
"""
import csv
import datetime
import json
import os
import sys
import urllib.request
import zipfile

URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"


def main():
    args = sys.argv[1:]
    if args[0] == "--contact":
        contact, out = args[1], args[2]
        src = os.path.join(out, "submissions.zip")
        os.makedirs(out, exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": contact})
        with urllib.request.urlopen(req) as r, open(src, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    else:
        src, out = args[0], args[1]
    d = os.path.join(out, "edgar")
    os.makedirs(d, exist_ok=True)
    today = datetime.date.today().year
    n_cik = n_rows = 0
    with zipfile.ZipFile(src) as z, open(os.path.join(d, "edgar_names.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cik", "name", "years", "ticker"])
        for member in z.namelist():
            # CIK##########.json holds a filer; its -submissions-NNN parts hold only filings.
            if not member.endswith(".json") or "-submissions-" in member:
                continue
            s = json.loads(z.read(member))
            cik = str(s.get("cik", "")).lstrip("0")
            if not cik or not s.get("name"):
                continue
            n_cik += 1
            tickers = s.get("tickers") or []
            ticker = tickers[0] if tickers else ""
            former = s.get("formerNames") or []
            # The current name runs from the last former name's end to now.
            start = max((str(x.get("to", ""))[:4] for x in former), default="")
            w.writerow([cik, s["name"], f"{start}/{today}" if start else "", ticker])
            n_rows += 1
            for x in former:
                y0, y1 = str(x.get("from", ""))[:4], str(x.get("to", ""))[:4]
                w.writerow([cik, x.get("name", ""), f"{y0}/{y1}" if y0 and y1 else "", ""])
                n_rows += 1
    with open(os.path.join(d, "manifest.toml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f'''id = "edgar"
version = "{datetime.date.today().isoformat()}"
schema = 1
kind = "helpers"
licence = "public (SEC EDGAR)"
description = "SEC filers: {n_rows} current and former names of {n_cik} CIKs, with years and tickers"
attach = ["cik"]
tables = ["edgar_names.csv"]
''')
    print(f"wrote {d}: {n_cik} CIKs, {n_rows} names")


if __name__ == "__main__":
    main()
