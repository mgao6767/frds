"""Builds an SEC EDGAR pack: every filer's name, its former names with
dates, and its tickers, keyed by CIK.

python edgar.py SUBMISSIONS_ZIP OUT_DIR
python edgar.py --contact "Your Name you@example.org" OUT_DIR
python edgar.py --index INDEX_DIR OUT_DIR
python edgar.py --headers HEADERS_CSV OUT_DIR

The third form reads EDGAR's quarterly full indexes (one file per quarter,
rows cik|name|form|date|..., as edgar/full-index/YYYY/QTRn/master.idx gives
them) and keeps the filers that ever filed a company report; each name a
CIK filed under gets its first and last year. It has no tickers.

The fourth reads 10-K filing headers in one CSV, as Loughran and McDonald's
10-K header data gives them (filing_date, cd_central_index_key,
cd_company_conformed_name, fc_former_conformed_name_N,
fc_date_of_name_change_N): each name a 10-K filer used, by the years it
filed under it, and its former names up to the year they changed.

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
import re
import sys
import urllib.request
import zipfile

URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"


# Forms only firms file: they keep companies and funds, and leave out the
# people who file only ownership reports.
FIRM_FORMS = ("10-K", "10-Q", "20-F", "40-F", "8-K", "6-K", "10-KSB", "10-QSB", "10-K405", "S-1", "F-1", "N-CSR", "N-Q", "NSAR-A", "NSAR-B", "13F-HR", "DEF 14A",
              "424B1", "424B2", "424B3", "424B4", "424B5", "SUPPL", "FWP", "D", "REGDEX", "F-6", "F-6EF", "F-6 POS", "ARS", "425",
              "S-3", "S-4", "S-8", "F-3", "F-4", "10-12B", "10-12G", "N-1A", "485BPOS", "497", "N-2", "S-11")


# EDGAR's tags after a name: a state ("/DE/"), "/NEW/", "/ADR/", "/FA".
TAG = re.compile(r"\s*/\s*[A-Za-z0-9 .&]{1,8}/?\s*$")


def clean(name):
    name = " ".join(name.split())
    while True:
        cut = TAG.sub("", name)
        if cut == name or not cut:
            return name
        name = cut


def from_index(src, out):
    """Name spans by CIK from the quarterly indexes."""
    spans = {}  # (cik, name) -> [first year, last year]
    firms = set()
    for fn in sorted(os.listdir(src)):
        path = os.path.join(src, fn)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="latin-1") as f:
            for line in f:
                p = line.rstrip("\n").split("|")
                if len(p) < 4 or not p[0].isdigit() or len(p[3]) < 4 or not p[3][:4].isdigit():
                    continue
                cik, name, form, y = p[0].lstrip("0"), clean(p[1]), p[2], int(p[3][:4])
                if form.split("/")[0] in FIRM_FORMS:
                    firms.add(cik)
                # One name whatever its case and stops ("APPLE INC", "Apple Inc.").
                k = (cik, "".join(c for c in name.upper() if c.isalnum() or c == " "))
                s = spans.get(k)
                if s is None:
                    spans[k] = [y, y, name]
                else:
                    s[0], s[1] = min(s[0], y), max(s[1], y)
    d = os.path.join(out, "edgar")
    os.makedirs(d, exist_ok=True)
    n_rows = 0
    with open(os.path.join(d, "edgar_names.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cik", "name", "years"])
        for (cik, _), (y0, y1, name) in sorted(spans.items(), key=lambda x: (int(x[0][0]), x[1][0])):
            if cik in firms:
                w.writerow([cik, name, f"{y0}/{y1}"])
                n_rows += 1
    return d, len(firms), n_rows


def from_headers(src, out):
    """Names by CIK from 10-K headers: one pass over one file."""
    spans = {}  # (cik, key) -> [first, last, name]
    first = {}  # cik -> first filing year
    changes = {}  # cik -> {(former key, year it changed)}

    def key(name):
        return "".join(c for c in clean(name).upper() if c.isalnum() or c == " ")

    def note(cik, name, y0, y1):
        name = clean(name)
        if not name:
            return
        k = (cik, "".join(c for c in name.upper() if c.isalnum() or c == " "))
        s = spans.get(k)
        if s is None:
            spans[k] = [y0, y1, name]
        else:
            s[0], s[1] = min(s[0], y0), max(s[1], y1)

    csv.field_size_limit(1 << 24)
    with open(src, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            cik = (r.get("cd_central_index_key") or r.get("filer_cik") or "").strip().lstrip("0")
            d = (r.get("filing_date") or "").strip()
            if not cik.isdigit() or len(d) < 4 or not d[:4].isdigit():
                continue
            y = int(d[:4])
            first[cik] = min(first.get(cik, y), y)
            note(cik, r.get("cd_company_conformed_name") or "", y, y)
            for i in range(1, 6):
                fn, fd = r.get(f"fc_former_conformed_name_{i}") or "", (r.get(f"fc_date_of_name_change_{i}") or "").strip()
                if fn.strip() and len(fd) >= 4 and fd[:4].isdigit():
                    # Used until it changed; since when, the headers do not say.
                    yc = int(fd[:4])
                    note(cik, fn, min(yc, first[cik]), yc)
                    changes.setdefault(cik, set()).add((key(fn), yc))
    # Headers carry a firm's later name on its older filings, so a name runs
    # from the firm's last change of name before it, not from where it is
    # first seen.
    for (cik, k), s in spans.items():
        before = [yc for fk, yc in changes.get(cik, ()) if fk != k and yc <= s[1]]
        if before:
            s[0] = max(s[0], max(before))
    d = os.path.join(out, "edgar")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "edgar_names.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cik", "name", "years"])
        rows = sorted(spans.items(), key=lambda x: (int(x[0][0]), x[1][0]))
        for (cik, _), (y0, y1, name) in rows:
            w.writerow([cik, name, f"{y0}/{y1}"])
    return d, len({c for c, _ in spans}), len(spans)


def main():
    args = sys.argv[1:]
    if args[0] == "--headers":
        d, n_cik, n_rows = from_headers(args[1], args[2])
        manifest(d, n_cik, n_rows, "from 10-K headers, with years")
        return
    if args[0] == "--index":
        d, n_cik, n_rows = from_index(args[1], args[2])
        manifest(d, n_cik, n_rows, "with years")
        return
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
    manifest(d, n_cik, n_rows, "with years and tickers")


def manifest(d, n_cik, n_rows, what):
    with open(os.path.join(d, "manifest.toml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f'''id = "edgar"
version = "{datetime.date.today().isoformat()}"
schema = 1
kind = "helpers"
licence = "public (SEC EDGAR)"
description = "SEC filers: {n_rows} current and former names of {n_cik} CIKs, {what}"
attach = ["cik"]
tables = ["edgar_names.csv"]
''')
    print(f"wrote {d}: {n_cik} CIKs, {n_rows} names")


if __name__ == "__main__":
    main()
