"""Builds public firm-name bench tasks from Wikidata (CC0): the name a firm
is commonly known by against official names, joined by an identifier.

python wd_tasks.py WD_DIR LEI2_ZIP EDGAR_NAMES_CSV OUT_DIR

WD_DIR holds two Wikidata query results (CSV: item, id, English label):
lei.csv for items with an LEI (P1278), cik.csv for items with an SEC CIK
(P5531). LEI2_ZIP is GLEIF's golden copy; EDGAR_NAMES_CSV is the EDGAR
pack's edgar_names.csv (cik, name, years; packs/builders/edgar.py).

wd_gleif: A holds 3,000 Wikidata labels; B the legal names of 60,000 active
GLEIF entities, among them every entity of A.
wd_sec: A holds Wikidata labels of firms that filed with the SEC; B each
CIK's latest EDGAR name.
Labels equal to the official name, case aside, are left out: they are no
test. Writes OUT_DIR/wd_<gleif|sec>/{a,b,truth}.csv.
"""
import csv
import io
import os
import random
import sys
import zipfile

N_A, N_B = 3000, 60000


def labels(path):
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            k = list(r.values())
            out.setdefault(k[1].strip().upper(), k[2].strip())
    return out


def write(out, name, a, b, truth):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    for fn, rows in (("a.csv", a), ("b.csv", b)):
        with open(os.path.join(d, fn), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name"])
            w.writerows([[x] for x in rows])
    with open(os.path.join(d, "truth.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a_row", "b_row"])
        w.writerows(truth)
    print(name, len(a), len(b), len(truth))


def task(out, name, wd, official, rng):
    ids = [i for i in wd if i in official and wd[i].lower() != official[i].lower()]
    rng.shuffle(ids)
    ids = ids[:N_A]
    rest = [i for i in official if i not in set(ids)]
    rng.shuffle(rest)
    pool = ids + rest[: max(0, N_B - len(ids))]
    rng.shuffle(pool)
    at = {i: k for k, i in enumerate(pool)}
    write(out, name, [wd[i] for i in ids], [official[i] for i in pool], [(k, at[i]) for k, i in enumerate(ids)])


def main():
    wd_dir, lei_zip, edgar, out = sys.argv[1:5]
    rng = random.Random(7)
    legal = {}
    z = zipfile.ZipFile(lei_zip)
    with z.open(z.namelist()[0]) as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")):
            if r.get("Entity.EntityStatus") == "ACTIVE":
                legal[r["LEI"]] = r["Entity.LegalName"].strip()
    task(out, "wd_gleif", labels(os.path.join(wd_dir, "lei.csv")), legal, rng)
    latest = {}
    with open(edgar, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            end = r["years"].split("/")[-1]
            cik = str(int(r["cik"]))
            if cik not in latest or end > latest[cik][0]:
                latest[cik] = (end, r["name"].strip())
    sec = {k: v[1] for k, v in latest.items()}
    wd = {str(int(k)): v for k, v in labels(os.path.join(wd_dir, "cik.csv")).items() if k.isdigit()}
    task(out, "wd_sec", wd, sec, rng)


if __name__ == "__main__":
    main()
