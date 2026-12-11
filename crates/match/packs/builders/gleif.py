"""Builds a legal-entity pack from GLEIF's golden copy (public, CC0).

python gleif.py LEI2_ZIP RR_ZIP OUT_DIR

LEI2_ZIP and RR_ZIP are GLEIF's golden-copy CSV files (level 1 entities and
level 2 relationships), from https://www.gleif.org/en/lei-data/gleif-golden-copy.
Writes OUT_DIR/gleif/ with manifest.toml, gleif_names.csv (every legal,
other and transliterated name of each LEI, with its country) and
gleif_parents.csv (each LEI's direct accounting parent, where reported).
Match attaches it when a table has LEIs.
"""
import csv
import datetime
import io
import os
import sys
import zipfile


def rows(path):
    z = zipfile.ZipFile(path)
    with z.open(z.namelist()[0]) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline=""))


def main():
    lei2, rr, out = sys.argv[1], sys.argv[2], sys.argv[3]
    d = os.path.join(out, "gleif")
    os.makedirs(d, exist_ok=True)
    n_names = n_lei = 0
    with open(os.path.join(d, "gleif_names.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lei", "name", "country"])
        names_cols = None
        for r in rows(lei2):
            if names_cols is None:
                names_cols = ["Entity.LegalName"] + [c for c in r if (c.startswith("Entity.OtherEntityNames.OtherEntityName.") or c.startswith("Entity.TransliteratedOtherEntityNames.TransliteratedOtherEntityName.")) and c.count(".") == 3]
            n_lei += 1
            seen = set()
            for c in names_cols:
                v = (r.get(c) or "").strip()
                if v and v.lower() not in seen:
                    seen.add(v.lower())
                    w.writerow([r["LEI"], v, r.get("Entity.LegalAddress.Country", "")])
                    n_names += 1
    n_par = 0
    with open(os.path.join(d, "gleif_parents.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lei", "parent_lei"])
        for r in rows(rr):
            if r["Relationship.RelationshipType"] == "IS_DIRECTLY_CONSOLIDATED_BY" and r["Relationship.RelationshipStatus"] == "ACTIVE":
                w.writerow([r["Relationship.StartNode.NodeID"], r["Relationship.EndNode.NodeID"]])
                n_par += 1
    with open(os.path.join(d, "manifest.toml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f'''id = "gleif"
version = "{datetime.date.today().isoformat()}"
schema = 1
kind = "helpers"
licence = "public (GLEIF golden copy, CC0)"
description = "Legal entities: {n_names} names of {n_lei} LEIs with countries, and {n_par} direct parents"
attach = ["lei"]
tables = ["gleif_names.csv", "gleif_parents.csv"]
''')
    print(f"wrote {d}: {n_lei} LEIs, {n_names} names, {n_par} parents")


if __name__ == "__main__":
    main()
