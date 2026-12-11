"""Builds public firm-name bench tasks from GLEIF's golden copy (CC0).

python gleif_tasks.py LEI2_ZIP OUT_DIR

For each task, A holds names an entity went by (a previous legal name, or a
trading name) and B the current legal names of 30,000 entities of the same
country, among them every entity of A. truth.csv says which. Names equal to
the current one, letter for letter, are left out: they are no test.
Writes OUT_DIR/gleif_<country>_<prev|trade>/{a,b,truth}.csv.
"""
import csv
import io
import os
import random
import sys
import zipfile

TASKS = [("US", "PREVIOUS_LEGAL_NAME"), ("GB", "PREVIOUS_LEGAL_NAME"), ("DE", "PREVIOUS_LEGAL_NAME"), ("CA", "PREVIOUS_LEGAL_NAME"), ("GB", "TRADING_OR_OPERATING_NAME"), ("US", "TRADING_OR_OPERATING_NAME"),
         ("FR", "PREVIOUS_LEGAL_NAME"), ("NL", "PREVIOUS_LEGAL_NAME"), ("IT", "PREVIOUS_LEGAL_NAME"), ("ES", "PREVIOUS_LEGAL_NAME")]
N_A, N_B = 3000, 30000


def main():
    src, out = sys.argv[1], sys.argv[2]
    countries = {c for c, _ in TASKS}
    legal = {c: [] for c in countries}  # (lei, legal name)
    other = {t: [] for t in TASKS}  # (lei, other name)
    z = zipfile.ZipFile(src)
    with z.open(z.namelist()[0]) as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")):
            c = r.get("Entity.LegalAddress.Country")
            if c not in countries or r.get("Entity.EntityStatus") != "ACTIVE":
                continue
            lei, name = r["LEI"], r["Entity.LegalName"].strip()
            legal[c].append((lei, name))
            for i in range(1, 6):
                t = r.get(f"Entity.OtherEntityNames.OtherEntityName.{i}.type")
                v = (r.get(f"Entity.OtherEntityNames.OtherEntityName.{i}") or "").strip()
                if t and v and (c, t) in other and v.lower() != name.lower():
                    other[(c, t)].append((lei, v))
    for (c, t), rows in other.items():
        rnd = random.Random(f"{c}{t}")
        seen, a = set(), []
        for lei, v in rnd.sample(rows, len(rows)):
            if lei not in seen:
                seen.add(lei)
                a.append((lei, v))
            if len(a) == N_A:
                break
        need = {lei for lei, _ in a}
        rest = [x for x in legal[c] if x[0] not in need]
        b = [x for x in legal[c] if x[0] in need] + rnd.sample(rest, min(len(rest), N_B - len(need)))
        rnd.shuffle(b)
        row_b = {lei: k for k, (lei, _) in enumerate(b)}
        d = os.path.join(out, f"gleif_{c.lower()}_{'prev' if t.startswith('PREV') else 'trade'}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "a.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["name"])
            w.writerows([[v] for _, v in a])
        with open(os.path.join(d, "b.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["name"])
            w.writerows([[v] for _, v in b])
        with open(os.path.join(d, "truth.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["a_row", "b_row"])
            w.writerows([[k, row_b[lei]] for k, (lei, _) in enumerate(a)])
        print(d, len(a), len(b))


if __name__ == "__main__":
    main()
