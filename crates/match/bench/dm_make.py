"""Builds bench tasks from the DeepMatcher structured datasets (Magellan).

python dm_make.py DOWNLOAD_DIR OUT_DIR

DOWNLOAD_DIR holds one folder per dataset (e.g. Walmart-Amazon) with
tableA.csv, tableB.csv and train/valid/test.csv (ltable_id, rtable_id,
label), as https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/
Structured/<name>/exp_data/ gives them. The true matches are the pairs
labelled 1 in any of the three; labels.csv keeps every labelled pair, for
the suite's `labelled` metric (most true matches are not labelled at all).
Writes OUT_DIR/dm_<name>/{a,b,truth,labels}.csv.
"""
import csv
import os
import sys


def main():
    src, out = sys.argv[1], sys.argv[2]
    for name in sorted(os.listdir(src)):
        d = os.path.join(src, name)
        if not os.path.isfile(os.path.join(d, "tableA.csv")):
            continue
        rows = {}
        for side in "AB":
            with open(os.path.join(d, f"table{side}.csv"), encoding="utf-8", errors="replace", newline="") as f:
                r = list(csv.reader(f))
            head, body = r[0], r[1:]
            rows[side] = (head[1:], {row[0]: k for k, row in enumerate(body)}, [row[1:] for row in body])
        t, labels = set(), {}
        for part in ("train", "valid", "test"):
            with open(os.path.join(d, f"{part}.csv"), encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    p = (rows["A"][1][r["ltable_id"]], rows["B"][1][r["rtable_id"]])
                    labels[p] = r["label"].strip()
                    if r["label"].strip() == "1":
                        t.add(p)
        o = os.path.join(out, "dm_" + name.lower().replace("-", "_"))
        os.makedirs(o, exist_ok=True)
        for side, fn in (("A", "a.csv"), ("B", "b.csv")):
            with open(os.path.join(o, fn), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(rows[side][0])
                w.writerows(rows[side][2])
        with open(os.path.join(o, "truth.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["a_row", "b_row"])
            w.writerows(sorted(t))
        # Only these pairs were labelled; other links are neither right nor wrong.
        with open(os.path.join(o, "labels.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["a_row", "b_row", "label"])
            w.writerows([[a, b, y] for (a, b), y in sorted(labels.items())])
        print(o.split(os.sep)[-1], len(rows["A"][2]), len(rows["B"][2]), len(t))


if __name__ == "__main__":
    main()
