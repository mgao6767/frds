"""Scores frds Match against two baselines on a pair of tables with known truth.

python score.py DIR [--engine PATH_TO_LINKS_CSV] [--no-splink] [--fields state,sic,assets]

DIR holds a.csv, b.csv and truth.csv (from make_firms.py, or any pair with a
`name` column and truth as a_row, b_row; an A row may have
several right answers). Each method gives at most one B row
for each A row, with a score; the table shows recall at 95% precision (the
most links found while at most 1 in 20 is wrong) and at 99%.

Baselines:
  jw      Jaro-Winkler on cleaned names (case, punctuation and legal forms
          gone), the best B for each A.
  splink  Splink with a default setup: Jaro-Winkler on the cleaned name, exact
          match on each other field, blocking on the first word and on the
          first four letters, u by random sampling, m by EM.
Needs: pandas, rapidfuzz, splink.
"""

import argparse
import csv
import os
import re
import time

import pandas as pd

LEGAL = r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|plc|lp|the)\b"


def clean(s):
    s = str(s).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(LEGAL, " ", s)
    return " ".join(s.split())


def truth_of(d):
    t = {}
    with open(os.path.join(d, "truth.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t.setdefault(int(r["a_row"]), set()).add(int(r["b_row"]))
    return t


def recall_at(links, truth, precision):
    """links: list of (a, b, score). The best recall at the given precision."""
    links = sorted(links, key=lambda x: -x[2])
    total = len(truth)
    right = 0
    best = 0.0
    for k, (a, b, _) in enumerate(links, 1):
        right += b in truth.get(a, ())
        if right / k >= precision:
            best = max(best, right / total)
    return best


def jw(a, b):
    from rapidfuzz import process
    from rapidfuzz.distance import JaroWinkler
    ca = [clean(x) for x in a["name"]]
    cb = [clean(x) for x in b["name"]]
    out = []
    for i, x in enumerate(ca):
        r = process.extractOne(x, cb, scorer=JaroWinkler.normalized_similarity)
        if r:
            out.append((i, r[2], r[1]))
    return out


def splink(a, b, fields):
    import logging
    import splink.comparison_library as cl
    from splink import Linker, SettingsCreator, block_on
    from splink.backends.duckdb import DuckDBAPI
    a = a.copy()
    b = b.copy()
    for df in (a, b):
        df["clean"] = [clean(x) for x in df["name"]]
        df["first"] = [x.split(" ")[0] if x else "" for x in df["clean"]]
        df["start"] = [x[:4] for x in df["clean"]]
        for f in fields:
            df[f] = df[f].astype(str).replace({"": None, "nan": None})
    a["unique_id"] = range(len(a))
    b["unique_id"] = range(len(b))
    comparisons = [cl.JaroWinklerAtThresholds("clean", [0.95, 0.9, 0.8])] + [cl.ExactMatch(f) for f in fields]
    settings = SettingsCreator(link_type="link_only", comparisons=comparisons,
                               blocking_rules_to_generate_predictions=[block_on("first"), block_on("start")])
    db = DuckDBAPI()
    da = db.register(a[["unique_id", "clean", "first", "start"] + fields], dataset_display_name="a")
    dbb = db.register(b[["unique_id", "clean", "first", "start"] + fields], dataset_display_name="b")
    linker = Linker([da, dbb], settings, log_level=logging.WARNING)
    linker.training.estimate_u_using_random_sampling(max_pairs=1e6, seed=1)
    for rule in (block_on("first"), block_on("start")):
        linker.training.estimate_parameters_using_expectation_maximisation(rule)
    pred = linker.inference.predict().as_pandas_dataframe()
    pred = pred[pred["source_dataset_l"] != pred["source_dataset_r"]]
    flip = pred["source_dataset_l"] == "b"
    pa = pred["unique_id_l"].where(~flip, pred["unique_id_r"])
    pb = pred["unique_id_r"].where(~flip, pred["unique_id_l"])
    p = pd.DataFrame({"a": pa.astype(int), "b": pb.astype(int), "w": pred["match_weight"]})
    p = p.sort_values("w", ascending=False).drop_duplicates("a")
    return list(p[["a", "b", "w"]].itertuples(index=False, name=None))


def engine(path):
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append((int(r["a"]), int(r["b"]), float(r["bits"])))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--engine", action="append", default=[])
    p.add_argument("--no-splink", action="store_true")
    p.add_argument("--fields", default="state,sic,assets")
    p.add_argument("--trim", default="", help="col:n,... cut these columns to n characters for Splink (fairer on codes)")
    p.add_argument("--known-only", action="store_true", help="score only A rows the truth covers")
    args = p.parse_args()
    a = pd.read_csv(os.path.join(args.dir, "a.csv"), dtype=str, keep_default_na=False)
    b = pd.read_csv(os.path.join(args.dir, "b.csv"), dtype=str, keep_default_na=False)
    truth = truth_of(args.dir)
    fields = [f for f in args.fields.split(",") if f]
    rows = []
    t = time.time()
    rows.append(("jw (names)", jw(a, b), time.time() - t))
    if not args.no_splink:
        t = time.time()
        rows.append((f"splink ({', '.join(['name'] + fields)})", splink(a, b, fields), time.time() - t))
        if args.trim:
            ta, tb = a.copy(), b.copy()
            for spec in args.trim.split(","):
                col, n = spec.split(":")
                for df in (ta, tb):
                    df[col] = df[col].str[: int(n)]
            t = time.time()
            rows.append((f"splink, {args.trim}", splink(ta, tb, fields), time.time() - t))
    for e in args.engine:
        rows.append((f"frds ({os.path.basename(e)})", engine(e), None))
    print(f"{len(a)} × {len(b)}, {len(truth)} true links")
    print(f"{'method':40} {'recall@95%':>10} {'recall@99%':>10} {'seconds':>8}")
    if args.known_only:
        rows = [(n, [x for x in l if x[0] in truth], s) for n, l, s in rows]
    for name, links, secs in rows:
        print(f"{name:40} {recall_at(links, truth, 0.95):10.3f} {recall_at(links, truth, 0.99):10.3f} {'' if secs is None else f'{secs:8.1f}'}")


if __name__ == "__main__":
    main()
