"""Makes two tables of invented firms, with the truth of which rows are one firm.

python make_firms.py OUT_DIR [--firms 10000] [--seed 1]

B is the reference: every firm once, its name as registered, its state, a
four-digit industry code and its assets in millions. A is the messy side: most
firms of B again, written as a news feed or a hand-collected list would write
them (abbreviations, typos, legal forms changed or dropped, words run
together), assets in thousands from another year, some values missing; and
firms that are not in B at all, many with names close to one that is.

Writes a.csv, b.csv and truth.csv (a_row, b_row).
"""

import argparse
import csv
import math
import os
import random

COMMON = """american national first united general pacific atlantic southern northern western eastern
central energy bank financial systems technologies capital resources data health medical services
industries electric power gas oil petroleum chemical pharmaceuticals software networks communications
media entertainment foods brands retail stores motors auto airlines air transport logistics shipping
steel metals mining gold silver copper insurance trust savings mortgage realty properties homes
construction engineering instruments devices labs biotech therapeutics genetics solar water waste
environmental security defense aerospace marine semiconductor electronics computer digital interactive
mobile wireless cable broadcasting publishing paper packaging plastics textiles apparel footwear
restaurants hotels resorts gaming leisure education consulting staffing advisors partners ventures
investors equity growth income select premier summit pinnacle liberty heritage pioneer frontier
eagle falcon phoenix lion bear bull star sun moon river lake mountain valley harbor bay coast""".split()

DESCRIPTORS = ["Holdings", "Group", "International", "Industries", "Enterprises", "Global", "Worldwide"]
LEGAL = ["Inc", "Corp", "Corporation", "Co", "Company", "Ltd", "LLC", "PLC", "LP"]
ABBREV = {"international": "Intl", "national": "Natl", "manufacturing": "Mfg", "holdings": "Hldgs",
          "corporation": "Corp", "company": "Co", "industries": "Inds", "services": "Svcs", "systems": "Sys",
          "communications": "Comm", "technologies": "Techs", "financial": "Finl", "american": "Amer",
          "pharmaceuticals": "Pharm", "laboratories": "Labs", "brothers": "Bros", "resources": "Res",
          "group": "Grp", "insurance": "Ins", "electric": "Elec", "chemical": "Chem", "savings": "Svgs"}
STATES = "CA NY TX FL IL PA OH GA NC MI NJ VA WA AZ MA TN IN MO MD WI CO MN SC AL LA KY OR OK CT UT IA NV AR MS KS NM NE ID WV HI NH ME MT RI DE SD ND AK VT WY".split()


def coined(rng):
    """A made-up word that could be a brand: Zentrix, Corvala."""
    on = "b c d f g h k l m n p r s t v z br cr dr fl gr kr pl pr st tr ch sh".split()
    vo = "a e i o u ai ea io ou".split()
    end = ["", "", "x", "n", "r", "s", "l", "ta", "ra", "na", "co", "lex", "tron", "vex", "ium"]
    w = "".join(rng.choice(on) + rng.choice(vo) for _ in range(rng.choice([1, 2, 2, 3]))) + rng.choice(end)
    return w.capitalize()


def zipf_pick(rng, words, s=1.1):
    """Common words are picked often, rare ones seldom."""
    r = rng.random()
    i = int(len(words) * (r ** (1 + s)))
    return words[min(i, len(words) - 1)]


def firm(rng):
    words = []
    if rng.random() < 0.6:
        words.append(coined(rng))
    for _ in range(rng.choice([1, 1, 2, 2, 3]) - (1 if words else 0) or 1):
        w = zipf_pick(rng, COMMON).capitalize()
        if w not in words:
            words.append(w)
    rng.shuffle(words) if rng.random() < 0.3 else None
    desc = rng.choice(DESCRIPTORS) if rng.random() < 0.25 else None
    legal = rng.choice(LEGAL) if rng.random() < 0.9 else None
    sic = f"{rng.randint(10, 89)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
    return {
        "words": words,
        "desc": desc,
        "legal": legal,
        "state": rng.choice(STATES[:12]) if rng.random() < 0.6 else rng.choice(STATES),
        "sic": sic,
        "assets": round(math.exp(rng.gauss(6, 2)), 3),
    }


def registered(f):
    parts = list(f["words"]) + ([f["desc"]] if f["desc"] else []) + ([f["legal"]] if f["legal"] else [])
    return " ".join(parts).upper() if len(parts) else "UNKNOWN"


def typo(rng, w):
    if len(w) < 5:
        return w
    i = rng.randrange(1, len(w) - 1)
    k = rng.random()
    if k < 0.33:
        return w[:i] + w[i + 1:]
    if k < 0.66:
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    return w[:i] + rng.choice("aeiourstn") + w[i:]


def messy(rng, f):
    """The firm as a news feed or a hand-collected list writes it."""
    words = [w for w in f["words"]]
    out = []
    for w in words:
        if w.lower() in ABBREV and rng.random() < 0.4:
            w = ABBREV[w.lower()]
        if rng.random() < 0.08:
            w = typo(rng, w)
        out.append(w)
    if len(out) >= 2 and rng.random() < 0.05:
        k = rng.randrange(len(out) - 1)
        out[k:k + 2] = [out[k] + out[k + 1].lower()]
    if rng.random() < 0.05:
        out.insert(0, "The")
    desc = f["desc"]
    if desc and rng.random() < 0.3:
        desc = None
    elif desc and rng.random() < 0.3:
        desc = ABBREV.get(desc.lower(), desc)
    legal = f["legal"]
    r = rng.random()
    if r < 0.3:
        legal = None
    elif r < 0.5:
        legal = rng.choice(["Inc", "Corp", "Co", "Inc."])
    elif r < 0.6 and legal:
        legal = ABBREV.get(legal.lower(), legal)
    name = " ".join(out + ([desc] if desc else []))
    if legal:
        name += (", " if rng.random() < 0.3 else " ") + legal
    if rng.random() < 0.1 and "&" not in name and " And " in name:
        name = name.replace(" And ", " & ")
    case = rng.random()
    if case < 0.4:
        name = name.upper()
    elif case < 0.5:
        name = name.lower()
    return name


def near(rng, f):
    """Another firm with a name close to `f`: one word swapped or added, or
    the same words with another descriptor, elsewhere and in another trade."""
    g = firm(rng)
    words = list(f["words"])
    k = rng.random()
    if k < 0.4 and len(words) >= 2:
        words[rng.randrange(len(words))] = zipf_pick(rng, COMMON).capitalize()
    elif k < 0.7:
        words.append(zipf_pick(rng, COMMON).capitalize())
    else:
        g["desc"] = rng.choice([d for d in DESCRIPTORS if d != f["desc"]])
    g["words"] = words
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--firms", type=int, default=10000)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    firms = [firm(rng) for _ in range(args.firms)]
    # Look-alikes in B itself: the same name in another state ("First National Bank").
    for _ in range(args.firms // 20):
        g = dict(firms[rng.randrange(len(firms))])
        g["state"] = rng.choice(STATES)
        g["sic"] = f"{rng.randint(10, 89)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
        g["assets"] = round(math.exp(rng.gauss(6, 2)), 3)
        firms.append(g)
    rng.shuffle(firms)

    a_rows, truth = [], []
    for j, f in enumerate(firms):
        if rng.random() < 0.6:
            assets = f["assets"] * 1000 * math.exp(rng.gauss(0.05, 0.25))
            sic = f["sic"]
            r = rng.random()
            if r < 0.15:
                sic = sic[:3]
            elif r < 0.25:
                sic = sic[:2] + f"{rng.randint(0, 99):02d}"
            elif r < 0.3:
                sic = ""
            a_rows.append({
                "name": messy(rng, f),
                "state": "" if rng.random() < 0.1 else (f["state"] if rng.random() < 0.95 else rng.choice(STATES)),
                "sic": sic,
                "assets": "" if rng.random() < 0.15 else f"{assets:.0f}",
                "_b": j,
            })
    # Firms not in B, a third of them close to one that is.
    for _ in range(len(a_rows) // 4):
        g = near(rng, firms[rng.randrange(len(firms))]) if rng.random() < 0.6 else firm(rng)
        a_rows.append({"name": messy(rng, g), "state": g["state"], "sic": g["sic"],
                       "assets": f"{g['assets'] * 1000:.0f}", "_b": None})
    rng.shuffle(a_rows)

    with open(os.path.join(args.out, "b.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "state", "sic", "assets"])
        for f in firms:
            w.writerow([registered(f), f["state"], f["sic"], f["assets"]])
    with open(os.path.join(args.out, "a.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "state", "sic", "assets"])
        for r in a_rows:
            w.writerow([r["name"], r["state"], r["sic"], r["assets"]])
    with open(os.path.join(args.out, "truth.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["a_row", "b_row"])
        for i, r in enumerate(a_rows):
            if r["_b"] is not None:
                w.writerow([i, r["_b"]])
    print(f"{len(a_rows)} rows in A, {len(firms)} in B, {sum(r['_b'] is not None for r in a_rows)} true links")


if __name__ == "__main__":
    main()
