"""Builds a CRSP name-history pack from your own CRSP subscription.

python crsp_names.py STOCKNAMES OUT_DIR

STOCKNAMES is CRSP's stocknames file (stocknames.sas7bdat from WRDS, or a
CSV of it). Writes OUT_DIR/crsp-names/ with manifest.toml and
crsp_stocknames.csv: every name, ticker and CUSIP a PERMNO has had, with
dates. Match attaches it to a task when a table has PERMNOs, PERMCOs, CUSIPs
or tickers. CRSP is licensed: the pack stays on your machine.
"""
import datetime
import os
import sys

import pandas as pd


def main():
    src, out = sys.argv[1], sys.argv[2]
    if src.lower().endswith(".sas7bdat"):
        sn = pd.read_sas(src, encoding="latin-1")
    else:
        sn = pd.read_csv(src, low_memory=False)
    sn.columns = [c.lower() for c in sn.columns]
    d = os.path.join(out, "crsp-names")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "crsp_stocknames.csv")
    sn.to_csv(path, index=False)
    # Identifiers as whole numbers, as other tables write them.
    sn = pd.read_csv(path, dtype=str, keep_default_na=False)
    sn["permno"] = sn.permno.str.replace(r"\.0$", "", regex=True)
    sn.to_csv(path, index=False)
    with open(os.path.join(d, "manifest.toml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f'''id = "crsp-names"
version = "{datetime.date.today().isoformat()}"
schema = 1
kind = "helpers"
licence = "CRSP, licensed: built from your own subscription, not to be shared"
description = "Every name, ticker and CUSIP each CRSP PERMNO has had, with dates ({len(sn)} rows)"
attach = ["permno", "permco", "cusip", "ticker"]
tables = ["crsp_stocknames.csv"]
''')
    print(f"wrote {d}: {len(sn)} rows")


if __name__ == "__main__":
    main()
