"""Builds a CRSP/Compustat link pack (CCM) from your own subscription.

python ccm_links.py LINKTABLE OUT_DIR

LINKTABLE is CCM's link table (ccmxpf_linktable.sas7bdat from WRDS, or a
CSV of it). Writes OUT_DIR/ccm-links/ with manifest.toml and
ccm_linktable.csv: which PERMNO each GVKEY was, with dates. Match attaches
it when a table has GVKEYs or PERMNOs. CCM is licensed: the pack stays on
your machine.
"""
import datetime
import os
import sys

import pandas as pd


def main():
    src, out = sys.argv[1], sys.argv[2]
    if src.lower().endswith(".sas7bdat"):
        t = pd.read_sas(src, encoding="latin-1")
    else:
        t = pd.read_csv(src, dtype=str, keep_default_na=False)
    t.columns = [c.lower() for c in t.columns]
    d = os.path.join(out, "ccm-links")
    os.makedirs(d, exist_ok=True)
    t.to_csv(os.path.join(d, "ccm_linktable.csv"), index=False)
    with open(os.path.join(d, "manifest.toml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f'''id = "ccm-links"
version = "{datetime.date.today().isoformat()}"
schema = 1
kind = "helpers"
licence = "CRSP/Compustat Merged, licensed: built from your own subscription, not to be shared"
description = "Which CRSP PERMNO each Compustat GVKEY was, with dates ({len(t)} rows)"
attach = ["gvkey", "permno", "permco"]
tables = ["ccm_linktable.csv"]
''')
    print(f"wrote {d}: {len(t)} rows")


if __name__ == "__main__":
    main()
