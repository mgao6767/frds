"""Builds a bank-structure pack from the Federal Reserve's NIC data.

python nic_banks.py STRUCTURE_DIR LINK_FILE OUT_DIR

STRUCTURE_DIR holds the NIC attribute and relationship files as WRDS ships
them (wrds_struct_attributes_active, wrds_struct_attributes_closed,
wrds_struct_relationships; .sas7bdat or .csv). LINK_FILE is the New York
Fed's CRSP-FRB link (RSSD to PERMCO; wrds_bank_crsp_link). NIC and the link
are public; WRDS's copies are used here because they are already on disk.

Writes OUT_DIR/nic-banks/ with manifest.toml, nic_attributes.csv (names,
places and dates of each entity), nic_relationships.csv (who controlled whom,
when) and nic_crsp_link.csv. Match attaches it when a table has RSSDs or
PERMCOs, or, when enough of A's names are banks', through another table that has
them (a CRSP/Compustat pack for a task of GVKEYs).
"""
import datetime
import os
import sys

import pandas as pd


def rd(path):
    for ext in (".sas7bdat", ".csv"):
        if os.path.exists(path + ext):
            d = pd.read_sas(path + ext, encoding="latin-1") if ext == ".sas7bdat" else pd.read_csv(path + ext, low_memory=False)
            d.columns = [c.lower() for c in d.columns]
            return d
    sys.exit(f"{path} not found (.sas7bdat or .csv)")


def main():
    sdir, link, out = sys.argv[1], sys.argv[2], sys.argv[3]
    cols = ["id_rssd", "nm_lgl", "nm_short", "city", "state_abbr_nm", "cntry_nm", "date_start", "date_end", "date_exist_cmnc", "date_exist_term", "entity_type"]
    at = pd.concat([rd(os.path.join(sdir, "wrds_struct_attributes_active"))[cols], rd(os.path.join(sdir, "wrds_struct_attributes_closed"))[cols]])
    rel = rd(os.path.join(sdir, "wrds_struct_relationships"))
    lk = rd(link[: -len(".sas7bdat")] if link.endswith(".sas7bdat") else link[: -len(".csv")] if link.endswith(".csv") else link)
    d = os.path.join(out, "nic-banks")
    os.makedirs(d, exist_ok=True)
    at.to_csv(os.path.join(d, "nic_attributes.csv"), index=False)
    rel.to_csv(os.path.join(d, "nic_relationships.csv"), index=False)
    lk.to_csv(os.path.join(d, "nic_crsp_link.csv"), index=False)
    with open(os.path.join(d, "manifest.toml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f'''id = "nic-banks"
version = "{datetime.date.today().isoformat()}"
schema = 1
kind = "helpers"
licence = "built from WRDS copies of public data (Federal Reserve NIC, New York Fed CRSP-FRB link): do not share a build"
domain = "banks"
description = "US bank holding companies and their subsidiaries: names, places and dates ({len(at)} rows), who controlled whom ({len(rel)} rows), and RSSD to PERMCO"
attach = ["rssd", "permco"]
tables = ["nic_attributes.csv", "nic_relationships.csv", "nic_crsp_link.csv"]
''')
    print(f"wrote {d}: {len(at)} entity rows, {len(rel)} relationships")


if __name__ == "__main__":
    main()
