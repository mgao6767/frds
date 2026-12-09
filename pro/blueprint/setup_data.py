"""Make the throwaway study project the Node checks (test.mjs, pub.mjs) are tried on.

    python -I pro/blueprint/setup_data.py <WRDS folder> <project folder>

SAS reads a slice of Compustat's annual file and its company names file out
of the WRDS folder, which it opens read only, into a scratch folder inside the
project's parent; pandas writes them as Stata files into <project>/data/raw,
typed (gvkey kept as text); the CSV copies are deleted. Nothing of the data is
printed: only how many rows and columns each file has.
"""

import os
import shutil
import subprocess
import sys

import pandas as pd

SAS = os.environ.get("FRDS_SAS", r"C:\Program Files\SASHome\SASFoundation\9.4\sas.exe")

wrds, project = (os.path.abspath(a) for a in sys.argv[1:3])
work = os.path.join(os.path.dirname(project), "study-setup-work")
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
raw = os.path.join(project, "data", "raw")
os.makedirs(raw, exist_ok=True)

funda = ["gvkey", "fyear", "datadate", "indfmt", "datafmt", "popsrc", "consol", "at", "dltt", "dlc", "ib", "sale", "ceq", "oibdp"]
program = f"""
libname comp "{os.path.join(wrds, 'comp', 'sasdata', 'd_na')}" access=readonly;
proc export data=comp.funda(keep={' '.join(funda)} where=(fyear >= 2005 and fyear <= 2020))
  outfile="{os.path.join(work, 'funda.csv')}" dbms=csv replace; run;
proc export data=comp.names(keep=gvkey sic)
  outfile="{os.path.join(work, 'names.csv')}" dbms=csv replace; run;
"""
sas_file = os.path.join(work, "export.sas")
open(sas_file, "w").write(program)
subprocess.run([SAS, "-sysin", sas_file, "-log", os.path.join(work, "export.log"), "-print", os.path.join(work, "export.lst"), "-nosplash", "-batch", "-noterminal"], check=False)
log = open(os.path.join(work, "export.log"), errors="replace").read()
if any(line.startswith("ERROR") for line in log.splitlines()):
    print("SAS reported errors; see", os.path.join(work, "export.log"))
    sys.exit(1)

f = pd.read_csv(os.path.join(work, "funda.csv"), dtype={"gvkey": str, "indfmt": str, "datafmt": str, "popsrc": str, "consol": str})
# SAS writes a date as its number of days since 1 January 1960; read as anything else, every date is the same.
days = pd.to_numeric(f["datadate"], errors="coerce")
f["datadate"] = pd.to_datetime(days, unit="D", origin="1960-01-01") if days.notna().any() else pd.to_datetime(f["datadate"], format="mixed")
assert f["datadate"].nunique() > 1, "the dates did not read"
f.to_stata(os.path.join(raw, "funda.dta"), write_index=False, convert_dates={"datadate": "td"}, version=118)
n = pd.read_csv(os.path.join(work, "names.csv"), dtype={"gvkey": str, "sic": str})
n["sic"] = pd.to_numeric(n["sic"], errors="coerce")
n.to_stata(os.path.join(raw, "company.dta"), write_index=False, version=118)
shutil.rmtree(work)
print(f"funda.dta: {f.shape[0]} rows x {f.shape[1]} columns; company.dta: {n.shape[0]} rows x {n.shape[1]} columns")
