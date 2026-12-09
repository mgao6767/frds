"""The same study written by hand, as a researcher would, to hold the compiled script against.

    python -I spike/blueprint/reference.py <project folder> <compiled study.py>

Runs both on the project's data and says whether every coefficient and
standard error is identical, printing no value.
"""

import os
import runpy
import sys

import numpy as np
import pandas as pd
import pyfixest as pf

project, compiled = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.chdir(project)

# By hand: Compustat's screens, the latest record of a firm-year, the variables, the company file, the regression.
f = pd.read_stata("data/raw/funda.dta", convert_categoricals=False)
f = f[(f.indfmt == "INDL") & (f.datafmt == "STD") & (f.popsrc == "D") & (f.consol == "C") & (f["at"] > 0)]
f = f.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(["gvkey", "fyear"], keep="last")
f["lev"] = (f["dltt"] + f["dlc"]) / f["at"]
f["size"] = np.log(f["at"])
prior = f[["gvkey", "fyear", "at"]].assign(fyear=f["fyear"] + 1).rename(columns={"at": "at_prior"})
f = f.merge(prior, on=["gvkey", "fyear"], how="left")
f["roa"] = f["ib"] / f["at_prior"].where(f["at_prior"] != 0)
c = pd.read_stata("data/raw/company.dta", convert_categoricals=False)
panel = f.merge(c, on="gvkey", how="left", validate="m:1")
ref = pf.feols("roa ~ lev + size | gvkey + fyear", data=panel, vcov={"CRV1": "gvkey"})

# The compiled script, run as it is.
os.makedirs("out", exist_ok=True)
got = runpy.run_path(compiled)["fit_main"]

same_n = ref._N == got._N
b = (ref.coef().sort_index(), got.coef().sort_index())
s = (ref.se().sort_index(), got.se().sort_index())
exact_b = list(b[0].index) == list(b[1].index) and all(x == y for x, y in zip(b[0], b[1]))
exact_s = all(x == y for x, y in zip(s[0], s[1]))
gap = max(abs(b[0] - b[1]).max() / abs(b[0]).max(), abs(s[0] - s[1]).max() / abs(s[0]).max())
print(f"rows used identical: {same_n}")
print(f"coefficients identical to the last digit: {exact_b}")
print(f"standard errors identical to the last digit: {exact_s}")
if not (exact_b and exact_s):
    print(f"largest relative difference: {gap:.1e}")
print(f"table written: {os.path.exists('out/table1.tex')}")
