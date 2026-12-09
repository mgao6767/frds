"""Does the compiled script stop on data other than the data frds checked?

    python -I spike/blueprint/tamper.py <project folder> <compiled study.py> <scratch folder>

Copies the project's data into <scratch>, changes one thing in each copy, and
runs the compiled script (compiled for the unchanged data) on it. Says, for
each, whether it stopped and at which line of the script; prints no value.
"""

import os
import re
import runpy
import shutil
import sys
import traceback
import warnings

import pandas as pd

warnings.simplefilter("ignore")
project, compiled, scratch = (os.path.abspath(a) for a in sys.argv[1:4])


def drop_a_row(raw):
    f = pd.read_stata(os.path.join(raw, "funda.dta"), convert_categoricals=False)
    f.iloc[1:].to_stata(os.path.join(raw, "funda.dta"), write_index=False, convert_dates={"datadate": "td"}, version=118)


def repeat_a_firm(raw):
    c = pd.read_stata(os.path.join(raw, "company.dta"), convert_categoricals=False)
    pd.concat([c, c.iloc[[0]]]).to_stata(os.path.join(raw, "company.dta"), write_index=False, version=118)


def unmatch_a_firm(raw):
    # Same rows, one firm's code changed so that it matches nothing: only the count of matches can tell.
    f = pd.read_stata(os.path.join(raw, "funda.dta"), convert_categoricals=False)
    c = pd.read_stata(os.path.join(raw, "company.dta"), convert_categoricals=False)
    used = set(f["gvkey"])
    i = next(i for i, g in enumerate(c["gvkey"]) if g in used)
    c.loc[c.index[i], "gvkey"] = "ZZZZZZ"
    c.to_stata(os.path.join(raw, "company.dta"), write_index=False, version=118)


for name, change in [("a row of funda dropped", drop_a_row), ("a firm repeated in company", repeat_a_firm), ("a firm in company no longer matching", unmatch_a_firm)]:
    copy = os.path.join(scratch, re.sub(r"\W+", "_", name))
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(os.path.join(project, "data"), os.path.join(copy, "data"))
    change(os.path.join(copy, "data", "raw"))
    os.chdir(copy)
    try:
        runpy.run_path(compiled)
        print(f"{name}: NOT stopped")
    except Exception as e:
        frame = [f for f in traceback.extract_tb(e.__traceback__) if os.path.exists(f.filename) and os.path.samefile(f.filename, compiled)][-1]
        line = re.sub(r"\b\d{3,}\b", "N", frame.line)
        print(f"{name}: stopped at line {frame.lineno} ({type(e).__name__}): {line}")
    os.chdir(scratch)
    shutil.rmtree(copy)
