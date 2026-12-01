"""Build the demo research project used by the end-to-end checks.

    python e2e/make_demo.py <target-folder>

Needs pandas and duckdb. The project mixes datasets in every supported format,
scripts in several languages that read and write them, a notebook and a small
paper, so that previews, links, lineage and search all have something to show.
"""

import json
import os
import random
import shutil
import sys

import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "src-tauri", "tests", "fixtures")


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(text)


def main(root):
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root)
    write(root, ".here", "")
    write(root, "README.md", "# Demo project\n\nMonthly returns and annual fundamentals.\n")

    random.seed(1)
    lines = ["permno,date,ret,prc,shrout,ticker"]
    for i in range(200_000):
        ret = "" if i % 17 == 0 else str(round(random.gauss(0.01, 0.08), 5))
        lines.append(
            f"{10000 + i % 3000},20{10 + i % 14:02d}-{1 + i % 12:02d}-28,{ret},"
            f"{round(random.uniform(1, 300), 2)},{random.randint(1000, 900000)},"
            f"{random.choice(['AAPL', 'MSFT', 'IBM', 'GE', 'F'])}"
        )
    write(root, "raw/crsp_msf.csv", "\n".join(lines) + "\n")
    funda = [{"gvkey": str(1000 + i), "fyear": 2000 + i % 20, "at": round(random.uniform(10, 1e5), 1),
              "lt": round(random.uniform(1, 5e4), 1)} for i in range(500)]
    write(root, "raw/funda.json", json.dumps(funda))
    for src, dst in [("funda_v118.dta", "raw/funda.dta"), ("funda.sav", "raw/survey.sav"),
                     ("crsp.xlsx", "raw/crsp_sample.xlsx"), ("prices.feather", "raw/prices.feather"),
                     ("funda.sas7bdat", "raw/funda.sas7bdat"), ("paper_xmp.pdf", "paper/main.pdf")]:
        os.makedirs(os.path.dirname(os.path.join(root, dst)), exist_ok=True)
        shutil.copy(os.path.join(FIXTURES, src), os.path.join(root, dst))
    os.makedirs(os.path.join(root, "clean"), exist_ok=True)
    out = os.path.join(root, "clean", "crsp.parquet").replace("\\", "/")
    duckdb.sql(f"COPY (SELECT i AS permno, i * 0.5 AS ret, 'firm ' || i AS name FROM range(5000000) t(i)) "
               f"TO '{out}' (FORMAT parquet)")

    write(root, "code/01_clean.do", "* clean Compustat\nglobal raw \"raw\"\nuse \"$raw/funda.dta\", clear // load\n"
          "/* keep the\n   main items */\nkeep gvkey fyear at lt\ngen leverage = lt / at\n"
          "save \"clean/funda_clean.dta\", replace\n")
    write(root, "code/02_merge.py", "import pandas as pd\n\ncrsp = pd.read_csv(\"raw/crsp_msf.csv\")\n"
          "crsp.to_parquet(\"clean/crsp.parquet\")\nfunda = pd.read_stata(\"clean/funda_clean.dta\")\n"
          "names = pd.read_json(\"raw/funda.json\")\n")
    write(root, "code/03_plot.R", "library(arrow)\ncrsp <- read_parquet(\"clean/crsp.parquet\")\n"
          "ggsave(\"figures/returns.pdf\")\nwrite.csv(crsp, \"out/summary.csv\")\n")
    write(root, "code/04_tables.do", "use \"clean/funda_clean.dta\", clear\nreg leverage at\neststo m1\n"
          "esttab m1 using \"tables/t1.tex\", replace\n")
    write(root, "code/05_summary.sql", "-- monthly summary\nCOPY (SELECT ticker, avg(ret) AS ret FROM "
          "'raw/crsp_msf.csv' GROUP BY 1) TO 'out/by_ticker.parquet' (FORMAT parquet);\n")
    nb = {"cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Explore\n", "Read the **monthly** file."]},
        {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": 1, "source": ["import pandas as pd\n"]},
        {"cell_type": "code", "metadata": {}, "execution_count": 2,
         "outputs": [{"output_type": "execute_result", "execution_count": 2, "metadata": {},
                      "data": {"text/plain": ["   permno  ret\n", "0   10000  0.1"]}}],
         "source": ["msf = pd.read_csv('raw/crsp_msf.csv')\n", "msf.head()"]}],
        "metadata": {"kernelspec": {"name": "python3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    write(root, "code/06_explore.ipynb", json.dumps(nb, indent=1))
    write(root, "paper/main.tex", "\\documentclass{article}\n\\begin{document}\n\\input{../tables/t1}\n"
          "\\includegraphics{../figures/returns}\n\\end{document}\n")
    write(root, "notes/meeting.md", "# Meeting notes\n\nUse **winsorized** returns; check the `funda_clean` merge.\n")
    write(root, "notes/todo.txt", "Re-run the leverage regressions with industry fixed effects.\n")
    print(f"demo project written to {root}")


if __name__ == "__main__":
    main(sys.argv[1])
