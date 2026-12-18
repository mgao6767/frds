"""Build the made-up research project shown in the frds.io screenshots.

    python scripts/site-demo.py <target-folder> [--papers-from <papers.sqlite> [--papers-only]]

Every number in it is random. The names are generic on purpose: the project
looks like real empirical work without showing, or seeming to show, any
licensed data.

Needs pandas, pyarrow, openpyxl, python-docx and duckdb.

It has an older draft of the paper to compare with, and a few problems
planted in the annual financials for Data check to find. For frds Pro's
screenshots, --papers-from adds a literature folder of 10 real articles,
open access under CC BY (the list, with each one's DOI, is
scripts/site-papers.json; needs pypdf), copied from a frds library that has
them (its papers.sqlite, opened read-only); --papers-only adds just them to a
project written before. Nothing is downloaded.

"""

import io
import json
import os
import random
import shutil
import sys
import time

import duckdb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "src-tauri", "tests", "fixtures")


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(text)


def literature(root, library):
    """A literature folder of real articles, open access under CC BY (scripts/site-papers.json): each copied
    from a frds library's own copy of it, found by its DOI (the library's papers.sqlite, opened read-only).
    Their title and authors are set in the PDF's information from the journal's record, as some copies carry
    a cover page or none."""
    import sqlite3

    from pypdf import PdfReader, PdfWriter

    papers = json.load(open(os.path.join(HERE, "site-papers.json"), encoding="utf-8"))
    db = sqlite3.connect("file:" + library.replace("\\", "/") + "?mode=ro", uri=True)
    for p in papers:
        doi = p["doi"].lower().removeprefix("https://doi.org/")
        copies = [r[0] for r in db.execute(
            "SELECT c.path FROM copies c JOIN papers x ON x.id = c.paper WHERE lower(x.doi) IN (?, ?)", (doi, "https://doi.org/" + doi))]
        copy = next((c for c in copies if os.path.isfile(c)), None)
        if copy is None:
            raise SystemExit(f"{p['file']}: no copy of {p['doi']} in the library")
        with open(copy, "rb") as f:
            data = f.read()
        if not data.startswith(b"%PDF-"):
            raise SystemExit(f"{p['file']}: the library's copy is not a PDF")
        writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
        writer.add_metadata({"/Title": p["title"], "/Author": "; ".join(p["authors"]), "/CreationDate": f"D:{p['year']}0601000000"})
        out = os.path.join(root, "literature", p["file"])
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
            writer.write(f)
        # The year the article was published, as frds takes a PDF's year.
        t = time.mktime((p["year"], 6, 1, 0, 0, 0, 0, 0, -1))
        os.utime(out, (t, t))
    print(f"{len(papers)} articles copied into literature/")


def settle_times(root):
    """Files dated as a project's would be, over two months, so the Timeline has
    a story: the raw data downloaded in one sitting, then each script edited and
    run, what it makes a few minutes after it. Table 3 is left from before
    04_regressions.do was changed for the referee, so frds says it may be out of
    date. Days ago, plus hours, for each file; anything not named keeps its
    folder's age."""
    now = time.time()
    when = lambda d: now - d * 86400
    ages = {
        "data/raw/firm_financials_old.dta": 74.1,
        "data/raw/firm_financials.dta": 58.30, "data/raw/stock_returns_monthly.parquet": 58.29,
        "data/raw/analyst_forecasts.csv": 58.28, "data/raw/factors.xlsx": 58.27,
        # Given by a co-author, not made by any script here.
        "data/clean/leverage_annual.dta": 51.6,
        "README.md": 44.2,
        "notebooks/explore.ipynb": 37.4,
        "code/01_clean_financials.do": 21.25, "data/clean/financials.dta": 21.24,
        "code/02_build_panel.py": 17.15, "data/clean/panel.parquet": 17.14,
        "code/03_momentum.R": 13.10, "output/momentum_deciles.csv": 13.09, "output/figures/fig1_momentum.pdf": 13.09,
        "code/05_summary.sql": 9.30, "output/summary_by_industry.parquet": 9.29, "output/tables/table1.tex": 9.29,
        "code/00_master.do": 9.2,
        "output/tables/table3.tex": 6.4,
        "notes/todo.md": 4.1,
        "notes/referee_response.md": 2.35, "code/04_regressions.do": 2.3,
        "paper/referee_response.docx": 1.4,
        "paper/main.tex": 0.9, "paper/main.pdf": 0.89,
    }
    folders = [("data/raw", 58), ("code", 9), ("notebooks", 37), ("data/clean", 21), ("output", 9), ("paper", 1), ("notes", 4)]
    for folder, age in folders:
        for d, _, files in os.walk(os.path.join(root, folder)):
            for f in files:
                os.utime(os.path.join(d, f), (when(age), when(age)))
    for rel, age in ages.items():
        if os.path.exists(os.path.join(root, rel)):
            os.utime(os.path.join(root, rel), (when(age), when(age)))
    # The first draft is the older file, a month before.
    old = os.path.getmtime(os.path.join(root, "paper", "main.tex")) - 30 * 86400
    os.utime(os.path.join(root, "paper", "main_v1.tex"), (old, old))
    # The papers of the literature, saved now and then.
    lit = os.path.join(root, "literature")
    if os.path.isdir(lit):
        for i, f in enumerate(sorted(os.listdir(lit))):
            t = when(66 - i * 3.1)
            os.utime(os.path.join(lit, f), (t, t))


def word_draft(path):
    """The response to the referees, in Word, as co-authors pass it around."""
    from docx import Document
    from docx.shared import Pt

    d = Document()
    d.styles["Normal"].font.size = Pt(11)
    d.add_heading("Response to the referees", level=1)
    d.add_paragraph("Momentum and leverage, second round. We thank both referees for their careful reading. "
                    "Our answers follow each comment; page numbers refer to the revised manuscript.")
    d.add_heading("Referee 2", level=2)
    d.add_paragraph("Where does book_leverage come from?", style="List Number")
    d.add_paragraph("It is built in code/01_clean_financials.do as total liabilities over total assets, "
                    "winsorised at the 1st and 99th percentiles. The new footnote 7 says so.")
    d.add_paragraph("Please add industry fixed effects to Table 3.", style="List Number")
    d.add_paragraph("Done. The coefficient on leverage barely moves:")
    t = d.add_table(rows=1, cols=3)
    t.style = "Table Grid"
    for c, h in zip(t.rows[0].cells, ["", "Original", "Industry FE"]):
        c.text = h
    for row in [("Leverage", "0.112**", "0.104**"), ("", "(0.051)", "(0.049)"), ("Observations", "24,060", "24,060")]:
        for c, v in zip(t.add_row().cells, row):
            c.text = v
    d.add_paragraph("")
    d.add_paragraph("Is the sample free of duplicated firm-years?", style="List Number")
    d.add_paragraph("We found 60 firm-years saved twice in the raw financials and dropped them; nothing else changes.")
    d.save(path)


def main(root):
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root)
    rng = np.random.default_rng(7)
    random.seed(7)
    p = lambda rel: os.path.join(root, rel).replace("\\", "/")
    for d in ["data/raw", "data/clean", "output/tables", "output/figures", "code", "notebooks", "paper", "notes"]:
        os.makedirs(p(d), exist_ok=True)

    write(root, "README.md", "# Momentum and leverage\n\nReplication files for the paper. Run `code/00_master.do` from the project folder.\n"
          "\nAll data here are synthetic.\n")

    # Raw data: monthly stock returns, firm financials, analyst forecasts, macro factors.
    duckdb.sql(f"""COPY (
        SELECT 10000 + (i % 4000) AS firm_id,
               DATE '1995-01-31' + INTERVAL (i // 4000) MONTH AS month,
               round((random() - 0.49) * 0.24, 5) AS ret,
               round(5 + random() * 300, 2) AS price,
               (1000 + random() * 900000)::BIGINT AS shares,
               ['Manufacturing', 'Retail', 'Finance', 'Tech', 'Energy', 'Health'][1 + i % 6] AS industry
        FROM range(1200000) t(i)) TO '{p("data/raw/stock_returns_monthly.parquet")}' (FORMAT parquet)""")

    n = 24000
    fin = pd.DataFrame({
        "firm_id": rng.integers(10000, 14000, n),
        "fyear": rng.integers(1995, 2025, n),
        "assets": rng.lognormal(7, 1.5, n).round(1),
        "liabilities": rng.lognormal(6.5, 1.5, n).round(1),
        "sales": rng.lognormal(6.8, 1.4, n).round(1),
        "rnd": np.where(rng.random(n) < 0.4, np.nan, rng.lognormal(3, 1, n).round(2)),
    })
    # What Data check should find: R&D coded -99 for missing, one total assets entered in thousands, and a
    # block of rows saved twice.
    fin.loc[rng.choice(n, 140, replace=False), "rnd"] = -99
    fin.loc[1234, "assets"] = round(fin.loc[1234, "assets"] * 1000, 1)
    fin = pd.concat([fin, fin.iloc[5000:5060]], ignore_index=True)
    labels = {"firm_id": "Firm identifier", "fyear": "Fiscal year", "assets": "Total assets ($m)",
              "liabilities": "Total liabilities ($m)", "sales": "Net sales ($m)", "rnd": "R&D expense ($m)"}
    fin.to_stata(p("data/raw/firm_financials.dta"), write_index=False, variable_labels=labels, version=118)
    # The same file saved twice, as happens.
    shutil.copy(p("data/raw/firm_financials.dta"), p("data/raw/firm_financials_old.dta"))

    m = 60000
    pd.DataFrame({
        "firm_id": rng.integers(10000, 14000, m),
        "fpe": pd.to_datetime("2000-01-31") + pd.to_timedelta(rng.integers(0, 9000, m), "D"),
        "eps_mean": rng.normal(1.2, 0.9, m).round(3),
        "n_analysts": rng.integers(1, 30, m),
    }).to_csv(p("data/raw/analyst_forecasts.csv"), index=False)
    months = pd.date_range("1995-01-31", periods=360, freq="ME")
    pd.DataFrame({"month": months, "mkt_rf": rng.normal(0.006, 0.045, 360).round(4),
                  "smb": rng.normal(0.002, 0.03, 360).round(4), "hml": rng.normal(0.003, 0.03, 360).round(4),
                  "rf": rng.uniform(0, 0.004, 360).round(4)}).to_excel(p("data/raw/factors.xlsx"), index=False)

    # Outputs the scripts write, so the links resolve.
    clean = fin.assign(book_leverage=(fin.liabilities / fin.assets).round(4))
    clean.to_stata(p("data/clean/financials.dta"), write_index=False,
                   variable_labels={**labels, "book_leverage": "Book leverage"}, version=118)
    duckdb.sql(f"""COPY (SELECT r.*, round(random(), 4) AS lev, round((random() - 0.5) * 0.6, 4) AS mom_12_2
        FROM '{p("data/raw/stock_returns_monthly.parquet")}' r) TO '{p("data/clean/panel.parquet")}' (FORMAT parquet)""")
    pd.DataFrame({"firm_id": rng.integers(10000, 14000, 2000), "lev": rng.random(2000).round(4)}).to_stata(
        p("data/clean/leverage_annual.dta"), write_index=False, variable_labels={"firm_id": "Firm identifier", "lev": "Book leverage"}, version=118)
    pd.DataFrame({"decile": range(1, 11), "mean_ret": rng.normal(0.008, 0.004, 10).round(4)}).to_csv(p("output/momentum_deciles.csv"), index=False)
    write(root, "output/tables/table3.tex", "\\begin{tabular}{lcc}\n\\hline\n & (1) & (2) \\\\\nLeverage & 0.112** & 0.098* \\\\\n\\hline\n\\end{tabular}\n")
    write(root, "output/tables/table1.tex", "\\begin{tabular}{lrr}\n\\hline\nVariable & Mean & SD \\\\\n\\hline\n\\end{tabular}\n")
    shutil.copy(os.path.join(FIXTURES, "paper_xmp.pdf"), p("output/figures/fig1_momentum.pdf"))
    shutil.copy(os.path.join(FIXTURES, "paper_xmp.pdf"), p("paper/main.pdf"))

    # Code.
    write(root, "code/00_master.do", "* Runs the whole project, from raw data to the tables.\n"
          "version 18\nset more off\n\n"
          "do \"code/01_clean_financials.do\"\nshell python code/02_build_panel.py\ndo \"code/04_regressions.do\"\n")
    write(root, "code/01_clean_financials.do", "* Clean the annual financials and build book leverage.\n"
          "use \"data/raw/firm_financials.dta\", clear\n\n* Drop firms with no assets.\ndrop if assets <= 0 | missing(assets)\n"
          "gen book_leverage = liabilities / assets\nlabel variable book_leverage \"Book leverage\"\n"
          "winsor2 book_leverage, cuts(1 99) replace\n\nsave \"data/clean/financials.dta\", replace\n")
    write(root, "code/02_build_panel.py", "\"\"\"Merge monthly returns with the latest annual financials.\"\"\"\n"
          "import pandas as pd\n\nreturns = pd.read_parquet(\"data/raw/stock_returns_monthly.parquet\")\n"
          "financials = pd.read_stata(\"data/clean/financials.dta\")\n\n\n"
          "def momentum(df, window=12, skip=1):\n    \"\"\"Cumulative return over months t-12 to t-2.\"\"\"\n"
          "    g = df.sort_values(\"month\").groupby(\"firm_id\")[\"ret\"]\n"
          "    return g.transform(lambda r: (1 + r).rolling(window - skip).apply(lambda x: x.prod()).shift(skip) - 1)\n\n\n"
          "panel = returns.merge(financials, on=\"firm_id\", how=\"left\")\npanel[\"lev\"] = panel[\"book_leverage\"]\n"
          "panel[\"mom_12_2\"] = momentum(panel)\npanel.to_parquet(\"data/clean/panel.parquet\")\n")
    write(root, "code/03_momentum.R", "# Momentum deciles and the figure.\nlibrary(arrow)\nlibrary(dplyr)\nlibrary(ggplot2)\n\n"
          "panel <- read_parquet(\"data/clean/panel.parquet\")\n"
          "deciles <- panel %>% mutate(decile = ntile(mom_12_2, 10)) %>% group_by(decile) %>% summarise(mean_ret = mean(ret, na.rm = TRUE))\n"
          "write.csv(deciles, \"output/momentum_deciles.csv\", row.names = FALSE)\n"
          "ggplot(deciles, aes(decile, mean_ret)) + geom_col()\nggsave(\"output/figures/fig1_momentum.pdf\")\n")
    write(root, "code/04_regressions.do", "* Table 3: returns on leverage and momentum.\nuse \"data/clean/financials.dta\", clear\n"
          "merge 1:m firm_id using \"data/clean/leverage_annual.dta\", nogen\n\n"
          "reghdfe book_leverage sales rnd, absorb(firm_id fyear) cluster(firm_id)\neststo m1\n"
          "reghdfe book_leverage sales, absorb(firm_id fyear) cluster(firm_id)\neststo m2\n"
          "esttab m1 m2 using \"output/tables/table3.tex\", replace se star(* 0.10 ** 0.05 *** 0.01)\n")
    write(root, "code/05_summary.sql", "-- Summary statistics by industry for Table 1.\n"
          "COPY (\n  SELECT industry, count(*) AS firm_months, avg(ret) AS mean_ret, stddev(ret) AS sd_ret\n"
          "  FROM 'data/raw/stock_returns_monthly.parquet'\n  GROUP BY industry\n) TO 'output/summary_by_industry.parquet' (FORMAT parquet);\n")
    duckdb.sql(f"""COPY (SELECT industry, count(*) AS firm_months, avg(ret) AS mean_ret, stddev(ret) AS sd_ret
        FROM '{p("data/raw/stock_returns_monthly.parquet")}' GROUP BY industry) TO '{p("output/summary_by_industry.parquet")}' (FORMAT parquet)""")
    nb = {"cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# First look at the panel\n", "Distribution of **momentum** by industry."]},
        {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": 1,
         "source": ["import pandas as pd\n", "panel = pd.read_parquet('../data/clean/panel.parquet')\n", "panel.groupby('industry')['mom_12_2'].describe()"]}],
        "metadata": {"kernelspec": {"name": "python3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    write(root, "notebooks/explore.ipynb", json.dumps(nb, indent=1))
    paper = lambda v2: ("\\documentclass{article}\n\\title{Momentum and Leverage}\n\\begin{document}\n\\maketitle\n\n"
        "\\begin{abstract}\nWe show that the returns to momentum are " + ("lower" if v2 else "weaker") + " among highly levered firms"
        + (", and that the gap widens when funding is tight." if v2 else ".") + "\n\\end{abstract}\n\n"
        "\\section{Introduction}\nFirms that borrow more are more exposed to shocks to the supply of credit.\n"
        "We ask whether this exposure shows up in the returns to momentum strategies.\n\n"
        "\\section{" + ("Data and sample" if v2 else "Data") + "}\n\\label{sec:data}\n"
        "Monthly returns come from the stock file and annual financials from the firm file.\n"
        "Our sample runs from 1995 to " + ("2024" if v2 else "2020") + " and excludes financial firms.\n"
        + ("% TODO: ask coauthors whether to drop utilities too\n" if v2 else "")
        + "Leverage is total liabilities over total assets, winsorised at 1\\% and 99\\%.\n\n"
        "\\section{Results}\nTable~\\ref{tab:main} reports the main regressions.\n"
        + ("Momentum profits fall by half in the top leverage tercile.\n" if v2 else "")
        + "\\input{../output/tables/table1}\n\\input{../output/tables/table3}\n"
        "\\includegraphics{../output/figures/fig1_momentum}\n\\end{document}\n")
    write(root, "paper/main.tex", paper(True))
    write(root, "paper/main_v1.tex", paper(False))
    word_draft(p("paper/referee_response.docx"))
    if "--papers-from" in sys.argv:
        literature(root, sys.argv[sys.argv.index("--papers-from") + 1])
    write(root, "notes/referee_response.md", "# Response to referee 2\n\n1. *Where does `book_leverage` come from?* "
          "Built in `code/01_clean_financials.do` from total liabilities over total assets, winsorised at 1% and 99%.\n"
          "2. Re-run Table 3 with industry fixed effects.\n")
    write(root, "notes/todo.md", "- Check the merge in 04_regressions.do\n- Which financials file is current: firm_financials.dta or firm_financials_old.dta?\n")
    settle_times(root)
    print(f"demo project written to {root}")


if __name__ == "__main__":
    if "--papers-only" in sys.argv:
        # Only the literature folder, into a demo project written before.
        literature(sys.argv[1], sys.argv[sys.argv.index("--papers-from") + 1])
    else:
        main(sys.argv[1])
