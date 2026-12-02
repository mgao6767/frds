"""Build the made-up research project shown in the frds.io screenshots.

    python scripts/site-demo.py <target-folder>

Every number in it is random. The names are generic on purpose: the project
looks like real empirical work without showing, or seeming to show, any
licensed data.

Needs pandas, pyarrow, openpyxl and duckdb.
"""

import json
import os
import random
import shutil
import sys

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
    write(root, "paper/main.tex", "\\documentclass{article}\n\\title{Momentum and Leverage}\n\\begin{document}\n\\maketitle\n"
          "\\section{Results}\nTable~\\ref{tab:main} reports the main regressions.\n\\input{../output/tables/table1}\n"
          "\\input{../output/tables/table3}\n\\includegraphics{../output/figures/fig1_momentum}\n\\end{document}\n")
    write(root, "notes/referee_response.md", "# Response to referee 2\n\n1. *Where does `book_leverage` come from?* "
          "Built in `code/01_clean_financials.do` from total liabilities over total assets, winsorised at 1% and 99%.\n"
          "2. Re-run Table 3 with industry fixed effects.\n")
    write(root, "notes/todo.md", "- Check the merge in 04_regressions.do\n- Which financials file is current: firm_financials.dta or firm_financials_old.dta?\n")
    print(f"demo project written to {root}")


if __name__ == "__main__":
    main(sys.argv[1])
