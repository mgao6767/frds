"""Build the made-up research project shown in the frds.io screenshots.

    python scripts/site-demo.py <target-folder>

Every number in it is random. The names are generic on purpose: the project
looks like real empirical work without showing, or seeming to show, any
licensed data.

Needs pandas, pyarrow, openpyxl and duckdb.

For frds Pro's screenshots it also has a literature folder of made-up papers
(their titles, authors and text invented; the databases they name are real),
an older draft of the paper to compare with, and a few problems planted in
the annual financials for Data check to find.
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
sys.path.insert(0, os.path.join(HERE, "..", "e2e"))
from literature_test import pdf  # noqa: E402  (a small PDF writer, no dependencies)


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(text)


def wrapped(text, width=70):
    """A paragraph as lines of the PDF's body, broken at spaces."""
    out, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            out.append((12, False, line))
            line = word
        else:
            line = f"{line} {word}".strip()
    return out + [(12, False, line)] if line else out


# Made-up papers: (file, title, authors, year, introduction, data section, results).
PAPERS = [
    ("momentum_funding.pdf", "Momentum Crashes and Funding Liquidity", "Ana Lima; Tom Berg", 2021,
     "Momentum strategies earn high average returns but crash when markets rebound. Earlier studies document these crashes using portfolio returns.",
     "We obtain monthly stock returns from CRSP and annual accounting data from Compustat. The sample covers common stocks listed on the NYSE, AMEX and Nasdaq from 1965 to 2022, and we exclude financial firms and utilities. Our final sample includes 2,310,450 firm-month observations.",
     "Momentum crashes are twice as deep when funding liquidity is scarce."),
    ("analyst_leverage.pdf", "Analyst Coverage and Leverage Choices", "Mei Sato", 2019,
     "Analysts produce information that lowers the cost of external finance. Prior work relates coverage to equity issuance.",
     "Analyst forecasts come from I/B/E/S, accounting data from Compustat and returns from CRSP. We keep firms followed by at least one analyst between 1990 and 2018 and winsorise all ratios at the 1st and 99th percentiles. The sample has 61,240 firm-year observations.",
     "Firms that lose an analyst cut their leverage by two percentage points."),
    ("covenants_investment.pdf", "Loan Covenants and Corporate Investment", "Rafael Ortiz; Ines Kohl", 2020,
     "Covenant violations shift control rights to lenders. Studies of bond markets using TRACE find that prices react to violations.",
     "Loan terms and covenants come from DealScan, matched to Compustat by borrower name. Our sample includes 18,900 loans to non-financial firms from 1996 to 2019.",
     "Investment falls by a fifth in the year after a violation."),
    ("say_on_pay.pdf", "Executive Pay after Say on Pay", "Hannah Vries", 2018,
     "Shareholders vote on pay in many countries. The first studies of these votes used small hand-collected samples.",
     "Pay data come from Execucomp and voting results from ISS Voting Analytics. We study firms in the S&P 1500 from 2006 to 2017. The sample includes 14,320 firm-year observations.",
     "Pay grows more slowly at firms whose plans receive low support."),
    ("cash_acquirers.pdf", "Acquisitions by Cash-Rich Firms", "Omar Haddad; Lena Fischer", 2017,
     "Firms with large cash holdings make more acquisitions. We ask whether these deals destroy value.",
     "Acquisitions come from the SDC Platinum database of mergers and acquisitions, accounting data from Compustat and stock returns from CRSP. The sample includes 9,870 completed deals announced between 1985 and 2015.",
     "Cash-rich bidders earn announcement returns one percentage point lower."),
    ("liquidity_earnings.pdf", "Intraday Liquidity around Earnings Announcements", "Jun Park", 2022,
     "Liquidity dries up before earnings news. Daily measures from CRSP miss the hours that matter.",
     "Trades and quotes come from TAQ, and announcement dates and forecasts from I/B/E/S. We study announcements from 2003 to 2020 by firms with daily trading. The sample includes 152,300 announcements.",
     "Spreads widen by a third in the hour before an announcement."),
    ("board_networks.pdf", "Board Networks and Corporate Policy", "Clara Nunes", 2016,
     "Directors who sit on several boards carry practices between firms.",
     "Director data come from BoardEx and accounting data from Compustat. The sample includes firms in the Russell 3000 from 2000 to 2014, and 31,480 firm-year observations.",
     "Firms linked by a director converge in their payout policies."),
    ("bond_liquidity.pdf", "Corporate Bond Liquidity after the Crisis", "Elena Rossi; Sam Okafor", 2020,
     "Dealers hold fewer bonds since the crisis. Studies of equity markets using TAQ find similar changes in market making.",
     "Bond trades come from enhanced TRACE and bond characteristics from Mergent FISD. Issuer data come from Compustat. The sample includes 21,600 bonds traded between 2005 and 2019.",
     "Trading costs rose for bonds that dealers held most."),
    ("short_interest.pdf", "Short Interest and Earnings Surprises", "Victor Lund", 2023,
     "Short sellers are thought to be informed. Earlier work relies on monthly short interest.",
     "Short interest comes from Compustat, earnings forecasts from I/B/E/S and returns from CRSP. We study 1,850,000 firm-month observations from 1990 to 2021, excluding stocks priced below five dollars.",
     "High short interest predicts negative surprises."),
    ("ownership_esg.pdf", "Institutional Ownership and Environmental Ratings", "Grace Liu; Ben Adler", 2022,
     "Investors increasingly screen on environmental ratings.",
     "Institutional holdings come from Thomson Reuters 13F filings, ratings from MSCI ESG and accounting data from Compustat. The sample includes 42,700 firm-year observations from 2006 to 2020.",
     "Ownership by large funds rises after a rating upgrade."),
    ("bank_lending.pdf", "Bank Capital and Small Business Lending", "Nora Hale", 2024,
     "Small firms depend on banks for credit.",
     "Bank balance sheets come from the Call Reports, and loans to small businesses from the Community Reinvestment Act data. We study commercial banks from 1997 to 2022, with 210,400 bank-year observations.",
     "Banks with less capital cut small business lending first."),
    ("leverage_cycles.pdf", "A Model of Leverage Cycles", "Paul Meyer", 2015,
     "We build a model in which leverage rises in booms and falls in busts. Empirical work using Compustat finds leverage to be countercyclical for small firms.",
     None,
     "The model matches the cyclicality of leverage across firm size."),
]


def literature(root):
    """A literature folder of made-up papers, one page each, for Literature."""
    for name, title, authors, year, intro, data, results in PAPERS:
        lines = [(18, True, title), (12, False, authors.replace("; ", " and ")), (11, False, f"Working paper, {year}")]
        lines += [(13, True, "1. Introduction")] + wrapped(intro)
        if data:
            lines += [(13, True, "2. Data and Sample")] + wrapped(data)
        else:
            lines += [(13, True, "2. The Model")] + wrapped("Firms choose leverage each period to trade the tax benefits of debt against the cost of default.")
        lines += [(13, True, "3. Results")] + wrapped(results)
        pdf(os.path.join(root, "literature", name), title, authors, lines, year=year)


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
    # The first draft is the older file, a month before.
    old = os.path.getmtime(p("paper/main.tex")) - 30 * 86400
    os.utime(p("paper/main_v1.tex"), (old, old))
    literature(root)
    write(root, "notes/referee_response.md", "# Response to referee 2\n\n1. *Where does `book_leverage` come from?* "
          "Built in `code/01_clean_financials.do` from total liabilities over total assets, winsorised at 1% and 99%.\n"
          "2. Re-run Table 3 with industry fixed effects.\n")
    write(root, "notes/todo.md", "- Check the merge in 04_regressions.do\n- Which financials file is current: firm_financials.dta or firm_financials_old.dta?\n")
    print(f"demo project written to {root}")


if __name__ == "__main__":
    main(sys.argv[1])
