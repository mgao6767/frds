"""Build the made-up files shown on frds.io's task pages (the Stata, SAS, SPSS,
Parquet and large CSV viewers, and a Stata project's do-files).

    python scripts/site-task-demo.py <target-folder>

It writes two projects into the target folder: `files`, one dataset of each
kind, and `stata-project`, a small Stata project of do-files and the data they
read and write. Every number is random and every name generic. The SAS and
SPSS files are written by R's haven package (Rscript must be on the PATH,
with haven installed); the rest by DuckDB.

Give it a neutral folder, as the paths show in the screenshots (on Windows,
C:/Users/Public/frds-demo).
"""

import os
import shutil
import subprocess
import sys
import tempfile

import duckdb


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(text)


def sql_path(path):
    return path.replace("\\", "/").replace("'", "''")


# A panel of 4,000 made-up firms over 1995 to 2024, as an annual accounting file would have it.
FIRMS = """
    SELECT 100000 + f AS firm_id, 1995 + y AS fyear,
           'FIRM ' || lpad(f::VARCHAR, 4, '0') AS conm,
           (ARRAY['2834','3674','4911','6021','7372','5812','2911','3711'])[1 + f % 8] AS sic,
           round(exp(4 + 3 * (hash(f) % 1000) / 1000.0 + 0.05 * y + random()), 3) AS at,
           round(exp(3 + 3 * (hash(f) % 1000) / 1000.0 + 0.05 * y + random()), 3) AS sale,
           round((random() - 0.3) * 200, 3) AS ni,
           round(random() * 0.6, 4) AS lev,
           CASE WHEN random() < 0.08 THEN NULL ELSE round(random() * 3, 4) END AS bm
    FROM range(4000) a(f), range(30) b(y)
    WHERE random() < 0.85
"""


def r(script):
    """Runs R code from a file: Rscript has crashed on long code given with -e."""
    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False, encoding="utf-8") as f:
        f.write(script)
    try:
        subprocess.run(["Rscript", f.name], check=True)
    finally:
        os.remove(f.name)


def files(root):
    out = os.path.join(root, "files")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    con = duckdb.connect()
    con.execute("SELECT setseed(0.42)")
    con.execute(f"CREATE TABLE firms AS {FIRMS}")
    con.execute(f"COPY firms TO '{sql_path(os.path.join(out, 'firms.csv'))}' (HEADER)")
    # Monthly returns of 6,000 made-up stocks, 1990 to 2024.
    con.execute(f"""COPY (SELECT 10000 + s AS stock_id, (DATE '1990-01-31' + INTERVAL (m) MONTH)::DATE AS date,
                         round((random() - 0.49) * 0.3, 6) AS ret, round(5 + random() * 120, 2) AS prc,
                         (1000 + hash(s) % 90000)::BIGINT AS shrout, (ARRAY[1, 2, 3])[1 + s % 3] AS exchcd
                  FROM range(6000) a(s), range(420) b(m))
                  TO '{sql_path(os.path.join(out, 'stock_returns_monthly.parquet'))}' (FORMAT parquet)""")
    # Trades of a made-up day, 30 million rows: a CSV too large for a spreadsheet.
    con.execute(f"""COPY (SELECT 'TICK' || lpad((t % 3000)::VARCHAR, 4, '0') AS symbol,
                         TIMESTAMP '2024-03-15 09:30:00' + INTERVAL (t * 780 // 1000) MILLISECOND AS time,
                         round(10 + (hash(t % 3000) % 4000) / 10.0 + random(), 2) AS price,
                         (1 + (hash(t) % 50)) * 100 AS size, (ARRAY['N','Q','P','Z','K'])[1 + t % 5] AS exchange
                  FROM range(30000000) a(t))
                  TO '{sql_path(os.path.join(out, 'trades_2024-03-15.csv'))}' (HEADER)""")
    csv = sql_path(os.path.join(out, "firms.csv"))
    labelled = f"""
      library(haven)
      d <- read.csv('{csv}', colClasses = c(sic = 'character'))
      labels <- c(firm_id = 'Firm identifier', fyear = 'Fiscal year', conm = 'Company name',
                  sic = 'Standard industrial classification code', at = 'Total assets (millions)',
                  sale = 'Sales (millions)', ni = 'Net income (millions)', lev = 'Book leverage',
                  bm = 'Book-to-market ratio')
      for (v in names(labels)) attr(d[[v]], 'label') <- labels[[v]]
    """
    r(labelled + f"write_dta(d, '{sql_path(os.path.join(out, 'firm_financials.dta'))}', version = 15)")
    r(labelled + f"suppressWarnings(write_sas(d, '{sql_path(os.path.join(out, 'annual_fundamentals.sas7bdat'))}'))")
    r(f"""
      library(haven)
      set.seed(7)
      n <- 5000
      s <- data.frame(
        id = 1:n,
        wave = sample(1:4, n, TRUE),
        age = sample(18:80, n, TRUE),
        income = round(exp(rnorm(n, 10.8, 0.6))),
        savings_rate = round(runif(n, -0.1, 0.4), 3),
        risk_tolerance = sample(1:7, n, TRUE),
        owns_stocks = sample(0:1, n, TRUE),
        interview_date = as.Date('2024-01-01') + sample(0:300, n, TRUE)
      )
      labels <- c(id = 'Respondent ID', wave = 'Survey wave', age = 'Age in years', income = 'Household income',
                  savings_rate = 'Share of income saved', risk_tolerance = 'Risk tolerance, 1 (low) to 7 (high)',
                  owns_stocks = 'Owns stocks directly', interview_date = 'Date of interview')
      for (v in names(labels)) attr(s[[v]], 'label') <- labels[[v]]
      write_sav(s, '{sql_path(os.path.join(out, 'household_survey_2024.sav'))}')
    """)
    os.remove(os.path.join(out, "firms.csv"))


DOFILES = {
    "code/master.do": """* Runs the project from raw data to tables.
global root "C:/Users/Public/frds-demo/stata-project"
global raw "$root/data/raw"
global clean "$root/data/clean"
global out "$root/output"

do "$root/code/01_clean_financials.do"
do "$root/code/02_clean_returns.do"
do "$root/code/03_merge.do"
do "$root/code/04_tables.do"
""",
    "code/01_clean_financials.do": """* Annual accounting data: keep industrial firms, build leverage.
use "$raw/firm_financials.dta", clear
drop if inrange(real(sic), 6000, 6999)
gen book_leverage = lev
winsor2 book_leverage, cuts(1 99) replace
save "$clean/financials_clean.dta", replace
""",
    "code/02_clean_returns.do": """* Monthly returns to annual returns.
use "$raw/stock_returns_monthly.dta", clear
gen fyear = year(date)
collapse (sum) ret, by(stock_id fyear)
save "$clean/returns_annual.dta", replace
""",
    "code/03_merge.do": """* Link returns to accounting data and build the panel.
use "$clean/financials_clean.dta", clear
merge 1:1 firm_id fyear using "$raw/firm_stock_link.dta", keep(match) nogen
merge 1:1 stock_id fyear using "$clean/returns_annual.dta", keep(match) nogen
save "$clean/panel.dta", replace
""",
    "code/04_tables.do": """* Summary statistics and the main regression.
use "$clean/panel.dta", clear
estpost summarize book_leverage ret bm
esttab using "$out/table1_summary.tex", replace
reghdfe ret book_leverage bm, absorb(firm_id fyear)
esttab using "$out/table2_leverage.tex", replace
graph twoway scatter ret book_leverage
graph export "$out/figure1.pdf", replace
""",
}


def stata_project(root):
    out = os.path.join(root, "stata-project")
    shutil.rmtree(out, ignore_errors=True)
    for rel, text in DOFILES.items():
        write(out, rel, text)
    con = duckdb.connect()
    con.execute("SELECT setseed(0.17)")
    raw, clean = os.path.join(out, "data", "raw"), os.path.join(out, "data", "clean")
    os.makedirs(raw)
    os.makedirs(clean)
    os.makedirs(os.path.join(out, "output"))
    con.execute(f"CREATE TABLE firms AS {FIRMS}")
    con.execute("""CREATE TABLE returns AS SELECT 10000 + s AS stock_id, (DATE '1995-01-31' + INTERVAL (m) MONTH)::DATE AS date,
                   round((random() - 0.49) * 0.3, 6) AS ret FROM range(4000) a(s), range(360) b(m)""")
    tables = {
        "firms": os.path.join(raw, "firm_financials.csv"),
        "returns": os.path.join(raw, "stock_returns_monthly.csv"),
    }
    for t, p in tables.items():
        con.execute(f"COPY {t} TO '{sql_path(p)}' (HEADER)")
    con.execute(f"""COPY (SELECT DISTINCT firm_id, fyear, firm_id - 90000 AS stock_id FROM firms)
                  TO '{sql_path(os.path.join(raw, 'firm_stock_link.csv'))}' (HEADER)""")
    names = ["firm_financials", "stock_returns_monthly", "firm_stock_link"]
    for n in names:
        r(f"library(haven); write_dta(read.csv('{sql_path(os.path.join(raw, n + '.csv'))}'), '{sql_path(os.path.join(raw, n + '.dta'))}', version = 15)")
    for n in names:
        os.remove(os.path.join(raw, n + ".csv"))
    # The outputs, as a run of the do-files leaves them: the cleaned data and the tables.
    rawp, cleanp = sql_path(raw), sql_path(clean)
    r(f"""
      library(haven)
      f <- read_dta('{rawp}/firm_financials.dta')
      f <- f[f$sic != '6021', ]
      f$book_leverage <- pmin(pmax(f$lev, 0.01), 0.59)
      write_dta(f, '{cleanp}/financials_clean.dta', version = 15)
      m <- read_dta('{rawp}/stock_returns_monthly.dta')
      m$fyear <- as.integer(substr(m$date, 1, 4))
      a <- aggregate(ret ~ stock_id + fyear, data = m, FUN = sum)
      write_dta(a, '{cleanp}/returns_annual.dta', version = 15)
      l <- read_dta('{rawp}/firm_stock_link.dta')
      p <- merge(merge(f, l, by = c('firm_id', 'fyear')), a, by = c('stock_id', 'fyear'))
      write_dta(p, '{cleanp}/panel.dta', version = 15)
    """)
    write(out, "output/table1_summary.tex", "% Table 1: summary statistics\n")
    write(out, "output/table2_leverage.tex", "% Table 2: leverage and returns\n")


if __name__ == "__main__":
    target = sys.argv[1]
    files(target)
    stata_project(target)
    print("Built", target)
