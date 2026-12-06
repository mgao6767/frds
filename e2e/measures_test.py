"""End-to-end checks of Measures (frds Pro): the book on its page, an entry's
formula, fields and code in each language written for the project's own
files, the variants, the search, and the tab beside a dataset; on made-up
files in a folder of their own. Nothing is written to the project.

    python -X utf8 e2e/measures_test.py <frds.exe> <scratch-folder>

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import active_tab, invoke, tree_click  # noqa: E402
from compare_test import expand  # noqa: E402

PAGE = "document.querySelector('.tab-body:not([hidden]) .ms')"
PANEL = "document.querySelector('.tab-body:not([hidden]) .ms-panel')"


def make_project(root):
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "raw"))
    os.makedirs(os.path.join(root, "out"))
    # Compustat annual, with the columns of some measures and not of others (no ppent).
    with open(os.path.join(root, "raw", "funda.csv"), "w", encoding="utf-8") as f:
        f.write("gvkey,fyear,datadate,indfmt,datafmt,popsrc,consol,at,dltt,dlc,ceq,sale,ib\n")
        for firm in range(1, 6):
            for year in range(2015, 2021):
                f.write(f"{firm:06d},{year},{year}-12-31,INDL,STD,D,C,{100 * firm + year - 2000},{20 * firm},{5 * firm},{40 * firm},{80 * firm + year - 2010},{6 * firm}\n")
    # CRSP monthly, its columns in capitals as WRDS's file has them.
    with open(os.path.join(root, "raw", "crsp_msf.csv"), "w", encoding="utf-8") as f:
        f.write("PERMNO,DATE,RET,PRC,SHROUT\n")
        for stock in (10001, 10002):
            for m in range(24):
                f.write(f"{stock},{2019 + m // 12}-{m % 12 + 1:02d}-28,{0.01 * (m % 5 - 2):.2f},{-20.5 if m == 3 else 20 + m},{1000 + stock % 10}\n")
    # ExecuComp's annual compensation: three firms' executives, the first of each the chief executive.
    with open(os.path.join(root, "raw", "anncomp.csv"), "w", encoding="utf-8") as f:
        f.write("gvkey,co_per_rol,execid,year,tdc1,salary,ceoann\n")
        for firm in range(1, 4):
            for person in range(6):
                f.write(f"{firm:06d},{firm * 100 + person},{firm * 10 + person:05d},2020,{9000 - 1000 * person},{500 + 10 * person},{'CEO' if person == 0 else ''}\n")
    # Analysts' forecasts: a file frds knows, of a table the book has no measures of.
    with open(os.path.join(root, "raw", "ibes_statsum.csv"), "w", encoding="utf-8") as f:
        f.write("ticker,fpedats,statpers,meanest\nAAA,2020-12-31,2020-06-18,1.25\nBBB,2020-12-31,2020-06-18,0.40\n")
    with open(os.path.join(root, "out", "table1.csv"), "w", encoding="utf-8") as f:
        f.write("term,coef,se\nleverage,0.12,0.03\n")


def files_of(root):
    return sorted((os.path.relpath(os.path.join(d, f), root), os.path.getsize(os.path.join(d, f))) for d, _, fs in os.walk(root) for f in fs)


def main(exe, scratch):
    root = os.path.join(scratch, "measures-project")
    data = os.path.join(scratch, "measures-data")
    shutil.rmtree(data, ignore_errors=True)
    make_project(root)
    before = files_of(root)
    keys = os.path.join(scratch, "measures-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "test.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    key = node("issue", pem, "--name", "E2E Test", "--id", "T-1")
    shots = os.environ.get("FRDS_E2E_SHOTS")

    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public, "FRDS_KEYRING_SERVICE": "frds-e2e-test"})
    c = app.check
    ready = "/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')"
    button = "[...document.querySelectorAll('.toolbar-button')].find(b => /Measures/.test(b.innerText))"
    code = f"{PAGE}.querySelector('.ms-code pre').innerText"
    card = lambda name: f"[...{PAGE}.querySelectorAll('.ms-card')].find(b => b.querySelector('.ms-name').innerText === {json.dumps(name)})"
    language = lambda l: app.js(f"{PAGE}.querySelector('.ms-tab[data-language={l}]').click()")
    try:
        app.wait(ready, 60)
        c("without a licence, Measures is not on the toolbar", not app.js(f"!!{button}"))
        why = app.js("window.__TAURI_INTERNALS__.invoke('pro_measures_datasets', {}).then(() => null, e => String(e))")
        c("and its command is refused", bool(why))
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait(ready, 60)

        # What the app tells the plugin: the datasets that come from a known database.
        known = invoke(app, "pro_measures_datasets") or []
        by = {d["name"]: d for d in known}
        c("the project's Compustat and CRSP files are recognised, and the table of results is not", set(by) == {"funda.csv", "crsp_msf.csv", "ibes_statsum.csv", "anncomp.csv"})
        c("each with its columns as the file names them", "RET" in by.get("crsp_msf.csv", {}).get("columns", []) and "dltt" in by.get("funda.csv", {}).get("columns", []))

        # The page, from the toolbar.
        c("with one, Measures is on the toolbar", app.wait(f"!!{button}", 20))
        app.js(f"{button}.click()")
        c("its page lists the book by area", app.wait(f"{PAGE}?.querySelectorAll('.ms-card').length >= 15 && {PAGE}.querySelectorAll('.ms-area').length >= 5", 20))
        total = app.js(f"{PAGE}.querySelectorAll('.ms-card').length")
        c("and says how many measures there are", app.js(f"{PAGE}.querySelector('.ms-count').innerText") == f"{total} measures")
        # The groups down the left, as Settings lists its pages.
        groups = app.js(f"[...{PAGE}.querySelectorAll('.ms-groups button')].map(b => b.dataset.group)")
        c("the book's groups are listed down the left, all of it first", len(groups) >= 6 and groups[0] == "" and "Executives" in groups and app.js(f"{PAGE}.querySelector('.ms-groups button.on').dataset.group") == "")
        app.js(f"[...{PAGE}.querySelectorAll('.ms-groups button')].find(b => b.dataset.group === 'Executives').click()")
        c("a group shows its measures and no others", app.wait(f"!!{card('CEO pay slice')} && !{card('Book leverage')} && {PAGE}.querySelectorAll('.ms-card').length < {total}", 10))
        c("and the count beside each group adds up to the book", app.js(f"[...{PAGE}.querySelectorAll('.ms-groups button')].slice(1).reduce((n, b) => n + Number(b.querySelector('.ms-n').innerText), 0)") == total)
        app.js(f"{PAGE}.querySelector('.ms-groups button').click()")
        app.wait(f"!!{card('Book leverage')}", 10)
        c("a measure the project's data can make is marked, one it lacks a field of half marked", app.wait(f"!!{card('Book leverage')}.querySelector('.ms-dot.ready') && !!{card('Asset tangibility')}.querySelector('.ms-dot.partial')", 15))

        # An entry: its formula drawn, its fields, its code for the project's own file.
        app.js(f"{card('Book leverage')}.click()")
        c("an entry shows its formula typeset, as a fraction", app.wait(f"!!{PAGE}.querySelector('.ms-detail .ms-math .katex .mfrac') && {PAGE}.querySelector('.ms-detail h1').innerText === 'Book leverage'", 15))
        c("with what each field is on the field", app.js(f"[...{PAGE}.querySelectorAll('.ms-math [data-field]')].some(f => f.dataset.field === 'dltt' && f.title === 'Long-term debt, total')"))
        c("and the fonts it is set in come with the plugin", app.js("(document.getElementById('frds-measures-katex')?.textContent || '').includes('katex-fonts')"))
        c("its fields with what each is", "Long-term debt, total" in app.js(f"{PAGE}.querySelector('.ms-grid').innerText"))
        language("stata")
        txt = app.js(code)
        c("its Stata code loads the project's own file", 'import delimited "' in txt and "/raw/funda.csv" in txt)
        c("keeps the standard records and makes the measure", 'keep if indfmt == "INDL"' in txt and "gen double book_leverage = debt / (debt + ceq)" in txt)
        if shots:
            app.screenshot(os.path.join(shots, "measures-page.png"))
        language("python")
        txt = app.js(code)
        c("the Python code does the same, and guards the division", 'pd.read_csv("' in txt and 'df["book_leverage"] = df["debt"] / (df["debt"] + df["ceq"]).where(lambda s: s != 0)' in txt)
        language("sql")
        txt = app.js(code)
        c("the SQL reads the file by its path, as frds's Query does", "/raw/funda.csv'" in txt and 'nullif("debt" + "ceq", 0)' in txt)
        ran = invoke(app, "run_query", {"sql": txt})
        c("and runs in frds's own Query", bool(ran) and any(col.get("name") == "book_leverage" for col in ran.get("columns", [])))
        c("an entry says whether its code was run on real data", app.js(f"!!{PAGE}.querySelector('.ms-check')"))
        c("the tab is named Measures", active_tab(app) == "Measures")

        # Written for no file in particular.
        app.js(f"(() => {{ const s = {PAGE}.querySelector('.ms-pick'); s.value = ''; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
        language("r")
        txt = app.js(code)
        c("for no file in particular, the code loads nothing", "read_csv" not in txt and "book_leverage = debt / na_if(debt + ceq, 0)" in txt)

        # The language chosen stays for the next entry; the file's own names are used.
        language("python")
        app.js(f"{card('Momentum (months 12 to 2)')}.click()")
        app.wait(f"{PAGE}.querySelector('.ms-detail h1').innerText.startsWith('Momentum')", 10)
        txt = app.js(code)
        c("the next entry opens in the language last chosen", app.js(f"{PAGE}.querySelector('.ms-tab.on').innerText") == "Python")
        c("a recipe's code names the columns as the file does", 'df["RET"]' in txt and 'firm = df["PERMNO"]' in txt and 'parse_dates=["DATE"]' in txt)
        c("and says how it is built, in steps", app.js(f"{PAGE}.querySelectorAll('.ms-steps li').length") >= 3)
        ref = app.js(f"{PAGE}.querySelector('.ms-ref').innerText")
        c("with its sources, each with its authors' names, its journal, year, volume and pages", "Narasimhan Jegadeesh; Sheridan Titman" in ref and "Journal of Finance" in ref and "1993 48(1), 65–91" in ref)
        c("and a DOI to click, which opens the paper", app.js(f"{PAGE}.querySelector('.ms-ref button.ms-doi')?.dataset.doi") == "10.1111/j.1540-6261.1993.tb04702.x")
        why = app.js("window.__TAURI_INTERNALS__.invoke('pro_measures_open_doi', {doi: 'example.com/x'}).then(() => null, e => String(e))")
        c("only a DOI is opened", bool(why) and "not a DOI" in why)
        # Opening a paper opens the system's browser, so it is done only when asked for (FRDS_E2E_OPEN_DOI=1).
        if os.environ.get("FRDS_E2E_OPEN_DOI"):
            why = app.js("window.__TAURI_INTERNALS__.invoke('pro_measures_open_doi', {doi: '10.1111/j.1540-6261.1993.tb04702.x'}).then(() => null, e => String(e))")
            c("a DOI is handed to the system's browser", why is None)
        language("sql")
        ran = invoke(app, "run_query", {"sql": app.js(code)})
        c("a recipe's SQL, with a window over the months before, runs in frds's own Query too", bool(ran) and any(col.get("name") == "momentum" for col in ran.get("columns", [])))
        detail = app.js(f"{PAGE}.querySelector('.ms-detail').innerText")
        c("an entry names the published code its definition was read against, and how that code differs", bool(re.search("read against published code", detail, re.I)) and "Chen and Zimmermann (2022)" in detail and "Mom12m.do" in detail and bool(re.search("same formula", detail, re.I)) and "missing return as zero" in detail)
        # A measure of executives, summed within the firm and year, on the project's ExecuComp file.
        app.js(f"{card('CEO pay slice')}.click()")
        app.wait(f"{PAGE}.querySelector('.ms-detail h1').innerText.startsWith('CEO pay slice')", 10)
        txt = app.js(code)
        ran = invoke(app, "run_query", {"sql": txt})
        c("a measure of executives runs in frds's own Query on the project's ExecuComp file", "/raw/anncomp.csv'" in txt and bool(ran) and any(col.get("name") == "pay_slice" for col in ran.get("columns", [])))
        app.js(f"{card('Pay gap (tournament incentives)')}.click()")
        app.wait(f"{PAGE}.querySelector('.ms-detail h1').innerText.startsWith('Pay gap')", 10)
        c("an entry no published code was found for says so", "No published code was found" in app.js(f"{PAGE}.querySelector('.ms-detail').innerText"))
        # A comparison: drawn in a bracket, and made missing where a side is in each language.
        app.js(f"{card('Share repurchaser')}.click()")
        app.wait(f"{PAGE}.querySelector('.ms-detail h1').innerText.startsWith('Share repurchaser')", 10)
        txt = app.js(code)
        c("a comparison is drawn in a bracket, and its code gives missing where a side is", app.js(f"{PAGE}.querySelector('.ms-math .ms-eq').dataset.formula") == "repurchaser = prstkc > 0" and app.js(f"!!{PAGE}.querySelector('.ms-math .katex .mathbf')") and 'cast("prstkc" > 0 as integer)' in txt)
        language("python")

        # A variant.
        app.js(f"{card('Return on assets')}.click()")
        app.wait(f"{PAGE}.querySelector('.ms-detail h1').innerText === 'Return on assets'", 10)
        app.js(f"{PAGE}.querySelector('.ms-chip[data-variant=lagged]').click()")
        txt = app.js(code)
        c("a variant has its own formula and code", 'prev("at")' in txt and "drop_duplicates" in txt and app.js(f"/lag\\(at\\)/.test({PAGE}.querySelector('.ms-math .ms-eq:last-child').dataset.formula) && /t−1/.test({PAGE}.querySelector('.ms-math').innerText)"))

        # Search, and what the project's data can make.
        app.js(f"(() => {{ const i = {PAGE}.querySelector('.ms-bar input[type=search]'); i.value = 'novy 2013'; i.dispatchEvent(new Event('input', {{bubbles: true}})); }})()")
        c("the search finds a measure by its author and year", app.wait(f"{PAGE}.querySelectorAll('.ms-card').length === 1 && !!{card('Gross profitability')}", 10))
        app.js(f"(() => {{ const i = {PAGE}.querySelector('.ms-bar input[type=search]'); i.value = ''; i.dispatchEvent(new Event('input', {{bubbles: true}})); }})()")
        app.js(f"{PAGE}.querySelector('.ms-bar input[type=checkbox]').click()")
        c("the book can be narrowed to what the project's data can make", app.wait(f"(n => n > 3 && n < {total})({PAGE}.querySelectorAll('.ms-card').length) && !{card('Asset tangibility')} && !!{card('Sales growth')}", 10))
        app.js(f"{PAGE}.querySelector('.ms-bar input[type=checkbox]').click()")

        # Beside a dataset.
        expand(app, "raw")
        app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('funda.csv'))", 10)
        tree_click(app, "funda.csv")
        tab = "[...(document.querySelector('.tab-body:not([hidden])')?.querySelectorAll('.side-tabs button') || [])].find(b => b.innerText === 'Measures')"
        c("a dataset has a Measures tab", app.wait(f"!!{tab}", 20))
        app.js(f"{tab}.click()")
        c("which says where the file comes from and what it can make", app.wait(f"/Compustat/.test({PANEL}?.innerText || '') && /This file can make \\d+ measures/i.test({PANEL}.innerText)", 20))
        c("and what it lacks the columns of", app.js(f"/Asset tangibility\\s*lacks ppent/.test({PANEL}.innerText)"))
        app.js(f"{PANEL}.querySelector('.ms-row[data-measure=sales_growth]').click()")
        c("a measure opens where it is, with its code for this file", app.wait(f"/funda\\.csv/.test({PANEL}.querySelector('.ms-open .ms-code pre')?.innerText || '')", 10))
        if shots:
            app.screenshot(os.path.join(shots, "measures-dataset.png"))
        tree_click(app, "ibes_statsum.csv")
        app.wait(f"!!{tab}", 20)
        app.js(f"{tab}.click()")
        c("a file of a table the book has no measures of is told so, not that it lacks columns", app.wait(f"/I\\/B\\/E\\/S/.test({PANEL}?.innerText || '') && /no measures built from this table yet/.test({PANEL}.innerText)", 15))
        expand(app, "out")
        app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('table1.csv'))", 10)
        tree_click(app, "table1.csv")
        app.wait(f"!!{tab}", 20)
        app.js(f"{tab}.click()")
        c("a file from no known database is said to be so", app.wait(f"/does not recognise/.test({PANEL}?.innerText || '')", 15))

        c("nothing in the project was written or changed", files_of(root) == before)
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
