"""End-to-end checks of context menus, split panes, search grouping, the HTML
viewer, highlighting what a search found, and path variables.

    python -X utf8 e2e/features_test.py <frds.exe> <scratch-folder>

Run shell_test.py first: it builds the demo project and second folder this
uses. Nothing here opens Explorer or another program: those menu items are
checked for being offered, and the commands behind them for what they refuse.
"""

import datetime
import json
import re
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import CTRL, active_tab, invoke, invoke_error, menu, root_title, tab_titles, tree_click  # noqa: E402

BODY = ".pane.focused .tab-body:not([hidden]), .pane:only-child .tab-body:not([hidden])"


def word_document(path):
    """A Word document: a heading, a link, a table, a footnote, and a picture on the internet (never fetched)."""
    import zipfile
    ns = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    body = (
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Cash holdings over the cycle</w:t></w:r></w:p>'
        '<w:p><w:r><w:t xml:space="preserve">We study how firms hold cash, </w:t></w:r>'
        '<w:hyperlink r:id="rLink"><w:r><w:t>see the data</w:t></w:r></w:hyperlink>'
        '<w:r><w:footnoteReference w:id="1"/></w:r></w:p>'
        '<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/></w:tblPr><w:tblGrid><w:gridCol w:w="3000"/><w:gridCol w:w="3000"/></w:tblGrid>'
        '<w:tr><w:tc><w:p><w:r><w:t>beta</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>0.42</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                   '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
                   '<Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/></Types>')
        z.writestr("_rels/.rels",
                   f'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr("word/_rels/document.xml.rels",
                   f'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rStyles" Type="{rel}/styles" Target="styles.xml"/>'
                   f'<Relationship Id="rNotes" Type="{rel}/footnotes" Target="footnotes.xml"/>'
                   f'<Relationship Id="rLink" Type="{rel}/hyperlink" Target="https://example.invalid/data" TargetMode="External"/></Relationships>')
        z.writestr("word/document.xml", f'<?xml version="1.0"?><w:document {ns}><w:body>{body}</w:body></w:document>')
        z.writestr("word/styles.xml",
                   f'<?xml version="1.0"?><w:styles {ns}><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
                   '<w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style></w:styles>')
        z.writestr("word/footnotes.xml",
                   f'<?xml version="1.0"?><w:footnotes {ns}><w:footnote w:id="1"><w:p><w:r><w:t>Compustat annual, 1980 to 2023.</w:t></w:r></w:p></w:footnote></w:footnotes>')


def context(app, selector_js):
    """Right-click an element; return the labels of the menu that opens."""
    app.js(f"""(() => {{ const el = {selector_js}; const r = el.getBoundingClientRect();
        el.dispatchEvent(new MouseEvent('contextmenu', {{bubbles: true, cancelable: true, clientX: r.left + 5, clientY: r.top + 5}})); }})()""")
    app.wait("!!document.querySelector('.context-menu')", 5)
    return app.js("[...document.querySelectorAll('.context-menu .menu-row')].map(r => (r.classList.contains('disabled') ? '-' : '') + r.firstChild.innerText)")


def choose(app, label):
    app.js(f"[...document.querySelectorAll('.context-menu .menu-row')].find(r => r.firstChild.innerText === {json.dumps(label)}).click()")


def row(name):
    return f"[...document.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)})"


def drag(app, source_js, target_js, at="center"):
    """Drag one element onto another with the page's own drag events."""
    app.js(f"""(() => {{
        const src = {source_js}, dst = {target_js}, dt = new DataTransfer();
        const r = dst.getBoundingClientRect();
        const x = {json.dumps(at)} === 'right' ? r.right - 10 : r.left + r.width / 2, y = r.top + r.height / 2;
        const ev = (t, el) => el.dispatchEvent(new DragEvent(t, {{bubbles: true, cancelable: true, dataTransfer: dt, clientX: x, clientY: y}}));
        ev('dragstart', src); ev('dragenter', dst); ev('dragover', dst); ev('drop', dst); ev('dragend', src);
    }})()""")


def explorer_windows():
    """Open File Explorer windows, as {handle: title}."""
    import ctypes
    from ctypes import wintypes
    u = ctypes.WinDLL("user32")
    out = {}

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        cls = ctypes.create_unicode_buffer(64)
        u.GetClassNameW(hwnd, cls, 64)
        if cls.value == "CabinetWClass" and u.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(260)
            u.GetWindowTextW(hwnd, title, 260)
            out[hwnd] = title.value
        return True

    u.EnumWindows(each, 0)
    return out


def openwith_pids():
    """Process ids of Windows' "How do you want to open this file?" picker."""
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq OpenWith.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    return {int(line.split('","')[1]) for line in out.splitlines() if line.startswith('"OpenWith.exe"')}


def close_window(hwnd):
    import ctypes
    ctypes.WinDLL("user32").PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE


def main(exe, scratch):
    # Long names, as the index stores them (not 8.3 names such as JANEDO~1).
    scratch = os.path.realpath(scratch)
    demo = os.path.join(scratch, "shell-demo")
    shared = os.path.join(scratch, "shell-shared")
    data = os.path.join(scratch, "features-data")
    shutil.rmtree(data, ignore_errors=True)
    with open(os.path.join(shared, "report.html"), "w", encoding="utf-8") as f:
        f.write("""<html><head><style>td { color: rgb(1, 2, 3); }</style></head><body>
<h1>Regression table</h1><table><tr><td>beta</td><td>0.42</td></tr></table>
<script>window.__pwned = 1</script><img src="x" onerror="window.__pwned = 2">
<a href="https://example.invalid/">vendor</a></body></html>""")
    word_document(os.path.join(shared, "draft.docx"))
    # An output made before the script that makes it changed: Lineage says it may be out of date.
    two_days = time.time() - 2 * 86400
    os.utime(os.path.join(demo, "clean", "crsp.parquet"), (two_days, two_days))
    with open(os.path.join(shared, "notes.docx"), "w", encoding="utf-8") as f:
        f.write("not a Word document")
    with open(os.path.join(shared, "report.qmd"), "w", encoding="utf-8") as f:
        f.write('---\ntitle: "Leverage report"\nauthor:\n  - name: A. Author\ndate: 2026-01-01\n---\n\n## Data\n\n'
                '::: {.callout-note}\nRead from `raw/crsp_msf.csv`.\n:::\n\n```{python}\n#| echo: false\nimport pandas as pd\n```\n')
    with open(os.path.join(shared, "master.do"), "w") as f:
        f.write('global root "C:/somewhere/else"\nuse "$base/raw/crsp_msf.csv", clear\nuse "$base/raw/funda.dta", clear\n')

    # A master do-file that picks the project folder by user name, as many do.
    me = os.environ.get("USERNAME") or os.environ.get("USER") or "me"
    with open(os.path.join(shared, "master_by_user.do"), "w") as f:
        f.write('if "`c(username)\'" == "someone_else" global proj "X:/not/here"\n'
                f'if "`c(username)\'" == "{me}" global proj "{demo.replace(os.sep, "/")}"\n'
                'use "$proj/raw/funda.dta", clear\n')

    # A small panel with one value a thousand times its firm's usual, for frds Pro.
    with open(os.path.join(shared, "outliers.csv"), "w") as f:
        f.write("firm,month,size,staff\n")
        for i in range(400):
            staff = -99 if i in (40, 90, 140, 190, 240) else 20 + (i * 31 % 17)
            f.write(f"{i % 8},{i // 8},{(1000 if i == 123 else 1) * (10 + i % 8 + (i * 7919 % 13) / 10)},{staff}\n")

    # A longer panel, sorted by firm, with errors where a small sample does not
    # read: for checking every row of a large file (made small for the test).
    with open(os.path.join(shared, "panel_long.csv"), "w") as f:
        f.write("firm,month,size,staff\n")
        for i in range(2000):
            staff = -99 if i in (1100, 1500, 1900) else 20 + (i * 31 % 17)
            f.write(f"{i // 50},{i % 50},{(1000 if i == 1730 else 1) * (10 + (i // 50) % 8 + (i * 7919 % 13) / 10)},{staff}\n")

    # CDS-like contracts: several series under each ticker, by tier and tenor,
    # the subordinated ones twelve times dearer; one contract has eight days
    # recorded a hundred times too large.
    with open(os.path.join(shared, "contracts.csv"), "w") as f:
        f.write("ticker,tier,tenor,day,spread\n")
        for k in range(40):
            for d in range(60):
                for tier, level in (("SNR", 1.0), ("SUB", 12.0)):
                    for j, tenor in enumerate(("1Y", "5Y", "10Y")):
                        v = (1 + k % 5) * level * (1 + 0.3 * j) * (1 + ((k * 31 + d * 17 + j * 7) % 11 - 5) / 100)
                        if k == 9 and tier == "SNR" and tenor == "5Y" and 30 <= d < 38:
                            v *= 100
                        f.write(f"T{k:02d},{tier},{tenor},2020-{1 + d // 28:02d}-{1 + d % 28:02d},{v:.4f}\n")

    # Kinds beyond panels, checked in every row: a series with one day a
    # hundred times too large, a table with rows copied, and the contracts
    # sorted by day, so each contract's rows are spread through the file.
    with open(os.path.join(shared, "contracts.csv")) as f:
        lines = f.read().splitlines()
    with open(os.path.join(shared, "contracts_by_day.csv"), "w") as f:
        f.write("\n".join([lines[0]] + sorted(lines[1:], key=lambda l: (l.split(",")[3], l))) + "\n")
    with open(os.path.join(shared, "series_long.csv"), "w") as f:
        f.write("date,price\n")
        start = datetime.date(1990, 1, 1)
        for d in range(3000):
            v = 100 * (1 + ((d * 37) % 23 - 11) / 1000) * (1.0002 ** d)
            f.write(f"{start + datetime.timedelta(days=d)},{v * (100 if d == 2100 else 1):.3f}\n")
    with open(os.path.join(shared, "table_copies.csv"), "w") as f:
        f.write("a,b,c,label\n")
        rows = [f"{i / 10},{(i * 104729) % 997},{(i * 31) % 211},{'xyz'[i % 3]}" for i in range(6000)]
        rows += [rows[100], rows[4200]]
        f.write("\n".join(rows) + "\n")

    # Daily prices with firm codes padded with zeros: one firm's codes later
    # written without them, two rows with low and high swapped, and one firm's
    # close held still for eight days. Parquet, so the codes stay text.
    # And the same prices with none of these, to be told what holds.
    import duckdb
    for name, faults in (("prices", True), ("prices_clean", False)):
        lines = ["firm,date,open,high,low,close,volume"]
        for k in range(20):
            p = 20.0 + k * 3
            for d in range(120):
                o = p * (1 + ((k * 7 + d * 13) % 9 - 4) / 1000)
                cl = o * (1 + ((k * 11 + d * 5) % 13 - 6.5) / 1000)
                if faults and k == 12 and 60 < d <= 67:
                    cl = prev
                hi, lo = max(o, cl) * 1.004, min(o, cl) * 0.996
                if faults and k == 5 and d in (30, 77):
                    hi, lo = lo, hi
                code = f"{100 + k * 37:06d}"
                if faults and k == 3 and d >= 90:
                    code = code.lstrip("0")
                lines.append(f"{code},{datetime.date(2021, 1, 1) + datetime.timedelta(days=d)},{o:.4f},{hi:.4f},{lo:.4f},{cl:.4f},{1000 + (k * 31 + d * 17) % 500}")
                prev = cl
                p = cl
        csv = os.path.join(scratch, name + ".csv")
        with open(csv, "w") as f:
            f.write("\n".join(lines) + "\n")
        duckdb.sql(f"COPY (SELECT * FROM read_csv('{csv}', types={{'firm': 'VARCHAR', 'date': 'DATE'}})) TO '{os.path.join(shared, name + '.parquet')}' (FORMAT parquet)")

    # A monthly panel with one month's rows stamped with the month before.
    with open(os.path.join(shared, "months.csv"), "w") as f:
        f.write("permno,month,size\n")
        for k in range(20):
            for m in range(50):
                f.write(f"{10000 + k},{30 if m == 31 else m},{10 + k + (k * 7 + m * 3) % 10 / 10}\n")

    # Yearly to 1999, quarterly from 2000, written newest first.
    dates = [datetime.date(y, 12, 31) for y in range(1980, 2000)] + [datetime.date(y, m, 30 if m in (6, 9) else 31) for y in range(2000, 2011) for m in (3, 6, 9, 12)]
    with open(os.path.join(shared, "mixed_freq.csv"), "w") as f:
        f.write("datadate,sales\n")
        for k, d in enumerate(reversed(dates)):
            f.write(f"{d},{100 + (k * 37) % 23}\n")

    # Trades by symbol in time order, several in a second, some alike; and firms' segments by year.
    with open(os.path.join(shared, "trades.csv"), "w") as f:
        f.write("time,symbol,price,size\n")
        t = datetime.datetime(2026, 3, 2, 9, 30)
        for k in range(4000):
            t += datetime.timedelta(seconds=(k * 7) % 3)
            s = (k * 13) % 12
            f.write(f"{t:%Y-%m-%d %H:%M:%S},S{s:02d},{50 + s + ((k * 31) % 7) / 100:.2f},{100 * (1 + (k * 17) % 5)}\n")
    with open(os.path.join(shared, "segments.csv"), "w") as f:
        f.write("gvkey,sid,fyear,sales\n")
        for g in range(120):
            for s in range(1 + g % 4):
                for y in range(2005, 2020):
                    f.write(f"{1000 + g},{s + 1},{y},{(10 + g + s * 3) * (1.05 ** (y - 2005)) * (1 + ((g * 7 + y * 3 + s) % 9 - 4) / 100):.3f}\n")

    # Firms' accounts: an industry fixed for each firm but one row, and assets that are
    # liabilities plus equity but in three rows.
    with open(os.path.join(shared, "accounts.csv"), "w") as f:
        f.write("gvkey,fyear,sic,at,lt,ceq\n")
        for g in range(60):
            for y in range(2010, 2020):
                lt = 100 + (g * 37 + y * 11) % 900
                ceq = 50 + (g * 13 + y * 7) % 500
                at = lt + ceq
                if (g, y) in ((4, 2013), (30, 2016), (51, 2011)):
                    at = round(at * 1.3, 2)
                sic = 9999 if (g, y) == (17, 2015) else 2000 + (g % 9) * 100
                f.write(f"{1000 + g},{y},{sic},{at},{lt},{ceq}\n")

    # Firms reporting at different frequencies: most by quarter, six by year.
    with open(os.path.join(shared, "firm_freq.csv"), "w") as f:
        f.write("gvkey,datadate,sales\n")
        for g in range(30):
            for y in range(2010, 2020):
                for m in ((12,) if g < 6 else (3, 6, 9, 12)):
                    f.write(f"{1000 + g},{datetime.date(y, m, 30 if m in (6, 9) else 31)},{100 + g + (g * 7 + y * 3 + m) % 10 / 10}\n")

    # A dataset panel from a plugin, installed as a user would.
    shutil.copytree(os.path.join(HERE, "plugins", "test.columns"), os.path.join(data, "plugins", "test.columns"))

    # frds Pro: a test signing key, which development builds accept (release
    # builds accept only the publisher's), and a key from a stranger's.
    keys = os.path.join(scratch, "features-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pro = {}
    for who in ("test", "stranger"):
        pem = os.path.join(keys, who + ".pem")
        node("keygen", pem)
        pro[who + "_public"] = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
        pro[who] = node("issue", pem, "--name", "E2E Test", "--id", "T-1")

    # Data check's read limits made small (development builds only), so a small file stands for a large one.
    app = App(exe, args=[demo], data_dir=data, env={"FRDS_POLAR_API": "http://127.0.0.1:9", "FRDS_LICENCE_TEST_KEY": pro["test_public"], "FRDS_PRO_BUDGET": "4000", "FRDS_PRO_CALIBRATION_ROWS": "500"})
    try:
        run(app, demo, shared)
        licence(app, demo, pro)
    finally:
        app.close()
    print(f"\n{app.passes} passed, {len(app.failures)} failed")
    for f in app.failures:
        print(f"  FAIL {f}")
    return 1 if app.failures else 0


def run(app, demo, shared):
    c = app.check
    app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
    project = invoke(app, "list_projects")[0]
    invoke(app, "add_folder", {"project": project["id"], "path": shared})
    app.click(".project-name")
    app.click(".project-menu .menu-row", "shell-demo")
    app.wait("document.querySelectorAll('.root-folder').length === 2", 20)
    app.wait("!/Indexing/.test(document.querySelector('.status-index')?.innerText)", 60)

    # The tree: a folder's contents sit one step in from its heading.
    tree_click(app, "raw")
    app.wait(f"!!{row('crsp_msf.csv')}")
    left = app.js("""(() => { const h = document.querySelector('.root-title .tree-caret').getBoundingClientRect().left;
        const top = [...document.querySelectorAll('.root-folder:first-child .tree > div > .tree-row')][0].querySelector('.tree-caret').getBoundingClientRect().left;
        const deeper = """ + row("crsp_msf.csv") + """.querySelector('.tree-caret').getBoundingClientRect().left;
        return [h, top, deeper]; })()""")
    c("a project folder's contents are indented under it", left[1] >= left[0] + 10 and left[2] >= left[1] + 10)

    # The address bar is a box of its own.
    tree_click(app, "crsp_msf.csv", double=True)
    c("the address bar has a border", app.js("parseFloat(getComputedStyle(document.querySelector('.breadcrumbs')).borderTopWidth) > 0"))
    c("and the folder's icon", app.wait("!!document.querySelector('.breadcrumbs .file-icon img')"))

    # A plugin's panel beside the schema reads the dataset's columns and shows a cell.
    body = "document.querySelector('.tab-body:not([hidden])')"
    app.wait(f"[...{body}.querySelectorAll('.side-tabs button')].some(b => b.innerText === 'Column test')", 20)
    app.js(f"[...{body}.querySelectorAll('.side-tabs button')].find(b => b.innerText === 'Column test').click()")
    c("a plugin adds a tab beside the schema", app.wait(f"!!{body}.querySelector('.test-columns')", 20))
    got = app.js(f"Object.assign({{}}, {body}.querySelector('.test-columns').dataset)")
    info = invoke(app, "open_dataset", {"path": os.path.join(demo, "raw", "crsp_msf.csv")})
    first = invoke(app, "read_rows", {"path": os.path.join(demo, "raw", "crsp_msf.csv"), "offset": 0, "limit": 1})[0]
    c("which reads every row of a column", int(got["rows"]) == info["rowCount"])
    c("as numbers, the same as the grid's", float(got["first"]) == float(first[0]))
    c("and text", got["text"] == next((v for v, col in zip(first, info["columns"]) if col["dtype"] == "VARCHAR"), ""))
    app.js(f"[...{body}.querySelectorAll('.dataset-panel button')].find(b => b.innerText === 'Show row 5').click()")
    col = next(i for i, cl in enumerate(info["columns"]) if re.search("INT|DOUBLE|DECIMAL|FLOAT|DATE", cl["dtype"]))
    c("and can show a cell in the grid", app.wait(f"{body}.querySelector('.grid-wrap')?.dataset.cell === '{col},5'", 5))
    # A filter builds a grid of other rows: the cell shown is not marked there.
    first_col = info["columns"][col]["name"]
    app.js(f"""(() => {{ const i = {body}.querySelector('.filter-bar input');
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(i, '"{first_col}" IS NOT NULL');
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.form.requestSubmit(); }})()""")
    c("a filter afterwards marks no cell in its rows", app.wait(f"/ of /.test({body}.querySelector('.data-title').innerText) && !{body}.querySelector('.grid-wrap')?.dataset.cell", 20))
    app.js(f"[...{body}.querySelectorAll('.filter-bar button')].find(b => b.innerText === 'Clear').click()")
    app.wait(f"!/ of /.test({body}.querySelector('.data-title').innerText)", 20)
    app.js(f"[...{body}.querySelectorAll('.side-tabs button')].find(b => b.innerText === 'Schema').click()")
    c("the schema tab comes back", app.wait(f"!!{body}.querySelector('.schema-list')", 10))

    # Right-click menus.
    items = context(app, row("funda.dta"))
    c("right-click on a file offers useful actions", all(x in items for x in ["Open", "Open to the side", "Show in lineage", "Find scripts that read it", "Copy path", "Reveal in File Explorer", "Open in default app"]))
    app.key(".context-menu", "Escape")
    tree_click(app, "code")
    app.wait(f"!!{row('01_clean.do')}")
    items = context(app, row("01_clean.do"))
    c("scripts are not offered to their default program", "-Open in default app" in items)
    app.key(".context-menu", "Escape")
    items = context(app, "document.querySelector('.root-title')")
    c("a project folder offers removal from the project", "Remove from project" in items and "Open as list" in items)
    app.key(".context-menu", "Escape")
    err = invoke_error(app, "open_with_default", {"path": os.path.join(demo, "code", "01_clean.do")})
    c("the backend refuses to open a script", bool(err) and "only opens" in err)
    err = invoke_error(app, "reveal_in_folder", {"path": os.environ.get("WINDIR", "C:\\Windows")})
    c("and to show files outside the project", bool(err) and "not in the open project" in err)
    items = context(app, "document.querySelector('.tab')")
    c("right-click on a tab offers close, split and copy", all(x in items for x in ["Close", "Split right", "Copy path"]) and any("Close others" in x for x in items))
    app.key(".context-menu", "Escape")

    # Reveal opens File Explorer at the file; the new window is closed again.
    before = explorer_windows()
    invoke(app, "reveal_in_folder", {"path": os.path.join(demo, "raw", "funda.dta")})
    # A new Explorer window is titled for its folder only once it has opened it: wait for that.
    new = {}
    for _ in range(80):
        time.sleep(0.25)
        new = {h: t for h, t in explorer_windows().items() if h not in before}
        if any(t.split(" - ")[0] == "raw" for t in new.values()):
            break
    c("Reveal in File Explorer opens the file's folder", any(t.split(" - ")[0] == "raw" for t in new.values()))
    for h in new:
        close_window(h)

    # Open in default app goes through the system's file associations, and
    # only for data, documents and images. An allowed type no program is
    # registered for makes Windows ask which program to use (OpenWith.exe),
    # which shows the launch happened without starting any of the person's
    # programs; that one new process is closed again.
    def has_program(ext):
        if subprocess.run(["cmd", "/c", "assoc", "." + ext], capture_output=True).returncode == 0:
            return True
        # A program can also be registered for the person alone (an installer's
        # file types, frds's own among them), which assoc does not show.
        keys = [
            "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\FileExts\\." + ext + "\\UserChoice",
            "HKCU\\Software\\Classes\\." + ext,
            "HKLM\\Software\\Classes\\." + ext,
        ]
        return any(subprocess.run(["reg", "query", k], capture_output=True).returncode == 0 for k in keys)

    odd = os.path.join(shared, "sample.frdsprobe")
    with open(odd, "w") as f:
        f.write("probe\n")
    err = invoke_error(app, "open_with_default", {"path": odd})
    c("Open in default app refuses types that are not data, documents or images", err is not None and "only opens" in err)
    free = next((e for e in ("feather", "arrow", "por") if not has_program(e)), None)
    if free is None:
        print("  SKIPPED: every probe type has a program here, so the hand-off to Windows is not checked")
    else:
        probe = os.path.join(shared, "sample." + free)
        with open(probe, "w") as f:
            f.write("probe\n")
        before = openwith_pids()
        err = invoke_error(app, "open_with_default", {"path": probe})
        started = set()
        for _ in range(40):
            time.sleep(0.25)
            started = openwith_pids() - before
            if started:
                break
        if err is not None or not started:
            print(f"  open_with_default: error {err!r}, new picker processes {started}")
        c(f"Open in default app hands a .{free} file to Windows", err is None and bool(started))
        for pid in started:
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)

    # Query and lineage from a file.
    c("Query this file is offered for a Stata file", "Query this file" in context(app, row("funda.dta")))
    choose(app, "Query this file")
    c("and the query reads it", app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === 'Query' && !!document.querySelector('{BODY.split(',')[0]} canvas, {BODY.split(',')[1]} canvas')"
      f" && /\d+ rows/.test(document.querySelector('{BODY.split(',')[0]} .data-header, {BODY.split(',')[1]} .data-header')?.innerText || '')", 30))
    context(app, row("crsp_msf.csv"))
    choose(app, "Query this file")
    c("Query this file runs a query on it", app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === 'Query' && !!document.querySelector('{BODY.split(',')[0]} canvas, {BODY.split(',')[1]} canvas')", 20))
    context(app, row("02_merge.py"))
    choose(app, "Show in lineage")
    c("Show in lineage selects the file", app.wait("!!document.querySelector('.react-flow__node.is-selected, .react-flow__node .is-selected')", 20))
    lin = ".tab-body:not([hidden]) "
    # The file in focus is in the middle of the drawing, its name whole and readable.
    sel = f"document.querySelector('{lin}.react-flow__node.is-selected')"
    graph_box = f"document.querySelector('{lin}.lineage-graph').getBoundingClientRect()"
    c("the file in focus is centred", app.wait(
        f"(() => {{ const n = {sel}?.getBoundingClientRect(), g = {graph_box}; return n && Math.abs((n.x + n.width / 2) - (g.x + g.width / 2)) < 40 && Math.abs((n.y + n.height / 2) - (g.y + g.height / 2)) < 40; }})()", 10))
    c("with its whole name, at a readable size", app.js(
        f"(() => {{ const t = {sel}.querySelector('.node-name'); return t.innerText === '02_merge.py' && t.scrollWidth <= t.clientWidth && t.getBoundingClientRect().height >= 11; }})()"))
    c("and its folder under it", app.js(f"({sel}.querySelector('.node-dir')?.innerText || '').endsWith('code')"))
    # The legend says what colours and lines mean.
    app.js(f"document.querySelector('{lin}.legend-toggle').click()")
    c("the legend lists what the colours and lines mean", app.wait(
        f"(t => /Dataset/.test(t) && /A guess/.test(t) && /May be out of date/.test(t))(document.querySelector('{lin}.lineage-legend')?.innerText || '')", 5))
    app.js(f"document.querySelector('{lin}.legend-toggle').click()")
    # A node has a menu: focus on it, and what the file's own menu offers.
    items = context(app, f"[...document.querySelectorAll('{lin}.react-flow__node')].find(n => n.querySelector('.node-name')?.innerText === 'crsp.parquet')")
    c("a node's menu offers to focus on it and the file's own menu", "Focus here" in items and "Copy path" in items and "Query this file" in items)
    app.key(".context-menu", "Escape")
    drawn = lambda: app.js(f"[...document.querySelectorAll('{lin}.react-flow__node .node-name')].map(n => n.innerText)") or []
    c("and draws only what leads to it and follows from it", app.wait(
        f"[...document.querySelectorAll('{lin}.react-flow__node .node-name')].some(n => n.innerText.endsWith('crsp.parquet'))", 20)
      and not any(n.endswith("04_tables.do") for n in drawn()))
    focused = len(drawn())
    app.js(f"[...document.querySelectorAll('{lin}.lineage-bar button')].find(b => b.innerText === 'Whole project').click()")
    c("Whole project draws everything again", app.wait(f"document.querySelectorAll('{lin}.react-flow__node').length > {focused}", 20))
    c("and its button stays in view", app.js(
        f"(() => {{ const b = [...document.querySelectorAll('{lin}.lineage-bar button')].find(b => b.innerText === 'Whole project');"
        f" const r = b.getBoundingClientRect(), g = document.querySelector('{lin}.lineage-main').getBoundingClientRect();"
        f" return b.disabled && r.width > 0 && r.right <= g.right + 1; }})()"))
    # The side panel is resized by dragging its left edge.
    side = f"document.querySelector('{lin}.lineage-side')"
    w0 = app.js(f"{side}.getBoundingClientRect().width")
    hx, hy = app.center(f"{side}.querySelector('.side-panel-handle')")
    app.cdp("Input.dispatchMouseEvent", {"type": "mousePressed", "x": hx, "y": hy, "button": "left", "buttons": 1, "clickCount": 1})
    for i in range(1, 6):
        app.cdp("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": hx - 30 * i, "y": hy, "button": "left", "buttons": 1})
    app.cdp("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": hx - 150, "y": hy, "button": "left", "buttons": 0, "clickCount": 1})
    c("the side panel widens when its edge is dragged", app.wait(f"{side}.getBoundingClientRect().width > {w0} + 100", 5))
    c("and nothing in it scrolls sideways", app.js(f"{side}.scrollWidth <= {side}.clientWidth + 1"))
    # clean/crsp.parquet was made older than 02_merge.py, which writes it.
    stale = f"[...document.querySelectorAll('{lin}.panel-section')].find(s => s.querySelector('.panel-title')?.textContent === 'May be out of date')"
    c("Lineage lists an output older than what makes it", app.wait(
        f"[...({stale}?.querySelectorAll('.file-row') || [])].some(r => r.innerText.includes('crsp.parquet') && /older than/.test(r.innerText))", 20))
    c("and marks it in the graph", app.js(
        f"[...document.querySelectorAll('{lin}.react-flow__node')].some(n => !!n.querySelector('.node-name.stale') && n.querySelector('.node-name').innerText.trim().endsWith('crsp.parquet'))"))
    app.js(f"document.querySelector('{lin}.manifest-open').click()")
    man = ".tab-body:not([hidden]) .manifest-prose"
    c("the replication manifest opens from Lineage", app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === 'Replication manifest' && !!document.querySelector('{man} h2')", 20))
    c("with its data, code, outputs and checks", app.js(
        f"JSON.stringify([...document.querySelectorAll('{man} h2')].map(h => h.innerText)) === "
        + json.dumps(json.dumps(["Data", "Code (in an order to run it)", "Tables, figures and other outputs", "Check before submitting"], separators=(",", ":")))))
    c("listing a dataset with the script that makes it", app.js(
        f"[...document.querySelectorAll('{man} tr')].some(r => r.innerText.includes('clean/crsp.parquet') && r.innerText.includes('code/02_merge.py'))"))
    c("and the output that may be out of date", app.js(f"/clean\/crsp\.parquet.{{0,5}}: older than/.test(document.querySelector('{man}').innerText)"))
    app.js("navigator.clipboard.writeText = async (t) => { window.__copied = t; }")
    app.js("[...document.querySelectorAll('.tab-body:not([hidden]) .manifest-actions button')].find(b => b.innerText === 'Copy Markdown').click()")
    c("and it can be copied as Markdown", app.wait("(window.__copied || '').startsWith('# Replication package') && /\| `[^`]*crsp\.parquet` \|/.test(window.__copied)", 5))
    app.js("document.querySelector('.tab.active .tab-close')?.click()")
    app.js(f"document.querySelector('{lin}.focus-picker input').focus()")
    app.type(f"{lin}.focus-picker input", "ret")
    is_ret = "c.querySelector('.focus-choice-label').innerText === 'ret' && c.innerText.includes('column')"
    app.wait(f"[...document.querySelectorAll('{lin}.focus-choice')].some(c => {is_ret})", 20)
    app.js(f"[...document.querySelectorAll('{lin}.focus-choice')].find(c => {is_ret}).click()")
    c("a column can be picked to follow", app.wait(f"document.querySelector('{lin}.lineage-title')?.innerText === 'Column ret'", 20))
    c("which draws the datasets that have it", app.wait(
        f"[...document.querySelectorAll('{lin}.react-flow__node')].some(n => n.innerText.includes('crsp_msf.csv') && n.innerText.includes('has ret'))", 20))
    c("and the scripts that set it", app.wait(
        f"[...document.querySelectorAll('{lin}.react-flow__node')].some(n => n.innerText.includes('05_summary.sql') && n.innerText.includes('sets at 2'))", 20))
    c("and lists the lines that name it", app.wait(f"[...document.querySelectorAll('{lin}.lineage-side .touch')].some(t => /05_summary\\.sql\\s*:2/.test(t.innerText))", 20))
    c("the toolbar has Lineage and Query buttons", app.js("[...document.querySelectorAll('.activity-item')].map(b => b.innerText).join(' ')").count("Lineage") == 1)

    # Tabs: reorder by dragging, split by dropping on the right edge.
    for name in ("01_clean.do", "02_merge.py", "03_plot.R"):
        tree_click(app, name, double=True)
    before = tab_titles(app)
    tab = lambda n: f"[...document.querySelectorAll('.tab')].find(t => t.innerText.includes({json.dumps(n)}))"
    drag(app, tab("03_plot.R"), tab(before[0]))
    after = tab_titles(app)
    c("a tab can be dragged to another place", after[0] == "03_plot.R" and len(after) == len(before))
    drag(app, tab("02_merge.py"), "document.querySelector('.tab-bodies')", at="right")
    c("dropping a tab on the right edge splits the window", app.wait("document.querySelectorAll('.pane').length === 2"))
    c("and the window does not scroll sideways", app.wait("document.documentElement.scrollWidth <= innerWidth && document.body.scrollWidth <= innerWidth"))
    c("the tab moved to the new pane", app.js("[...document.querySelectorAll('.pane')[1].querySelectorAll('.tab')].map(t => t.innerText).join()").count("02_merge.py") == 1
      and "02_merge.py" not in app.js("[...document.querySelectorAll('.pane')[0].querySelectorAll('.tab')].map(t => t.innerText).join()"))
    drag(app, row("funda.json"), "document.querySelectorAll('.pane')[1].querySelector('.tab-bar')")
    c("a file can be dragged from the tree into a pane", app.wait("[...document.querySelectorAll('.pane')[1].querySelectorAll('.tab')].some(t => t.innerText.includes('funda.json'))"))
    app.js("document.querySelectorAll('.pane')[0].dispatchEvent(new MouseEvent('mousedown', {bubbles: true}))")
    menu(app, "split-right")
    c("View > Split Right shows the tab in the next pane too", app.wait(f"[...document.querySelectorAll('.pane')[1].querySelectorAll('.tab')].length >= 3"))
    context(app, row("survey.sav"))
    choose(app, "Open to the side")
    c("Open to the side opens beside the focused pane", app.wait("[...document.querySelectorAll('.pane')].slice(1).some(p => [...p.querySelectorAll('.tab')].some(t => t.innerText.includes('survey.sav')))"))
    # The same, with the mouse through the browser's own drag handling.
    for _ in range(10):
        if app.js("document.querySelectorAll('.pane').length") == 1:
            break
        app.js("document.querySelectorAll('.pane')[1].querySelector('.tab .tab-close').click()")
        time.sleep(0.2)
    app.wait("document.querySelectorAll('.pane').length === 1")
    titles = tab_titles(app)
    first, last = titles[0], titles[-1]
    x0, y0 = app.center(tab(last))
    x1, y1 = app.center(tab(first))
    started = app.drag(x0, y0, x1 - 30, y1)
    c("a mouse drag of a tab starts a real drag", started)
    c("and drops it in its new place", app.wait(f"[...document.querySelectorAll('.tab .tab-title')][0]?.innerText === {json.dumps(last)}"))
    x0, y0 = app.center(row("prices.feather"))
    x1, y1 = app.center("document.querySelector('.tab-bodies')", at="right")
    app.drag(x0, y0, x1, y1)
    c("a file dragged from the tree with the mouse to the right edge opens beside", app.wait(
        "document.querySelectorAll('.pane').length === 2 && [...document.querySelectorAll('.pane')[1].querySelectorAll('.tab')].some(t => t.innerText.includes('prices.feather'))"))
    # Closing a pane's last tab removes the pane.
    for _ in range(10):
        n = app.js("document.querySelectorAll('.pane').length")
        if n == 1:
            break
        app.js("document.querySelectorAll('.pane')[1].querySelector('.tab .tab-close').click()")
        time.sleep(0.2)
    c("a pane with no tabs left goes away", app.wait("document.querySelectorAll('.pane').length === 1", 10))

    # Search: grouping and sorting, and highlighting in what it opens.
    app.type(".toolbar-search", "leverage")
    app.key(".toolbar-search", "Enter")
    app.wait("[...document.querySelectorAll('.hit strong')].filter(s => /\\.do$/.test(s.innerText)).length >= 2", 20)
    app.js("(() => { const s = [...document.querySelectorAll('.hits-head select')][0]; Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(s, 'kind'); s.dispatchEvent(new Event('change', {bubbles: true})); })()")
    c("search results can be grouped by kind", app.wait("[...document.querySelectorAll('.hit-group-title')].some(g => g.innerText.includes('Scripts'))"))
    app.js("(() => { const s = [...document.querySelectorAll('.hits-head select')][1]; Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(s, 'name'); s.dispatchEvent(new Event('change', {bubbles: true})); })()")
    names = app.js("[...document.querySelectorAll('.hit-group')[0].querySelectorAll('.hit strong')].map(s => s.innerText)")
    c("and sorted by name", names == sorted(names, key=str.lower))
    app.js("[...document.querySelectorAll('.hit')].find(h => h.querySelector('strong').innerText === '04_tables.do').dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    c("opening a result highlights the words", app.wait("document.querySelectorAll('.tab-body:not([hidden]) mark.find-hit').length >= 1", 20))
    c("with a bar to step through them", app.wait("/of \\d+|\\d+ of \\d+/.test(document.querySelector('.tab-body:not([hidden]) .find-bar')?.innerText || '')"))
    # Typing in the search box: a result arriving between words must not
    # undo what was typed since, or eat the space.
    box = ".tab-body:not([hidden]) .search.big"
    app.type(".toolbar-search", "leverage")
    app.key(".toolbar-search", "Enter")
    app.wait(f"!!document.querySelector({json.dumps(box)})")
    app.js(f"document.querySelector({json.dumps(box)}).focus()")
    app.type(box, "")
    for piece in ["rea", "d ", "csv"]:
        app.cdp("Input.insertText", {"text": piece})
        time.sleep(0.6)
    c("typing keeps every letter and space while results arrive",
      app.js(f"document.querySelector({json.dumps(box)}).value") == "read csv")
    # A word inside a longer name: `stata` in pd.read_stata.
    app.type(box, "stata")
    c("words inside names in code are found", app.wait(
        "[...document.querySelectorAll('.hit strong')].some(s => s.innerText === '02_merge.py')", 20))
    c("with the line they are on", app.wait(
        "[...document.querySelectorAll('.hit')].some(h => h.innerText.includes('02_merge.py') && h.querySelector('.hit-snippet mark')?.innerText.toLowerCase() === 'stata')"))
    app.js("[...document.querySelectorAll('.hit')].find(h => h.querySelector('strong').innerText === '02_merge.py').dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    c("and highlighted in the file", app.wait(
        "[...document.querySelectorAll('.tab-body:not([hidden]) mark.find-hit')].some(m => m.innerText === 'stata')", 20))
    # One box, then choices with counts to narrow what it found.
    app.type(".toolbar-search", "leverage")
    app.key(".toolbar-search", "Enter")
    chip = lambda label: f"[...document.querySelectorAll('.tab-body:not([hidden]) .chip-choice')].find(b => b.innerText.startsWith({json.dumps(label)}))"
    c("results come with choices to narrow them, with counts", app.wait(f"/Scripts \\d+/.test({chip('Scripts')}?.innerText || '')", 20))
    app.js(f"{chip('Scripts')}.click()")
    c("choosing one keeps only those", app.wait(
        "document.querySelectorAll('.tab-body:not([hidden]) .hit').length > 0 && [...document.querySelectorAll('.tab-body:not([hidden]) .hit strong')].every(s => /\\.(do|py|R|sql|ipynb)$/.test(s.innerText))", 20))
    app.js("[...document.querySelectorAll('.tab-body:not([hidden]) .refine .link')].find(b => b.innerText === 'Clear choices').click()")
    c("and the choices can be cleared", app.wait(
        "[...document.querySelectorAll('.tab-body:not([hidden]) .hit strong')].some(s => !/\\.(do|py|R|sql|ipynb)$/.test(s.innerText))", 20))
    # Read by syntax: comments on their own, definitions, and what a script sets.
    app.type(".toolbar-search", "comment:compustat")
    app.key(".toolbar-search", "Enter")
    c("comment: finds words in comments", app.wait(
        "[...document.querySelectorAll('.hit')].some(h => h.innerText.includes('01_clean.do') && /Compustat/.test(h.querySelector('.hit-snippet mark')?.innerText || ''))", 20))
    app.type(box, "def:leverage")
    c("def: finds where a column is set, with the line", app.wait(
        "[...document.querySelectorAll('.hit')].some(h => h.innerText.includes('01_clean.do') && h.innerText.includes('sets leverage'))", 20))
    settings = invoke(app, "get_settings")
    invoke(app, "set_settings", {"settings": {**settings, "searchComments": False}})
    app.type(box, "compustat")
    c("comments can be left out of search", app.wait(
        "!!document.querySelector('.tab-body:not([hidden]) .hits') && ![...document.querySelectorAll('.hit strong')].some(s => s.innerText === '01_clean.do')", 20))
    invoke(app, "set_settings", {"settings": {**settings, "searchComments": True}})
    c("and put back", app.wait("[...document.querySelectorAll('.hit strong')].some(s => s.innerText === '01_clean.do')", 20))
    app.js("[...document.querySelectorAll('.hit')].find(h => h.querySelector('strong').innerText === '01_clean.do').dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    c("a script lists the columns it sets", app.wait(
        "[...document.querySelectorAll('.tab-body:not([hidden]) .def-item')].some(d => d.innerText.includes('leverage') && d.innerText.includes('line 7'))", 20))
    app.js("[...document.querySelectorAll('.tab-body:not([hidden]) .def-item')].find(d => d.innerText.includes('leverage')).click()")
    c("and clicking one goes to its line", app.wait("!!document.querySelector('.tab-body:not([hidden]) .line.focus[data-line=\"7\"]')"))
    # Side panel sections fold away from their heading, and stay folded.
    head = "[...document.querySelectorAll('.tab-body:not([hidden]) .panel-head')].find(h => /sets columns/i.test(h.innerText))"
    app.js(f"{head}.click()")
    c("a side panel section folds away", app.wait("!document.querySelector('.tab-body:not([hidden]) .def-item')", 5))
    c("and is remembered", app.js("localStorage.getItem('frds.panelClosed.sets')") == "1")
    app.js(f"{head}.click()")
    c("and opens again", app.wait("!!document.querySelector('.tab-body:not([hidden]) .def-item')", 5))
    # Go to definition: Ctrl+click a name in one script opens where another sets it.
    tree_click(app, "04_tables.do", double=True)
    word_at = """(() => {
        const l = [...document.querySelectorAll('.tab-body:not([hidden]) .line-text')].find(l => l.innerText.includes('reg leverage'));
        if (!l) return null;
        const w = document.createTreeWalker(l, NodeFilter.SHOW_TEXT);
        for (let n = w.nextNode(); n; n = w.nextNode()) {
            const i = n.data.indexOf('leverage');
            if (i >= 0) { const r = document.createRange(); r.setStart(n, i + 2); r.setEnd(n, i + 3);
                          const b = r.getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; }
        }
        return null; })()"""
    app.wait(f"!!{word_at}", 20)
    x, y = app.js(word_at)
    for kind in ("mousePressed", "mouseReleased"):
        app.cdp("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1, "modifiers": CTRL})
    c("Ctrl+click on a name goes to where it is set", app.wait(
        "document.querySelector('.tab.active .tab-title')?.innerText === '01_clean.do' && !!document.querySelector('.tab-body:not([hidden]) .line.focus[data-line=\"7\"]')", 20))
    tree_click(app, "04_tables.do", double=True)
    app.wait(f"!!{word_at}", 20)
    x, y = app.js(word_at)
    app.mouse(x, y, button="right")
    c("right-click on a name offers to go to its definition", app.wait(
        "[...document.querySelectorAll('.context-menu button, .context-menu [role=menuitem], .context-menu div')].some(b => b.innerText.startsWith('Go to definition of leverage'))", 10))
    app.key(".context-menu", "Escape")
    # A variable goes to where the script last gave it a value: click `crsp`
    # on line 4 and press F12 (dev tools are off, so the page gets the key).
    tree_click(app, "02_merge.py", double=True)
    at = lambda line, w: f"""(() => {{
        const l = document.querySelector('.tab-body:not([hidden]) .line[data-line="{line}"] .line-text');
        if (!l) return null;
        const t = document.createTreeWalker(l, NodeFilter.SHOW_TEXT);
        for (let n = t.nextNode(); n; n = t.nextNode()) {{
            const i = n.data.indexOf({json.dumps(w)});
            if (i >= 0) {{ const r = document.createRange(); r.setStart(n, i + 1); r.setEnd(n, i + 2);
                           const b = r.getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; }}
        }}
        return null; }})()"""
    app.wait(f"!!{at(4, 'crsp')}", 20)
    app.mouse(*app.js(at(4, "crsp")))
    app.press("F12", "F12", 0x7B)
    c("clicking a variable and pressing F12 goes to where it was set", app.wait(
        "!!document.querySelector('.tab-body:not([hidden]) .line.focus[data-line=\"3\"]')", 10))
    for kind in ("mousePressed", "mouseReleased"):
        app.cdp("Input.dispatchMouseEvent", {"type": kind, "x": app.js(at(3, "pd"))[0], "y": app.js(at(3, "pd"))[1],
                                             "button": "left", "clickCount": 1, "modifiers": CTRL})
    c("Ctrl+click on an import's name goes to the import", app.wait(
        "!!document.querySelector('.tab-body:not([hidden]) .line.focus[data-line=\"1\"]')", 10))
    # The Lineage button centres on the open file.
    app.js("document.querySelector('.activity-item[aria-label=Lineage]').click()")
    c("the Lineage button shows the open file's lineage", app.wait(
        "document.querySelector('.tab-body:not([hidden]) .lineage-title')?.innerText === '02_merge.py'", 20))
    context(app, row("survey.sav"))
    choose(app, "Show in lineage")
    c("a file no script reads or writes says so", app.wait(
        "document.querySelector('.tab-body:not([hidden]) .lineage-title')?.innerText === 'survey.sav'"
        " && /No script in the project was found to read or write survey.sav/.test(document.querySelector('.tab-body:not([hidden]) .lineage-graph')?.innerText || '')", 20))
    app.type(".toolbar-search", "var:permno")
    app.key(".toolbar-search", "Enter")
    app.wait("[...document.querySelectorAll('.hit strong')].some(s => s.innerText === 'crsp_msf.csv')", 20)
    app.js("[...document.querySelectorAll('.hit')].find(h => h.querySelector('strong').innerText === 'crsp_msf.csv').dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    c("opening a dataset marks the matching column", app.wait("[...document.querySelectorAll('.tab-body:not([hidden]) .schema-item.found .col-name')].some(n => n.innerText === 'permno')", 20))

    # Quarto: the text formatted and the code shown, without running anything.
    tree_click(app, "report.qmd", double=True)
    qmd = "document.querySelector('.tab-body:not([hidden]) .fx-prose')"
    c("a Quarto file is shown formatted", app.wait(f"{qmd}?.querySelector('.fx-front h1')?.innerText === 'Leverage report'", 20))
    c("with its callouts", app.wait(f"{qmd}.querySelector('.fx-callout-note .fx-callout-title')?.innerText === 'Note'"))
    c("and its code chunks coloured as code", app.wait(f"[...{qmd}.querySelectorAll('.fx-code .tok-keyword')].some(k => k.innerText === 'import')"))
    c("and says the code was not run", app.wait(f"/not run/.test({qmd}.querySelector('.fx-notice')?.innerText || '')"))
    c("Markdown fills the pane", app.js(f"{qmd}.querySelector('h2').getBoundingClientRect().width > 0.8 * document.querySelector('.tab-body:not([hidden])').getBoundingClientRect().width"))

    # HTML, rendered without its scripts.
    tree_click(app, "report.html", double=True)
    c("HTML is rendered", app.wait("!!document.querySelector('.tab-body:not([hidden]) .fx-html-page')?.shadowRoot?.querySelector('table')", 20))
    c("with its own styles kept inside", app.js("getComputedStyle(document.querySelector('.tab-body:not([hidden]) .fx-html-page').shadowRoot.querySelector('td')).color") == "rgb(1, 2, 3)"
      and app.js("getComputedStyle(document.querySelector('.toolbar')).color") != "rgb(1, 2, 3)")
    c("its scripts and event handlers do not run", app.js("window.__pwned === undefined && !document.querySelector('.tab-body:not([hidden]) .fx-html-page').shadowRoot.querySelector('script, [onerror]')"))
    href = app.js("location.href")
    app.js("document.querySelector('.tab-body:not([hidden]) .fx-html-page').shadowRoot.querySelector('a').click()")
    time.sleep(0.5)
    c("its links do not navigate the app", app.js("location.href") == href)
    app.js("document.querySelector('.tab-body:not([hidden]) .fx-html-bar button').click()")
    c("its source can be shown", app.wait("!document.querySelector('.tab-body:not([hidden]) .fx-html-source').hidden"))

    # Data in the margin of a script: the dataset a line reads, its shape, and its columns on a click.
    tree_click(app, "01_clean.do", double=True)
    chip = "[...document.querySelectorAll('.tab-body:not([hidden]) .margin-chip.dataset')]"
    c("a script's margin shows the shape of the dataset a line reads", app.wait(f"{chip}.some(c => /5 × 7/.test(c.innerText))", 20))
    app.js(f"{chip}.find(c => /5 × 7/.test(c.innerText)).click()")
    c("and its columns when clicked", app.wait("/gvkey/.test(document.querySelector('.margin-card')?.innerText || '') && /fyear/.test(document.querySelector('.margin-card').innerText)", 5))
    app.js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}))")
    c("which Escape closes", app.wait("!document.querySelector('.margin-card')", 5))
    # The dataset the script saves is not there: the column it sets is not yet made, not guessed.
    c("a line names the columns it uses of the dataset the script reads", app.wait(
        "[...document.querySelectorAll('.tab-body:not([hidden]) .margin-chip.uses')].some(c => /gvkey, fyear, at/.test(c.innerText) && /\+1/.test(c.innerText))", 10))
    c("a column whose dataset is not made yet says so", app.wait(
        "[...document.querySelectorAll('.tab-body:not([hidden]) .margin-chip.column')].some(c => /leverage/.test(c.innerText) && /not made yet/.test(c.innerText))", 10))

    # The Timeline: files in lanes by when they last changed, grouped into sessions; a file's links.
    app.js("document.querySelector('.activity-item[aria-label=Timeline]').click()")
    # Files are dots, or columns where they crowd together (as in a narrow pane); a column's tooltip starts with its count.
    c("the Timeline shows the project's files", app.wait("document.querySelectorAll('.timeline-dot').length + [...document.querySelectorAll('.timeline-column > title')].reduce((n, t) => n + parseInt(t.textContent.match(/\\d+/)?.[0] || '0'), 0) >= 5", 20))
    c("in lanes of scripts, datasets and outputs", app.wait(
        "['Scripts', 'Datasets', 'Outputs'].every(l => [...document.querySelectorAll('.timeline-lane text')].some(x => x.textContent === l))", 5))
    c("and grouped into sessions", app.wait("document.querySelectorAll('.timeline-session .timeline-row').length >= 5", 5))
    # A session lists its first 30 files, so the script is found by the filter, as a user would.
    app.type(".timeline-filter", "01_clean")
    app.wait("[...document.querySelectorAll('.timeline-row')].some(r => /01_clean\.do/.test(r.innerText))", 5)
    app.js("[...document.querySelectorAll('.timeline-row')].find(r => /01_clean\.do/.test(r.innerText)).click()")
    app.type(".timeline-filter", "")
    c("a script picked shows what it reads and writes",
      app.wait("/Reads/.test(document.querySelector('.timeline-detail')?.innerText || '') && /funda\.dta/.test(document.querySelector('.timeline-detail').innerText)", 5))
    c("with lines to them on the strip", app.wait("document.querySelectorAll('.timeline-link').length >= 1", 5))
    app.js("document.querySelector('.tab.active .tab-close, .tab.active [aria-label=Close]')?.click()")

    # Word, laid out in pages, with nothing fetched and links going nowhere.
    tree_click(app, "draft.docx", double=True)
    doc = "document.querySelector('.tab-body:not([hidden]) .fx-docx-page > div')?.shadowRoot"
    c("a Word document is shown in pages", app.wait(f"!!{doc}?.querySelector('section.docx')", 20))
    c("with its heading, table and footnote", app.js(
        f"(() => {{ const t = {doc}.textContent; return t.includes('Cash holdings over the cycle') && !!{doc}.querySelector('table')"
        " && t.includes('0.42') && t.includes('Compustat annual, 1980 to 2023.'); })()"))
    href = app.js("location.href")
    app.js(f"{doc}.querySelector('a').click()")
    time.sleep(0.5)
    c("its links do not navigate the app", app.js("location.href") == href)
    c("the page fits the pane", app.js(
        f"{doc}.querySelector('section.docx').getBoundingClientRect().width <= document.querySelector('.tab-body:not([hidden]) .fx-docx-page').clientWidth"))
    before = app.js("document.querySelector('.tab-body:not([hidden]) .fx-docx-zoom').innerText")
    app.js("[...document.querySelectorAll('.tab-body:not([hidden]) .fx-docx-bar button')].find(b => b.innerText === '+').click()")
    c("it can be zoomed", app.wait(f"document.querySelector('.tab-body:not([hidden]) .fx-docx-zoom').innerText !== {json.dumps(before)}", 5))
    app.type(".toolbar-search", "compustat annual")
    app.key(".toolbar-search", "Enter")
    c("search finds the words of a Word document", app.wait("[...document.querySelectorAll('.hit strong')].some(s => s.innerText === 'draft.docx')", 20))
    app.js("[...document.querySelectorAll('.hit')].find(h => h.querySelector('strong').innerText === 'draft.docx').dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    c("and opening it marks them", app.wait(f"[...({doc}?.querySelectorAll('mark.fx-find') || [])].some(m => /compustat/i.test(m.textContent))", 20))
    tree_click(app, "notes.docx", double=True)
    c("a file that is not a Word document says so", app.wait(
        "/could not be read as a Word document/.test(document.querySelector('.tab-body:not([hidden]) .fx-docx-page')?.shadowRoot?.textContent"
        " ?? document.querySelector('.tab-body:not([hidden]) .fx-docx-page > div')?.shadowRoot?.textContent ?? '')", 20))

    # Path variables: $base is unknown; frds suggests a value from the files that exist.
    menu(app, "path-variables")
    c("Index > Path Variables opens them", app.wait("!!document.querySelector('#project .path-vars')", 20))
    c("an unknown macro is listed", app.wait("[...document.querySelectorAll('#project .path-var .mono')].some(m => m.innerText === 'base')", 20))
    sugg = app.js("[...document.querySelectorAll('#project .path-var')].find(p => p.querySelector('.mono')?.innerText === 'base')?.querySelector('button:not(.link)')?.innerText || ''")
    c("with a value worked out from the files", os.path.normcase(demo) in os.path.normcase(sugg.replace("/", os.sep)))
    master = os.path.join(shared, "master.do")
    before = invoke(app, "script_links", {"path": master})
    app.js("[...document.querySelectorAll('#project .path-var')].find(p => p.querySelector('.mono')?.innerText === 'base').querySelector('button:not(.link)').click()")
    app.wait("[...document.querySelectorAll('#project .path-var .mono')].some(m => m.innerText === 'base' && m.nextSibling)", 10)
    time.sleep(1)
    after = invoke(app, "script_links", {"path": master})
    c("once set, the script's reads resolve to real files", not any(r["exists"] for r in before["reads"]) and all(r["exists"] for r in after["reads"]))
    c("and the variable is saved", ["base", sugg.replace("Use ", "")] in [list(x) for x in invoke(app, "path_variables")["set"]])

    # Paths chosen by user name: without this computer's details, each way the script may go is
    # followed, so the folder that exists is found; with them, this computer's branch.
    by_user = os.path.join(shared, "master_by_user.do")
    real = lambda: any(r["exists"] and r.get("path", "").lower().replace("\\", "/").endswith("shell-demo/raw/funda.dta")
                       for r in invoke(app, "script_links", {"path": by_user})["reads"])
    c("a path chosen by user name is followed both ways, finding the folder that exists", app.wait(
        "window.__TAURI_INTERNALS__.invoke('script_links', {path: " + json.dumps(by_user) + "}).then(l => l.reads.some(r => r.exists))", 30) and real())
    c("without asking who runs it", not invoke(app, "get_settings")["resolveWithComputer"])
    s = invoke(app, "get_settings")
    invoke(app, "set_settings", {"settings": {**s, "resolveWithComputer": True}})
    ok = app.wait("window.__TAURI_INTERNALS__.invoke('script_links', {path: " + json.dumps(by_user) + "}).then(l => l.reads.length > 0 && l.reads[0].exists)", 60)
    c("with this computer's details, its branch for this computer is followed", ok)
    c("and the link points at the real file", (invoke(app, "script_links", {"path": by_user})["reads"] or [{}])[0].get("path", "").lower().replace("\\", "/").endswith("shell-demo/raw/funda.dta"))
    invoke(app, "set_settings", {"settings": {**s, "resolveWithComputer": False}})
    app.wait("window.__TAURI_INTERNALS__.invoke('get_settings').then(s => !s.resolveWithComputer)", 10)
    c("turning it off again, the folder is still found both ways", app.wait(
        "window.__TAURI_INTERNALS__.invoke('script_links', {path: " + json.dumps(by_user) + "}).then(l => l.reads.some(r => r.exists))", 60) and real())

    app.screenshot(os.path.join(os.path.dirname(demo), "features-final.png"))


def licence(app, demo, pro):
    """frds Pro plugins ship with frds and start working with a licence key."""
    c = app.check
    body = "document.querySelector('.tab-body:not([hidden])')"
    anomalies = lambda: next((p for p in invoke(app, "list_plugins") if p["id"] == "frds.pro.anomalies"), None)
    # Every check on, where the default leaves those that take longest off: the files below are judged by all of them.
    app.js("localStorage.setItem('frds.dataCheck.off', '[]')")
    p = anomalies()
    c("the Pro plugin ships with frds", p is not None and p["source"] == "builtin")
    c("and is off without a licence", p is not None and not p["enabled"] and p["problem"] == "needs frds Pro")
    c("a key that is not one is refused", "not an frds Pro licence key" in (invoke_error(app, "set_licence", {"key": "hello"}) or ""))
    c("as is a key someone else signed", "not issued for frds Pro" in (invoke_error(app, "set_licence", {"key": pro["stranger"]}) or ""))
    forged = pro["test"].split(".")
    forged[1] = forged[1][:-2] + ("AA" if forged[1][-2:] != "AA" else "BA")
    c("or one changed after signing", bool(invoke_error(app, "set_licence", {"key": ".".join(forged)})))
    c("none of them is kept", invoke(app, "licence_status") == {"licence": None, "problem": None})

    # Entered in Settings, as a user would.
    menu(app, "plugins")
    app.wait("document.querySelectorAll('#plugins .plugin-actions input:disabled').length > 0", 20)
    c("without a licence, the Pro plugins' switches are locked", app.js("[...document.querySelectorAll('#plugins .plugin-actions input')].some(i => i.disabled)"))
    app.js("document.querySelector('#plugins .plugin-licence').click()")
    c("and lead to where a licence is entered, a page of its own", app.wait("!!document.querySelector('#pro textarea') && !document.querySelector('#plugins')", 10))
    menu(app, "licence")
    c("which Help > frds Pro Licence also opens", app.wait("!!document.querySelector('#pro textarea')", 20))
    app.js(f"""(() => {{ const a = document.querySelector('#pro textarea');
        Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(a, {json.dumps(pro["test"] + chr(10))});
        a.dispatchEvent(new Event('input', {{bubbles: true}})); a.form.requestSubmit(); }})()""")
    c("Settings takes a licence key and names its holder", app.wait("/Licensed to E2E Test/.test(document.querySelector('#pro')?.innerText || '')", 20))
    p = anomalies()
    c("which turns the Pro plugin on", p is not None and p["enabled"] and p["problem"] is None)
    menu(app, "plugins")
    c("and Settings' plugin list agrees", app.wait("document.querySelectorAll('#plugins .plugin-actions input').length > 0 && ![...document.querySelectorAll('#plugins .plugin-actions input')].some(i => i.disabled)", 10))

    app.js("location.reload()")
    app.wait("/\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
    if not app.js(f"!!{row('crsp_msf.csv')}"):
        tree_click(app, "raw")
        app.wait(f"!!{row('crsp_msf.csv')}")
    tree_click(app, "crsp_msf.csv", double=True)
    tab = f"[...({body}?.querySelectorAll('.side-tabs button') || [])].find(b => b.innerText === 'Data check')"
    c("after a reload the dataset has its Data check tab", app.wait(f"!!{tab}", 30))
    app.js(f"{tab}.click()")
    c("which checks the data", app.wait(f"/Checked \d+ column/.test({body}.querySelector('.uv-status')?.innerText || '') && !/…/.test({body}.querySelector('.uv-status').innerText)", 60))
    c("and says what the dataset is, and what to look at", app.wait(f"!!{body}.querySelector('.uv-summary') && ({body}.querySelectorAll('.uv-issue').length > 0 || /Nothing stood out/.test({body}.innerText))", 10))

    # The page of its own: a tab named for the dataset, sharing the tab's analysis.
    app.js(f"{body}.querySelector('.uv-open').click()")
    page = "document.querySelector('.tab-body:not([hidden]) .uv-page')"
    c("the full analysis opens in a tab of its own", app.wait(f"!!{page}?.querySelector('.uv-stats')", 20) and active_tab(app) == "Data check · crsp_msf.csv")
    c("with the settings: compare with, order, how many, columns", app.js(f"{page}.querySelectorAll('.uv-controls .uv-seg').length") == 2 and app.js(f"!!{page}.querySelector('.uv-controls select')"))
    app.js(f"[...{page}.querySelectorAll('.uv-controls .uv-seg')[0].querySelectorAll('button')].find(b => b.innerText === 'All rows').click()")
    c("comparing with all rows runs again", app.wait(f"/compared with its whole column/.test({page}.querySelector('.uv-controls').innerText) && !/…/.test({page}.querySelector('.uv-status').innerText)", 30))

    # On a panel with a planted value: found, explained, and shown in the grid.
    tree_click(app, "outliers.csv", double=True)
    tab2 = f"[...({body}?.querySelectorAll('.side-tabs button') || [])].find(b => b.innerText === 'Data check')"
    app.wait(f"!!{tab2}", 30)
    app.js(f"{tab2}.click()")
    app.wait(f"!!{body}.querySelector('.uv-open')", 30)
    c("a firm column is guessed", app.wait(f"{body}.querySelector('.uv-compare select')?.selectedOptions[0]?.innerText === 'Same firm'", 30))
    app.js(f"{body}.querySelector('.uv-open').click()")
    app.wait(f"!!{page}?.querySelector('tbody tr') && !/…/.test({page}.querySelector('.uv-status').innerText)", 30)
    first = app.js(f"[...{page}.querySelector('tbody tr').children].map(td => td.innerText)")
    print("  first finding:", first)
    c("the planted value comes first, with why", first[0] == "124" and first[2] == "size" and "1,000×" in first[5])
    app.js(f"{page}.querySelector('tbody tr').click()")
    c("and clicking it opens the dataset at its cell", app.wait(f"{body}?.querySelector('.grid-wrap')?.dataset.cell === '2,123'", 20) and active_tab(app) == "outliers.csv")
    # Marked is not enough: the grid must have scrolled to it (rows are 24 px, under a 28 px header).
    in_view = f"""(() => {{ const s = {body}?.querySelector('.grid-wrap .dvn-scroller'); if (!s) return false;
        const y = 123 * 24 + 28; return s.scrollTop > 0 && y >= s.scrollTop && y + 24 <= s.scrollTop + s.clientHeight; }})()"""
    c("with that row scrolled into view", app.wait(in_view, 10))

    # An issue says what it is, unfolds into what to do, and shows its rows in the grid.
    app.js("[...document.querySelectorAll('.tab .tab-title')].find(t => t.innerText === 'Data check · outliers.csv').click()")
    app.wait(f"!!{page}?.querySelector('.uv-issue')", 20)
    issue = f"[...{page}.querySelectorAll('.uv-issue')].find(li => /-99 in staff/.test(li.innerText))"
    c("a code for missing is one issue", app.wait(f"!!{issue}", 10))
    app.js(f"{issue}.querySelector('.uv-issue-head').click()")
    c("which unfolds into what to do and a condition", app.wait(f"/set it to missing/.test({issue}.innerText) && {issue}.querySelector('code.uv-condition')?.innerText === '\"staff\" = -99'", 10))
    app.js(f"[...{issue}.querySelectorAll('button')].find(b => b.innerText === 'Show these rows').click()")
    c("and shows just those rows in the grid", app.wait(f"/5 of 400/.test({body}?.querySelector('.data-title')?.innerText || '')", 30) and active_tab(app) == "outliers.csv")
    app.js(f"[...{body}.querySelectorAll('.filter-bar button')].find(b => b.innerText === 'Clear').click()")

    # What a column holds can be set by hand: an identifier is not checked.
    app.js("[...document.querySelectorAll('.tab .tab-title')].find(t => t.innerText === 'Data check · outliers.csv').click()")
    app.wait(f"!!{page}?.querySelector('.uv-controls')", 20)
    app.js(f"[...{page}.querySelectorAll('.uv-controls button')].find(b => b.innerText === 'Choose…').click()")
    c("the columns chooser says what each column holds", app.wait(f"{page}.querySelector('select[aria-label=\"What staff holds\"]')?.value === 'measure'", 10))
    app.js(f"""(() => {{ const s = {page}.querySelector('select[aria-label="What staff holds"]'); s.value = 'id'; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()""")
    c("and changing it checks again without that column", app.wait(f"!/…/.test({page}.querySelector('.uv-status').innerText) && !{issue}", 30))
    c("the page offers to check the file again", app.js(f"[...{page}.querySelectorAll('button')].some(b => b.innerText === 'Check again')"))

    # A large file (made small here) asks first, and can be checked in every row, a chunk at a time.
    app.js("localStorage.setItem('frds.dataCheck.askAbove', '1000')")
    tree_click(app, "panel_long.csv", double=True)
    long_tab = f"[...({body}?.querySelectorAll('.side-tabs button') || [])].find(b => b.innerText === 'Data check')"
    app.wait(f"!!{long_tab} && /panel_long/.test({body}?.querySelector('.data-title')?.innerText || '')", 30)
    app.js(f"{long_tab}.click()")
    c("a large file asks before it is checked", app.wait(f"{body}?.querySelectorAll('.uv-ask .uv-choice').length === 2", 30))
    c("offering a quick check and a check of every row, each with about how long", app.wait(f"[...{body}.querySelectorAll('.uv-choice')].every(b => /about/.test(b.innerText))", 30))
    app.js(f"[...{body}.querySelectorAll('.uv-choice')].pop().click()")
    c("every row is checked", app.wait(f"/of every row, all 2,000/.test({body}?.querySelector('.uv-status')?.innerText || '')", 60))
    long_issues = app.js(f"[...{body}.querySelectorAll('.uv-issue')].map(li => li.innerText)") or []
    c("finding what the sample did not read: each code for missing", any(x.startswith("3 values of -99 in staff") for x in long_issues))
    c("and the value in other units", any("in size" in x and "1,000×" in x for x in long_issues))
    c("told with what it does to the column's mean and spread", any("1,000×" in x and "With them the mean of size is" in x and "standard deviation" in x for x in long_issues))

    # Several series under each ticker: each value is compared with its own contract.
    tree_click(app, "contracts.csv", double=True)
    app.wait(f"!!{long_tab} && /contracts/.test({body}?.querySelector('.data-title')?.innerText || '')", 30)
    app.js(f"{long_tab}.click()")
    app.wait(f"{body}?.querySelectorAll('.uv-ask .uv-choice').length === 2", 30)
    app.js(f"[...{body}.querySelectorAll('.uv-choice')].pop().click()")
    app.wait(f"/of every row/.test({body}?.querySelector('.uv-status')?.innerText || '')", 60)
    contract_issues = app.js(f"[...{body}.querySelectorAll('.uv-issue')].map(li => li.innerText)") or []
    c("contracts: the stretch in other units is found in its own contract", any("in spread" in x and "100×" in x and x.startswith("8 values") for x in contract_issues))
    c("told with where they are: one contract, eight days", any("in spread" in x and "100×" in x and "All in one series, over 8 days" in x for x in contract_issues))
    c("and the dearer tier is not taken for a change of units", sum("change of units" in x for x in contract_issues) == 1)
    shots = os.environ.get("FRDS_E2E_SHOTS")
    if shots:
        app.screenshot(os.path.join(shots, "contracts-panel.png"))
    app.js(f"{body}.querySelector('.uv-open').click()")
    c("the page says each contract is its own series", app.wait(f"/has several series, one for each/.test({page}?.innerText || '')", 20))
    c("and offers to copy a summary", app.js(f"!!{page}.querySelector('.uv-copy-summary')"))
    c("with what is only for context folded, closed", app.js(f"[...{page}.querySelectorAll('details.uv-context')].every(d => !d.open)"))
    c("after every row, the page says what the whole file is", app.wait(f"/40 ticker\s?s over 60 days/.test({page}?.innerText || '') && /Every .?ticker.?s? is in every day/.test({page}?.innerText || '')", 10))
    app.js(f"{page}.querySelector('.uv-look .uv-issue-head').click()")
    app.js(f"[...{page}.querySelectorAll('.uv-dismiss button')].find(b => b.innerText === 'Mark as fine').click()")
    c("an issue marked fine leaves the list, kept apart", app.wait(f"/1 marked fine/.test({page}.querySelector('.uv-look').innerText) && !/change of units/.test({page}.querySelector('.uv-look').innerText)", 10))
    c("and is remembered for the file", app.js("Object.keys(JSON.parse(localStorage.getItem('frds.dataCheck.files') || '{}')).some(k => k.endsWith('contracts.csv'))"))
    app.js(f"{page}.querySelector('.uv-look details.uv-fine-list').open = true")
    app.js(f"{page}.querySelector('.uv-look details:last-of-type .uv-issue-head').click()")
    app.js(f"[...{page}.querySelectorAll('.uv-dismiss button')].find(b => b.innerText === 'Show again').click()")
    c("and can be shown again", app.wait(f"/change of units/.test({page}.querySelector('.uv-look').innerText) && !/marked fine/.test({page}.querySelector('.uv-look').innerText)", 10))
    c("and where findings gather, by series, after every row", app.wait(f"/T09/.test([...{page}.querySelectorAll('.uv-card')].find(e => /BY SERIES/i.test(e.innerText))?.innerText || '')", 10))
    seg = f"{page}.querySelectorAll('.uv-controls .uv-seg')[0]"
    app.js(f"[...{seg}.querySelectorAll('button')].find(b => b.innerText === 'All rows').click()")
    c("choosing all rows still offers the grouping the file suggests", app.wait(f"[...{seg}.querySelectorAll('button')].some(b => /^Same/.test(b.innerText) && /tier/.test(b.innerText))", 20))
    c("and says these settings are kept for the file", app.wait(f"/chose for this file before/.test({page}.innerText)", 10))
    app.js(f"[...{page}.querySelectorAll('.uv-remembered button')].find(b => /guesses/.test(b.innerText)).click()")
    c("and the guesses can be had back", app.wait(f"[...{seg}.querySelectorAll('button')].find(b => /^Same/.test(b.innerText))?.getAttribute('class')?.includes('on') && !/chose for this file before/.test({page}.innerText)", 30))

    def every_row(name):
        app.js("localStorage.setItem('frds.dataCheck.askAbove', '1000')")
        tree_click(app, name, double=True)
        app.wait(f"!!{long_tab} && new RegExp({json.dumps(name.split('.')[0])}).test({body}?.querySelector('.data-title')?.innerText || '')", 30)
        app.js(f"{long_tab}.click()")
        # Asked first, unless the tab came back from before a reload and checked already: one choice where
        # the file fits in a quick check's read (which then reads every row), else two, the last being every row.
        status = f"({body}?.querySelector('.uv-status')?.innerText || '')"
        every = f"/of every row/.test({status})"
        # Every row of a file small enough for one read: not the first rows, nor blocks spread through it.
        whole = f"(t => /Checked \d+ columns? of [\d,]+ rows/.test(t) && !/first|blocks|…/.test(t))({status})"
        # The choices are settled once each says about how long it takes.
        asked = f"(b => b.length >= 1 && b.every(x => /about/.test(x.innerText)))([...({body}?.querySelectorAll('.uv-ask .uv-choice') || [])])"
        app.wait(f"{asked} || {every} || {whole}", 30)
        choices = app.js(f"{body}.querySelectorAll('.uv-ask .uv-choice').length") or 0
        before = app.js(status) or ""
        app.js(f"[...{body}.querySelectorAll('.uv-ask .uv-choice')].pop()?.click()")
        # The check just chosen, finished: not what the panel said before it began.
        done = whole if choices == 1 else every
        if choices:
            done = f"({done}) && {status} !== {json.dumps(before)}"
        if not app.wait(done, 60) and choices:
            c(f"{name}: its check finishes", False)
        if shots:
            app.screenshot(os.path.join(shots, name.split(".")[0] + "-panel.png"))
        return app.js(f"[...{body}.querySelectorAll('.uv-issue')].map(li => li.innerText)") or []
    found = every_row("series_long.csv")
    c("a single series, every row: the day a hundred times too large", any("in price" in x and "100×" in x for x in found))
    c("and says how many days the whole file has", app.js(f"/3,000 days/.test({body}.querySelector('.uv-summary')?.innerText || '')"))
    found = every_row("table_copies.csv")
    c("a table with no key, every row: the rows copied, counted over the whole file", any(x.startswith("4 rows are exact copies") and "2 sets" in x and "rows read" not in x for x in found))
    every_row("contracts_by_day.csv")
    app.js(f"{body}.querySelector('.uv-open').click()")
    c("contracts sorted by day, every row: the page says each contract's rows are spread through the file", app.wait(f"/spread through the file/.test({page}?.innerText || '')", 20))
    c("and says each value was compared with its whole column, not that groups are too small", app.js(f"/only with its whole column/.test({page}.innerText) && !/No groups have/.test({page}.innerText)"))
    c("and counts its 40 tickers over every row, without claiming how balanced", app.js(f"/40 ticker\s?s/.test({page}.innerText) && !/in every day/.test({page}.innerText)"))
    if shots:
        app.screenshot(os.path.join(shots, "contracts-page.png"))
        # The page in Chinese too, to read its sentences as shown.
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "language": "zh-CN"}})
        app.wait("document.documentElement.lang === 'zh-CN'", 10)
        app.wait(f"/数据检查/.test(document.body.innerText) && !!{page}?.querySelector('.uv-stats')", 20)
        app.screenshot(os.path.join(shots, "contracts-page-zh.png"))
        invoke(app, "set_settings", {"settings": {**s, "language": s["language"]}})
        app.wait("document.documentElement.lang !== 'zh-CN'", 10)
    # Daily prices, every row: orders between columns, a value held still, codes that lost their zeros.
    found = every_row("prices.parquet")
    c("prices: two rows breaking an order between columns that holds everywhere else, told once, as a chain", sum("break" in x and "≤" in x for x in found) == 1 and any(x.startswith("2 rows break low ≤ open / close ≤ high") and "rows read" not in x for x in found))
    c("a close held still for days where it usually moves, over every row", any("close stays exactly the same for 8 days in a row in one firm" in x and "rows read" not in x for x in found))
    c("codes that lost their leading zeros, one firm under two codes", any("shorter than its usual 6 digits" in x and "It also appears in full, so one firm goes under two codes" in x for x in found))
    c("and not told the codes are numbers kept as text", not any("numbers stored as text" in x for x in found))
    if shots:
        app.screenshot(os.path.join(shots, "prices-panel.png"))
    app.js(f"{body}.querySelector('.uv-open').click()")
    c("the page says the two values may be swapped", app.wait(f"/swapped/.test({page}?.innerText || '')", 20))
    app.js(f"[...{page}.querySelectorAll('.uv-controls button.uv-link')].find(b => b.innerText === 'Choose…')?.click()")
    c("the page says what was not checked, and why", app.js(f"/Not checked: .*firm.* beyond the form of their codes/.test({page}.innerText)"))
    c("choosing columns, each column's role says why it was guessed", app.wait(f"[...{page}.querySelectorAll('.uv-pick-why')].some(e => /stored as a date/.test(e.innerText)) && [...{page}.querySelectorAll('.uv-pick-why')].some(e => /different values/.test(e.innerText))", 10))
    app.js(f"[...{page}.querySelectorAll('.uv-issue')].find(li => /leading zeros/.test(li.innerText))?.querySelector('.uv-issue-head')?.click()")
    c("and what to do about lost zeros", app.wait(f"/Pad .?firm.? with zeros/.test({page}.innerText)", 10))
    fix = f"[...{page}.querySelectorAll('.uv-issue')].find(li => /leading zeros/.test(li.innerText))?.querySelector('.uv-fix-code')?.innerText || ''"
    c("with the fix to paste, in Stata first", app.js(f"({fix}).includes('replace firm = substr(\"000000\" + firm, -6, .)')"))
    app.js(f"[...{page}.querySelectorAll('.uv-issue')].find(li => /leading zeros/.test(li.innerText)).querySelector('.uv-fix [data-lang=python]').click()")
    c("and in Python a click away, remembered", app.wait(f"({fix}).includes('.str.zfill(6)')", 10) and app.js("localStorage.getItem('frds.dataCheck.fixLanguage') === 'python'"))
    app.js(f"[...{page}.querySelectorAll('.uv-issue')].find(li => /break/.test(li.innerText))?.querySelector('.uv-issue-head')?.click()")
    c("an order broken offers no fix, only its rows", app.wait(f"!![...{page}.querySelectorAll('.uv-issue.open')].find(li => /break/.test(li.innerText))?.querySelector('.uv-cond')", 10) and not app.js(f"!![...{page}.querySelectorAll('.uv-issue')].find(li => /break/.test(li.innerText))?.querySelector('.uv-fix')"))
    if shots:
        app.screenshot(os.path.join(shots, "prices-page.png"))
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "language": "zh-CN"}})
        app.wait("document.documentElement.lang === 'zh-CN'", 10)
        app.wait(f"/数据检查/.test(document.body.innerText) && /前导零/.test({page}?.innerText || '')", 20)
        app.screenshot(os.path.join(shots, "prices-page-zh.png"))
        invoke(app, "set_settings", {"settings": {**s, "language": s["language"]}})
        app.wait("document.documentElement.lang !== 'zh-CN'", 10)
    found = every_row("prices_clean.parquet")
    c("clean prices: nothing called a likely error", app.js(f"!{body}.querySelector('.uv-issue .uv-dot.w3, .uv-issue[data-weight=\"3\"]')") and not any("break" in x or "zeros" in x or "carried" in x for x in found))
    c("and told the orders kept in every row", app.wait(f"/low ≤ open \/ close ≤ high in every row/.test({body}?.innerText || '')", 20))
    if shots:
        app.screenshot(os.path.join(shots, "prices-clean-panel.png"))
    # The checks are rules: one turned off is no longer told of, at once, and is said to be off.
    app.js(f"{body}.querySelector('.uv-open').click()")
    app.wait(f"!!{page}?.querySelector('.uv-rules-toggle')", 20)
    app.js(f"{page}.querySelector('.uv-rules-toggle').click()")
    c("the page lists the checks as rules, those that cannot apply saying why", app.wait(f"{page}.querySelectorAll('.uv-rule').length >= 20 && [...{page}.querySelectorAll('.uv-rule.skipped .uv-pick-why')].length >= 1", 10))
    app.js(f"{page}.querySelector('.uv-rule[data-rule=orders] input').click()")
    c("a rule turned off is left out at once, every row not read again", app.wait(f"/checks turned off \(orders between columns\)/.test({page}.innerText) && !/low ≤ open/.test({page}.querySelector('.uv-fine')?.innerText || '') && /of every row/.test({page}.innerText)", 20))
    c("and is remembered for the file", "orders" in next((v.get("settings", {}).get("off", []) for k, v in (app.js("JSON.parse(localStorage.getItem('frds.dataCheck.files') || '{}')") or {}).items() if k.endswith("prices_clean.parquet")), []))
    c("after every row, rules the pass ran itself are not said to be skipped", app.js(f"['carried-forward', 'frequency', 'time-order', 'spikes'].every(id => !{page}.querySelector(`.uv-rule[data-rule=${{id}}]`).classList.contains('skipped'))"))
    if shots:
        app.screenshot(os.path.join(shots, "rules-page.png"))
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "language": "zh-CN"}})
        app.wait("document.documentElement.lang === 'zh-CN'", 10)
        app.wait(f"/检查项/.test({page}?.innerText || '')", 20)
        app.js(f"{page}.querySelector('.uv-rules-toggle')?.getAttribute('aria-expanded') === 'true' || {page}.querySelector('.uv-rules-toggle')?.click()")
        app.js(f"{page}.querySelector('.uv-rules')?.scrollIntoView()")
        app.screenshot(os.path.join(shots, "rules-page-zh.png"))
        invoke(app, "set_settings", {"settings": {**s, "language": s["language"]}})
        app.wait("document.documentElement.lang !== 'zh-CN'", 10)
        app.wait(f"!!{page}?.querySelector('.uv-rules-toggle')", 20)
        app.js(f"{page}.querySelector('.uv-rules-toggle')?.getAttribute('aria-expanded') === 'true' || {page}.querySelector('.uv-rules-toggle')?.click()")
    app.wait(f"!!{page}.querySelector('.uv-rule[data-rule=orders] input')", 10)
    app.js(f"{page}.querySelector('.uv-rule[data-rule=orders] input').click()")
    c("turned on again, it is told again at once, its work having been done by the pass", app.wait(f"/low ≤ open/.test({page}.querySelector('.uv-fine')?.innerText || '') && !/checks turned off/.test({page}.innerText) && /of every row/.test({page}.innerText)", 20))
    app.js("localStorage.removeItem('frds.dataCheck.askAbove')")

    # Kept for a file across a reload: the grouping chosen, a remembered column the
    # file no longer has (still checked), and an issue marked fine that has grown.
    tree_click(app, "contracts.csv", double=True)
    app.wait(f"!!{long_tab} && /contracts\.csv/.test({body}?.querySelector('.data-title')?.innerText || '')", 30)
    app.js(f"{long_tab}.click()")
    app.wait(f"!!{body}.querySelector('.uv-compare select')", 30)
    app.js(f"(() => {{ const s = {body}.querySelector('.uv-compare select'); s.value = ''; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
    app.wait(f"/compared with its whole column|All rows/.test({body}.querySelector('.uv-compare select').selectedOptions[0]?.innerText || '')", 20)
    files = app.js("JSON.parse(localStorage.getItem('frds.dataCheck.files') || '{}')") or {}
    base = next((k for k in files if k.endswith("contracts.csv")), "")[: -len("contracts.csv")]
    files[base + "series_long.csv"] = {"settings": {"within": ["no_such_column"], "time": "date", "level": "balanced", "exclude": [], "roles": {}}}
    files[base + "table_copies.csv"] = {"dismissed": [{"key": "repeated-rows|||", "count": 1, "level": "balanced"}]}
    app.js(f"localStorage.setItem('frds.dataCheck.files', {json.dumps(json.dumps(files))})")
    app.js("location.reload()")
    app.wait("/\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
    tree_click(app, "contracts.csv", double=True)
    app.wait(f"!!{long_tab} && /contracts\.csv/.test({body}?.querySelector('.data-title')?.innerText || '')", 30)
    app.js(f"{long_tab}.click()")
    app.wait(f"{body}?.querySelectorAll('.uv-ask .uv-choice').length === 2 || !!{body}?.querySelector('.uv-compare select')", 30)
    app.js(f"[...{body}.querySelectorAll('.uv-choice')][0]?.click()")
    c("after a reload, the grouping chosen for the file is kept", app.wait(f"/All rows/.test({body}.querySelector('.uv-compare select')?.selectedOptions[0]?.innerText || '')", 30))
    found = every_row("series_long.csv")
    c("a remembered column the file no longer has does not stop the check", app.wait(f"/of every row/.test({body}.querySelector('.uv-status')?.innerText || '') && !/Could not/.test({body}.innerText)", 30))
    found = every_row("table_copies.csv")
    c("an issue marked fine that has grown is shown again, saying so", any(x.startswith("4 rows are exact copies") for x in found) and app.js(f"[...{body}.querySelectorAll('.uv-issue')].some(li => /more than the 1 marked fine/.test(li.innerText))"))
    found = every_row("firm_freq.csv")
    c("firms at different frequencies are told with how many at each", any("at different frequencies: 24 by quarter, 6 by year" in x for x in found))
    found = every_row("accounts.csv")
    c("accounts: an industry that changes in one row of one firm is told", any("sic" in x and "same in every row of each" in x and "1 row with another value" in x for x in found))
    c("and assets that are not liabilities plus equity in three rows", any(x.startswith("at equals lt + ceq") and "but not in 3" in x for x in found))
    found = every_row("trades.csv")
    c("trades: no likely error claimed, and no key claimed for rows at irregular times", not app.js(f"!!{body}.querySelector('.uv-issue .uv-dot.w3')") and not any("combination" in x for x in found))
    c("and the symbol taken for what the rows are of", app.js(f"/12 .?symbol/.test({body}.querySelector('.uv-summary')?.innerText || '')"))
    found = every_row("segments.csv")
    c("firms' segments by year: nothing claimed, and years written as years", not app.js(f"!!{body}.querySelector('.uv-issue .uv-dot.w3')") and app.js(f"/over 15 years, 2005 – 2019/.test({body}.querySelector('.uv-summary')?.innerText || '')"))
    app.js(f"{body}.querySelector('.uv-open').click()")
    c("and the page says each segment is a series of its own", app.wait(f"/Each .?gvkey.? has several series, one for each .?sid/.test({page}?.innerText || '')", 20))
    found = every_row("mixed_freq.csv")
    c("yearly dates turning quarterly are told, with when", any(re.search(r"datadate steps by year until 2000-03(-31)?, then by quarter", x) for x in found))
    c("and rows written newest first are said not to be in time order", any("not in time order" in x for x in found))
    c("and the file is described as a series of mixed frequency, not as quarters", app.js(f"/A mixed-frequency series: 64 dates/.test({body}.querySelector('.uv-summary')?.innerText || '')"))
    found = every_row("months.csv")
    c("a month with twice its rows, as if stamped with the wrong month, is told", any("far more rows than usual" in x and "2000-01" not in x for x in found))
    every_row("prices.parquet")
    # The tab came back from before the reload with the rows read only: every row, as last time.
    app.js(f"{body}.querySelector('.uv-whole button')?.click()")
    app.wait(f"/of every row/.test({body}?.querySelector('.uv-status')?.innerText || '')", 60)
    c("a file checked again the same way says nothing changed since the last check", app.wait(f"/The same as the last check, on/.test({body}?.innerText || '')", 20) and not app.js(f"!!{body}.querySelector('.uv-new')"))
    # The swapped rows put right in the file, then checked again from the page: one issue no longer found.
    import duckdb
    prices = os.path.join(os.path.dirname(demo), "shell-shared", "prices.parquet")
    fixed = prices + ".fixed"
    duckdb.sql(f"COPY (SELECT firm, date, open, greatest(high, low) AS high, least(high, low) AS low, close, volume FROM '{prices}') TO '{fixed}' (FORMAT parquet)")
    os.replace(fixed, prices)
    app.js(f"{body}.querySelector('.uv-open').click()")
    app.wait(f"[...({page}?.querySelectorAll('button.uv-link') || [])].some(b => b.innerText === 'Check again')", 20)
    app.js(f"[...{page}.querySelectorAll('button.uv-link')].find(b => b.innerText === 'Check again').click()")
    app.wait(f"!!{page}?.querySelector('.uv-whole button')", 30)
    app.js(f"{page}.querySelector('.uv-whole button').click()")
    c("fixed in the file and checked again: the order no longer broken is said to be gone", app.wait(f"/Since the last check, on .*1 no longer found \\(an order broken\\)/.test({page}?.innerText || '')", 60))
    app.js("navigator.clipboard.writeText = async (t) => { window.__copied = t; }")
    app.js(f"{page}.querySelector('.uv-copy-summary').click()")
    c("the summary copied keeps what held, what was not checked and what changed", app.wait("/in every row/.test(window.__copied || '') && /Not checked:/.test(window.__copied || '') && /Since the last check/.test(window.__copied || '')", 10))
    if shots:
        app.screenshot(os.path.join(shots, "prices-since.png"))
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "language": "zh-CN"}})
        app.wait("document.documentElement.lang === 'zh-CN'", 10)
        app.wait(f"/与上次检查/.test({page}?.innerText || '')", 20)
        app.js(f"[...{page}.querySelectorAll('.uv-controls button.uv-link')].find(b => b.innerText === '选择…')?.click()")
        app.screenshot(os.path.join(shots, "prices-since-zh.png"))
        invoke(app, "set_settings", {"settings": {**s, "language": s["language"]}})
        app.wait("document.documentElement.lang !== 'zh-CN'", 10)

    # The default for every file: the checks that take longest start off; a file's own choice can be
    # made the default, which a file that chose nothing then follows, and one that chose keeps its own.
    app.js("localStorage.removeItem('frds.dataCheck.off')")
    app.js("location.reload()")
    app.wait("/\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
    rule = lambda id: f"{page}?.querySelector('.uv-rule[data-rule={id}]')"
    def rules_of(name):
        every_row(name)
        app.js(f"{body}.querySelector('.uv-open').click()")
        app.wait(f"!!{page}?.querySelector('.uv-rules-toggle')", 20)
        app.js(f"{page}.querySelector('.uv-rules-toggle').getAttribute('aria-expanded') === 'true' || {page}.querySelector('.uv-rules-toggle').click()")
        app.wait(f"!!{rule('rows')}", 10)
    rules_of("prices.parquet")
    c("by default the checks that take longest are off, saying they take longer", app.wait(f"['rows', 'pairs', 'spikes'].every(id => (r => r && !r.querySelector('input').checked && /takes longer/.test(r.innerText))({page}?.querySelector(`.uv-rule[data-rule=${{id}}]`))) && /every file starts with/.test({page}.querySelector('.uv-rules-default')?.innerText || '')", 20))
    app.js(f"{rule('rows')}.querySelector('input').click()")
    app.wait(f"!!{page}?.querySelector('.uv-rules-make-default') && {rule('rows')}.querySelector('input').checked", 30)
    app.js(f"{page}.querySelector('.uv-rules-make-default').click()")
    kept = lambda name: next((v.get("settings") or {} for k, v in (app.js("JSON.parse(localStorage.getItem('frds.dataCheck.files') || '{}')") or {}).items() if k.endswith(name)), {})
    c("a file's checks can be made the default for every file", app.wait("(o => o.length === 2 && o.includes('pairs') && o.includes('spikes'))(JSON.parse(localStorage.getItem('frds.dataCheck.off') || '[]'))", 10) and "off" not in kept("prices.parquet"))
    c("a file whose checks were chosen keeps its own", kept("prices_clean.parquet").get("off") == [])
    rules_of("accounts.csv")
    c("and another file follows the new default", app.wait(f"(r => r && (r.classList.contains('skipped') || r.querySelector('input').checked))({rule('rows')}) && [{rule('pairs')}, {rule('spikes')}].every(r => r && !r.querySelector('input').checked)", 20))
    if shots:
        app.js(f"{page}.querySelector('.uv-rules')?.scrollIntoView()")
        app.screenshot(os.path.join(shots, "rules-default.png"))

    invoke(app, "remove_licence")
    p = anomalies()
    c("removing the key turns it off again", p is not None and not p["enabled"] and invoke(app, "licence_status")["licence"] is None)
    app.js("location.reload()")
    app.wait("/\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
    if not app.js(f"!!{row('crsp_msf.csv')}"):
        tree_click(app, "raw")
        app.wait(f"!!{row('crsp_msf.csv')}")
    tree_click(app, "crsp_msf.csv", double=True)
    app.wait(f"[...({body}?.querySelectorAll('.side-tabs button') || [])].some(b => b.innerText === 'Column test')", 30)
    c("and after a reload the dataset has no Data check tab", not app.js(f"!!{tab}"))
    # The page's tab, kept across the reload, now names only the file.
    app.js("[...document.querySelectorAll('.tab')].find(t => t.querySelector('.tab-title')?.innerText === 'crsp_msf.csv' && t.querySelector('.tab-glyph'))?.click()")
    c("a page tab kept from before says its plugin is not loaded", app.wait("!![...document.querySelectorAll('.dataset-page.empty-state')].some(e => /not loaded now/.test(e.innerText))", 10))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
