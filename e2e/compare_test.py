"""End-to-end checks of Compare (frds Pro): Compare with… on a script, a
LaTeX source, a Word document and datasets, the picker of their versions,
and the views, on made-up files in a folder of their own.

    python -X utf8 e2e/compare_test.py <frds.exe> <scratch-folder>

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, tab_titles  # noqa: E402

PAGE = "document.querySelector('.tab-body:not([hidden]) .cmp')"
NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def docx(path, paras, mtime):
    """A small Word document: (style, text) paragraphs; text split into runs at '|'."""
    def p(style, text):
        ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        runs = "".join(f'<w:r><w:t xml:space="preserve">{t}</w:t></w:r>' for t in text.split("|"))
        return f"<w:p>{ppr}{runs}</w:p>"
    body = "".join(p(s, t) for s, t in paras)
    styles = f'<w:styles {NS}><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style></w:styles>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f'<?xml version="1.0"?><w:document {NS}><w:body>{body}</w:body></w:document>')
        z.writestr("word/styles.xml", styles)
    os.utime(path, (mtime, mtime))


def write(path, text, mtime, encoding="utf-8"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding=encoding, newline="") as f:
        f.write(text)
    os.utime(path, (mtime, mtime))


def make_project(root):
    shutil.rmtree(root, ignore_errors=True)
    old, new = time.time() - 86400 * 30, time.time() - 3600
    body = "".join(f"gen x{i} = {i}\n" for i in range(40))
    # The new script saved as UTF-8 with a byte order mark; its old copy, from another computer, as GBK with Windows line endings.
    write(os.path.join(root, "code", "clean_data.do"), "﻿use raw, clear\n* 数据清理\n" + body.replace("gen x7 = 7", "gen x7 = 70") + "drop if missing(y)\nsave clean, replace\n", new)
    write(os.path.join(root, "code", "old", "clean_data_v1.do"), "use raw, clear\r\n* 数据清理\r\n" + body.replace("\n", "\r\n") + "save clean, replace\r\n", old, encoding="gbk")
    write(os.path.join(root, "code", "tables.do"), "esttab using t1.tex\n", new)
    # Two scripts named alike but for a country: not versions, but similar names.
    write(os.path.join(root, "code", "reg_US.do"), "reg y x if us\n", new)
    write(os.path.join(root, "code", "reg_UK.do"), "reg y x if uk\n", new)
    # A long log: about 12 MB, one line changed.
    lines = [f"{i:>8} iteration log likelihood = -{i * 7 % 100003}.25\n" for i in range(240_000)]
    write(os.path.join(root, "logs", "run.log"), "".join(lines), new)
    lines[120_000] = "  120000 iteration log likelihood = converged\n"
    write(os.path.join(root, "logs", "old", "run_v1.log"), "".join(lines), old)
    intro = "We study how firms hold cash\nover the business cycle.\n\n"
    data = "The data come from Compustat and CRSP, matched by the\nCCM link table, from 1980 to 2020.\n\n"
    results = "Cash holdings rise in recessions, more so for firms\nwithout access to bond markets.\n\n"
    write(os.path.join(root, "paper", "main_v2.tex"), "\\section{Introduction}\n" + intro + "\\section{Data}\n" + data + results + "% check with coauthors\n", old)
    write(os.path.join(root, "paper", "main.tex"), "\\section{Introduction}\nWe study how firms hold cash over the business\ncycle.\n\n\\section{Data and Sample}\n" + results.replace("for firms\n", "for firms % ask WRDS about the link\n") + data.replace("2020", "2023") + "% checked\n", new)
    docx(os.path.join(root, "paper", "draft_old.docx"), [("Heading1", "Introduction"), ("", "We study how |firms hold cash."), ("", "The sample runs from 1980 to 2020.")], old)
    docx(os.path.join(root, "paper", "draft.docx"), [("Heading1", "Introduction"), ("", "We study how firms |hold cash over the cycle."), ("", "The sample runs from 1980 to 2023.")], new)
    # The lock file Word leaves beside a document it has open: not a document.
    write(os.path.join(root, "paper", "~$draft.docx"), "lock", new)
    # A panel of returns and its older copy: a return within float noise, one changed, a tag's case, a firm each side alone, a column added.
    write(os.path.join(root, "data", "old", "panel_v1.csv"), "permno,date,ret,tag\n1,2020-01-31,0.5,x\n1,2020-02-29,0.25,y\n2,2020-01-31,1.0,z\n3,2020-01-31,2.0,w\n", old)
    write(os.path.join(root, "data", "panel.csv"), "permno,date,ret,tag,extra\n1,2020-01-31,0.5000000001,x,7\n1,2020-02-29,0.25,Y,7\n2,2020-01-31,1.5,z,7\n4,2020-01-31,3.0,v,7\n", new)
    # The app's own made-up Compustat rows, as Stata and as SAS saved them.
    fixtures = os.path.join(HERE, "..", "src-tauri", "tests", "fixtures")
    shutil.copy(os.path.join(fixtures, "funda_v118.dta"), os.path.join(root, "data", "funda.dta"))
    shutil.copy(os.path.join(fixtures, "funda.sas7bdat"), os.path.join(root, "data", "funda.sas7bdat"))


def right_click(app, name):
    # The tree may still be filling in after the project opens.
    app.wait(f"[...document.querySelectorAll('.tree-row .tree-name')].some(n => n.textContent === {json.dumps(name)})", 20)
    app.js(f"""(() => {{ const el = [...document.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)});
        const r = el.getBoundingClientRect();
        el.dispatchEvent(new MouseEvent('contextmenu', {{bubbles: true, cancelable: true, clientX: r.left + 5, clientY: r.top + 5}})); }})()""")
    app.wait("!!document.querySelector('.context-menu')", 5)
    return app.js("[...document.querySelectorAll('.context-menu .menu-row')].map(r => r.firstChild.innerText)")


def choose(app, label):
    app.js(f"[...document.querySelectorAll('.context-menu .menu-row')].find(r => r.firstChild.innerText === {json.dumps(label)}).click()")


def expand(app, name):
    app.wait(f"[...document.querySelectorAll('.tree-row .tree-name')].some(n => n.textContent === {json.dumps(name)})", 15)
    app.js(f"""(() => {{ const r = [...document.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)});
        if (r && r.querySelector('.tree-caret')?.textContent === '▸') r.dispatchEvent(new MouseEvent('click', {{bubbles: true}})); }})()""")


def page_text(app):
    return app.js(f"{PAGE}?.innerText || ''")


def main(exe, scratch):
    root = os.path.join(scratch, "compare-project")
    data = os.path.join(scratch, "compare-data")
    shutil.rmtree(data, ignore_errors=True)
    make_project(root)
    keys = os.path.join(scratch, "compare-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "test.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    key = node("issue", pem, "--name", "E2E Test", "--id", "T-1")
    shots = os.environ.get("FRDS_E2E_SHOTS")

    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    c = app.check
    try:
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        expand(app, "paper")
        app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('main.tex'))", 10)
        items = right_click(app, "main.tex")
        c("without a licence, Compare is not offered", "Open" in items and "Compare with…" not in items)
        app.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
        invoke(app, "set_licence", {"key": key})
        c("a licence key is taken", (invoke(app, "licence_status") or {}).get("licence") is not None)
        app.js("location.reload()")
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        for d in ("code", "paper"):
            expand(app, d)
        app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('main.tex'))", 10)

        # LaTeX: its other version is found beside it, the older one on the left.
        menu_items = right_click(app, "main.tex")
        c("Compare with… is in a .tex file's menu", "Compare with…" in menu_items)
        choose(app, "Compare with…")
        c("the picker lists the file's other version", app.wait(f"/main_v2\\.tex/.test({PAGE}?.innerText || '')", 20))
        c("and not a file of another name", "tables" not in page_text(app))
        if shots:
            app.screenshot(os.path.join(shots, "compare-picker.png"))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-item')].find(b => /main_v2/.test(b.innerText)).click()")
        c("the two are compared", app.wait(f"/changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))
        txt = page_text(app)
        c("older on the left", app.js(f"{PAGE}.querySelector('.cmp-files > div').innerText.includes('main_v2.tex')"))
        c("the tab is named for both", any("main.tex ↔ main_v2.tex" in t for t in tab_titles(app)))
        c("a rewrapped paragraph is not a change", "We study how firms hold cash over the business" in txt and app.js(f"![...{PAGE}.querySelectorAll('.cmp-cell.del, .cmp-cell.add')].some(e => /business/.test(e.innerText))"))
        c("a changed word is marked", app.js(f"[...{PAGE}.querySelectorAll('span.d')].some(s => s.innerText === '2020') && [...{PAGE}.querySelectorAll('span.a')].some(s => s.innerText === '2023')"))
        c("a moved paragraph is linked both ways", app.js(f"{PAGE}.querySelectorAll('.cmp-movelink').length") == 2)
        c("a renamed heading is a change", app.js(f"[...{PAGE}.querySelectorAll('span.a')].some(s => /and Sample/.test(s.innerText))"))
        if shots:
            app.screenshot(os.path.join(shots, "compare-tex.png"))
        n = app.js(f"{PAGE}.querySelectorAll('.cmp-cell.del, .cmp-cell.add, .cmp-cell.mov').length")
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-check')].find(l => /Hide comments/.test(l.innerText)).querySelector('input').click()")
        c("comments can be hidden", app.wait(f"!/coauthors/.test({PAGE}?.innerText || '') && /changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))
        c("leaving fewer changes", app.js(f"{PAGE}.querySelectorAll('.cmp-cell.del, .cmp-cell.add, .cmp-cell.mov').length") < n)
        c("a comment at the end of a line is hidden too", "ask WRDS" not in page_text(app))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-seg button')].find(b => b.innerText === 'One column').click()")
        c("one column shows the changes inline", app.wait(f"!!{PAGE}?.querySelector('.cmp-grid.one')", 20) and app.js(f"[...{PAGE}.querySelectorAll('.cmp-grid.one span.d')].some(s => s.innerText === '2020')"))
        if shots:
            app.screenshot(os.path.join(shots, "compare-tex-one.png"))
        app.js(f"{PAGE}.querySelectorAll('.cmp-bar .cmp-button')[1].click()")
        c("next change goes to the first", app.wait(f"/^1 of/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 5))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-button')].find(b => /Swap/.test(b.innerText)).click()")
        c("sides can be swapped", app.wait(f"{PAGE}?.querySelector('.cmp-files > div')?.innerText.includes('main.tex') && !{PAGE}.querySelector('.cmp-files > div').innerText.includes('main_v2')", 20))
        c("the view chosen is kept with the tab", app.js(f"!!{PAGE}.querySelector('.cmp-grid.one')"))

        # A script: its old copy in a backup folder, line endings not a change.
        right_click(app, "clean_data.do")
        choose(app, "Compare with…")
        c("a script's backup in an old/ folder is found", app.wait(f"/clean_data_v1\\.do/.test({PAGE}?.innerText || '')", 20))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-item')].find(b => /clean_data_v1/.test(b.innerText)).click()")
        c("one line changed, one added, line endings aside", app.wait(f"/1 changed · 1 added/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))
        c("unchanged lines are folded", app.js(f"[...{PAGE}.querySelectorAll('.cmp-fold')].some(b => /Show \\d+ unchanged/.test(b.innerText))"))
        c("the changed characters are marked", app.js(f"[...{PAGE}.querySelectorAll('span.a')].some(s => s.innerText === '70')"))
        c("a changed line keeps its code's colours", app.js(f"[...{PAGE}.querySelectorAll('.cmp-cell.add span.tok-keyword')].some(s => s.innerText === 'gen')"))
        c("an old copy saved as GBK is read as GBK, and says so, its Chinese not a change", "read as GBK" in page_text(app) and not app.js(f"[...{PAGE}.querySelectorAll('.cmp-cell.del, .cmp-cell.add')].some(e => /数据/.test(e.innerText))"))
        c("a byte order mark is not a change", not app.js(f"[...{PAGE}.querySelectorAll('.cmp-cell.del, .cmp-cell.add')].some(e => /use raw/.test(e.innerText))"))
        if shots:
            app.screenshot(os.path.join(shots, "compare-do.png"))

        # Names alike but for a country: offered apart, as similar names.
        right_click(app, "reg_US.do")
        choose(app, "Compare with…")
        c("a name alike but for a tag is a similar name, not a version", app.wait(f"/Similar names/i.test({PAGE}?.innerText || '') && /reg_UK/.test({PAGE}?.innerText || '') && /No other versions/.test({PAGE}?.innerText || '')", 20))
        if shots:
            app.screenshot(os.path.join(shots, "compare-similar.png"))

        # A 12 MB log: only what is drawn is sent; a fold's rows come when it is opened.
        expand(app, "logs")
        app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('run.log'))", 10)
        right_click(app, "run.log")
        choose(app, "Compare with…")
        app.wait(f"/run_v1\\.log/.test({PAGE}?.innerText || '')", 20)
        t0 = time.time()
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-item')].find(b => /run_v1/.test(b.innerText)).click()")
        c("a 12 MB file is compared", app.wait(f"/1 changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 60))
        print(f"  (12 MB log compared and drawn in {time.time() - t0:.1f} s)")
        c("its unchanged lines folded on both sides of the change", app.js(f"[...{PAGE}.querySelectorAll('.cmp-fold')].map(b => b.innerText).join('|')") == "Show 119,997 unchanged|Show 119,996 unchanged")
        app.js(f"{PAGE}.querySelector('.cmp-fold').click()")
        c("opening a fold draws its first rows, folding the rest", app.wait(f"/Show 117,997 unchanged/.test({PAGE}?.innerText || '') && /iteration log likelihood = -0\\.25/.test({PAGE}?.innerText || '')", 20))

        # Word: runs split differently are not a change; the words that are, are.
        right_click(app, "draft.docx")
        choose(app, "Compare with…")
        app.wait(f"/draft_old\\.docx/.test({PAGE}?.innerText || '')", 20)
        c("Word's lock file is not offered as a version", "~$" not in page_text(app))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-item')].find(b => /draft_old/.test(b.innerText)).click()")
        c("a Word document is compared", app.wait(f"/2 changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))
        c("its heading shown as one", app.js(f"!!{PAGE}.querySelector('.cmp-cell.h1')"))
        c("its added words marked", app.js(f"[...{PAGE}.querySelectorAll('span.a')].some(s => /over the cycle/.test(s.innerText))"))
        if shots:
            app.screenshot(os.path.join(shots, "compare-docx.png"))

        # Datasets: paired by the firm and the date, numbers within a tolerance by default.
        expand(app, "data")
        app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('panel.csv'))", 10)
        menu_items = right_click(app, "panel.csv")
        c("Compare with… is in a dataset's menu", "Compare with…" in menu_items)
        choose(app, "Compare with…")
        c("its older copy is found", app.wait(f"/panel_v1\\.csv/.test({PAGE}?.innerText || '')", 20))
        c("and no Git history is offered for a dataset", "History in Git" not in page_text(app))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-item')].find(b => /panel_v1/.test(b.innerText)).click()")
        tabs = f"[...{PAGE}.querySelectorAll('.cmp-tabs button')].map(b => b.innerText).join('|')"
        c("two datasets are compared, rows paired by the firm and the date", app.wait(f"/Rows paired by permno, date/.test({PAGE}?.querySelector('.cmp-summary')?.innerText || '')", 30))
        c("two rows changed, one only on each side, float noise aside", app.js(tabs) == "Columns|Changed rows (2)|Only on the left (1)|Only on the right (1)")
        c("the older copy on the left", app.js(f"{PAGE}.querySelector('.cmp-files > div').innerText.includes('panel_v1.csv')"))
        c("the key's chooser stays shut until asked for", app.js(f"{PAGE}.querySelector('.cmp-keybox').offsetParent === null"))
        c("the column added is marked", app.js(f"[...{PAGE}.querySelectorAll('.cmp-table tr')].some(r => /extra/.test(r.innerText) && /added/.test(r.innerText))"))
        c("each column's values changed are counted", app.js(f"[...{PAGE}.querySelectorAll('.cmp-table tr')].find(r => /^ret/.test(r.innerText))?.querySelector('.cmp-numcell')?.innerText.trim().startsWith('1')"))
        if shots:
            app.screenshot(os.path.join(shots, "compare-data-columns.png"))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-tabs button')].find(b => /Changed rows/.test(b.innerText)).click()")
        c("a changed value shows the old struck out and the new", app.wait(f"[...{PAGE}.querySelectorAll('td.cmp-changed')].some(t => t.querySelector('span.d')?.innerText === 'y' && t.querySelector('span.a')?.innerText === 'Y')", 10))
        if shots:
            app.screenshot(os.path.join(shots, "compare-data-rows.png"))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-bar .cmp-seg button')].find(b => b.innerText === 'Exact').click()")
        c("exactly, the return within float noise is a change too", app.wait(f"{tabs}.includes('Changed rows (3)')", 30))
        c("and the tab shown is kept", app.js(f"{PAGE}.querySelector('.cmp-tabs button.on')?.innerText.startsWith('Changed rows')"))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-bar .cmp-check')].find(l => /Ignore case/.test(l.innerText)).querySelector('input').click()")
        c("ignoring case, a tag in capitals is not a change", app.wait(f"{tabs}.includes('Changed rows (2)')", 30))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-bar .cmp-seg button')].find(b => b.innerText === 'Within').click()")
        app.wait(f"!!{PAGE}?.querySelector('.cmp-tol') && !{PAGE}.querySelector('.cmp-tol').disabled", 30)
        app.js(f"(() => {{ const t = {PAGE}.querySelector('.cmp-tol'); t.value = '0.5'; t.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}})); }})()")
        c("a tolerance set by the user: 1.0 and 1.5 within a half of the larger", app.wait(f"{tabs}.includes('Changed rows (0)')", 30))
        # Rows paired by columns that repeat: whole rows compared, and said so.
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-summary .cmp-link')].find(b => /Change/.test(b.innerText)).click()")
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-keybox label')].find(l => /date/.test(l.innerText)).querySelector('input').click()")
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-keybox .cmp-button')].find(b => b.innerText === 'Pair rows').click()")
        c("a key that repeats is refused, whole rows compared", app.wait(f"/do not pick out one row/.test({PAGE}?.innerText || '') && /Rows compared whole/.test({PAGE}.querySelector('.cmp-summary').innerText)", 30))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-summary .cmp-link')].find(b => /Change/.test(b.innerText)).click()")
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-keybox .cmp-button')].find(b => b.innerText === 'Find for me').click()")
        c("and found again on request", app.wait(f"/Rows paired by permno, date/.test({PAGE}?.querySelector('.cmp-summary')?.innerText || '')", 30))
        # CSV can be compared as text too.
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-bar .cmp-check')].find(l => /Compare as text/.test(l.innerText)).querySelector('input').click()")
        c("CSV compared as text, line by line", app.wait(f"/changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 30))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-bar .cmp-check')].find(l => /Compare as text/.test(l.innerText)).querySelector('input').click()")
        c("and back as data", app.wait(f"!!{PAGE}?.querySelector('.cmp-summary')", 30))
        # Two formats: Stata against SAS, found by a search in the picker.
        right_click(app, "funda.dta")
        choose(app, "Compare with…")
        app.wait(f"!!{PAGE}?.querySelector('.cmp-pick input[type=search]')", 20)
        app.js(f"(() => {{ const i = {PAGE}.querySelector('.cmp-pick input[type=search]'); i.value = 'funda'; i.dispatchEvent(new Event('input', {{bubbles: true}})); }})()")
        c("a dataset of another format is offered", app.wait(f"[...{PAGE}.querySelectorAll('.cmp-item')].some(b => /funda\\.sas7bdat/.test(b.innerText))", 20))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-item')].find(b => /funda\\.sas7bdat/.test(b.innerText)).click()")
        ok = app.wait(f"/Rows paired by gvkey/.test({PAGE}?.querySelector('.cmp-summary')?.innerText || '') && {tabs} === 'Columns|Changed rows (1)|Only on the left (2)|Only on the right (0)'", 30)
        c("Stata against SAS: paired by gvkey, a total missing in SAS a change within the tolerance, two firms only in Stata", ok)
        c("columns SAS lacks are dropped, its date added, a label changed", app.js(f"(() => {{ const t = {PAGE}.querySelector('.cmp-table').innerText; return /lt\\s*dropped/.test(t) && /datadate\\s*added/.test(t) && /at\\s*label changed/.test(t); }})()"))
        if shots:
            app.screenshot(os.path.join(shots, "compare-data-formats.png"))
        # What a page keeps is let go when it compares again or closes.
        kept = "Promise.all([...Array(60).keys()].map(i => window.__TAURI_INTERNALS__.invoke('pro_compare_data_rows', {id: i + 1, kind: 'left', from: 0, to: 1}).then(r => r ? 1 : 0, () => 0))).then(x => x.reduce((a, b) => a + b, 0))"
        c("only the comparisons shown are kept, one for each tab of datasets", app.js(kept) == 2)
        app.js("[...document.querySelectorAll('.tab')].find(t => t.querySelector('.tab-title')?.innerText === 'funda.dta ↔ funda.sas7bdat').querySelector('.tab-close').click()")
        c("closing a tab lets its comparison go", app.wait(f"({kept}).then(n => n === 1)", 10))

        # Compare on its own: from the toolbar, a file picked in each of two panels.
        app.js("document.querySelector('.activity-item[aria-label=Compare]').click()")
        c("Compare has a button of its own on the toolbar, opening two panels", app.wait(f"{PAGE}?.querySelectorAll('.cmp-panel').length === 2", 20))
        panel = lambda i: f"{PAGE}.querySelectorAll('.cmp-panel')[{i}]"
        row = lambda i, name: f"[...{panel(i)}.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)})"
        def enter(i, name):
            app.wait(f"!!{row(i, name)}", 10)
            app.js(f"{row(i, name)}.dispatchEvent(new MouseEvent('click', {{bubbles: true}}))")
        c("each panel is the side bar's tree of the project's folders, with its icons", app.wait(f"/compare-project/i.test({panel(0)}.querySelector('.root-title')?.innerText || '') && !!{row(0, 'code')}", 10))
        c("and Compare waits for a file on each side", app.js(f"{PAGE}.querySelector('.cmp-go').disabled"))
        enter(0, "code"); enter(0, "clean_data.do")
        c("a click picks a file, marked as in the side bar", app.wait(f"{row(0, 'clean_data.do')}?.classList.contains('selected')", 10))
        enter(1, "paper")
        c("with a script on the left, the right greys out files of another kind", app.wait(f"{row(1, 'main.tex')}?.classList.contains('dimmed')", 10))
        c("and Word's lock file is never offered", app.js(f"{row(1, '~$draft.docx')}?.classList.contains('dimmed') !== false"))
        enter(1, "main.tex")
        c("a greyed-out file cannot be picked", app.js(f"/none chosen/.test({panel(1)}.querySelector('.cmp-picked').innerText)"))
        enter(1, "code"); enter(1, "old"); enter(1, "clean_data_v1.do")
        c("a file picked on each side, Compare is ready", app.wait(f"!{PAGE}.querySelector('.cmp-go').disabled", 10))
        if shots:
            app.screenshot(os.path.join(shots, "compare-two-panels.png"))
        app.js(f"{PAGE}.querySelector('.cmp-go').click()")
        c("the two are compared, the line only the older has as deleted", app.wait(f"/1 changed · 1 deleted/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))
        c("each where it was put: the newer on the left, as picked", app.js(f"{PAGE}.querySelector('.cmp-files > div').innerText.includes('clean_data.do') && !{PAGE}.querySelector('.cmp-files > div').innerText.includes('_v1')"))
        c("the tab named for both", any("clean_data.do ↔ clean_data_v1.do" in t for t in tab_titles(app)))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-button')].find(b => /Choose other files/.test(b.innerText)).click()")
        c("choosing other files goes back to the panels, as they were", app.wait(f"{PAGE}?.querySelectorAll('.cmp-panel').length === 2 && /clean_data_v1\\.do/.test({panel(1)}.querySelector('.cmp-picked').innerText) && !{PAGE}.querySelector('.cmp-go').disabled", 10))

        # Two kinds are not compared.
        err = app.js(f"window.__TAURI_INTERNALS__.invoke('pro_compare', {{a: {json.dumps(os.path.join(root, 'paper', 'main.tex'))}, b: {json.dumps(os.path.join(root, 'paper', 'draft.docx'))}}}).then(() => null, e => String(e))")
        c("files of two kinds are refused", "same kind" in (err or ""))
        # Tabs are kept a moment after the last change.
        time.sleep(1)
    finally:
        app.close()

    # The tabs come back after a restart, with their pair and view.
    again = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    try:
        again.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        # Named once the plugins have loaded, before any of their pages is drawn.
        named = "(() => { const t = [...document.querySelectorAll('.tab .tab-title')].map(t => t.innerText); return t.includes('main.tex ↔ main_v2.tex') && t.includes('draft.docx ↔ draft_old.docx'); })()"
        again.check("after a restart the comparisons' tabs are back, named for both files", again.wait(named, 20))
        again.js("[...document.querySelectorAll('.tab')].find(t => t.querySelector('.tab-title')?.innerText === 'main.tex ↔ main_v2.tex').click()")
        again.check("and show their pair, swapped and in one column as left", again.wait(f"/changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '') && !!{PAGE}.querySelector('.cmp-grid.one') && {PAGE}.querySelector('.cmp-files > div').innerText.includes('main.tex')", 30))
        again.js("[...document.querySelectorAll('.tab')].find(t => t.querySelector('.tab-title')?.innerText === 'panel.csv ↔ panel_v1.csv').click()")
        again.check("a comparison of datasets is back with the key and the tab it showed", again.wait(f"/Rows paired by permno, date/.test({PAGE}?.querySelector('.cmp-summary')?.innerText || '') && /Changed rows/.test({PAGE}.querySelector('.cmp-tabs button.on')?.innerText || '')", 30))
    finally:
        again.close()
    failures = app.failures + again.failures
    print(f"{app.passes + again.passes} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
