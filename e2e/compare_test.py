"""End-to-end checks of Compare (frds Pro): Compare with… on a script, a
LaTeX source and a Word document, the picker of their versions, and the two
views, on made-up files in a folder of their own.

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


def write(path, text, mtime):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.utime(path, (mtime, mtime))


def make_project(root):
    shutil.rmtree(root, ignore_errors=True)
    old, new = time.time() - 86400 * 30, time.time() - 3600
    body = "".join(f"gen x{i} = {i}\n" for i in range(40))
    write(os.path.join(root, "code", "clean_data.do"), "use raw, clear\n" + body.replace("gen x7 = 7", "gen x7 = 70") + "drop if missing(y)\nsave clean, replace\n", new)
    write(os.path.join(root, "code", "old", "clean_data_v1.do"), "use raw, clear\r\n" + body.replace("\n", "\r\n") + "save clean, replace\r\n", old)
    write(os.path.join(root, "code", "tables.do"), "esttab using t1.tex\n", new)
    intro = "We study how firms hold cash\nover the business cycle.\n\n"
    data = "The data come from Compustat and CRSP, matched by the\nCCM link table, from 1980 to 2020.\n\n"
    results = "Cash holdings rise in recessions, more so for firms\nwithout access to bond markets.\n\n"
    write(os.path.join(root, "paper", "main_v2.tex"), "\\section{Introduction}\n" + intro + "\\section{Data}\n" + data + results + "% check with coauthors\n", old)
    write(os.path.join(root, "paper", "main.tex"), "\\section{Introduction}\nWe study how firms hold cash over the business\ncycle.\n\n\\section{Data and Sample}\n" + results + data.replace("2020", "2023") + "% checked\n", new)
    docx(os.path.join(root, "paper", "draft_old.docx"), [("Heading1", "Introduction"), ("", "We study how |firms hold cash."), ("", "The sample runs from 1980 to 2020.")], old)
    docx(os.path.join(root, "paper", "draft.docx"), [("Heading1", "Introduction"), ("", "We study how firms |hold cash over the cycle."), ("", "The sample runs from 1980 to 2023.")], new)


def right_click(app, name):
    app.js(f"""(() => {{ const el = [...document.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)});
        const r = el.getBoundingClientRect();
        el.dispatchEvent(new MouseEvent('contextmenu', {{bubbles: true, cancelable: true, clientX: r.left + 5, clientY: r.top + 5}})); }})()""")
    app.wait("!!document.querySelector('.context-menu')", 5)
    return app.js("[...document.querySelectorAll('.context-menu .menu-row')].map(r => r.firstChild.innerText)")


def choose(app, label):
    app.js(f"[...document.querySelectorAll('.context-menu .menu-row')].find(r => r.firstChild.innerText === {json.dumps(label)}).click()")


def expand(app, name):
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
        c("the tab is named for both", any("main_v2.tex ↔ main.tex" in t for t in tab_titles(app)))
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
        if shots:
            app.screenshot(os.path.join(shots, "compare-do.png"))

        # Word: runs split differently are not a change; the words that are, are.
        right_click(app, "draft.docx")
        choose(app, "Compare with…")
        app.wait(f"/draft_old\\.docx/.test({PAGE}?.innerText || '')", 20)
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-item')].find(b => /draft_old/.test(b.innerText)).click()")
        c("a Word document is compared", app.wait(f"/2 changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))
        c("its heading shown as one", app.js(f"!!{PAGE}.querySelector('.cmp-cell.h1')"))
        c("its added words marked", app.js(f"[...{PAGE}.querySelectorAll('span.a')].some(s => /over the cycle/.test(s.innerText))"))
        if shots:
            app.screenshot(os.path.join(shots, "compare-docx.png"))

        # Two kinds are not compared.
        err = app.js(f"window.__TAURI_INTERNALS__.invoke('pro_compare', {{a: {json.dumps(os.path.join(root, 'paper', 'main.tex'))}, b: {json.dumps(os.path.join(root, 'paper', 'draft.docx'))}}}).then(() => null, e => String(e))")
        c("files of two kinds are refused", "same kind" in (err or ""))
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
