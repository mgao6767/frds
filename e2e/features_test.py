"""End-to-end checks of context menus, split panes, search grouping, the HTML
viewer, highlighting what a search found, and path variables.

    python -X utf8 e2e/features_test.py <frds.exe> <scratch-folder>

Run shell_test.py first: it builds the demo project and second folder this
uses. Nothing here opens Explorer or another program: those menu items are
checked for being offered, and the commands behind them for what they refuse.
"""

import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import active_tab, invoke, invoke_error, menu, root_title, tab_titles, tree_click  # noqa: E402

BODY = ".pane.focused .tab-body:not([hidden]), .pane:only-child .tab-body:not([hidden])"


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


def main(exe, scratch):
    # Long names, as the index stores them (not 8.3 names such as ADRIAN~1).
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
    with open(os.path.join(shared, "master.do"), "w") as f:
        f.write('global root "C:/somewhere/else"\nuse "$base/raw/crsp_msf.csv", clear\nuse "$base/raw/funda.dta", clear\n')

    app = App(exe, args=[demo], data_dir=data)
    try:
        run(app, demo, shared)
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
    c("the backend refuses to open a script", bool(err) and "would run" in err)
    err = invoke_error(app, "reveal_in_folder", {"path": os.environ.get("WINDIR", "C:\\Windows")})
    c("and to show files outside the project", bool(err) and "not in the open project" in err)
    items = context(app, "document.querySelector('.tab')")
    c("right-click on a tab offers close, split and copy", all(x in items for x in ["Close", "Split right", "Copy path"]) and any("Close others" in x for x in items))
    app.key(".context-menu", "Escape")

    # Query and lineage from a file.
    c("Query this file is offered only where the Query tab can read the file", "Query this file" not in context(app, row("funda.dta")))
    app.key(".context-menu", "Escape")
    context(app, row("crsp_msf.csv"))
    choose(app, "Query this file")
    c("Query this file runs a query on it", app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === 'Query' && !!document.querySelector('{BODY.split(',')[0]} canvas, {BODY.split(',')[1]} canvas')", 20))
    context(app, row("02_merge.py"))
    choose(app, "Show in lineage")
    c("Show in lineage selects the file", app.wait("!!document.querySelector('.react-flow__node.is-selected, .react-flow__node .is-selected')", 20))
    c("the toolbar has Lineage and Query buttons", app.js("[...document.querySelectorAll('.toolbar-button')].map(b => b.innerText).join(' ')").count("Lineage") == 1)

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
    # Closing a pane's last tab removes the pane.
    for _ in range(10):
        n = app.js("document.querySelectorAll('.pane').length")
        if n == 1:
            break
        app.js("document.querySelectorAll('.pane')[1].querySelector('.tab .tab-close').click()")
        time.sleep(0.2)
    c("a pane with no tabs left goes away", app.js("document.querySelectorAll('.pane').length") == 1)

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
    app.type(".toolbar-search", "var:permno")
    app.key(".toolbar-search", "Enter")
    app.wait("[...document.querySelectorAll('.hit strong')].some(s => s.innerText === 'crsp_msf.csv')", 20)
    app.js("[...document.querySelectorAll('.hit')].find(h => h.querySelector('strong').innerText === 'crsp_msf.csv').dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    c("opening a dataset marks the matching column", app.wait("[...document.querySelectorAll('.tab-body:not([hidden]) .schema-item.found .col-name')].some(n => n.innerText === 'permno')", 20))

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

    app.screenshot(os.path.join(os.path.dirname(demo), "features-final.png"))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
