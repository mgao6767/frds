"""End-to-end checks of the app shell, run against a built frds.exe.

    python -X utf8 e2e/shell_test.py <frds.exe> <scratch-folder>

Builds the demo project and a second folder in the scratch folder, starts
frds with its own data folder, and drives it through the WebView2 DevTools
protocol. Windows only: it marks a file "offline" to stand in for a file
that OneDrive or Dropbox keeps in the cloud.
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402

ALT, CTRL, SHIFT = 1, 2, 8


def png(path, w=40, h=24):
    """A small striped PNG, written without any imaging library."""
    rows = b"".join(
        b"\x00" + b"".join(bytes((x * 6 % 256, y * 10 % 256, 160)) for x in range(w)) for y in range(h)
    )

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def invoke_error(app, cmd, args=None):
    """The error a command fails with, or None if it succeeds."""
    return app.js(
        f"window.__TAURI_INTERNALS__.invoke({json.dumps(cmd)}, {json.dumps(args or {})}).then(() => null, e => String(e))"
    )


def invoke(app, cmd, args=None):
    return app.js(f"window.__TAURI_INTERNALS__.invoke({json.dumps(cmd)}, {json.dumps(args or {})})")


def menu(app, item):
    """What choosing a menu item does: the native menu sends this same event."""
    app.js(f"window.__TAURI_INTERNALS__.invoke('plugin:event|emit', {{event: 'menu', payload: {json.dumps(item)}}})")


def active_tab(app):
    return app.js("(document.querySelector('.tab.active .tab-title') || {}).innerText || ''")


def tab_titles(app):
    return app.js("[...document.querySelectorAll('.tab .tab-title')].map(t => t.innerText)")


def tree_click(app, name, double=False):
    """Click a row in the side bar's file tree by its name."""
    kind = "dblclick" if double else "click"
    return app.js(
        f"""(() => {{ const r = [...document.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.innerText === {json.dumps(name)});
           if (!r) return false; r.dispatchEvent(new MouseEvent({json.dumps(kind)}, {{bubbles: true}})); return true; }})()"""
    )


def root_title(app, name, kind="click"):
    """Click the heading of one of the project's folders in the side bar."""
    return app.js(
        f"""(() => {{ const r = [...document.querySelectorAll('.root-title')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)});
           if (!r) return false; r.dispatchEvent(new MouseEvent({json.dumps(kind)}, {{bubbles: true}})); return true; }})()"""
    )


def large_sort(app, c, scratch):
    """A sort of a large Feather file shows its first rows before the file is loaded, and the
    rest once every row is sorted."""
    try:
        import pyarrow as pa
        import pyarrow.feather as feather
    except ImportError:
        print("  SKIPPED: Python has no pyarrow module to write a Feather file, so sorting a large file is not checked")
        return
    n = 120_000
    path = os.path.join(scratch, "large_sort.feather")
    # v is every number below n once, in an order unlike the rows'.
    feather.write_feather(pa.table({"id": list(range(n)), "v": [(i * 7919) % n for i in range(n)], "name": [f"row {i}" for i in range(n)]}), path, compression="uncompressed")
    s0 = invoke(app, "get_settings")
    invoke(app, "set_settings", {"settings": {**s0, "largeFileMb": 1}})
    try:
        info = invoke(app, "open_dataset", {"path": path})
        c("a Feather file over the size set is read a page at a time", info["large"] and info["rowCount"] == n)
        v = invoke(app, "view_dataset", {"path": path, "filter": None, "sort": "v", "descending": True})
        c("sorting it gives every row", v["rowCount"] == n)
        first = invoke(app, "read_rows", {"path": v["path"], "offset": 0, "limit": 2})
        c("its first rows, largest first", [r[1] for r in first] == [str(n - 1), str(n - 2)])
        deep = invoke(app, "read_rows", {"path": v["path"], "offset": 100_000, "limit": 1})
        c("and rows past them once every row is sorted", deep[0][1] == str(n - 1 - 100_000))
        invoke(app, "close_dataset", {"path": v["path"]})
        v = invoke(app, "view_dataset", {"path": path, "filter": "v % 2 = 0", "sort": "v", "descending": False})
        c("a filter and a sort: the rows it keeps, smallest first", v["rowCount"] == n // 2 and invoke(app, "read_rows", {"path": v["path"], "offset": 50_000, "limit": 1})[0][1] == "100000")
        invoke(app, "close_dataset", {"path": v["path"]})
        invoke(app, "close_dataset", {"path": path})
    finally:
        invoke(app, "set_settings", {"settings": s0})
        os.remove(path)


def main(exe, scratch):
    demo = os.path.join(scratch, "shell-demo")
    shared = os.path.join(scratch, "shell-shared")
    data = os.path.join(scratch, "shell-data")
    for d in (demo, shared, data):
        shutil.rmtree(d, ignore_errors=True)
    subprocess.run([sys.executable, os.path.join(HERE, "make_demo.py"), demo], check=True)
    os.makedirs(os.path.join(shared, "figures"))
    png(os.path.join(shared, "figures", "returns.png"))
    with open(os.path.join(shared, "lookup.csv"), "w") as f:
        f.write("code,meaning\n1,alpha\n2,beta\n")
    cloud = os.path.join(shared, "in_the_cloud.csv")
    with open(cloud, "w") as f:
        f.write("x,y\n1,2\n")
    with open(os.path.join(shared, ".hidden_note.txt"), "w") as f:
        f.write("hidden\n")
    with open(os.path.join(shared, "links.md"), "w") as f:
        f.write("# Links\n\nSee [the data vendor](https://example.invalid/vendor) and ![chart](https://example.invalid/c.png).\n")
    # Stand in for a OneDrive online-only file.
    subprocess.run(["attrib", "+O", cloud], check=False, capture_output=True)
    if not subprocess.run(["attrib", cloud], capture_output=True, text=True).stdout[:20].count("O"):
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"$f = Get-Item -LiteralPath '{cloud}'; $f.Attributes = $f.Attributes -bor [IO.FileAttributes]::Offline"],
                       check=False)

    passes, failures = 0, []

    def tally(app):
        nonlocal passes, failures
        passes += app.passes
        failures += app.failures

    try:
        app = App(exe, args=[demo], data_dir=data)
        try:
            run(app, demo, shared)
        finally:
            app.close()
        app.check("the test's browser profile is its own", os.path.isdir(os.path.join(data, "webview")))
        tally(app)

        # Launching on a file opens its project, with the file in a tab.
        app = App(exe, args=[os.path.join(demo, "raw", "funda.dta")], data_dir=data)
        try:
            launch_on_file(app, "the project that holds it")
        finally:
            app.close()
        tally(app)

        fresh = os.path.join(scratch, "shell-data-fresh")
        shutil.rmtree(fresh, ignore_errors=True)
        app = App(exe, args=[os.path.join(demo, "raw", "funda.dta")], data_dir=fresh)
        try:
            # A file no project holds opens on its own (e2e/open_alone_test.py tells the rest).
            c = app.check
            c("launching on a file no project holds opens it on its own", app.wait("!!document.querySelector('.loose-bar') && document.querySelector('.tab.active .tab-title')?.innerText === 'funda.dta'", 30))
            c("and makes no project for its folder", invoke(app, "list_projects") == [])
        finally:
            app.close()
        tally(app)
    finally:
        subprocess.run(["attrib", "-O", cloud], check=False, capture_output=True)
    print(f"\n{passes} passed, {len(failures)} failed")
    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


def launch_on_file(app, what):
    c = app.check
    c(f"launching on a file opens {what}", app.wait("document.querySelector('.project-name')?.innerText.includes('shell-demo')", 30))
    c(f"with the file in a tab ({what})", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'funda.dta'", 20))
    time.sleep(1)
    c(f"and the tab stays open ({what})", active_tab(app) == "funda.dta")


def role_count(app, role):
    """The count the side bar shows beside a role, or None."""
    return app.js(f"(() => {{ const n = document.querySelector('.role-group[data-role={role}] .role-count'); return n ? Number(n.innerText.replace(/\\D/g, '')) : null; }})()")


def role_row(app, role, name):
    """The JS for a file's row under a role in the side bar."""
    return f"[...document.querySelectorAll('.role-group[data-role={role}] .tree-row')].find(r => r.querySelector('.tree-name')?.innerText === {json.dumps(name)})"


def open_type(app, role, ext):
    """Open one type of a role's files in the side bar, when the role is split by type."""
    app.js(f"document.querySelector('.role-group[data-role={role}] .type-group[data-ext=\"{ext}\"] .type-row')?.click()")


def roles(app, c):
    app.js("[...document.querySelectorAll('.sidebar-switch button')][1].click()")
    c("the side bar switches to roles", app.wait("document.querySelectorAll('.role-group').length === 6", 20))
    full = invoke(app, "file_role_counts")
    counts = full["counts"]
    c("each role shows its count", app.wait(f"Number(document.querySelector('.role-group[data-role=script] .role-count')?.innerText.replace(/\\D/g, '')) === {counts['script']}") and counts["script"] > 0 and counts["raw"] > 0)

    app.js("document.querySelector('.role-group[data-role=raw] .role-title').click()")
    raw_types = full["types"]["raw"]
    c("a role opens to its types, most common first", app.wait(f"document.querySelectorAll('.role-group[data-role=raw] .type-group').length === {len(raw_types)}", 20)
      and app.js("document.querySelector('.role-group[data-role=raw] .type-group').dataset.ext") == raw_types[0]["ext"]
      and sum(x["count"] for x in raw_types) == counts["raw"])
    open_type(app, "raw", "csv")
    c("and a type to its files", app.wait(f"!!{role_row(app, 'raw', 'crsp_msf.csv')}", 20))

    # Treat as ▸ Outputs from the file's menu moves it, and marks it as the user's choice.
    raw, out = counts["raw"], counts["output"]
    app.js(f"{role_row(app, 'raw', 'crsp_msf.csv')}.dispatchEvent(new MouseEvent('contextmenu', {{bubbles: true, cancelable: true, clientX: 100, clientY: 100}}))")
    c("a file's menu has Treat as ▸", app.wait("[...document.querySelectorAll('.context-menu .menu-row')].some(r => r.innerText.startsWith('Treat as'))"))
    app.js("[...document.querySelectorAll('.context-menu .menu-row')].find(r => r.innerText.startsWith('Treat as')).dispatchEvent(new MouseEvent('mouseover', {bubbles: true}))")
    c("pointing at it opens the roles", app.wait("[...document.querySelectorAll('.context-menu .context-menu .menu-row')].some(r => r.innerText === 'Outputs')"))
    app.js("[...document.querySelectorAll('.context-menu .context-menu .menu-row')].find(r => r.innerText === 'Outputs').click()")
    c("choosing one moves the file", app.wait(f"Number(document.querySelector('.role-group[data-role=raw] .role-count')?.innerText.replace(/\\D/g, '')) === {raw - 1}", 10)
      and role_count(app, "output") == out + 1)
    app.js("document.querySelector('.role-group[data-role=output] .role-title').click()")
    app.wait("!!document.querySelector('.role-group[data-role=output] .type-group, .role-group[data-role=output] .windowed')")
    open_type(app, "output", "csv")
    c("and marks it as set by hand", app.wait(f"!!{role_row(app, 'output', 'crsp_msf.csv')}?.querySelector('.role-set')", 20))
    invoke(app, "set_file_role", {"path": app.js(f"{role_row(app, 'output', 'crsp_msf.csv')}.dataset.path"), "role": None})
    c("Automatic gives it back its own role", app.wait(f"Number(document.querySelector('.role-group[data-role=raw] .role-count')?.innerText.replace(/\\D/g, '')) === {raw}", 10))

    # A role's name opens its files as a tab, sorted by the index.
    app.js("document.querySelector('.role-group[data-role=script] .role-name').click()")
    c("a role opens as a tab", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Scripts'"))
    # Only the rows on screen are drawn: all of them here, a demo has few scripts.
    c("listing its files", app.wait(f"document.querySelectorAll('.tab-body:not([hidden]) .role-tr[data-path]').length === {min(counts['script'], 15)}", 20))
    app.js("[...document.querySelectorAll('.tab-body:not([hidden]) .role-th')].find(h => h.innerText.startsWith('Size')).click()")
    biggest = invoke(app, "file_role_page", {"query": {"role": "script", "sort": "size", "desc": True, "filter": "", "offset": 0, "limit": 1}})["files"][0]["path"]
    c("sorted by size, largest first", app.wait(f"document.querySelector('.tab-body:not([hidden]) .role-tr[data-path]')?.dataset.path === {json.dumps(biggest)}", 10))

    # A type's name opens the role's files of that type as a tab.
    app.js("document.querySelector('.role-group[data-role=raw] .type-group[data-ext=csv] .type-name').click()")
    c("a type opens as a tab", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Raw data · .csv'")
      and app.wait("(rows => rows.length > 0 && rows.every(r => r.dataset.path.endsWith('.csv')))([...document.querySelectorAll('.tab-body:not([hidden]) .role-tr[data-path]')])"))

    app.js("document.querySelector('.sidebar-switch button').click()")
    c("and back to folders", app.wait("document.querySelectorAll('.root-folder').length > 0 && !document.querySelector('.role-group')"))


def run(app, demo, shared):
    c = app.check
    c("starts on the project passed on the command line", app.wait("document.querySelector('.project-name')?.innerText.includes('shell-demo')", 30))
    c("the version is in the title", app.wait("/frds \\d+\\.\\d+\\.\\d+/.test(document.title)") and "shell-demo" in app.js("document.title"))
    c("indexing finishes and the status bar counts files", app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText)", 60))
    c("file tree has icons", app.wait("document.querySelectorAll('.tree-row .file-icon img').length >= 4"))
    app.js("window.__marker = 42")

    # Tabs: single click previews, the next preview replaces it, double click keeps it.
    tree_click(app, "raw")
    app.wait("[...document.querySelectorAll('.tree-name')].some(n => n.innerText === 'crsp_msf.csv')")
    tree_click(app, "crsp_msf.csv")
    c("single click opens a preview tab", app.wait("document.querySelector('.tab.preview .tab-title')?.innerText === 'crsp_msf.csv'"))
    tree_click(app, "funda.dta")
    app.wait("document.querySelector('.tab.preview .tab-title')?.innerText === 'funda.dta'")
    c("the next preview replaces it", tab_titles(app) == ["funda.dta"])
    tree_click(app, "funda.dta", double=True)
    c("double click keeps it open", app.wait("document.querySelectorAll('.tab.preview').length === 0") and tab_titles(app) == ["funda.dta"])
    c("a dataset opens in the grid", app.wait("!!document.querySelector('.tab-body:not([hidden]) canvas')", 20))

    # Code is coloured by the highlight plugin.
    tree_click(app, "code")
    app.wait("[...document.querySelectorAll('.tree-name')].some(n => n.innerText === '02_merge.py')")
    tree_click(app, "02_merge.py", double=True)
    c("python is highlighted by the plugin", app.wait("document.querySelectorAll('.tab-body:not([hidden]) .tok-keyword').length >= 2", 20))
    tree_click(app, "01_clean.do", double=True)
    c("stata is highlighted too", app.wait("document.querySelectorAll('.tab-body:not([hidden]) .tok-keyword').length > 3", 20))
    c("a script shows what it reads and writes", app.wait("/Reads/i.test(document.querySelector('.tab-body:not([hidden]) .io')?.innerText || '')"))

    # Notebook, Markdown and PDF viewers are plugins.
    tree_click(app, "06_explore.ipynb", double=True)
    c("notebook viewer shows cells", app.wait("document.querySelectorAll('.tab-body:not([hidden]) .fx-cell').length >= 2", 20))
    c("notebook code cells are highlighted", app.js("document.querySelectorAll('.tab-body:not([hidden]) .fx-cell .tok-keyword').length > 0"))
    tree_click(app, "README.md", double=True)
    c("markdown is formatted", app.wait("!!document.querySelector('.tab-body:not([hidden]) .fx-prose h1, .tab-body:not([hidden]) .fx-prose h2')", 20))
    tree_click(app, "paper")
    app.wait("[...document.querySelectorAll('.tree-name')].some(n => n.innerText === 'main.pdf')")
    tree_click(app, "main.pdf", double=True)
    c("pdf pages render", app.wait("!!document.querySelector('.tab-body:not([hidden]) .page canvas, .tab-body:not([hidden]) .canvasWrapper canvas')", 30))
    # The text layer (selection, find, links) lies exactly over the drawn page.
    c("and the text over a page lies exactly on it", app.wait(
        "(p => { if (!p?.querySelector('.textLayer span')) return false; const a = p.querySelector('canvas').getBoundingClientRect(), b = p.querySelector('.textLayer').getBoundingClientRect();"
        " return Math.abs(a.width - b.width) < 1 && Math.abs(a.height - b.height) < 1 && Math.abs(a.x - b.x) < 1 && Math.abs(a.y - b.y) < 1; })"
        "(document.querySelector('.tab-body:not([hidden]) .pdfViewer .page'))", 30))
    tree_click(app, "main.tex", double=True)
    c("latex is highlighted", app.wait("document.querySelectorAll('.tab-body:not([hidden]) .tok-keyword').length > 3", 20))

    # Back and forward, with the keyboard and with the toolbar.
    before = active_tab(app)
    app.press("ArrowLeft", "ArrowLeft", 37, ALT)
    c("Alt+Left goes back", app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText !== {json.dumps(before)}") and active_tab(app) == "main.pdf")
    app.press("ArrowRight", "ArrowRight", 39, ALT)
    c("Alt+Right goes forward", app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === {json.dumps(before)}"))
    app.click(".toolbar .icon-button[title^='Back']")
    c("the Back button goes back", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'main.pdf'"))
    n = len(tab_titles(app))
    app.press("w", "KeyW", 87, CTRL)
    c("Ctrl+W closes the tab", app.wait(f"document.querySelectorAll('.tab').length === {n - 1}"))
    app.press("T", "KeyT", 84, CTRL | SHIFT)
    c("Ctrl+Shift+T reopens it", app.wait(f"document.querySelectorAll('.tab').length === {n}") and "main.pdf" in tab_titles(app))
    app.press("w", "KeyW", 87, CTRL)
    app.press("ArrowLeft", "ArrowLeft", 37, ALT)
    c("Back reaches a closed tab again", app.wait("[...document.querySelectorAll('.tab .tab-title')].some(t => t.innerText === 'main.pdf')"))
    # Reopening a tab whose file is open again in a new tab shows that tab, not an empty pane.
    app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'main.pdf'")
    app.press("w", "KeyW", 87, CTRL)
    tree_click(app, "main.pdf", double=True)
    app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'main.pdf'")
    app.press("T", "KeyT", 84, CTRL | SHIFT)
    time.sleep(1)
    c("Ctrl+Shift+T on a file open again leaves its tab shown", app.wait(
        "document.querySelector('.tab.active .tab-title')?.innerText === 'main.pdf' && !!document.querySelector('.tab-body:not([hidden])')", 5))
    c("breadcrumbs show the path", "paper" in app.text(".breadcrumbs"))

    # Search: BM25 over names, variables and file contents.
    app.type(".toolbar-search", "permno")
    app.key(".toolbar-search", "Enter")
    c("search finds datasets by variable", app.wait("document.querySelectorAll('.tab-body:not([hidden]) .hit').length >= 2", 20))
    app.type(".search.big", "merge")
    c("search finds words inside scripts", app.wait("[...document.querySelectorAll('.tab-body:not([hidden]) .hit')].some(h => /\\.(do|py|R|sql)/.test(h.innerText))", 20))
    app.type(".search.big", "kind:paper")
    c("filters narrow the search", app.wait("[...document.querySelectorAll('.tab-body:not([hidden]) .hit')].every(h => /\\.pdf/.test(h.innerText)) && document.querySelectorAll('.tab-body:not([hidden]) .hit').length >= 1", 20))
    # Every tab's settings and focus, beside its tabs: Search's settings are Settings' indexing page.
    app.js("document.querySelector('.pane.current .tab-gear').click()")
    c("a tab's settings open beside it", app.wait("!!document.querySelector('.view-settings .settings-page .settings-card')", 10))
    app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
    c("and Escape closes them", app.wait("!document.querySelector('.view-settings')", 5))
    app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'F11', bubbles: true, cancelable: true}))")
    c("F11 puts the tab alone in the window, with the way out shown", app.wait("!!document.querySelector('.app.focus') && !!document.querySelector('.focus-bar .focus-exit')", 5))
    app.js("document.querySelector('.focus-bar .focus-exit').click()")
    c("and its button leaves focus", app.wait("!document.querySelector('.app.focus')", 5))
    c("the views are down the left edge, the one in front marked", app.wait("document.querySelector('.activity-item.on')?.getAttribute('aria-label') === 'Search' && !document.querySelector('.toolbar .activity-item')", 5))
    # How they are shown is a choice in Appearance: icons alone, and smaller.
    menu(app, "settings")
    app.wait("!!document.querySelector('.tab-body:not([hidden]) .settings-pages button')", 10)
    app.js("document.querySelector('.tab-body:not([hidden]) .settings-pages button').click()")
    page = "document.querySelector('.tab-body:not([hidden]) .settings-page')"
    app.wait(f"!!{page}?.querySelector('[data-setting=railSize]')", 10)
    # Every control in a card ends on the card's one edge; measured, not judged by eye.
    c("each card of Appearance has one edge its controls end on", app.js(f"""[...{page}.querySelectorAll('.settings-card')].every(card => {{
        const ends = [...card.querySelectorAll(':scope > .setting .setting-control')].map(e => Math.round(e.getBoundingClientRect().right));
        return ends.length > 0 && Math.max(...ends) - Math.min(...ends) <= 1; }})"""))
    app.js(f"{page}.querySelector('input[data-setting=railLabels]').click()")
    app.js(f"[...{page}.querySelectorAll('[data-setting=railSize] button')][0].click()")
    c("Appearance can show the navigation bar as icons alone, compact", app.wait("document.querySelector('.activity-bar').matches('.compact:not(.named)') && getComputedStyle(document.querySelector('.activity-item .sr-only')).position === 'absolute'", 5))
    c("its icons share one centre line, evenly spaced within each group", app.wait("""(() => { const slots = [...document.querySelectorAll('.activity-slot')];
        const r = slots.map(e => e.querySelector('.activity-item .ico').getBoundingClientRect());
        const xs = r.map(b => Math.round(b.left + b.width / 2));
        const gaps = r.slice(1).map((b, i) => slots[i + 1].querySelector('.activity-rule') ? null : Math.round(b.top - r[i].top)).filter(g => g !== null);
        return Math.max(...xs) - Math.min(...xs) <= 1 && Math.max(...gaps) - Math.min(...gaps) <= 1; })()""", 5))
    app.js(f"{page}.querySelector('input[data-setting=railLabels]').click()")
    app.js(f"[...{page}.querySelectorAll('[data-setting=railSize] button')][1].click()")
    # Asked together and again until both hold: the bar is drawn before each change is saved, and may be drawn once more as the saves answer.
    c("or with their labels again, none cut short", app.wait("document.querySelector('.activity-bar').matches('.normal.named')"
      " && [...document.querySelectorAll('.activity-label')].every(l => l.scrollWidth <= l.clientWidth + 1)", 5),
      app.js("document.querySelector('.activity-bar').className + ' | ' + [...document.querySelectorAll('.activity-label')].filter(l => l.scrollWidth > l.clientWidth + 1).map(l => l.textContent + ' ' + l.scrollWidth + '>' + l.clientWidth).join(', ')"))
    groups = app.js("[...document.querySelectorAll('.activity-slot[role=group]')].map(g => g.querySelector('.activity-group').textContent + ':' + g.querySelector('.activity-item').getAttribute('aria-label'))")
    if not c("the bar's views of the project and its tools that work on their own are two named groups", groups == ["Project:Files", "Tools:Match"]):
        print("  groups:", groups)
    app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'w', ctrlKey: true, bubbles: true, cancelable: true}))")

    # A second folder, elsewhere on disk.
    project = invoke(app, "list_projects")[0]
    invoke(app, "add_folder", {"project": project["id"], "path": shared})
    app.click(".project-name")
    app.click(".project-menu .menu-row", "shell-demo")
    c("a project can hold several folders", app.wait("document.querySelectorAll('.root-folder').length === 2", 20))
    c("the second folder is indexed", app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText) && !/Indexing/.test(document.querySelector('.status-index')?.innerText)", 60))
    app.type(".toolbar-search", "lookup")
    app.key(".toolbar-search", "Enter")
    c("search covers the second folder", app.wait("[...document.querySelectorAll('.tab-body:not([hidden]) .hit')].some(h => h.innerText.includes('lookup.csv'))", 20))

    # Cloud-only files are marked, never read while indexing, and need consent to open.
    c("cloud-only files are marked in the tree", app.wait("[...document.querySelectorAll('.tree-row.cloud .tree-name')].some(n => n.innerText === 'in_the_cloud.csv')", 20))
    c("the status bar counts cloud-only files", "only in the cloud" in app.text(".status-index"))
    tree_click(app, "in_the_cloud.csv", double=True)
    c("opening one asks first", app.wait("!!document.querySelector('.tab-body:not([hidden]) .cloud-prompt button')", 20))
    app.click(".tab-body:not([hidden]) .cloud-prompt button")
    c("after consent it opens", app.wait("!!document.querySelector('.tab-body:not([hidden]) canvas')", 20))

    # A query must not download a cloud-only file either.
    err = invoke_error(app, "run_query", {"sql": "SELECT * FROM 'in_the_cloud.csv'"})
    c("a query may not read a cloud-only file", bool(err) and "cloud-only" in err)
    err = invoke_error(app, "run_query", {"sql": "SELECT * FROM '**/*.csv'"})
    c("nor through a glob", bool(err) and "cloud-only" in err)
    c("other queries still run", invoke_error(app, "run_query", {"sql": "SELECT * FROM 'lookup.csv'"}) is None)
    s0 = invoke(app, "get_settings")
    invoke(app, "set_settings", {"settings": {**s0, "cloudFiles": "never"}})
    err = invoke_error(app, "run_query", {"sql": "SELECT * FROM 'in_the_cloud.csv'"}) or ""
    c("with downloads off, queries are refused too", "cloud-only" in err)
    invoke(app, "set_settings", {"settings": s0})

    # Parquet is read in place on every scroll, sort and filter, so consent
    # given when opening it must last until it is closed.
    try:
        import duckdb
    except ImportError:
        duckdb = None
    if duckdb is None:
        print("  SKIPPED: Python has no duckdb module to write a Parquet file, so Parquet consent is not checked")
    else:
        pq = os.path.join(os.path.dirname(shared), "cloud_check.parquet")
        if os.path.exists(pq):
            subprocess.run(["attrib", "-O", pq], check=False, capture_output=True)
            os.remove(pq)
        duckdb.connect().execute(f"COPY (SELECT range AS x FROM range(10)) TO '{pq}' (FORMAT parquet)")
        subprocess.run(["attrib", "+O", pq], check=False, capture_output=True)
        try:
            c("a cloud Parquet file is refused without consent", "cloud-only" in (invoke_error(app, "open_dataset", {"path": pq}) or ""))
            c("and opens with it", invoke_error(app, "open_dataset", {"path": pq, "allowDownload": True}) is None)
            c("then its rows can be read", invoke_error(app, "read_rows", {"path": pq, "offset": 0, "limit": 5}) is None)
            c("filtered and sorted", invoke_error(app, "view_dataset", {"path": pq, "filter": "x > 3", "sort": "x", "descending": True}) is None)
            c("a filter may not read other files", "not read other files" in (invoke_error(app, "view_dataset", {"path": pq, "filter": "x IN (FROM 'lookup.csv' SELECT code)", "sort": None, "descending": False}) or ""))
            invoke(app, "close_dataset", {"path": pq})
        finally:
            subprocess.run(["attrib", "-O", pq], check=False, capture_output=True)

    large_sort(app, c, os.path.dirname(shared))

    # Links in documents do not navigate the window, and nothing remote loads.
    href = app.js("location.href")
    tree_click(app, "links.md", double=True)
    app.wait("!!document.querySelector('.tab-body:not([hidden]) .fx-prose a')", 20)
    app.js("document.querySelector('.tab-body:not([hidden]) .fx-prose a').click()")
    time.sleep(1)
    c("a link in Markdown does not navigate away", app.js("location.href") == href and app.js("window.__marker === 42"))
    c("remote images in Markdown are not loaded", app.js("!document.querySelector('.tab-body:not([hidden]) .fx-prose img')"))
    c("the content security policy blocks remote loads", app.js(
        """new Promise(res => { document.addEventListener('securitypolicyviolation', () => res(true), {once: true});
           const i = new Image(); i.src = 'https://example.invalid/x.png'; setTimeout(() => res(false), 2000); })"""))

    tree_click(app, "figures")
    app.wait("[...document.querySelectorAll('.tree-name')].some(n => n.innerText === 'returns.png')")
    tree_click(app, "returns.png", double=True)
    c("images open in the image viewer", app.wait("document.querySelector('.tab-body:not([hidden]) .plugin-host img')?.naturalWidth === 40", 20))

    # Folder details view.
    root_title(app, "shell-demo", "dblclick")
    c("a folder opens as a details list", app.wait("document.querySelectorAll('.tab-body:not([hidden]) .folder-table tbody tr').length >= 4", 20))
    app.js("[...document.querySelectorAll('.tab-body:not([hidden]) .folder-table tbody tr')].find(r => r.innerText.includes('raw')).dispatchEvent(new MouseEvent('dblclick', {bubbles: true}))")
    c("double click goes into a subfolder", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'raw'"))
    c("folder view shows sizes and kinds", app.wait("/Dataset/.test(document.querySelector('.tab-body:not([hidden]) .folder-table')?.innerText)"))

    # The side bar by role: counts, a role opened in place, Treat as ▸ to correct one, a role's tab.
    roles(app, c)

    # The menu bar's items run through the `menu` event.
    menu(app, "open-lineage")
    c("menu: Lineage opens", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Lineage'"))
    c("lineage graph has nodes", app.wait("document.querySelectorAll('.tab-body:not([hidden]) .react-flow__node').length >= 5", 20))
    menu(app, "open-query")
    c("menu: Query opens", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Query'"))
    menu(app, "toggle-sidebar")
    c("menu: Toggle Sidebar hides it", app.wait("document.querySelector('.sidebar').hidden"))
    menu(app, "toggle-sidebar")
    c("and shows it again with folders still open", app.wait("!document.querySelector('.sidebar').hidden") and tree_click(app, "crsp_msf.csv"))

    # A note typed and its tab closed before the box is left: saved all the same.
    note_box = ".tab-body:not([hidden]) .note-input"
    app.wait("!!document.querySelector('.tab-body:not([hidden]) .notes-bar .link')", 20)
    app.js("document.querySelector('.tab-body:not([hidden]) .notes-bar .link').click()")
    app.wait(f"!!document.querySelector({json.dumps(note_box)})")
    app.js(f"document.querySelector({json.dumps(note_box)}).focus()")
    app.type(note_box, "merged on permno, checked")
    menu(app, "close-tab")
    time.sleep(0.5)
    tree_click(app, "crsp_msf.csv")
    c("a note typed, its tab closed with the caret still in the box, is kept",
      app.wait(f"document.querySelector({json.dumps(note_box)})?.value === 'merged on permno, checked'", 10))
    app.type(note_box, "")
    app.js(f"(() => {{ const b = document.querySelector({json.dumps(note_box)}); b.focus(); b.blur(); }})()")
    time.sleep(0.5)

    # A query written over the one a tab opened with stays when the tab is come back to with Ctrl+Tab.
    sql_box = ".tab-body:not([hidden]) .query-input textarea"
    app.js("""(() => { const r = [...document.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.innerText === 'crsp_msf.csv');
        r.dispatchEvent(new MouseEvent('contextmenu', {bubbles: true, cancelable: true, clientX: 100, clientY: 100})); })()""")
    app.wait("[...document.querySelectorAll('.context-menu .menu-row')].some(r => r.innerText === 'Query this file')")
    app.js("[...document.querySelectorAll('.context-menu .menu-row')].find(r => r.innerText === 'Query this file').click()")
    app.wait(f"document.querySelector({json.dumps(sql_box)})?.value.includes('crsp_msf')", 20)
    app.type(sql_box, "SELECT 42 AS answer")
    app.press("Tab", "Tab", 9, CTRL)
    time.sleep(0.5)
    app.press("Tab", "Tab", 9, CTRL | SHIFT)
    time.sleep(0.5)
    c("a query rewritten is still there after Ctrl+Tab away and back",
      app.wait("document.querySelector('.tab.active .tab-title')?.innerText.startsWith('Query')") and app.js(f"document.querySelector({json.dumps(sql_box)})?.value") == "SELECT 42 AS answer")
    menu(app, "close-tab")

    # Theme: follows the system, or is forced either way.
    app.emulate_dark(True)
    c("follows the system's dark mode", app.wait("getComputedStyle(document.body).backgroundColor === 'rgb(30, 30, 30)'"))
    c("the lineage graph follows it", app.wait("!!document.querySelector('.react-flow.dark')"))
    app.screenshot(os.path.join(os.path.dirname(demo), "shell-dark.png"))
    menu(app, "theme-light")
    c("menu: Light theme overrides the system", app.wait("document.documentElement.dataset.theme === 'light' && getComputedStyle(document.body).backgroundColor === 'rgb(255, 255, 255)'"))
    app.emulate_dark(False)
    menu(app, "theme-dark")
    c("menu: Dark theme overrides the system", app.wait("getComputedStyle(document.body).backgroundColor === 'rgb(30, 30, 30)'"))
    c("the theme is saved in settings", app.wait("true") and invoke(app, "get_settings")["theme"] == "dark")
    menu(app, "theme-system")
    app.wait("!document.documentElement.dataset.theme")

    # Keys the page must not take: F5 and Ctrl+R rescan instead of reloading.
    app.press("F5", "F5", 116)
    app.press("r", "KeyR", 82, CTRL)
    time.sleep(1)
    c("right-click on the page shows no browser menu", app.js(
        "(() => { const e = new MouseEvent('contextmenu', {bubbles: true, cancelable: true}); document.querySelector('.tree-row').dispatchEvent(e); return e.defaultPrevented; })()"))
    c("but text fields keep theirs", app.js(
        "(() => { const e = new MouseEvent('contextmenu', {bubbles: true, cancelable: true}); document.querySelector('.toolbar-search').dispatchEvent(e); return !e.defaultPrevented; })()"))
    c("F5 rescans", app.wait("[...document.querySelectorAll('.alert')].some(a => a.innerText.includes('Looking for changes'))"))

    # Settings.
    app.press(",", "Comma", 188, CTRL)
    c("Ctrl+, opens Settings", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Settings'"))
    c("Settings is in pages, the first shown", app.wait("document.querySelectorAll('.settings-pages button').length >= 6 && !!document.querySelector('.settings-pages button.on') && !document.querySelector('.plugin-table')"))
    app.js("[...document.querySelectorAll('.settings-pages button')].find(b => b.innerText === 'Plugins').click()")
    c("its Plugins page lists the plugins", app.wait("document.querySelectorAll('.plugin-table tr').length >= 5"))
    s = invoke(app, "get_settings")

    def setting(**kw):
        invoke(app, "set_settings", {"settings": {**invoke(app, "get_settings"), **kw}})

    setting(fileIcons=False)
    c("file icons can be turned off", app.wait("document.querySelectorAll('.tree .file-icon').length === 0"))
    setting(fileIcons=True)
    setting(showHiddenFiles=True)
    c("hidden files can be shown", app.wait("[...document.querySelectorAll('.tree-name')].some(n => n.innerText === '.hidden_note.txt')", 20))
    setting(showHiddenFiles=False)
    setting(fontSize=16)
    c("text size changes", app.wait("getComputedStyle(document.documentElement).fontSize === '16px'"))
    app.press("0", "Digit0", 48, CTRL)
    c("Ctrl+0 resets text size", app.wait("getComputedStyle(document.documentElement).fontSize === '13px'"))
    setting(previewTabs=False)
    tree_click(app, "lookup.csv")
    c("with preview tabs off a click keeps the tab", app.wait("[...document.querySelectorAll('.tab')].some(t => t.innerText.includes('lookup.csv') && !t.classList.contains('preview'))"))
    setting(previewTabs=True, maxTabs=3)
    for name in ("crsp_msf.csv", "funda.json", "survey.sav", "prices.feather"):
        tree_click(app, name, double=True)
        time.sleep(0.3)
    c("the number of open tabs is capped", app.wait("document.querySelectorAll('.tab').length === 3"))
    setting(maxTabs=12, rescanMinutes=0, watchFolders=False)
    c("settings are clamped and saved", invoke(app, "get_settings")["rescanMinutes"] == 0)
    setting(watchFolders=True)
    setting(maxTabs=999)
    c("out-of-range settings are clamped", invoke(app, "get_settings")["maxTabs"] <= 50)
    setting(**{k: s[k] for k in s})

    # Watching: a new file shows up without a rescan.
    with open(os.path.join(demo, "raw", "brand_new.csv"), "w") as f:
        f.write("a,b\n1,2\n")
    c("new files appear in the tree", app.wait("[...document.querySelectorAll('.tree-name')].some(n => n.innerText === 'brand_new.csv')", 30))
    app.type(".toolbar-search", "brand_new")
    app.key(".toolbar-search", "Enter")
    c("and in search", app.wait("[...document.querySelectorAll('.tab-body:not([hidden]) .hit')].some(h => h.innerText.includes('brand_new.csv'))", 20))

    # Switching projects starts afresh: no tabs, no history from the last one.
    other = invoke(app, "create_project", {"name": "other"})
    invoke(app, "add_folder", {"project": other["id"], "path": shared})
    menu(app, f"open-project-{other['id']}")
    c("switching projects closes the old tabs", app.wait(
        "document.querySelector('.project-name')?.innerText.includes('other') && document.querySelectorAll('.tab').length === 0", 20))
    c("and clears Back", app.js("document.querySelector(\".toolbar .icon-button[title^='Back']\").disabled"))
    app.press("T", "KeyT", 84, CTRL | SHIFT)
    time.sleep(0.5)
    c("and the list of closed tabs", app.js("document.querySelectorAll('.tab').length === 0"))
    menu(app, f"open-project-{project['id']}")
    app.wait("document.querySelector('.project-name')?.innerText.includes('shell-demo')", 20)

    # The page loaded again after a plugin is turned off (Settings, Plugins, Reload now) leaves nothing
    # of the old page open: its tabs never get to close their files and results, so they are closed as it goes.
    csv = os.path.join(demo, "raw", "crsp_msf.csv")
    invoke(app, "open_dataset", {"path": csv})
    view = invoke(app, "view_dataset", {"path": csv, "filter": "ret > 0", "sort": None, "descending": False})
    result = invoke(app, "run_query", {"sql": "SELECT 1 AS one"})
    is_open = lambda path: invoke(app, "dataset_is_open", {"path": path})  # noqa: E731
    menu(app, "settings")
    app.wait("[...document.querySelectorAll('.tab-body:not([hidden]) .settings-pages button')].some(b => b.innerText === 'Plugins')", 10)
    app.js("[...document.querySelectorAll('.tab-body:not([hidden]) .settings-pages button')].find(b => b.innerText === 'Plugins').click()")
    switch = "[...document.querySelectorAll('.tab-body:not([hidden]) .plugin-table tr')].find(r => /frds\\.pdf /.test(r.querySelector('div[title]')?.title || ''))?.querySelector('input[type=checkbox]')"
    app.wait(f"!!{switch}", 10)
    app.js(f"{switch}.click()")
    reload = "[...document.querySelectorAll('.tab-body:not([hidden]) .banner button.link')][0]"
    shown = app.wait(f"!!{reload}", 10) and is_open(csv) and is_open(view["path"]) and is_open(result["path"])
    c("a plugin turned off offers to load the page again, a file, a filter and a query's result still open", shown)
    if shown:
        app.js("window.__old_page = true")
        app.js(f"{reload}.click()")
        app.wait("!window.__old_page && (!!document.querySelector('.status-bar') || !!document.querySelector('.welcome'))", 30)
        c("the page loaded again leaves none of them open", not is_open(view["path"]) and not is_open(result["path"]), f"{is_open(view['path'])} {is_open(result['path'])}")
    invoke(app, "set_plugin_enabled", {"id": "frds.pdf", "enabled": True})
    app.reload("document.querySelector('.project-name')?.innerText.includes('shell-demo')", 30)
    # The mark the F5 checks look for, which loading the page again took away.
    app.js("window.__marker = 1")

    app.screenshot(os.path.join(os.path.dirname(demo), "shell-final.png"))

    # Negative control for the F5 check: without the app's key handler, does a
    # synthetic F5 reload the page? If not, that check proves nothing.
    app.js("window.addEventListener('keydown', e => e.stopImmediatePropagation(), true)")
    app.press("F5", "F5", 116)
    time.sleep(2)
    reloaded = app.js("window.__marker === undefined")
    print(f"NOTE negative control: a synthetic F5 without the app's handler {'reloads' if reloaded else 'does NOT reload'} the page")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
