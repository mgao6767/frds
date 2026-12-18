"""End-to-end checks of frds Pro's Databases page, against a made-up server
shaped like a large one (a development build's `fake.invalid`, with
FRDS_FAKE_DATABASE set: about 200 schemas, most of which may not be read), so
no network and no real database are needed: a connection added in Settings
from a pasted URL and tested, Connect listing the tables, what may not be read
kept apart, search grouped into tables and columns, a table previewed with a
double click, a query typed in frds's own SQL editor and run, its rows saved
and opened, a refused query, a stopped one, Disconnect, the tab after a
restart without connecting, and the connection removed in Settings.

    python -X utf8 e2e/databases_test.py <frds.exe> <scratch-folder>

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, tab_titles  # noqa: E402

PAGE = "document.querySelector('.tab-body:not([hidden]) .dbs')"
SIDE = f"{PAGE}?.querySelector('.dbs-sidebar')"
SET = "document.querySelector('.dbs-settings')"
ROWS = "Number((/(\\d[\\d,]*) rows?/.exec(document.querySelector('.tab-body:not([hidden]) .dbs .dbs-q-status')?.innerText || '') || [0, '-1'])[1].replace(/,/g, ''))"


def field(app, root, name, value):
    app.js(f"(e => {{ e.value = {json.dumps(value)}; e.dispatchEvent(new Event('input', {{bubbles: true}})); e.dispatchEvent(new Event('change', {{bubbles: true}})); e.dispatchEvent(new Event('paste', {{bubbles: true}})); e.dispatchEvent(new FocusEvent('blur')); }})({root}.querySelector('[name={name}]'))")


def row(app, name, event="click"):
    """A row of the Sidebar's tree, by its name: clicked, or double clicked as a mouse does it (a click, then
    a second click on the row as it is drawn after the first)."""
    find = f"[...{SIDE}.querySelectorAll('.dbs-sb-tree .dbs-sb-row')].find(r => r.querySelector('.dbs-sb-name')?.innerText.trim() === {json.dumps(name)})"
    ok = app.js(f"(r => {{ if (!r) return false; r.dispatchEvent(new MouseEvent('click', {{bubbles: true, detail: 1}})); return true; }})({find})")
    if ok and event == "dblclick":
        time.sleep(0.3)
        app.js(f"(r => r && r.dispatchEvent(new MouseEvent('click', {{bubbles: true, detail: 2}})))({find})")
    return ok


def names(app):
    return app.js(f"[...{SIDE}.querySelectorAll('.dbs-sb-tree .dbs-sb-row .dbs-sb-name')].map(n => n.innerText.trim())") or []


def query(app, sql):
    # Typed as React hears it: the value set through the element's own setter, then an input event.
    app.js(f"(t => {{ Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(t, {json.dumps(sql)}); t.dispatchEvent(new Event('input', {{bubbles: true}})); }})({PAGE}.querySelector('.dbs-q-editor textarea'))")
    time.sleep(0.3)
    app.js(f"{PAGE}.querySelector('.dbs-q-run').click()")


def to_page(app):
    app.js("[...document.querySelectorAll('.tab')].find(t => /^Databases/.test(t.querySelector('.tab-title')?.innerText || ''))?.click()")
    return app.wait(f"!!{PAGE}", 10)


def main(exe, scratch):
    root = os.path.join(scratch, "databases-project")
    data = os.path.join(scratch, "databases-data")
    picked = os.path.join(scratch, "databases-saved")
    for d in (root, data, picked):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(root)
    os.makedirs(picked)
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write("# A project\n")
    keys = os.path.join(scratch, "databases-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "test.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    key = node("issue", pem, "--name", "E2E Test", "--id", "T-1")
    env = {
        "FRDS_LICENCE_TEST_KEY": public,
        "FRDS_FAKE_DATABASE": "1",
        "FRDS_KEYRING_SERVICE": f"frds-e2e-databases-{os.getpid()}",
        "FRDS_E2E_PICK_FOLDER": picked,
    }
    shots = os.environ.get("FRDS_E2E_SHOTS")
    shot = lambda a, name: shots and a.screenshot(os.path.join(shots, name))
    results = os.path.join(data, "local", "database-results")

    app = App(exe, args=[root], data_dir=data, env=env)
    c = app.check
    try:
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        c("Databases is offered with a licence", app.wait("!!document.querySelector('.activity-item[aria-label=Databases]')", 20))
        app.js("document.querySelector('.activity-item[aria-label=Databases]').click()")
        c("with no connection, the page shows the form to add one", app.wait(f"!!{PAGE}?.querySelector('.dbs-empty-box .dbs-settings [name=host]')", 20))
        shot(app, "databases-empty.png")

        # A connection added from a pasted URL, tested and saved, in the page itself.
        SET = f"{PAGE}.querySelector('.dbs-empty-box .dbs-settings')"
        field(app, SET, "url", "postgresql://reader@fake.invalid:5432/research?sslmode=require")
        c("a pasted URL fills the details", app.wait(f"{SET}.querySelector('[name=host]').value === 'fake.invalid' && {SET}.querySelector('[name=database]').value === 'research' && {SET}.querySelector('[name=user]').value === 'reader'", 5))
        c("and is not kept in the field, as it may hold a password", app.js(f"{SET}.querySelector('[name=url]').value") == "")
        field(app, SET, "name", "Made up")
        field(app, SET, "password", "test-only")
        field(app, SET, "tls", "off")
        c("no encryption is warned about", app.wait(f"!!{SET}.querySelector('.dbs-warn:not([hidden])')", 5))
        field(app, SET, "tls", "verify")
        app.js(f"{SET}.querySelector('.dbs-test').click()")
        c("Test says the result beside it", app.wait(f"/Signed in/.test({SET}.querySelector('.dbs-status')?.innerText || '')", 20))
        shot(app, "databases-settings-form.png")
        app.js(f"{SET}.querySelector('.dbs-save').click()")
        c("Save leads to the connection, ready to connect", app.wait(f"!{PAGE}.querySelector('.dbs-empty-box') && !!{PAGE}.querySelector('.dbs-sidebar')", 10))
        servers = invoke(app, "pro_db_servers", {}) or []
        c("its password kept, not in its details", len(servers) == 1 and servers[0]["signed"] and "test-only" not in json.dumps(servers))
        with open(os.path.join(data, "databases", "servers.json"), encoding="utf-8") as f:
            c("nor in frds's files", "test-only" not in f.read())
        SET = "document.querySelector('.dbs-settings')"
        app.js(f"{SIDE}.querySelector('.dbs-sb-do-settings').click()")
        c("the gear opens the connections, listing it", app.wait(f"[...{SET}.querySelectorAll('.dbs-item-name')].some(n => n.innerText.includes('Made up'))", 10))
        shot(app, "databases-settings-list.png")
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        app.wait(f"!{SET}", 5)

        # Connect lists the tables; what may not be read is kept apart.
        c("the page shows the connection, not connected", app.wait(f"{SIDE}?.querySelector('.dbs-sb-server option')?.innerText === 'Made up' && /Not connected/.test({SIDE}.querySelector('.dbs-sb-state')?.innerText || '')", 20))
        c("nothing asked of the server before Connect", app.js(f"!!{SIDE}.querySelector('.dbs-sb-connect')"))
        shot(app, "databases-not-connected.png")
        app.js(f"{SIDE}.querySelector('.dbs-sb-connect').click()")
        c("Connect connects and lists the tables", app.wait(f"/Connected/.test({SIDE}.querySelector('.dbs-sb-state')?.innerText || '') && {SIDE}.querySelectorAll('.dbs-sb-tree .dbs-sb-row').length > 3", 30))
        shown = names(app)
        print("tree:", shown[:12])
        c("only schemas with tables that may be read are shown", {"comp", "crsp", "markets"} <= set(shown) and "private" not in shown and len(shown) <= 7)
        c("the rest behind a toggle that says how many", app.js(f"/Show \\d+ schemas you can.t read/.test({SIDE}.querySelector('.dbs-sb-tree').innerText)"))
        shot(app, "databases-tree.png")
        app.js(f"(f => {{ f.value = 'gvkey'; f.dispatchEvent(new Event('input', {{bubbles: true}})); }})({SIDE}.querySelector('.dbs-sb-filter input'))")
        c("search keeps tables and columns apart, each with how many", app.wait(f"[...{SIDE}.querySelectorAll('.dbs-sb-group')].some(g => /[\\d,]+ columns? match/.test(g.innerText))", 10))
        print("groups:", app.js(f"[...{SIDE}.querySelectorAll('.dbs-sb-group')].map(g => g.innerText)"))
        shot(app, "databases-search.png")
        app.js(f"(f => {{ f.value = ''; f.dispatchEvent(new Event('input', {{bubbles: true}})); }})({SIDE}.querySelector('.dbs-sb-filter input'))")
        app.wait(f"!{SIDE}.querySelector('.dbs-sb-group')", 10)

        # A double click previews a table, in frds's own SQL editor.
        row(app, "markets")
        c("a schema opens to its tables", app.wait(f"(n => n.includes('firms') && n.includes('prices'))([...{SIDE}.querySelectorAll('.dbs-sb-name')].map(x => x.innerText.trim()))", 10))
        row(app, "prices", "dblclick")
        c("a double click previews the table", app.wait(f"{ROWS} === 6 && /Preview of markets\\.prices/.test({PAGE}.innerText)", 20))
        c("leaving the query being written alone", app.js(f"({PAGE}.querySelector('.dbs-q-editor textarea')?.value || '') === ''"))
        c("its rows in frds's data viewer", app.wait(f"!!{PAGE}.querySelector('.dbs-q-view .data-view')", 20))
        shot(app, "databases-preview.png")
        query(app, "select * from markets.firms")
        c("a query typed and run gives its rows", app.wait(f"{ROWS} === 3", 20))
        c("in frds's SQL editor, coloured as in Query", app.js(f"!!{PAGE}.querySelector('.dbs-q-editor .tok-keyword')"))
        app.js(f"{PAGE}.querySelector('.dbs-q-save[data-csv=\"1\"]').click()")
        c("saved as CSV in the folder picked", app.wait(f"/Saved to /.test({PAGE}.innerText)", 20) and any(f.endswith(".csv") for f in os.listdir(picked)))
        n = len(tab_titles(app))
        app.js(f"{PAGE}.querySelector('.dbs-q-open').click()")
        c("opened as a dataset in a tab of its own", app.wait(f"document.querySelectorAll('.tab').length === {n + 1} && /\\.parquet/.test(document.querySelector('.tab.active .tab-title')?.innerText || '')", 20))
        c("its rows in the data viewer", app.wait("/\\b3 rows/.test(document.querySelector('.tab-body:not([hidden]) .data-title')?.innerText || '')", 20))
        to_page(app)
        c("back to the page, its rows still there", app.wait(f"{ROWS} === 3", 10))
        query(app, "select * from private.salaries")
        c("a query the server refuses says why", app.wait(f"/permission denied/.test({PAGE}.innerText)", 20))
        query(app, "select * from markets.prices -- slow")
        c("a running query can be stopped", app.wait(f"(b => b && !b.hidden)({PAGE}.querySelector('.dbs-q-stop'))", 10))
        time.sleep(1.5)
        app.js(f"{PAGE}.querySelector('.dbs-q-stop').click()")
        c("and stops", app.wait(f"/Stopped/.test({PAGE}.innerText) && (b => !b || b.hidden)({PAGE}.querySelector('.dbs-q-stop'))", 20))
        query(app, "select * from markets.firms")
        app.wait(f"{ROWS} === 3", 20)
        if shots:
            # Dark and Chinese, to see that nothing is cut off or lost; then back.
            before = invoke(app, "get_settings")
            invoke(app, "set_settings", {"settings": {**before, "language": "zh-CN", "theme": "dark"}})
            app.wait("document.documentElement.lang === 'zh-CN'", 10)
            time.sleep(1)
            row(app, "prices", "dblclick")
            app.wait(f"{ROWS} === 6", 20)
            time.sleep(0.5)
            shot(app, "databases-dark-zh.png")
            app.js(f"{SIDE}.querySelector('.dbs-sb-do-settings').click()")
            app.wait("!!document.querySelector('.dbs-settings')", 10)
            app.js("(b => b && b.click())(document.querySelector('.dbs-settings .dbs-edit'))")
            time.sleep(1)
            shot(app, "databases-dark-zh-settings.png")
            app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
            invoke(app, "set_settings", {"settings": before})
            app.wait("document.documentElement.lang !== 'zh-CN'", 10)
            time.sleep(1)
        app.js(f"{SIDE}.querySelector('.dbs-sb-disconnect').click()")
        c("Disconnect says so, the tables still browsable", app.wait(f"/Not connected/.test({SIDE}.querySelector('.dbs-sb-state')?.innerText || '') && {SIDE}.querySelectorAll('.dbs-sb-tree .dbs-sb-row').length > 3", 10))
    finally:
        app.close()

    # After a restart: the tab and its query, the tables listed, nothing asked of the server.
    again = App(exe, args=[root], data_dir=data, env=env)
    c = again.check
    try:
        again.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        to_page(again)
        c("the page comes back after a restart, not connected", again.wait(f"/Not connected/.test({SIDE}?.querySelector('.dbs-sb-state')?.innerText || '')", 20))
        c("the rows an earlier run kept are gone", not (os.listdir(results) if os.path.isdir(results) else []))
        c("its tables browsable from the list kept here", again.wait(f"{SIDE}.querySelectorAll('.dbs-sb-tree .dbs-sb-row').length > 3", 20))
        c("the query kept", again.wait(f"/markets\\.firms/.test({PAGE}.querySelector('.dbs-q-editor textarea')?.value || '')", 10))
        query(again, "select * from markets.prices -- slow")
        again.wait(f"(b => b && !b.hidden)({PAGE}.querySelector('.dbs-q-stop'))", 10)
        time.sleep(1.5)
        again.js("document.querySelector('.tab.active .tab-close').click()")
        c("closing the tab lets go of what it ran", again.wait("![...document.querySelectorAll('.tab')].some(t => /Databases/.test(t.innerText))", 10))
        time.sleep(2)
        c("and keeps nothing of it", not (os.listdir(results) if os.path.isdir(results) else []))
        # Settings ▸ Databases: the connection removed, asked twice in place.
        again.press(",", "Comma", 188, 2)
        again.wait("[...document.querySelectorAll('.settings-pages button')].some(b => b.innerText.trim() === 'Databases')", 10)
        again.js("[...document.querySelectorAll('.settings-pages button')].find(b => b.innerText.trim() === 'Databases').click()")
        c("Settings has a page of connections", again.wait(f"[...({SET}?.querySelectorAll('.dbs-item-name') || [])].some(n => n.innerText.includes('Made up'))", 10))
        shot(again, "databases-settings-page.png")
        again.js(f"{SET}.querySelector('.dbs-edit').click()")
        again.wait(f"!!{SET}.querySelector('.dbs-remove')", 10)
        again.js(f"{SET}.querySelector('.dbs-remove').click()")
        c("Remove asks once more", again.wait(f"/Click again/.test({SET}.querySelector('.dbs-remove').innerText)", 5) and len(invoke(again, "pro_db_servers", {}) or []) == 1)
        again.js(f"{SET}.querySelector('.dbs-remove').click()")
        time.sleep(1)
        c("then removes it", invoke(again, "pro_db_servers", {}) == [])
        c("its list of tables gone too", not [f for f in os.listdir(os.path.join(data, "databases")) if f.endswith(".sqlite")])
    finally:
        again.close()
    passes = app.passes + again.passes
    failures = app.failures + again.failures
    print(f"{passes} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
