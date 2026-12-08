"""End-to-end checks of a file opened with frds from outside every project, run against a built frds.exe.

    python -X utf8 e2e/open_alone_test.py <frds.exe, a debug build> <scratch-folder>

Open with frds on a dataset that no project holds opens that file on its own:
no project is opened, made or indexed for it, and the project last open is
still the one frds starts with next time. A file in a project opens that
project, as before.
"""

import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke  # noqa: E402

READY = "!!document.querySelector('.status-bar') || !!document.querySelector('.welcome')"
GRID = "!!document.querySelector('.tab-body:not([hidden]) canvas')"
BAR = "document.querySelector('.loose-bar')"
passes, failures = 0, []


def check(name, ok):
    global passes
    print(f"{'PASS' if ok else 'FAIL'} {name}", flush=True)
    if ok:
        passes += 1
    else:
        failures.append(name)


def projects(app):
    return sorted(p["name"] for p in invoke(app, "list_projects") or [])


def toolbar(app):
    return app.js("[...document.querySelectorAll('.toolbar-button')].map(b => b.innerText).join('|')")


def launch(exe, data, *args):
    app = App(exe, args=list(args), data_dir=data)
    app.wait(READY, 60)
    time.sleep(1.5)
    return app


def main(exe, scratch):
    scratch = os.path.abspath(scratch)
    shutil.rmtree(scratch, ignore_errors=True)
    proj, elsewhere, data = (os.path.join(scratch, n) for n in ("study", "downloads", "data"))
    for d in (proj, elsewhere, data):
        os.makedirs(d)
    open(os.path.join(proj, "panel.csv"), "w").write("firm,year,x\n1,2020,0.5\n2,2020,1.5\n")
    loose = os.path.join(elsewhere, "crsp_sample.csv")
    open(loose, "w").write("permno,ret\n10001,0.01\n10002,-0.02\n10003,0.03\n")
    open(os.path.join(elsewhere, "other.csv"), "w").write("a\n1\n")
    json.dump({"language": "en"}, open(os.path.join(data, "settings.json"), "w"))

    # A project, opened and closed as usual.
    app = launch(exe, data, proj)
    try:
        check("a folder passed to frds opens as a project", "study" in app.js("document.title"))
    finally:
        app.close()

    # Open with frds on a dataset outside every project.
    app = launch(exe, data, loose)
    try:
        check("a file outside every project opens on its own, named in the title", app.js("document.title").startswith("crsp_sample.csv"))
        check("and is shown in the grid", app.wait(GRID, 30))
        check("no project is made for its folder", projects(app) == ["study"])
        check("the bar says it is on its own", "on its own" in (app.js(f"{BAR}?.innerText") or ""))
        check("the side bar is hidden", app.js("!document.querySelector('.sidebar') || document.querySelector('.sidebar').hidden"))
        tb = toolbar(app)
        check("Search, Lineage and Timeline, which are about a project, are not offered", not any(w in tb for w in ("Search", "Lineage", "Timeline")) and "Query" in tb)
        q = invoke(app, "run_query", {"sql": "SELECT count(*) AS n FROM 'crsp_sample.csv'"})
        check("Query finds the file by its name, in its folder", (q or {}).get("rowCount") == 1)
        check("nothing is indexed: a search finds neither file", not (invoke(app, "search", {"query": "crsp_sample"}) or {}).get("hits") and not (invoke(app, "search", {"query": "panel"}) or {}).get("hits"))
        check("the project to start with is still the last one opened", invoke(app, "last_project") is not None)
    finally:
        app.close()

    # The next ordinary start opens that project, not the file.
    app = launch(exe, data)
    try:
        check("the next start opens the project last open", "study" in app.js("document.title"))
    finally:
        app.close()

    # A path that cannot be read opens on its own too, and says so; it never falls back on the last project.
    app = launch(exe, data, os.path.join(elsewhere, "gone.csv"))
    try:
        check("a file that is not there does not open the last project", "study" not in app.js("document.title") and app.wait(f"!!{BAR}", 10))
        check("and still no project is made", projects(app) == ["study"])
    finally:
        app.close()

    # From the bar: back to the projects.
    app = launch(exe, data, loose)
    try:
        app.js(f"[...{BAR}.querySelectorAll('button')].find(b => b.innerText === 'Projects').click()")
        check("Projects goes back to the welcome screen", app.wait("!!document.querySelector('.welcome')", 10))
        check("which leaves the project to start with as it was", invoke(app, "last_project") is not None)
    finally:
        app.close()

    # From the bar: the file's folder made a project, the file still open.
    app = launch(exe, data, loose)
    try:
        app.js(f"[...{BAR}.querySelectorAll('button')].find(b => /as a project/.test(b.innerText)).click()")
        check("Open its folder as a project makes and opens one", app.wait("/^downloads/.test(document.title)", 15) and projects(app) == ["downloads", "study"])
        check("with the file open in it", app.wait(GRID, 30) and not app.js(f"!!{BAR}"))
        check("and the side bar shown, with the folder's other file", app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('other.csv'))", 20))
    finally:
        app.close()

    # A file in a project opens that project.
    app = launch(exe, data, loose)
    try:
        check("a file in a project opens its project", app.wait("/^downloads/.test(document.title)", 15) and not app.js(f"!!{BAR}"))
        check("and no other project is made", projects(app) == ["downloads", "study"])
    finally:
        app.close()

    print(f"{passes} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
