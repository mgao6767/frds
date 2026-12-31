"""End-to-end check of closing a project, the recent projects on the
welcome screen, picking up where frds left off, and the About dialog. Run
against a built frds.exe after shell_test.py (it builds the demo project).

    python -X utf8 e2e/session_test.py <frds.exe> <scratch-folder>
"""

import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, menu, tab_titles  # noqa: E402

BODY = ".tab-body:not([hidden])"


def open_result(app, name):
    app.type(".toolbar-search", f"name:{name}")
    app.key(".toolbar-search", "Enter")
    hit = f"[...document.querySelectorAll('{BODY} .hit')].find(h => h.querySelector('strong')?.innerText === {json.dumps(name)})"
    app.wait(f"!!{hit}", 30)
    app.js(f"{hit}.dispatchEvent(new MouseEvent('dblclick', {{bubbles: true}}))")
    app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === {json.dumps(name)}", 20)


def started(app):
    return app.wait("!!window.__TAURI_INTERNALS__ && !!document.querySelector('.toolbar, .welcome')", 60)


def main(exe, scratch):
    demo = os.path.join(scratch, "shell-demo")
    if not os.path.isdir(demo):
        # Not a pass: nothing was checked.
        print("NOT RUN: run shell_test.py first, with the same scratch folder; it builds the demo project")
        return 2
    data = os.path.join(scratch, "session-data")
    shutil.rmtree(data, ignore_errors=True)
    passes, failures = 0, []

    def run(args, steps):
        nonlocal passes, failures
        app = App(exe, args=args, data_dir=data)
        try:
            started(app)
            steps(app)
        finally:
            app.close()
            time.sleep(1)
        passes, failures = passes + app.passes, failures + app.failures

    # 1. Open the demo and two files, one in a pane to the side.
    def first(app):
        open_result(app, "01_clean.do")
        open_result(app, "02_merge.py")
        app.js("document.querySelector('.tab.active')?.dispatchEvent(new MouseEvent('mousedown', {bubbles: true}))")
        menu(app, "split-right")
        app.check("two panes open", app.wait("document.querySelectorAll('.pane').length === 2"))
        # A query over a dataset, run: kept with the tabs.
        open_result(app, "crsp_msf.csv")
        app.js("document.querySelector('.activity-item[aria-label=Query]').click()")
        query = "document.querySelector('.tab-body:not([hidden]) .query-view')"
        app.check("Query suggests a query over the dataset looked at", app.wait(f"/crsp_msf\\.csv/.test({query}?.querySelector('textarea').value || '')", 10))
        app.js(f"{query}.querySelector('button.primary').click()")
        app.check("which runs when asked", app.wait(f"!!{query}.querySelector('.data-body')", 30))
        time.sleep(1.5)  # the tabs are kept a moment after they change

    run([demo], first)

    # 2. Started again with nothing on the command line: the same project and tabs.
    def second(app):
        app.check("frds picks up the project it had open", app.wait("!!document.querySelector('.toolbar')", 30))
        app.check("with its tabs", app.wait("[...document.querySelectorAll('.tab-title')].map(t => t.innerText).join() .includes('01_clean.do')", 20)
                  and "02_merge.py" in ",".join(tab_titles(app)))
        app.check("and its panes", app.js("document.querySelectorAll('.pane').length") == 2)
        # The query is back as it was written, not run again at the start.
        app.js("[...document.querySelectorAll('.tab')].find(t => t.innerText.includes('Query')).click()")
        query = "document.querySelector('.tab-body:not([hidden]) .query-view')"
        app.check("a Query tab comes back with its query", app.wait(f"/crsp_msf\\.csv/.test({query}?.querySelector('textarea').value || '')", 10))
        # Brought to the front by a click, it still waits to be asked (a click shows a tab; it does not open it anew).
        time.sleep(2)
        app.check("not run again until asked, a click on its tab included", not app.js(f"!!{query}.querySelector('.data-body')"))
        # About, from the Help menu.
        menu(app, "about")
        app.check("About opens a dialog", app.wait("!!document.querySelector('dialog.about-dialog[open]')", 10))
        app.check("that says what frds is for", "research projects" in (app.js("document.querySelector('dialog.about-dialog').innerText") or ""))
        app.check("and makes no promise about files", "never" not in (app.js("document.querySelector('dialog.about-dialog').innerText") or "").lower())
        app.js("[...document.querySelectorAll('dialog.about-dialog button')].pop().click()")
        app.check("and closes", app.wait("!document.querySelector('dialog.about-dialog')", 10))
        # Close Project.
        menu(app, "close-project")
        app.check("Close Project shows the welcome screen", app.wait("!!document.querySelector('.welcome')", 10))
        app.check("listing recent projects", app.wait("/Recent projects/i.test(document.querySelector('.welcome')?.innerText || '')", 10)
                  and app.wait("[...document.querySelectorAll('.welcome-project .welcome-when')].some(p => p.innerText.trim().length > 0)", 10))
        app.check("the welcome screen's actions line up", app.js("""(() => { const r = [...document.querySelectorAll('.welcome-action .welcome-action-icon')].map(e => e.getBoundingClientRect());
            const t = [...document.querySelectorAll('.welcome-action')].map(e => e.getBoundingClientRect());
            return r.length >= 3 && Math.max(...r.map(b => b.left)) - Math.min(...r.map(b => b.left)) <= 1
              && Math.max(...t.map(b => b.height)) - Math.min(...t.map(b => b.height)) <= 1; })()"""))
        # Before any project is open, Settings and the shortcuts open over the welcome screen, and Esc goes back.
        tile = lambda name: f"[...document.querySelectorAll('.welcome-action')].find(b => b.innerText.includes('{name}')).click()"
        app.js(tile("Settings"))
        app.check("the welcome screen's Settings opens Settings", app.wait("!!document.querySelector('.home-page .settings-page')", 10))
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
        app.check("and Esc goes back to the welcome screen", app.wait("!document.querySelector('.home-page') && !!document.querySelector('.welcome')", 5))
        app.js(tile("Keyboard shortcuts"))
        app.check("as do the keyboard shortcuts", app.wait("!!document.querySelector('.home-page') && /Ctrl/.test(document.querySelector('.home-page-body').innerText)", 10))
        app.js("document.querySelector('.home-page-bar button').click()")
        app.check("whose back button returns too", app.wait("!document.querySelector('.home-page') && !!document.querySelector('.welcome')", 5))
        # Taking a project off the list can be undone; nothing is forgotten until then.
        app.js("document.querySelector('.welcome-project .welcome-forget').click()")
        app.check("a project taken off the list offers Undo", app.wait("!!document.querySelector('.welcome-gone button')", 5))
        app.js("document.querySelector('.welcome-gone button').click()")
        app.check("and Undo puts it back", app.wait("!document.querySelector('.welcome-gone') && document.querySelectorAll('.welcome-project .welcome-forget').length >= 1", 5)
                  and len(app.js("window.__TAURI_INTERNALS__.invoke('list_projects')")) >= 1)

    run([], second)

    # 3. After closing, frds starts on the welcome screen; opening the project brings its tabs back.
    def third(app):
        app.check("a closed project stays closed next time", app.wait("!!document.querySelector('.welcome')", 30))
        app.js("document.querySelector('.welcome-project').click()")
        app.check("opening it again brings back its tabs", app.wait("[...document.querySelectorAll('.tab-title')].some(t => t.innerText === '01_clean.do')", 20))
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "startup": "fresh"}})

    run([], third)

    # 4. Set to start fresh: the welcome screen, and projects open with no tabs.
    def fourth(app):
        app.check("set to start fresh, frds starts on the welcome screen", app.wait("!!document.querySelector('.welcome')", 30))
        app.js("document.querySelector('.welcome-project').click()")
        app.wait("!!document.querySelector('.toolbar')", 20)
        time.sleep(1)
        app.check("and the project opens with no tabs", not any(t.endswith((".do", ".py")) for t in tab_titles(app)))

    run([], fourth)

    print(f"\n{passes} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
