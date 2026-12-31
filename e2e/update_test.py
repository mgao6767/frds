"""End-to-end checks of the notice of a newer frds, run against a built frds.exe.

    python -X utf8 e2e/update_test.py <frds.exe, a debug build> <scratch-folder>

A debug build asks nowhere for the latest release unless FRDS_UPDATE_URL says
where, so no check ever reaches frds.io. Here a small server on this computer
stands in for the website, answering as the site's latest.json does.
"""

import http.server
import json
import os
import shutil
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, invoke_error  # noqa: E402

READY = "!!document.querySelector('.status-bar')"
NOTICE = "document.querySelector('.status-update')"


def serve(answers):
    """A server that gives, for a path, the status and body in `answers`, and counts what it was asked."""
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append((self.path, self.headers.get("User-Agent", "")))
            status, body = answers.get(self.path, (404, ""))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, asked


def main(exe, scratch):
    root = os.path.join(scratch, "update-project")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    open(os.path.join(root, "notes.txt"), "w").write("a file\n")
    server, asked = serve(
        {
            "/newer.json": (200, json.dumps({"version": "99.1.0", "note": "See what an AI agent changed\nsecond line", "url": "https://elsewhere.example/", "more": [1, 2]})),
            "/same.json": (200, json.dumps({"version": "0.0.1"})),
            "/bad.json": (200, "<!doctype html><title>Not found</title>"),
        }
    )
    base = f"http://127.0.0.1:{server.server_address[1]}"
    results = []

    def run(name, url, check):
        data = os.path.join(scratch, f"update-data-{name}")
        shutil.rmtree(data, ignore_errors=True)
        app = App(exe, args=[root], data_dir=data, env={"FRDS_UPDATE_URL": url} if url else {})
        app.checks = results
        try:
            app.wait(READY, 60)
            check(app, data)
        finally:
            app.close()

    def record(name, ok):
        results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name)

    def newer(app, data):
        record("a newer release is told of in the status bar", app.wait(f"/frds 99\\.1\\.0 is out/.test({NOTICE}?.innerText || '')", 30))
        record("outside what the status bar says of the index", app.js(f"!{NOTICE}.closest('.status-index')"))
        # Announced once, with the site's line on what is new and three ways to answer.
        banner = "document.querySelector('.update-alert')"
        record("and announced once, with what is new in a line", app.wait(f"/frds 99\\.1\\.0 is out/.test({banner}?.innerText || '') && /See what an AI agent changed/.test({banner}.innerText) && !/second line/.test({banner}.innerText)", 15),)
        record("with See what's new, Later and Skip this version", app.js(f"[...{banner}.querySelectorAll('button')].map(b => b.innerText).join('|')") == "See what's new|Later|Skip this version")
        app.js(f"[...{banner}.querySelectorAll('button')].find(b => b.innerText === 'Later').click()")
        # The window updates immediately. Wait for the asynchronous settings save too.
        saved = "window.__TAURI_INTERNALS__.invoke('get_settings')"
        record("Later: the announcement goes, the status bar goes on naming the release", app.wait(f"!{banner} && !!{NOTICE} && {saved}.then(s => s.updateTold === '99.1.0')", 10))
        s0 = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s0, "updateTold": ""}})
        app.wait(f"!!{banner}", 10)
        app.js(f"[...{banner}.querySelectorAll('button')].find(b => b.innerText === 'Skip this version').click()")
        record("Skip this version: nothing more is said of it", app.wait(f"!{banner} && !{NOTICE} && {saved}.then(s => s.updateSkipped === '99.1.0')", 10))
        s0 = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s0, "updateSkipped": ""}})
        app.wait(f"!!{NOTICE}", 10)
        record("closing the window asks only when frds is working, until the person has said", s0["onClose"] == "ask")
        record("what was heard is kept with frds's data, to ask at most once a day", json.load(open(os.path.join(data, "update.json")))["version"] == "99.1.0")
        n = len(asked)
        record("asking again within the day asks the website nothing", invoke(app, "check_update") == "99.1.0" and len(asked) == n)
        record("the request says nothing of the person or the project", all("update-project" not in p and os.environ.get("USERNAME", "\0") not in ua for p, ua in asked))
        settings = invoke(app, "get_settings")
        record("looking for a newer frds is on at first", settings["checkUpdates"] is True)
        invoke(app, "set_settings", {"settings": {**settings, "checkUpdates": False}})
        record("turned off in Settings, the notice goes", app.wait(f"!{NOTICE}", 15))
        record("and the website is not asked", invoke(app, "check_update") is None and len(asked) == n)

    def quiet(what):
        def check(app, data):
            app.wait("/\\d+ files? ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
            record(f"{what}: nothing is said", invoke(app, "check_update") is None and not app.js(f"!!{NOTICE}") and invoke_error(app, "check_update") is None)

        return check

    run("newer", f"{base}/newer.json", newer)
    run("same", f"{base}/same.json", quiet("the latest release is this one or older"))
    run("bad", f"{base}/bad.json", quiet("the website answers with something unreadable"))
    run("missing", f"{base}/none.json", quiet("the website has no such file"))
    run("unreachable", "http://127.0.0.1:9/latest.json", quiet("the website cannot be reached"))
    n = len(asked)
    run("unset", None, quiet("a debug build told of no address"))
    record("and a debug build told of no address asks nowhere", len(asked) == n)
    server.shutdown()

    failed = [n for n, ok in results if not ok]
    print(f"{len(results) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])))
