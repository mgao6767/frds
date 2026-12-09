"""End-to-end checks of frds Pro's Blueprint for agents (MCP over HTTP), run against a built frds.exe.

    python -X utf8 e2e/blueprint_agents_test.py <frds.exe, a debug build> <scratch-folder>

A made-up project of two CSV files. frds is started with agents turned on; the checks talk to it
as an agent would, over HTTP: refused without a licence and from web pages, then a blueprint built
step by step, checked and compiled, and nothing in the project changed. Then agents are turned
off, and frds stops listening.
"""

import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from blueprint_test import licence  # noqa: E402
from driver import App  # noqa: E402
from shell_test import invoke  # noqa: E402

PORT = 4791


def post(msg, headers=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/mcp",
        data=json.dumps(msg).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            body = r.read()
            return r.status, json.loads(body) if body else None
    except urllib.error.HTTPError as e:
        return e.code, None


def call(name, args, n=[100]):
    n[0] += 1
    _, a = post({"jsonrpc": "2.0", "id": n[0], "method": "tools/call", "params": {"name": name, "arguments": args}})
    r = a.get("result") or {}
    return (r.get("content") or [{}])[0].get("text", json.dumps(a.get("error"))), bool(r.get("isError")) or "error" in a


def fingerprint(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def main(exe, scratch):
    scratch = os.path.abspath(scratch)
    root = os.path.join(scratch, "agents-project")
    data = os.path.join(scratch, "agents-data")
    for d in (root, data):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(root, "data"))
    os.makedirs(data)
    rows = ["gvkey,fyear,at,ib"] + [f"{f:06d},{y},{10 + f + y % 7},{(f * y) % 5 - 1}" for f in range(1, 41) for y in range(2001, 2011)]
    open(os.path.join(root, "data", "firms.csv"), "w").write("\n".join(rows) + "\n")
    open(os.path.join(root, "data", "sector.csv"), "w").write("gvkey,sector\n" + "".join(f"{f:06d},{'AB'[f % 2]}\n" for f in range(1, 41)))
    json.dump({"language": "en", "agents": True, "agentsPort": PORT}, open(os.path.join(data, "settings.json"), "w"))
    before = fingerprint(root)
    public, key = licence(scratch)

    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    c = app.check
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "0"}}}
    try:
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        s, a = post(init)
        c("without a licence, a clear error", s == 200 and "needs frds Pro" in json.dumps(a))
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)

        c("a web page's request is refused", post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"Origin": "https://example.com"})[0] == 403)
        c("a request under another host name is refused", post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"Host": f"attacker.example:{PORT}"})[0] == 403)
        c("a notification is accepted without an answer", post({"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202)
        s, a = post(init)
        c("initialize names the project's folder", s == 200 and "agents-project" in a["result"]["instructions"])
        _, a = post({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in a["result"]["tools"]}
        c("the tools are listed", {"describe_project", "describe_dataset", "start_blueprint", "add_step", "check_blueprint", "compile_blueprint", "operations"} <= names)

        text, err = call("describe_project", {})
        c("the project's datasets are described", not err and "data/firms.csv: 400 rows" in text and "data/sector.csv: 40 rows" in text)
        text, err = call("describe_dataset", {"file": "../outside.csv"})
        c("a file outside the project is refused", err and "outside the project" in text)

        call("start_blueprint", {"name": "Made-up", "language": "stata", "script": "code/study"})
        text, err = call("add_step", {"step": {"id": "firms", "op": "load", "file": "data/firms.csv", "roles": {"entity": "gvkey", "time": "fyear"}, "why": "The firms' years."}})
        c("a load step is checked against the data", not err and "400 rows" in text and "one row per gvkey × fyear" in text)
        text, err = call("add_step", {"step": {"id": "sector", "op": "load", "file": "data/sector.csv", "why": "Each firm's sector."}})
        text, err = call("add_step", {"step": {"id": "panel", "op": "join", "left": "firms", "right": "sector", "on": ["gvkey"], "relation": "1:1", "keep": "left", "why": "Sector onto each year."}})
        c("a wrong relation is caught", "m:1" in text)
        text, err = call("change_step", {"id": "panel", "set": {"relation": "m:1"}})
        c("and passes once changed", not err and "panel (join): ok" in text)
        text, err = call("add_step", {"step": {"id": "vars", "op": "derive", "from": "panel", "define": {"roa": "ib / lag(at)"}, "why": "Return on last year's assets."}})
        c("a lag by period is checked", not err and "vars (derive): ok" in text)
        text, _ = call("add_step", {"step": {"id": "main", "op": "estimate", "from": "vars", "y": "roa", "x": ["at"], "fe": ["gvkey"], "cluster": ["gvkey"], "table": "out/table1.tex", "why": "Within firms."}})
        blueprint = text.split(":\n\n", 1)[-1]
        c("the answer gives the blueprint to save", blueprint.startswith("[study]") and "[[step]]" in blueprint)
        # The agent saves it, as the tools ask.
        open(os.path.join(root, "blueprint.toml"), "w", newline="\n").write(blueprint)
        text, err = call("check_blueprint", {})
        c("the saved blueprint passes", not err and "Every step passes." in text)
        text, err = call("compile_blueprint", {})
        c("it compiles to Stata, with its assertions", not err and "assert _N == 400" in text and "reghdfe roa at" in text)
        text, err = call("compile_blueprint", {"language": "python"})
        c("and to Python", not err and "pyfixest" in text)
        os.remove(os.path.join(root, "blueprint.toml"))
        c("frds wrote nothing to the project", fingerprint(root) == before)

        # Blueprint turned off and the window reloaded: a clear error within seconds, not a wait.
        invoke(app, "set_plugin_enabled", {"id": "frds.pro.blueprint", "enabled": False})
        app.js("location.reload()")
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        t0 = time.time()
        s, a = post(init)
        c("Blueprint turned off: a clear error within seconds", "not running" in json.dumps(a) and time.time() - t0 < 30)
        invoke(app, "set_plugin_enabled", {"id": "frds.pro.blueprint", "enabled": True})
        app.js("location.reload()")
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        s, a = post({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        c("and on again, it answers", s == 200 and "tools" in json.dumps(a))

        settings = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**settings, "agents": False}})
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/mcp", data=b"{}", method="POST"), timeout=3)
            off = False
        except urllib.error.HTTPError:
            off = False
        except Exception:
            off = True
        c("turned off, frds stops listening", off)
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
