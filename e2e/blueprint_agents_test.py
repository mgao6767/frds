"""End-to-end checks of frds's tools for agents and frds Pro's Blueprint (MCP over HTTP), run against a built frds.exe.

    python -X utf8 e2e/blueprint_agents_test.py <frds.exe, a debug build> <scratch-folder>

A made-up project of CSV files and a script. frds is started with agents turned on; the checks talk to
it as an agent would, over HTTP. Without a licence, frds's own tools answer (summary, health, lineage,
what a change affects, a dataset's columns) and frds Pro's and Blueprint's say they need frds Pro. With
one: web pages refused, two datasets compared, a Data check, then a blueprint built step by step,
checked and compiled, and nothing in the project changed. With Blueprint off, frds's tools still
answer at once. Then agents are turned off, and frds stops listening.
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
# Blueprint is held back for now (OFFERED in src-tauri/src/blueprint.rs): its tools are not offered, and the
# checks that build a blueprint are skipped. Set to True when it comes back.
BLUEPRINT = False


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
    # A script making a cleaned copy, as an agent might have changed it: firm 000003 dropped, one value changed, -99 for missing.
    os.makedirs(os.path.join(root, "code"))
    open(os.path.join(root, "code", "clean.py"), "w").write("import pandas as pd\ndf = pd.read_csv('data/firms.csv')\ndf.to_csv('data/clean.csv')\n")
    open(os.path.join(root, "code", "table.py"), "w").write("import pandas as pd\ndf = pd.read_csv('data/clean.csv')\ndf.to_csv('out/table1.csv')\n")
    clean = [rows[0]] + [r for r in rows[1:] if not r.startswith("000003,")]
    clean = [r.replace("000005,2004,", "000005,2004,") if not r.startswith("000005,2004,") else "000005,2004,99,1" for r in clean]
    clean = [r if not (r.startswith("000007,") or r.startswith("000011,")) or not r.split(",")[1] in ("2003", "2008") else ",".join(r.split(",")[:3] + ["-99"]) for r in clean]
    open(os.path.join(root, "data", "clean.csv"), "w").write("\n".join(clean) + "\n")
    json.dump({"language": "en", "agents": True, "agentsPort": PORT}, open(os.path.join(data, "settings.json"), "w"))
    before = fingerprint(root)
    public, key = licence(scratch)

    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    c = app.check
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "0"}}}
    try:
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        s, a = post(init)
        c("without a licence, frds answers and names the project", s == 200 and "agents-project" in a["result"]["instructions"] and "change_impact" in a["result"]["instructions"])
        _, a = post({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in a["result"]["tools"]}
        c("frds's tools are listed, Blueprint's not", {"project_summary", "project_health", "file_lineage", "change_impact", "dataset_schema", "compare_datasets", "check_dataset"} <= names and "add_step" not in names)
        c("each is marked read-only", all(t.get("annotations", {}).get("readOnlyHint") for t in a["result"]["tools"]))
        # The status bar can name the files a moment before the last of them is read: ask until the counts are in.
        for _ in range(40):
            text, err = call("project_summary", {})
            v = json.loads(text) if not err else {}
            if v.get("scripts") == 2 and v.get("datasets") == 3:
                break
            time.sleep(0.5)
        c("the summary counts the scripts and datasets", v.get("scripts") == 2 and v.get("datasets") == 3, text[:300])
        text, err = call("file_lineage", {"path": "data/clean.csv"})
        v = json.loads(text) if not err else {}
        c("lineage: what writes a file and what it reads", v.get("writtenBy", {}).get("shown", [{}])[0].get("path") == "code/clean.py" and v["writtenBy"]["shown"][0].get("reads") == ["data/firms.csv"], text[:300])
        c("lineage: what reads it and what that writes", v.get("readBy", {}).get("shown", [{}])[0].get("writes") == ["out/table1.csv"], text[:300])
        text, err = call("change_impact", {"path": "data/firms.csv"})
        v = json.loads(text) if not err else {}
        c("a change's impact: the scripts to run again, in order", [x for x in v.get("runAgain", {}).get("shown", [])] == ["code/clean.py", "code/table.py"], text[:300])
        text, err = call("project_health", {})
        v = json.loads(text) if not err else {}
        c("health answers with its lists", not err and {"stale", "brokenLinks", "unusedDatasets"} <= set(v), text[:300])
        text, err = call("dataset_schema", {"path": "data/firms.csv"})
        v = json.loads(text) if not err else {}
        c("a dataset's columns", [x["name"] for x in v.get("columns", [])] == ["gvkey", "fyear", "at", "ib"], text[:300])
        text, err = call("file_lineage", {"path": "../outside.csv"})
        c("a path outside the project is refused", err and "outside the project" in text, text)
        # An edit, then taken back: out of date while it stands, and not after, though the script's time is newer.
        marked = False
        for _ in range(60):
            text, err = call("changes_since_mark", {})
            marked = not err and json.loads(text).get("marked") is True
            if marked:
                break
            time.sleep(0.5)
        c("frds marked the project when the agent connected", marked, text[:200])
        script = os.path.join(root, "code", "clean.py")
        words = open(script, "rb").read()
        stale = lambda: [x["path"] for x in json.loads(call("project_health", {})[0])["stale"]["shown"]]  # noqa: E731
        open(script, "wb").write(words + b"# a note\n")
        os.utime(script, (time.time() + 60, time.time() + 60))
        c("a changed script makes what it writes out of date", "data/clean.csv" in stale(), str(stale()))
        v = json.loads(call("change_impact", {"path": "code/clean.py"})[0])
        c("and is itself the first to run again", v["runAgain"]["shown"] == ["code/clean.py", "code/table.py"], str(v["runAgain"]))
        open(script, "wb").write(words)
        os.utime(script, (time.time() + 120, time.time() + 120))
        c("the edit taken back, nothing is out of date for it", "data/clean.csv" not in stale(), str(stale()))
        v = json.loads(call("changes_since_mark", {})[0])
        c("nor is it a change since the mark", v["scripts"]["total"] == 0 and v["outOfDate"]["total"] == 0, json.dumps(v)[:400])
        c("a file's lineage says plainly that it is not out of date", json.loads(call("file_lineage", {"path": "data/clean.csv"})[0]).get("stale") is False)
        text, err = call("compare_datasets", {"left": "data/firms.csv", "right": "data/clean.csv"})
        c("Compare says calmly that it needs frds Pro", err and "frds Pro" in text, text)
        text, err = call("describe_project", {})
        c("so does Blueprint", err and "needs frds Pro" in text, text) if BLUEPRINT else c("Blueprint's tools are not frds's", err and "no tool named" in text, text)
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)

        c("a web page's request is refused", post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"Origin": "https://example.com"})[0] == 403)
        c("a request under another host name is refused", post({"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"Host": f"attacker.example:{PORT}"})[0] == 403)
        c("a notification is accepted without an answer", post({"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202)
        s, a = post(init)
        if BLUEPRINT:
            c("initialize names the project's folder, Blueprint's part after frds's", s == 200 and "agents-project" in a["result"]["instructions"] and a["result"]["instructions"].index("change_impact") < a["result"]["instructions"].index("blueprint tools"))
        else:
            c("initialize names the project's folder, with frds's tools and not Blueprint's", s == 200 and "agents-project" in a["result"]["instructions"] and "change_impact" in a["result"]["instructions"] and "blueprint tools" not in a["result"]["instructions"])
        t0 = time.time()
        _, a = post({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in a["result"]["tools"]}
        if BLUEPRINT:
            c("the tools are listed", {"describe_project", "describe_dataset", "start_blueprint", "add_step", "check_blueprint", "compile_blueprint", "operations", "file_lineage", "compare_datasets"} <= names)
        else:
            c("with a licence, frds's tools are listed at once, and not Blueprint's", {"file_lineage", "compare_datasets", "check_dataset"} <= names and "add_step" not in names and "describe_project" not in names and time.time() - t0 < 1.5)

        text, err = call("compare_datasets", {"left": "data/firms.csv", "right": "data/clean.csv"})
        v = json.loads(text) if not err else {}
        c("Compare pairs the rows by their key", v.get("pairedBy") == ["gvkey", "fyear"], text[:400])
        c("and counts what changed", v.get("counts", {}).get("onlyLeft") == 10 and v["counts"].get("changed") == 5 and v["counts"].get("onlyRight") == 0, text[:400])
        c("with the changed values shown", any(r["changes"].get("ib", {}).get("to") == "-99" for r in v.get("changedRows", {}).get("first", [])), text[:600])
        text, err = call("check_dataset", {"path": "data/clean.csv"})
        v = json.loads(text) if not err else {}
        c("a Data check answers with its findings", not err and v.get("rowsInFile") == 390 and "findings" in v, text[:400])

        if BLUEPRINT:
            text, err = call("describe_project", {})
            c("the project's datasets are described", not err and "data/firms.csv: 400 rows" in text and "data/sector.csv: 40 rows" in text, text[:300])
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

        if BLUEPRINT:
            # Blueprint turned off and the window reloaded: a clear error within seconds, not a wait.
            invoke(app, "set_plugin_enabled", {"id": "frds.pro.blueprint", "enabled": False})
            app.js("location.reload()")
            app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
            t0 = time.time()
            s, a = post(init)
            c("Blueprint turned off: frds still answers, within seconds", s == 200 and "agents-project" in a["result"]["instructions"] and time.time() - t0 < 15)
            t0 = time.time()
            text, err = call("file_lineage", {"path": "data/clean.csv"})
            c("and its tools at once", not err and time.time() - t0 < 5)
            text, err = call("describe_project", {})
            c("Blueprint's say it is not running", err and "not running" in text and time.time() - t0 < 30, text)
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
