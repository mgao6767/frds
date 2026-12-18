"""End-to-end checks of Changes: what changed in a project since it was marked, run against a built frds.exe.

    python -X utf8 e2e/changes_test.py <frds.exe, a debug build> <scratch-folder>

A made-up project of CSV files and two scripts. frds starts with agents turned on and no mark. An agent
connects (over HTTP, as Claude Code would): frds marks the project. The "agent" then changes a script,
rewrites a dataset with fewer rows and a new column, adds a script and removes a file; the Changes page
and the agent tool `changes_since_mark` say so, the output made from the changed data is out of date, and
a second agent connecting does not replace the mark. A dataset is kept only as a summary: the rows dropped
by its key and each column's summary are shown, with no copy to compare with. With frds Pro a script opens in
Compare against its copy; with copies of datasets turned on, Mark now keeps them and a dataset changed again
opens in Compare against its copy. Mark now starts again from nothing. A large dataset read gently keeps frds
under half a processor; frds closed while it is read keeps the mark, goes on when opened again, and Stop leaves
the rest unread. The page in Chinese fits. Screenshots go to
<scratch>/changes-shots. frds writes nothing in the project.
"""

import glob
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from blueprint_test import licence  # noqa: E402
from driver import App  # noqa: E402
from shell_test import invoke  # noqa: E402

PORT = 4793
INDEXED = "/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')"
PAGE = ".changes-view"


def post(msg):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/mcp",
        data=json.dumps(msg).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        body = r.read()
        return json.loads(body) if body else None


def initialize(client):
    return post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": client, "version": "1"}}})


def since():
    a = post({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "changes_since_mark", "arguments": {}}})
    return json.loads(a["result"]["content"][0]["text"])


def fingerprint(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def write(root, rel, text, hours_ago=None):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", newline="\n").write(text)
    if hours_ago is not None:
        t = time.time() - hours_ago * 3600
        os.utime(p, (t, t))


def rows_of(group):
    """The page's rows in a group, as (name, the line under it, its buttons)."""
    return f"""[...document.querySelectorAll('{PAGE} .changes-group[data-group="{group}"] .changes-row')].map(r => [
        r.querySelector('.changes-base').innerText, r.querySelector('.changes-what').innerText,
        [...r.querySelectorAll('.changes-actions button')].map(b => b.innerText)])"""


def cut_off(app):
    """Text cut off on the page: an element whose text is wider than its box."""
    return app.js(f"""[...document.querySelectorAll('{PAGE} button, {PAGE} .changes-tag, {PAGE} .changes-base, {PAGE} h3, {PAGE} .data-title strong')]
        .filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.innerText)""")


def settings_page(app, c, shots, name):
    """Settings ▸ Changes, opened from the Changes page: its intro shown, no label cut off, every control on one edge."""
    app.click(f"{PAGE} .changes-kept button.link")
    c(f"{name}: Settings opens on Changes, saying what a mark is", app.wait("!!document.querySelector('#changes') && !!document.querySelector('.settings-intro')", 10))
    time.sleep(0.5)
    m = app.js("""(() => {
        const rows = [...document.querySelectorAll('.settings-page .setting')];
        const cut = rows.map(r => r.querySelector('.setting-text > div')).filter(e => e && e.scrollWidth > e.clientWidth + 1).map(e => e.innerText);
        const edges = [...new Set(rows.map(r => Math.round(r.querySelector('.setting-control').lastElementChild.getBoundingClientRect().right)))];
        const labels = [...new Set(rows.map(r => Math.round(r.querySelector('.setting-text').getBoundingClientRect().left)))];
        return {rows: rows.length, cut, edges, labels};
    })()""")
    c(f"{name}: seven settings, none cut off", m["rows"] == 7 and m["cut"] == [], json.dumps(m))
    c(f"{name}: one label edge and one control edge", len(m["edges"]) == 1 and len(m["labels"]) == 1, json.dumps(m))
    app.screenshot(os.path.join(shots, f"settings-{name}.png"))
    app.click(".activity-item", "Changes")
    app.wait(f"!!document.querySelector('{PAGE}')", 10)


def main(exe, scratch):
    scratch = os.path.abspath(scratch)
    root = os.path.join(scratch, "changes-project")
    data = os.path.join(scratch, "changes-data")
    shots = os.path.join(scratch, "changes-shots")
    for d in (root, data, shots):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(data)
    os.makedirs(shots)
    rows = ["gvkey,fyear,at"] + [f"{f:06d},{y},{10 + f + y % 7}" for f in range(1, 41) for y in range(2001, 2011)]
    # Made in order, hours ago, so nothing is out of date to begin with.
    write(root, "data/firms.csv", "\n".join(rows) + "\n", 5)
    write(root, "code/clean.py", "import pandas as pd\ndf = pd.read_csv('data/firms.csv')\ndf.to_csv('data/clean.csv')\n", 5)
    write(root, "data/clean.csv", "\n".join(rows) + "\n", 4)
    write(root, "code/table.py", "import pandas as pd\ndf = pd.read_csv('data/clean.csv')\ndf.to_csv('out/table1.csv')\n", 4)
    write(root, "out/table1.csv", "gvkey,n\n000001,10\n", 3)
    write(root, "notes.md", "# Notes\n", 3)
    json.dump({"language": "en", "agents": True, "agentsPort": PORT, "markDatasets": "rows", "markPace": "normal"}, open(os.path.join(data, "settings.json"), "w"))
    public, key = licence(scratch)

    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    c = app.check
    try:
        app.wait(INDEXED, 60)
        app.click(".activity-item", "Changes")
        c("Changes opens from the activity bar", app.wait(f"!!document.querySelector('{PAGE}')", 10))
        c("without a mark it says what a mark is", app.wait(f"document.querySelector('{PAGE} .changes-empty')?.innerText.includes('Nothing to compare with yet')", 10))
        app.screenshot(os.path.join(shots, "1-no-mark.png"))
        c("an agent asking before a mark is told so", since().get("marked") is False)

        # An agent connects: frds marks the project.
        a = initialize("claude-code")
        c("initialize tells the agent about changes_since_mark", "changes_since_mark" in a["result"]["instructions"])
        c("the project is marked for Claude Code", app.wait(f"document.querySelector('{PAGE} .data-title')?.innerText.includes('when Claude Code connected')", 30),
          app.js(f"document.querySelector('{PAGE}')?.innerText"))
        c("and nothing has changed since", app.wait(f"document.querySelector('{PAGE} .changes-nothing') !== null", 10))
        v = since()
        c("the agent tool says the same", v.get("marked") is True and v["markedWhen"] == "Claude Code connected" and v["scripts"]["total"] == 0 and v["data"]["total"] == 0, json.dumps(v)[:300])
        before_agent = fingerprint(root)

        # The agent's work: a filter added to the script, the data written again with it, a new script, a file removed.
        time.sleep(1.5)
        write(root, "code/clean.py", "import pandas as pd\ndf = pd.read_csv('data/firms.csv')\ndf = df[df.gvkey != 3]\ndf['big'] = df['at'] > 30\ndf.to_csv('data/clean.csv')\n")
        clean = ["gvkey,fyear,at,big"] + [f"{r},{int(r.split(',')[2]) > 30}" for r in rows[1:] if not r.startswith("000003,")]
        write(root, "data/clean.csv", "\n".join(clean) + "\n")
        write(root, "code/robustness.py", "import pandas as pd\ndf = pd.read_csv('data/clean.csv')\nprint(df.describe())\n")
        os.remove(os.path.join(root, "notes.md"))
        after_agent = fingerprint(root)
        c("the script's change is listed with its lines", app.wait(f"JSON.stringify({rows_of('scripts')}).includes('1 line added')", 60) or app.wait(f"JSON.stringify({rows_of('scripts')}).includes('2 lines added')", 5),
          app.js(f"JSON.stringify({rows_of('scripts')})"))
        scripts = app.js(rows_of("scripts"))
        names = [r[0] for r in scripts]
        c("the new script is listed as added", "robustness.py" in names and any(r[0] == "robustness.py" and r[1].startswith("Added") for r in scripts), json.dumps(scripts))
        clean_row = next((r for r in scripts if r[0] == "clean.py"), None)
        c("the changed script: 2 lines added, none removed", clean_row is not None and "2 lines added, 0 removed" in clean_row[1], json.dumps(clean_row))
        c("without frds Pro, no Compare button", clean_row is not None and "Compare" not in clean_row[2], json.dumps(clean_row))
        c("the data's rows and new column", app.wait(f"JSON.stringify({rows_of('data')}).includes('400 rows, now 390')", 20) and "Columns added: big" in json.dumps(app.js(rows_of("data"))),
          json.dumps(app.js(rows_of("data"))))
        c("the output made from it is out of date", app.wait(f"JSON.stringify({rows_of('stale')}).includes('table1.csv')", 20), json.dumps(app.js(rows_of("stale"))))
        stale = app.js(rows_of("stale"))
        c("because the data changed after it was made", any("clean" in r[1] and "changed after it was made" in r[1] for r in stale), json.dumps(stale))
        other = app.js(rows_of("other"))
        c("the removed file is listed, with nothing to open", any(r[0] == "notes.md" and r[1].startswith("Removed") and r[2] == [] for r in other), json.dumps(other))
        c("the rows dropped, counted by the data's key", "About 0 rows added, 10 dropped" in json.dumps(app.js(rows_of("data"))), json.dumps(app.js(rows_of("data"))))
        c("and its columns' summaries that moved", "mean" in (app.js(f"document.querySelector('{PAGE} .changes-group[data-group=\"data\"] .changes-columns')?.innerText") or ""),
          app.js(f"document.querySelector('{PAGE} .changes-group[data-group=\"data\"]')?.innerText"))
        c("the copies' size is shown", "Copies kept at the mark" in app.text(f"{PAGE} .changes-kept"))
        c("nothing is cut off", cut_off(app) == [], json.dumps(cut_off(app)))
        app.screenshot(os.path.join(shots, "2-changes.png"))

        v = since()
        sc = {x["path"]: x for x in v["scripts"]["shown"]}
        c("the agent tool lists the same changes", sc.get("code/clean.py", {}).get("linesAdded") == 2 and sc.get("code/robustness.py", {}).get("what") == "added"
          and v["data"]["shown"][0]["rows"] == {"before": 400, "after": 390} and v["data"]["shown"][0].get("columnsAdded") == ["big"]
          and v["data"]["shown"][0].get("rowsAboutDropped") == 10 and v["data"]["shown"][0].get("rowsAboutAdded") == 0
          and any(x["name"] == "at" for x in v["data"]["shown"][0].get("columnsSummaryChanged", []))
          and v["outOfDate"]["shown"][0]["path"] == "out/table1.csv", json.dumps(v)[:900])

        # Another agent connecting does not replace a mark whose changes are still to be looked at.
        initialize("codex-mcp-client")
        time.sleep(3)
        c("a second agent leaves the mark alone", since().get("markedWhen") == "Claude Code connected" and "when Claude Code connected" in app.text(f"{PAGE} .data-title"))

        # With frds Pro, a change opens in Compare against the copy kept at the mark.
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait(INDEXED, 60)
        app.click(".activity-item", "Changes")
        c("with frds Pro, Compare is offered for the changed script", app.wait(f"JSON.stringify({rows_of('scripts')}).includes('Compare')", 20), json.dumps(app.js(rows_of("scripts"))))
        app.js(f"""[...document.querySelectorAll('{PAGE} .changes-group[data-group="scripts"] .changes-row')].find(r => r.querySelector('.changes-base').innerText === 'clean.py').querySelector('.changes-actions button').click()""")
        c("Compare opens on the two versions of the script", app.wait("(document.querySelector('.tab.active .tab-title')?.innerText || '').includes('clean.py ↔ clean.py')", 20),
          app.js("document.querySelector('.tab.active .tab-title')?.innerText"))
        c("showing the line the agent added", app.wait("document.body.innerText.includes(\"df['big'] = df['at'] > 30\")", 20))
        time.sleep(1)
        app.screenshot(os.path.join(shots, "3-compare.png"))
        app.click(".activity-item", "Changes")
        app.wait(f"!!document.querySelector('{PAGE}')", 10)
        app.wait(f"JSON.stringify({rows_of('data')}).includes('Open')", 20)
        c("no copy of the data, so no Compare for it", "Compare" not in json.dumps(app.js(rows_of("data"))), json.dumps(app.js(rows_of("data"))))

        # Copies of datasets turned on: Mark now keeps them, and the data changed again opens in Compare against its copy.
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "markDataCopies": True}})
        app.click(f"{PAGE} .changes-head-actions button", "Mark now")
        c("Mark now with copies of datasets", app.wait(f"document.querySelector('{PAGE} .changes-nothing') !== null", 30), app.js(f"document.querySelector('{PAGE}')?.innerText"))
        time.sleep(1.5)
        write(root, "data/clean.csv", "\n".join(r for r in clean if not r.startswith("000004,")) + "\n")
        c("Compare is offered for the changed data", app.wait(f"JSON.stringify({rows_of('data')}).includes('Compare')", 60), json.dumps(app.js(rows_of("data"))))
        c("its rows dropped, and changed none, once counted", app.wait(f"JSON.stringify({rows_of('data')}).includes('About 0 rows added, 10 dropped, 0 changed')", 120), json.dumps(app.js(rows_of("data"))))
        app.js(f"""document.querySelector('{PAGE} .changes-group[data-group="data"] .changes-row .changes-actions button').click()""")
        c("the data opens in Compare against its copy", app.wait("(document.querySelector('.tab.active .tab-title')?.innerText || '').includes('clean.csv ↔ clean.csv')", 20)
          and app.wait("/390/.test(document.querySelector('.tab-body:not([hidden])')?.innerText || '') && /380/.test(document.querySelector('.tab-body:not([hidden])')?.innerText || '')", 60),
          app.js("(document.querySelector('.tab-body:not([hidden])')?.innerText || '').slice(0, 400)"))
        time.sleep(1)
        app.screenshot(os.path.join(shots, "3b-compare-data.png"))
        # Mark now with that tab open: the copy it reads must not stop the new mark.
        app.click(".activity-item", "Changes")
        app.wait(f"!!document.querySelector('{PAGE}')", 10)

        # Mark now: a new starting point.
        app.click(f"{PAGE} .changes-head-actions button", "Mark now")
        c("Mark now starts again from nothing", app.wait(f"document.querySelector('{PAGE} .changes-nothing') !== null", 30) and "when you marked the project" in app.text(f"{PAGE} .data-title"),
          app.js(f"document.querySelector('{PAGE}')?.innerText"))
        c("the agent tool follows", since().get("markedWhen") == "the user marked it")

        settings_page(app, c, shots, "en")

        # A large dataset read gently, frds closed partway, and opened again.
        big = ["permno,date,ret"] + [f"{i % 5000},{20000101 + i // 5000},{(i % 97) / 1000}" for i in range(2_000_000)]
        write(root, "data/big.csv", "\n".join(big) + "\n")
        del big
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "markPace": "gentle"}})
        app.wait(f"JSON.stringify({rows_of('data')}).includes('big.csv')", 60)
        app.click(f"{PAGE} .changes-head-actions button", "Mark now")
        c("the datasets are read after the mark, and the page says so", app.wait(f"!!document.querySelector('{PAGE} .changes-reading')", 60),
          app.js(f"document.querySelector('{PAGE} .data-header')?.innerText"))
        c("with a Stop button", "Stop" in app.text(f"{PAGE} .changes-head-actions"))
        proc = psutil.Process(app.proc.pid)
        proc.cpu_percent(None)
        samples, rss = [], []
        for _ in range(16):
            time.sleep(0.5)
            samples.append(proc.cpu_percent(None))
            rss.append(proc.memory_info().rss >> 20)
        cpu = sum(samples) / len(samples)
        c("reading gently keeps frds under half a processor", cpu < 50, f"{cpu:.0f}% of one processor, memory {min(rss)}–{max(rss)} MB")
        print(f"  reading gently: {cpu:.0f}% of one processor on average, memory {min(rss)}–{max(rss)} MB")
        c("the page still answers at once", app.wait(f"!!document.querySelector('{PAGE} .changes-body')", 2))
        app.screenshot(os.path.join(shots, "4-reading.png"))
        app.close()
        home = os.path.join(data, "local", "marks")
        project_dir = next(d for d in glob.glob(os.path.join(home, "*")) if os.path.isfile(os.path.join(d, "current")))
        current = open(os.path.join(project_dir, "current")).read().strip()
        left = json.load(open(os.path.join(project_dir, current, "mark.json")))
        c("closed partway, the mark is kept with the rest still to read", left.get("pending") is True and any(f["path"].endswith("big.csv") for f in left["files"]))
        passes, failures = app.passes, app.failures
        app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
        app.passes, app.failures = passes, failures
        c = app.check
        app.wait(INDEXED, 60)
        app.click(".activity-item", "Changes")
        c("opened again, it goes on reading", app.wait(f"!!document.querySelector('{PAGE} .changes-reading')", 30), app.js(f"document.querySelector('{PAGE} .data-header')?.innerText"))
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "markPace": "normal"}})
        c("and finishes", app.wait(f"!document.querySelector('{PAGE} .changes-reading')", 240))
        done = json.load(open(os.path.join(project_dir, open(os.path.join(project_dir, "current")).read().strip(), "mark.json")))
        c("every dataset read, the large one too", not done.get("pending") and all(f.get("print") for f in done["files"] if f["path"].endswith(".csv")),
          json.dumps([(os.path.basename(f["path"]), bool(f.get("print")), f.get("notRead")) for f in done["files"]]))
        c("no folder left of the mark cut short", [d for d in os.listdir(project_dir) if os.path.isdir(os.path.join(project_dir, d))] == [current])
        invoke(app, "set_settings", {"settings": {**s, "markPace": "gentle"}})
        app.click(f"{PAGE} .changes-head-actions button", "Mark now")
        app.wait(f"!!document.querySelector('{PAGE} .changes-reading')", 60)
        app.click(f"{PAGE} .changes-head-actions button", "Stop")
        c("Stop leaves the rest unread", app.wait(f"!document.querySelector('{PAGE} .changes-reading')", 10))
        time.sleep(1)
        stopped = json.load(open(os.path.join(project_dir, open(os.path.join(project_dir, "current")).read().strip(), "mark.json")))
        c("and says which", not stopped.get("pending") and any(f.get("notRead") == "stopped" for f in stopped["files"]))
        os.remove(os.path.join(root, "data", "big.csv"))
        app.wait(f"JSON.stringify({rows_of('data')}).includes('big.csv')", 60)
        app.click(f"{PAGE} .changes-head-actions button", "Mark now")
        app.wait(f"document.querySelector('{PAGE} .changes-nothing') !== null", 60)

        # The page in Chinese, with a change to show.
        write(root, "code/robustness.py", "import pandas as pd\ndf = pd.read_csv('data/clean.csv')\nprint(df.describe())\nprint(df.head())\n")
        after_agent = fingerprint(root)
        app.wait(f"document.querySelector('{PAGE} .changes-group') !== null", 60)
        s = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s, "language": "zh-CN"}})
        c("in Chinese", app.wait(f"document.querySelector('{PAGE} .data-title')?.innerText.includes('改动')", 10) and app.wait(f"document.querySelector('{PAGE}')?.innerText.includes('新增 1 行')", 20),
          app.js(f"document.querySelector('{PAGE}')?.innerText"))
        c("nothing is cut off in Chinese", cut_off(app) == [], json.dumps(cut_off(app)))
        settings_page(app, c, shots, "zh-CN")
        app.screenshot(os.path.join(shots, "4-zh-CN.png"))
        c("frds wrote nothing in the project", fingerprint(root) == after_agent and before_agent != after_agent)
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
