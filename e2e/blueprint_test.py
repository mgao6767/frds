"""End-to-end checks of frds Pro's view of a study's blueprint (blueprint.toml), run against a built frds.exe.

    python -X utf8 e2e/blueprint_test.py <frds.exe, a debug build> <scratch-folder>

A made-up project with a plan and a script compiled from it (each section
headed by its step's id and mark, as the compiler writes them). The plan
shows as its steps, with its formulas and regression typeset; each step says
whether the script still matches it; a step changed since is marked; and any
other TOML file is shown as text.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, tree_click  # noqa: E402

PLAN = """[study]
name = "Leverage and profitability"
language = "stata"
script = "code/frds/study"
version = 1

[[step]]
id = "funda"
op = "load"
file = "data/raw/funda.csv"
roles = { entity = "gvkey", time = "fyear" }
why = "The annual fundamentals."

[[step]]
id = "screened"
op = "filter"
from = "funda"
where = "indfmt == 'INDL' and at > 0"
by = ["gvkey", "fyear"]
first = "-datadate"
why = "The standard screen, and one record a firm-year."

[[step]]
id = "vars"
op = "derive"
from = "screened"
define = { lev = "(dltt + dlc) / at", roa = "ib / lag(at)" }
why = "The variables."

[[step]]
id = "company"
op = "load"
file = "data/raw/company.csv"
roles = { entity = "gvkey" }
why = "The firm's industry."

[[step]]
id = "panel"
op = "join"
left = "vars"
right = "company"
on = ["gvkey"]
relation = "m:1"
keep = "left"
why = "Each firm-year with its industry."

[[step]]
id = "main"
op = "estimate"
from = "panel"
y = "roa"
x = ["lev"]
fe = ["gvkey", "fyear"]
cluster = ["gvkey"]
table = "out/table1.tex"
why = "Within firm and year."
"""

# The same plan as version 0 of the blueprint language wrote it: still shown.
PLAN_V0 = """[study]
name = "Leverage and profitability"
language = "stata"
script = "code/frds/study"

[[step]]
id = "funda"
kind = "load"
file = "data/raw/funda.csv"
roles = { entity = "gvkey", time = "fyear" }

[[step]]
id = "screened"
kind = "restrict"
from = "funda"
keep = "indfmt == 'INDL' and at > 0"
latest = { by = "datadate" }

[[step]]
id = "vars"
kind = "construct"
from = "screened"
define = { lev = "(dltt + dlc) / at", roa = "ib / lag(at)" }

[[step]]
id = "company"
kind = "load"
file = "data/raw/company.csv"
roles = { entity = "gvkey" }

[[step]]
id = "panel"
kind = "merge"
left = "vars"
right = "company"
on = ["gvkey"]
expect = "m:1"
keep = "left"

[[step]]
id = "main"
kind = "regress"
from = "panel"
y = "roa"
x = ["lev"]
fe = ["gvkey", "fyear"]
cluster = ["gvkey"]
table = "out/table1.tex"
"""


def mark(step):
    """The compiler's mark of a step: FNV-1a over its JSON, as JavaScript writes it."""
    s = json.dumps(step, separators=(",", ":"), ensure_ascii=False)
    h = 0x811C9DC5
    for ch in s.encode("utf-16-le").decode("utf-16-le"):
        h = ((h ^ ord(ch)) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def script_for(plan_text):
    plan = tomllib.loads(plan_text)
    lines = ["* Leverage and profitability", "* Compiled by frds from the study's blueprint."]
    for k, s in enumerate(plan["step"], 1):
        title = f"* Step {k}  {s.get('op', s.get('kind'))}  {s['id']}"
        lines += ["", "*" + "=" * 79, f"{title}{' ' * max(2, 68 - len(title))}[{mark(s)}]", "*" + "-" * 79, "* Operation:  (frds's sentence)", "*" + "=" * 79, "* (code)"]
    return "\n".join(lines) + "\n"


def licence(scratch):
    keys = os.path.join(scratch, "plan-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "test.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    return public, node("issue", pem, "--name", "E2E Test", "--id", "T-1")


# Blueprint is held back for now (OFFERED in src-tauri/src/blueprint.rs): its plugin is not built into frds, so
# its view is not checked. Set to True when it comes back.
BLUEPRINT = False


def main(exe, scratch):
    if not BLUEPRINT:
        print("Blueprint is held back for now: its view is not checked. 0 passed, 0 failed")
        return 0
    scratch = os.path.abspath(scratch)
    root = os.path.join(scratch, "plan-project")
    data = os.path.join(scratch, "plan-data")
    for d in (root, data):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(root, "data", "raw"))
    os.makedirs(os.path.join(root, "code", "frds"))
    os.makedirs(data)
    open(os.path.join(root, "data", "raw", "funda.csv"), "w").write("gvkey,fyear,datadate,indfmt,at,dltt,dlc,ib\n001000,2010,2010-12-31,INDL,10,1,1,1\n")
    open(os.path.join(root, "data", "raw", "company.csv"), "w").write("gvkey,sic\n001000,2834\n")
    open(os.path.join(root, "blueprint.toml"), "w", newline="\n").write(PLAN)
    open(os.path.join(root, "old.toml"), "w", newline="\n").write(PLAN_V0)
    open(os.path.join(root, "code", "frds", "study.do"), "w").write(script_for(PLAN))
    open(os.path.join(root, "pyproject.toml"), "w").write('[project]\nname = "not-a-plan"\n')
    json.dump({"language": "en"}, open(os.path.join(data, "settings.json"), "w"))
    public, key = licence(scratch)

    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    c = app.check
    view = "document.querySelector('.tab-body:not([hidden]) .sp')"
    states = f"[...({view}?.querySelectorAll('.sp-state') || [])].map(s => s.className.replace('sp-state ', ''))"
    try:
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)

        tree_click(app, "blueprint.toml", double=True)
        c("a study's blueprint opens as its steps", app.wait(f"{view}?.querySelectorAll('.sp-card').length === 6", 20))
        c("named, with where it compiles to", app.wait(f"/Leverage and profitability/.test({view}.innerText) && /code\\/frds\\/study\\.do/.test({view}.innerText)", 5))
        c("its formulas and its regression typeset", app.js(f"{view}.querySelectorAll('.sp-math .katex').length") == 3)
        c("a filter said as a list of conditions, and its first row of each group", app.js(f"{view}.querySelectorAll('.sp-conds li').length") == 2 and "the one with the largest datadate" in app.js(f"{view}.innerText"))
        c("a join said with its relation", "many rows of vars to one of company (m:1)" in app.js(f"{view}.innerText"))
        c("each step's why is shown", "The standard screen, and one record a firm-year." in app.js(f"{view}.innerText"))
        c("a blueprint in the current version says nothing of versions", "version 0" not in app.js(f"{view}.innerText"))
        c("every step is as compiled, and the blueprint says so", app.js(states) == ["same"] * 6 and app.js(f"{view}.querySelector('.sp-status').classList.contains('ok')"))
        app.js(f"[...{view}.querySelectorAll('.sp-tabs button')].find(b => b.innerText === 'Text').click()")
        c("Text shows the blueprint as written", app.wait(f"!{view}.querySelector('pre.sp-text').hidden && /\\[\\[step\\]\\]/.test({view}.querySelector('pre.sp-text').innerText)", 5))
        app.js(f"[...{view}.querySelectorAll('.sp-tabs button')].find(b => b.innerText === 'Steps').click()")
        app.js(f"[...{view}.querySelectorAll('.sp-link')].find(b => b.innerText === 'screened').click()")
        c("a step's input takes you to that step", app.wait(f"!!{view}.querySelector('.sp-card.flash')", 3))
        app.js(f"[...{view}.querySelectorAll('a')].find(a => a.innerText === 'data/raw/funda.csv').click()")
        c("a file the plan names opens in frds", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'funda.csv'", 15))

        # A step changed after the script was compiled.
        open(os.path.join(root, "blueprint.toml"), "w", newline="\n").write(PLAN.replace("at > 0", "at > 1"))
        app.js("document.querySelectorAll('.tab .tab-close').forEach(b => b.click())")
        time.sleep(1)
        tree_click(app, "blueprint.toml", double=True)
        app.wait(f"{view}?.querySelectorAll('.sp-card').length === 6", 20)
        c("a step changed since compiling is marked, and only it", app.wait(f"JSON.stringify({states}) === JSON.stringify(['same', 'changed', 'same', 'same', 'same', 'same'])", 10))
        c("and the plan says to compile it again", "1 step has changed" in app.js(f"{view}.querySelector('.sp-status').innerText") and app.js(f"{view}.querySelector('.sp-status').classList.contains('warn')"))

        # A plan in version 0 of the blueprint language is still shown, and says it will be upgraded.
        app.js("document.querySelectorAll('.tab .tab-close').forEach(b => b.click())")
        time.sleep(1)
        tree_click(app, "old.toml", double=True)
        c("a version-0 plan still opens as its steps", app.wait(f"{view}?.querySelectorAll('.sp-card').length === 6", 20) and "latest datadate" in app.js(f"{view}.innerText"))
        c("and says frds upgrades it", "version 0 of the blueprint language" in app.js(f"{view}.innerText"))

        # Another TOML file is shown as text.
        app.js("document.querySelectorAll('.tab .tab-close').forEach(b => b.click())")
        time.sleep(1)
        tree_click(app, "pyproject.toml", double=True)
        c("another TOML file is shown as text, not as a plan", app.wait("/not-a-plan/.test(document.querySelector('.tab-body:not([hidden])')?.innerText || '')", 15) and not app.js(f"!!{view}"))
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
