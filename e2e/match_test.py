"""End-to-end checks of Match: Match with… on a dataset, picking what to
match it to, setting up what to compare, the result, checking records one
at a time, saving, changing the setup (answers carry over), and knowledge
kept for every match, on made-up firms in a folder of their own.

    python -X utf8 e2e/match_test.py <frds.exe> <scratch-folder>

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import csv
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_test import choose, right_click  # noqa: E402
from driver import App  # noqa: E402
from shell_test import invoke, invoke_error, tab_titles  # noqa: E402

PAGE = "document.querySelector('.tab-body:not([hidden]) .match-view')"
WORDS = ["Acme", "Globex", "Initech", "Umbrella", "Stark", "Wayne", "Hooli", "Vandelay", "Soylent", "Tyrell", "Cyberdyne", "Wonka", "Gringotts", "Oscorp", "Massive", "Dynamic",
         "Pioneer", "Summit", "Harbor", "Granite", "Cedar", "Falcon", "Orion", "Atlas", "Beacon", "Crescent", "Delta", "Evergreen", "Frontier", "Liberty"]
KINDS = ["Widgets", "Systems", "Pharma", "Industries", "Foods", "Robotics", "Energy", "Bancorp", "Holdings", "Logistics"]
STATES = ["NY", "CA", "TX", "IL", "MA", "WA"]


def make_project(root):
    """Your firms (as a loan file names them) and a register of firm names
    with GVKEYs, among them every firm, and a table of former names."""
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    rng = random.Random(3)
    firms = [(f"{w} {k}", rng.choice(STATES)) for w in WORDS for k in rng.sample(KINDS, 4)]
    rng.shuffle(firms)
    register = []
    for i, (name, state) in enumerate(firms):
        register.append((f"{name.upper()} INC", f"{10000 + i:06d}", state))
    # Others of like names, in other states.
    for i, (name, _) in enumerate(firms[:60]):
        register.append((f"{name.split()[0].upper()} CAPITAL CORP", f"{20000 + i:06d}", rng.choice(STATES)))
    rng.shuffle(register)
    yours = []
    for i, (name, state) in enumerate(firms[:100]):
        shown = name.replace("Industries", "Inds").replace("Systems", "Sys") if i % 3 == 0 else name
        yours.append((shown + (" Corp" if i % 2 else ""), state))
    with open(os.path.join(root, "loans.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["borrower", "state"])
        w.writerows(yours)
    with open(os.path.join(root, "compustat_names.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["conm", "gvkey", "state"])
        w.writerows(register)
    with open(os.path.join(root, "former_names.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gvkey", "former_name"])
        w.writerows([(f"{10000 + i:06d}", f"Old {name}") for i, (name, _) in enumerate(firms[:80])])


def page(app):
    return app.js(f"{PAGE}?.innerText || ''")


def pick(app, slot, name):
    """Click a file in one slot's picker."""
    return app.js(f"""(() => {{ const s = document.querySelectorAll('.tab-body:not([hidden]) .match-slot')[{slot}];
        const r = [...s.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)});
        if (!r) return false; r.click(); return true; }})()""")


def choose_option(app, sel, value):
    """Choose an option of the k-th select matching `sel` on the page, as a person would."""
    return app.js(f"""(() => {{ const e = {PAGE}.querySelector({json.dumps(sel)}); if (!e) return false;
        Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(e, {json.dumps(value)});
        e.dispatchEvent(new Event('change', {{bubbles: true}})); return e.value === {json.dumps(value)}; }})()""")


def main(exe, scratch):
    root = os.path.join(scratch, "match-project")
    data = os.path.join(scratch, "match-data")
    out = os.path.join(scratch, "match-out")
    for d in (data, out):
        shutil.rmtree(d, ignore_errors=True)
    make_project(root)
    shots = os.environ.get("FRDS_E2E_SHOTS")
    shot = lambda name: shots and app.screenshot(os.path.join(shots, name))

    os.makedirs(out, exist_ok=True)
    app = App(exe, args=[root], data_dir=data, env={"FRDS_E2E_PICK_FOLDER": out})
    c = app.check
    try:
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 860, "deviceScaleFactor": 1, "mobile": False})
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('loans.csv'))", 10)

        # Started from a dataset's menu: it is the first slot.
        c("Match with… is in a dataset's menu", "Match with…" in right_click(app, "loans.csv"))
        choose(app, "Match with…")
        c("a Match tab opens", app.wait(f"!!{PAGE}", 10) and "Match" in tab_titles(app))
        c("the dataset is the firms to match", app.wait(f"/loans\\.csv/.test({PAGE}?.querySelector('.match-slot')?.innerText || '')", 5))
        c("Match waits for the second file", app.js(f"{PAGE}.querySelector('.match-big').disabled"))
        app.wait(f"{PAGE}.querySelectorAll('.match-slot')[1].querySelectorAll('.tree-row').length > 0", 10)
        shot("match-pick.png")
        c("the second file is picked from the tree", pick(app, 1, "compustat_names.csv"))
        c("then Match can start", app.wait(f"!{PAGE}.querySelector('.match-big').disabled", 15))

        # The setup: Match's proposal of what to compare, each part changeable.
        grid = f"[...{PAGE}.querySelectorAll('.match-grid select')].map(s => s.value)"
        c("Match proposes the columns of names", app.js(grid)[:2] == ["borrower", "conm"])
        c("with examples of their values", "GRANITE" in page(app).upper() or "INC" in page(app))
        c("and finds the other columns that correspond", app.wait(f"[...{PAGE}.querySelectorAll('.match-pair:not(.match-pair-add)')].some(p => /state.*state/s.test(p.innerText))", 5))
        c("how Match works is told on the page", "How Match works" in page(app))
        c("B's key is set to its ID", choose_option(app, ".match-grid > div:nth-child(12) select", "gvkey"))
        shot("match-setup.png")
        app.click(".tab-body:not([hidden]) .match-big")

        # The result: how many matched, by how sure, and what was compared.
        c("the result comes", app.wait(f"!!{PAGE}?.querySelector('.match-big-number')", 60))
        text = page(app)
        c("it says how many of the 100 records matched", "of 100 records matched" in text)
        c("it says what was compared", "name: borrower ↔ conm" in text and "state" in text)
        rows = app.js(f"[...{PAGE}.querySelectorAll('.match-tr:not(.match-th)')].map(r => [...r.children].map(c => c.innerText))")
        c("the links are listed", len(rows) == 100)
        c("each with B's key beside it", sum(1 for r in rows if r[1].rstrip()[-6:].isdigit()) >= 90)
        right = sum(1 for r in rows if r[1].startswith(r[0].split()[0].upper()) and "CAPITAL" not in r[1])
        c(f"most links are right ({right} of 100)", right >= 90)
        shot("match-result.png")
        # The page scrolls to its last row (the list had been cut off).
        app.js(f"{PAGE}.scrollTop = 1e7")
        c("the page scrolls to the end of the list", app.wait(f"""(() => {{ const v = {PAGE}.getBoundingClientRect(), r = {PAGE}.querySelector('.match-more, .match-tr:last-of-type').getBoundingClientRect(); return r.bottom <= v.bottom + 1 && r.top >= v.top; }})()""", 5))
        app.js(f"{PAGE}.scrollTop = 0")
        sure_before = int(app.js(f"{PAGE}.querySelector('.match-legend strong').innerText").replace(",", ""))

        # Checking: one firm at a time, a number key picks.
        app.click(".tab-body:not([hidden]) .match-teach button")
        c("a firm to check comes with its candidates", app.wait(f"{PAGE}?.querySelectorAll('.match-candidate').length > 0", 10))
        c("each candidate says what counted", app.js(f"{PAGE}.querySelectorAll('.match-chip').length > 0"))
        shot("match-check.png")
        answered = 0
        for _ in range(10):
            if not app.js(f"!!{PAGE}?.querySelector('.match-candidate')"):
                break
            # The truth: the candidate whose name starts like the firm's.
            mine = app.js(f"{PAGE}.querySelector('.match-record.yours .match-record-name').innerText").split()[0].upper()
            names = app.js(f"[...{PAGE}.querySelectorAll('.match-candidate .match-record-name')].map(n => n.innerText)")
            k = next((i for i, n in enumerate(names) if n.startswith(mine) and "CAPITAL" not in n), None)
            app.js(f"window.dispatchEvent(new KeyboardEvent('keydown', {{key: {json.dumps(str(k + 1) if k is not None else '0')}}}))")
            app.wait(f"!!{PAGE}?.querySelector('.match-reason')", 5)
            if answered == 0:
                c("a reason may be given, from what was compared", app.js(f"[...{PAGE}.querySelectorAll('.match-reason .match-chip')].some(b => b.innerText === 'state')") or k is None)
                shot("match-reason.png")
            app.js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter'}))")
            answered += 1
            app.wait(f"!{PAGE}?.querySelector('.match-reason')", 5)
        c("after the round the result is run again", app.wait(f"/Updated with your/.test({PAGE}?.innerText || '')", 60))
        c("the answers are counted", f"You checked {answered} record" in page(app))
        app.click(".tab-body:not([hidden]) .match-links .segmented button", "Checked")
        c("the checked firms are listed", app.wait(f"{PAGE}.querySelectorAll('.match-tr:not(.match-th)').length == {answered}", 10))
        sure_after = int(app.js(f"{PAGE}.querySelector('.match-legend strong').innerText").replace(",", ""))
        c(f"sure matches do not fall ({sure_before} -> {sure_after})", sure_after >= sure_before)
        shot("match-after.png")

        # Saving: the links with both sides' columns, the answers, the recipe.
        # (The folder dialog cannot be driven: a debug build takes the folder
        # from FRDS_E2E_PICK_FOLDER. The page's match is the first of this run.)
        sid = 1
        with open(os.path.join(out, "loans_links.csv"), "w", encoding="utf-8") as f:
            f.write("mine\n")
        files = invoke(app, "match_save", {"id": sid, "stem": "loans"})
        c("three files are saved", len(files or []) == 3)
        with open(os.path.join(out, "loans_links.csv"), encoding="utf-8") as f:
            c("a file already there is left as it was", f.read() == "mine\n")
        os.replace(os.path.join(out, "loans_links (2).csv"), os.path.join(out, "loans_links.csv"))
        with open(os.path.join(out, "loans_links.csv"), encoding="utf-8") as f:
            links = list(csv.DictReader(f))
        c("every firm of yours has a row", len(links) == 100)
        c("with B's columns beside it, identifiers as written", all(len(r["gvkey"]) == 6 for r in links if r["gvkey"]))
        c("and the answers win", sum(1 for r in links if r["match_status"] == "confirmed") >= 1)
        kept = invoke(app, "match_remember", {"id": sid})
        c("confirmed matches are kept as knowledge", "by gvkey" in (kept or ""))

        # Changing the setup: what was set is still there; knowledge kept for
        # every match is listed in it, and more can be kept from the project.
        app.click(".tab-body:not([hidden]) .match-actions button", "Change setup")
        c("the setup is as it was", app.wait(f"[...{PAGE}.querySelectorAll('.match-grid select')].map(s => s.value).includes('gvkey')", 10))
        c("the kept matches are listed in it", app.wait(f"/Your matches/.test({PAGE}?.innerText || '')", 10))
        app.click(".tab-body:not([hidden]) .match-helpers-col button", "Keep a table from the project")
        app.wait(f"{PAGE}.querySelectorAll('.match-helpers .tree-row').length > 0", 10)
        app.js(f"""[...{PAGE}.querySelectorAll('.match-helpers .tree-row')].find(r => r.querySelector('.tree-name')?.textContent === 'former_names.csv').click()""")
        c("a table of former names by GVKEY is kept", app.wait(f"/Kept: 80 rows of names from former_names\\.csv, by gvkey/.test({PAGE}?.innerText || '')", 20))
        c("and listed with a switch", app.wait(f"[...{PAGE}.querySelectorAll('.match-know')].some(k => /former-names/.test(k.innerText) && k.querySelector('input:checked'))", 10))
        err = invoke_error(app, "match_pack_add", {"path": os.path.join(root, "loans.csv")})
        c("a table with no identifier is refused, saying why", "no identifier" in (err or ""))
        # Not comparing the state any more.
        app.js(f"""[...{PAGE}.querySelectorAll('.match-pair:not(.match-pair-add)')].find(p => /state/.test(p.innerText)).querySelector('button').click()""")
        c("a pair can be left out", app.wait(f"![...{PAGE}.querySelectorAll('.match-pair:not(.match-pair-add)')].some(p => /state/.test(p.innerText))", 5))
        shot("match-setup-again.png")
        app.click(".tab-body:not([hidden]) .match-big")
        c("the match runs again", app.wait(f"!!{PAGE}?.querySelector('.match-big-number')", 60))
        text = page(app)
        c("the answers carry over", f"You checked {answered} record" in text)
        c("the state is no longer compared", "state" not in text.split("Compared:")[1].split("\n")[0])
        c("the kept knowledge is used, with a switch", app.js(f"[...{PAGE}.querySelectorAll('.match-pack-toggle')].some(t => /former-names/.test(t.innerText))"))
        shot("match-packs.png")
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    for f in app.failures:
        print("  FAIL", f)
    sys.exit(1 if app.failures else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
