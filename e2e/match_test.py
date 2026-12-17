"""End-to-end checks of Match: Match with… on a dataset, picking what to
match it to, setting up what to compare, the result, checking records one
at a time, saving, changing the setup (answers carry over), and knowledge
kept for every match, on made-up firms in a folder of their own.

    python -X utf8 e2e/match_test.py <frds.exe> <scratch-folder>

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import csv
import json
import re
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

        # The setup: Match's proposal, each part changeable in place.
        sel = lambda n: app.js(f"{PAGE}.querySelector('select[aria-label={n}]')?.value")
        c("Match proposes the columns of names", app.wait(f"{PAGE}.querySelector('select[aria-label=names-a]')?.value === 'borrower'", 5) and sel("names-b") == "conm")
        boxes = app.js(f"[...{PAGE}.querySelectorAll('.match-card select')].map(e => e.offsetHeight + 'x' + e.offsetWidth)")
        c(f"every select in the setup is one size ({boxes})", bool(boxes) and len(set(boxes)) == 1)
        c("each with an example of its values", app.js(f"[...{PAGE}.querySelectorAll('select[aria-label=names-a] option')].some(o => o.textContent === 'borrower (e.g. Granite Energy)')"))
        c("and finds the other columns that correspond", app.js(f"!!{PAGE}.querySelector('select[aria-label=pair-a-state]')"))
        c("and proposes B's ID as its key", sel("key-b") == "gvkey" and sel("key-a") == "")
        c("the setup fits on one screen", app.js(f"{PAGE}.scrollHeight <= {PAGE}.clientHeight + 1"))
        c("one button stands out: Match", app.js(f"{PAGE}.querySelectorAll('button.primary').length") == 1)
        shot("match-setup.png")
        app.click(".tab-body:not([hidden]) .match-big")

        # The result: how many matched, by how sure, and what was compared.
        c("the result comes", app.wait(f"!!{PAGE}?.querySelector('.match-big-number')", 60))
        text = page(app)
        c("it says how many of the 100 records matched", "of 100 records matched" in text)
        compared = text.split("Compared:")[1].split("\n")[0]
        c("it says what was compared, as columns", "borrower ↔ conm" in compared and "state" in compared and "descriptors" not in compared and "legal form" not in compared)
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

        # Checking: one record at a time, one key press each.
        app.click(".tab-body:not([hidden]) .match-teach button, .tab-body:not([hidden]) .match-allsure button")
        c("a record to check comes with its candidates", app.wait(f"{PAGE}?.querySelectorAll('.match-candidate').length > 0", 10))
        c("each candidate says what counted", app.js(f"{PAGE}.querySelectorAll('.match-chip').length > 0"))
        shot("match-check.png")
        answered, one_key = 0, True
        for n in range(10):
            if not app.js(f"!!{PAGE}?.querySelector('.match-candidate')"):
                break
            # The truth: the candidate whose name starts like the record's.
            mine = app.js(f"{PAGE}.querySelector('.match-record.yours .match-record-name').innerText").split()[0].upper()
            names = app.js(f"[...{PAGE}.querySelectorAll('.match-candidate .match-record-name')].map(n => n.innerText)")
            k = next((i for i, nm in enumerate(names) if nm.startswith(mine) and "CAPITAL" not in nm), None)
            app.js(f"window.dispatchEvent(new KeyboardEvent('keydown', {{key: {json.dumps(str(k + 1) if k is not None else '0')}}}))")
            answered += 1
            moved = app.wait(f"!/Checking record {n + 1} of/.test({PAGE}?.innerText || '')", 5)
            one_key = one_key and moved
        c("each record takes one key press", one_key)
        c("after the round the result is run again", app.wait(f"/Updated with your/.test({PAGE}?.innerText || '')", 60))
        c("the answers are counted", f"You checked {answered} record" in page(app))
        app.click(".tab-body:not([hidden]) .match-filter", "Checked")
        c("the legend filters the list: the checked records", app.wait(f"{PAGE}.querySelectorAll('.match-tr:not(.match-th)').length == {answered}", 10))
        sure_after = int(app.js(f"{PAGE}.querySelector('.match-legend strong').innerText").replace(",", ""))
        # An answered record leaves the bands for Checked: at most one fewer sure for each.
        c(f"sure matches do not fall but by the records answered ({sure_before} -> {sure_after}, {answered} answered)", sure_after + answered >= sure_before)
        confirmed = int((re.search(r"You checked \d+ records? \((\d+) matched\)", page(app)) or [0, "0"])[1])
        shot("match-after.png")
        heights = app.js(f"[...{PAGE}.querySelectorAll('.match-actions > button')].map(b => b.offsetHeight)")
        c(f"the result's buttons are one size ({heights})", bool(heights) and len(set(heights)) == 1)
        app.click(".tab-body:not([hidden]) .match-head .match-actions > button", "Save…")
        app.wait(f"!!{PAGE}.querySelector('.match-save-panel')", 5)
        said = app.js(f"{PAGE}.querySelector('.match-save-panel')?.innerText || ''")
        c("Save first says which files it writes", "loans_links.csv" in said and "each record with its match" in said and "loans_match.json" in said)
        c("and that the matched answers are kept", "also kept" in said)
        shot("match-save.png")
        app.click(".tab-body:not([hidden]) .match-save-panel button", "Cancel")
        c("Cancel closes it", app.wait(f"!{PAGE}.querySelector('.match-save-panel')", 5))
        if sure_before == sure_after + confirmed:
            c("a notice with nothing changed says so", "as before" in page(app))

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

        # Changing the setup: what was set is still there; the matches kept
        # are used, and another table can be added and kept for every match.
        app.click(".tab-body:not([hidden]) .match-actions button", "Change setup")
        c("the setup is as it was", app.wait(f"{PAGE}.querySelector('select[aria-label=key-b]')?.value === 'gvkey'", 10))
        helpers = f"[...{PAGE}.querySelectorAll('.match-helper')].map(h => h.innerText)"
        c("the kept answers are listed, to use", app.wait(f"{helpers}.some(h => /Your answers/.test(h))", 10))
        app.click(".tab-body:not([hidden]) .match-add")
        app.wait(f"{PAGE}.querySelectorAll('.match-helpers .tree-row').length > 0", 10)
        app.js(f"""[...{PAGE}.querySelectorAll('.match-helpers .tree-row')].find(r => r.querySelector('.tree-name')?.textContent === 'former_names.csv').click()""")
        c("an added table says how it joins", app.wait(f"{helpers}.some(h => /former_names\\.csv\\s+other names for compustat_names\\.csv, by gvkey/.test(h))", 20))
        shot("match-helper.png")
        app.js(f"[...{PAGE}.querySelectorAll('.match-helper')].find(h => /former_names/.test(h.innerText)).querySelector('.match-helper-end input').click()")
        c("it can be kept for every match, and reads the same", app.wait(f"[...{PAGE}.querySelectorAll('.match-helper')].some(h => /former_names\\.csv\\s+other names for compustat_names\\.csv, by gvkey/.test(h.innerText) && h.querySelector('.match-helper-end input:checked'))", 20))
        c("no internal names on the page", not re.search(r"former-names|memory-", page(app)))
        err = invoke_error(app, "match_pack_add", {"path": os.path.join(root, "loans.csv")})
        c("a table with no identifier is refused, saying why", "no identifier" in (err or ""))
        # Not comparing the state any more.
        app.click(".tab-body:not([hidden]) button[aria-label='pair-x-state']")
        c("a pair can be left out", app.wait(f"!{PAGE}.querySelector('select[aria-label=pair-a-state]')", 5))
        shot("match-setup-again.png")
        app.click(".tab-body:not([hidden]) .match-big")
        c("the match runs again", app.wait(f"!!{PAGE}?.querySelector('.match-big-number')", 60))
        text = page(app)
        c("the answers carry over", f"You checked {answered} record" in text)
        c("the state is no longer compared", "state" not in text.split("Compared:")[1].split("\n")[0])
        c("the kept table is used, with a switch", app.js(f"[...{PAGE}.querySelectorAll('.match-pack-toggle')].some(t => /former_names\\.csv/.test(t.innerText))"))
        c("no internal names on the result", not re.search(r"former-names|memory-", page(app)))
        shot("match-packs.png")
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    for f in app.failures:
        print("  FAIL", f)
    sys.exit(1 if app.failures else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
