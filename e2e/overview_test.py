"""End-to-end checks of a dataset's overview, run against a built frds.exe.

    python -X utf8 e2e/overview_test.py <frds.exe, a debug build> <scratch-folder>

A made-up panel of firms by month is written and opened on its own. Its
overview is worked out only when asked for, tells what each column holds,
finds the panel's key, and says what stands out: a column that begins late,
one that is winsorised, two that carry the same information.

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import json
import math
import os
import random
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402

READY = "!!document.querySelector('.status-bar') || !!document.querySelector('.welcome')"
GRID = "!!document.querySelector('.tab-body:not([hidden]) canvas')"
OV = "document.querySelector('.tab-body:not([hidden]) .ov')"
FIRMS, MONTHS = 300, 120


def panel(path):
    """300 firms by 120 months from 2000: returns with a few wild ones, prices over orders of magnitude,
    a book-to-market that begins in 2005 and is cut off at both ends, and a firm that skips a year."""
    r = random.Random(1)
    lines = ["permno,date,ret,prc,shrout,mktcap,bm,exchcd,ticker,delisted"]
    bms = sorted(math.exp(r.gauss(-0.5, 0.8)) for _ in range(2000))
    low, high = bms[60], bms[-60]
    for f in range(FIRMS):
        first = 0 if f % 5 else r.randrange(0, 60)
        last = MONTHS if f % 7 else r.randrange(first + 12, MONTHS + 1)
        price = math.exp(r.gauss(3, 1.2))
        shares = round(math.exp(r.gauss(10, 1)))
        for m in range(first, last):
            if f == 8 and 36 <= m < 48:
                continue
            ret = r.gauss(0.01, 0.08) * (8 if r.random() < 0.01 else 1)
            price = max(0.05, price * (1 + ret))
            bm = "" if m < 60 else f"{min(high, max(low, math.exp(r.gauss(-0.5, 0.8)))):.4f}"
            day = f"{2000 + m // 12}-{m % 12 + 1:02d}-28"
            shown = "" if r.random() < 0.01 else f"{ret:.5f}"
            lines.append(f"{10000 + f},{day},{shown},{price:.3f},{shares},{price * shares:.1f},{bm},{1 + f % 3},T{f:03d},{0 if f % 7 else 1}")
    with open(path, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    return len(lines) - 1


def main(exe, scratch):
    scratch = os.path.abspath(scratch)
    shutil.rmtree(scratch, ignore_errors=True)
    folder, data = os.path.join(scratch, "downloads"), os.path.join(scratch, "data")
    for d in (folder, data):
        os.makedirs(d)
    json.dump({"language": "en"}, open(os.path.join(data, "settings.json"), "w"))
    file = os.path.join(folder, "msf_made_up.csv")
    rows = panel(file)
    shots = os.environ.get("FRDS_E2E_SHOTS")
    if shots:
        os.makedirs(shots, exist_ok=True)

    app = App(exe, args=[file], data_dir=data)
    c = app.check
    try:
        app.wait(READY, 60)
        c("the dataset opens in the grid", app.wait(GRID, 30))
        hint = "document.querySelector('.tab-body:not([hidden]) .filter-bar input')?.placeholder || ''"
        c("the filter's example is made of the dataset's own columns and values",
          app.wait(f"/e\\.g\\. ret > -?[0-9.]+ AND ticker = 'T000'\\./.test({hint})", 15))
        loaded = "performance.getEntriesByType('resource').some(r => /OverviewView/.test(r.name))"
        c("with a choice of its rows or its overview, the rows shown", app.js("document.querySelector('.header-actions [data-mode]')?.dataset.mode") == "rows")
        c("nothing of the overview is loaded or worked out until it is asked for", not app.js(loaded) and not app.js(f"!!{OV}"))

        app.click(".header-actions .segmented-control button", "Overview")
        c("Overview shows the dataset at a glance", app.wait(f"!!{OV}?.querySelector('.ov-tiles.lead')", 60))
        c("in place of the grid and its filter", not app.js(GRID) and not app.js("!!document.querySelector('.tab-body:not([hidden]) .filter-bar')"))
        tiles = app.js(f"[...{OV}.querySelectorAll('.ov-tiles.lead .ov-tile')].map(x => x.innerText)")
        c("its rows and columns counted", f"{rows:,}" in tiles[0] and tiles[1].split("\n")[1] == "10")
        c("every row read, and said so", f"From all {rows:,} rows" in app.js(f"{OV}.querySelector('.ov-read').innerText"))
        kinds = app.js(f"Object.fromEntries([...{OV}.querySelectorAll('.ov-card')].map(x => [x.dataset.column, x.querySelector('.ov-kind').innerText]))")
        c("a card a column, each told for what it holds",
          kinds == {"permno": "Identifier", "date": "Date", "ret": "Number", "prc": "Number", "shrout": "Number", "mktcap": "Number", "bm": "Number",
                    "exchcd": "Category", "ticker": "Identifier", "delisted": "Two values"})
        c("numbers drawn as a histogram, categories as their values",
          app.js(f"{OV}.querySelectorAll('[data-column=ret] .ov-bar').length >= 20 && {OV}.querySelectorAll('[data-column=exchcd] .ov-top').length === 3"))

        notes = app.js(f"[...{OV}.querySelectorAll('.ov-notes li')].map(x => [x.dataset.note, x.innerText])")
        said = {k: v for k, v in notes}
        c("what stands out is said: a column that begins late", "bm has no values before 2005" in said.get("startsAt", ""))
        c("one cut off at both ends", "bm" in said.get("piledBoth", "") and "winsorised" in said.get("piledBoth", ""))
        c("heavy tails", any(k == "heavyTails" and v.startswith("ret") for k, v in notes))
        c("and the key no row repeats", "Each row is one permno at one date" in said.get("keyUnique", ""))

        app.click(f".ov-notes li[data-note=startsAt] .ov-name")
        c("a column named in a note opens for a closer look", app.wait(f"{OV}.querySelector('.ov-detail')?.dataset.detail === 'bm'", 10))
        c("with its percentiles and what lies outside the usual range", app.js(f"/p99/.test({OV}.querySelector('.ov-facts').innerText) && /usual range/.test({OV}.querySelector('.ov-detail').innerText)"))
        app.js(f"{OV}.querySelector('[data-column=prc]').click()")
        c("a card opens its column, on a log scale where it spreads over orders of magnitude",
          app.wait(f"{OV}.querySelector('.ov-detail')?.dataset.detail === 'prc' && !!{OV}.querySelector('.ov-detail [role=radio]')", 10))
        if shots:
            app.screenshot(os.path.join(shots, "overview-top.png"))

        c("missing values by column, and over time", app.js(f"{OV}.querySelectorAll('[data-section=missing] .ov-pair').length === 2 && {OV}.querySelectorAll('.ov-absent-row svg').length >= 1"))
        cells = f"{OV}.querySelectorAll('.ov-matrix .ov-corr')"
        c("the columns of numbers compared with each other", app.js(f"{cells}.length") == 25 + 2)
        first = app.js(f"{OV}.querySelector('.ov-pairs .ov-pair').innerText")
        app.click(".ov [data-section=related] .segmented-control button", "Spearman")
        c("by Pearson's correlation or by ranks", app.wait(f"{OV}.querySelector('.ov-pairs .ov-pair').innerText !== {json.dumps(first)}", 10))

        key = app.js(f"[{OV}.querySelector('[data-key=id]').value, {OV}.querySelector('[data-key=time]').value]")
        c("the panel's key is found: an entity and a time", key == ["permno", "date"])
        c("and every row's key read", app.wait(f"!!{OV}.querySelector('[data-panel]')", 60))
        panel_tiles = dict(app.js(f"[...{OV}.querySelectorAll('[data-panel] .ov-tile')].map(x => x.innerText.split('\\n').slice(0, 2))"))
        c("its entities and periods counted", panel_tiles.get("Entities") == str(FIRMS) and panel_tiles.get("Periods") == str(MONTHS))
        c("monthly, with the firm that skips a year found",
          "monthly" in app.js(f"{OV}.querySelector('[data-panel]').innerText") and app.js(f"[...{OV}.querySelectorAll('[data-panel] .ov-tile')].find(x => /with gaps/.test(x.innerText)).innerText.split('\\n')[2]") == "1")
        c("rows over time, and entities coming and going", app.js(f"{OV}.querySelectorAll('[data-panel] figure').length") == 4)
        if shots:
            app.js(f"{OV}.querySelector('[data-section=missing]').scrollIntoView()")
            time.sleep(0.5)
            app.screenshot(os.path.join(shots, "overview-middle.png"))
            app.js(f"{OV}.querySelector('[data-section=time]').scrollIntoView()")
            time.sleep(0.5)
            app.screenshot(os.path.join(shots, "overview-time.png"))
            app.emulate_dark(True)
            app.js(f"{OV}.scrollTop = 0")
            time.sleep(0.6)
            app.screenshot(os.path.join(shots, "overview-dark.png"))
            app.emulate_dark(False)

        app.js(f"(() => {{ const s = {OV}.querySelector('[data-key=id]'); s.value = 'exchcd';"
               " s.dispatchEvent(new Event('change', {bubbles: true})); })()")
        c("another column chosen as the entity is checked as the key", app.wait(f"/rows share their exchcd and date/.test({OV}.querySelector('.ov-notes').innerText)", 30))

        app.click(".header-actions .segmented-control button", "Rows")
        c("Rows goes back to the grid", app.wait(GRID, 15) and not app.js(f"!!{OV}"))

        # The settings button beside a dataset's tab opens the Datasets settings, where how many
        # rows an overview reads is typed: kept as typed, saved on Enter.
        c("the settings button beside a dataset's tab is on", app.js("!document.querySelector('.tab-gear')?.disabled"))
        app.js("document.querySelector('.tab-gear').click()")
        box = "[...document.querySelectorAll('.setting')].find(r => /Rows an overview reads/.test(r.innerText))?.querySelector('input')"
        c("and opens the Datasets settings beside it", app.wait(f"!!{box}", 10))
        app.js(f"{box}.focus()")
        steady = True
        for typed in ("5", "50", "500", "5000"):
            app.js(f"(() => {{ const el = {box}; Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, '{typed}'); el.dispatchEvent(new Event('input', {{bubbles: true}})); }})()")
            time.sleep(0.3)
            steady = steady and app.js(f"{box}.value") == typed
        rows_setting = lambda: app.js("window.__TAURI_INTERNALS__.invoke('get_settings').then(s => s.overviewRows)")
        c("a number is kept as it is typed, not saved at each key", steady and rows_setting() == 200000)
        app.js(f"{box}.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}}))")
        c("and saved on Enter", app.wait("window.__TAURI_INTERNALS__.invoke('get_settings').then(s => s.overviewRows === 5000)", 10))
        app.js(f"(() => {{ const el = {box}; el.focus(); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, '6000'); el.dispatchEvent(new Event('input', {{bubbles: true}})); el.dispatchEvent(new FocusEvent('focusout', {{bubbles: true}})); }})()")
        c("or on leaving the box", app.wait("window.__TAURI_INTERNALS__.invoke('get_settings').then(s => s.overviewRows === 6000)", 10))
        app.js("document.querySelector('.tab-gear').click()")

        # Fewer rows than the file has: a sample, said so, or every row when asked.
        app.click(".header-actions .segmented-control button", "Overview")
        c("an open overview reads as many rows as the setting says", app.wait(f"/of the {rows:,} rows/.test({OV}?.querySelector('.ov-read')?.innerText || '')", 60))
        app.click(".ov-read .segmented-control button", "Every row")
        c("or every row, when asked", app.wait(f"/From all {rows:,} rows\\. Percentiles/.test({OV}?.querySelector('.ov-read')?.innerText || '')", 60))
        c("its different values then counted over every row", app.js(f"{OV}.querySelector('[data-column=permno]').innerText").find(f"{FIRMS}") >= 0)
        app.click(".ov-read .segmented-control button", "A sample")
        app.click(".header-actions .segmented-control button", "Rows")
        app.wait(GRID, 15)

        # A file let go under its tab is opened again without a word, its rows read as before.
        app.js(f"window.__TAURI_INTERNALS__.invoke('close_dataset', {{path: {json.dumps(file)}}})")
        time.sleep(0.5)
        x, y = app.center("document.querySelector('.tab-body:not([hidden]) canvas')")
        for _ in range(30):
            app.cdp("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": x, "y": y, "deltaX": 0, "deltaY": 3000})
        time.sleep(2)
        c("a file let go under its tab is opened again quietly",
          app.wait(f"window.__TAURI_INTERNALS__.invoke('read_rows', {{path: {json.dumps(file)}, offset: 0, limit: 1}}).then(() => true, () => false)", 20)
          and app.js(GRID) and not app.js("!!document.querySelector('.tab-body:not([hidden]) .message')"))
        # Let go again soon after: not opened again in a loop, but said calmly, with a way to load it.
        app.js(f"window.__TAURI_INTERNALS__.invoke('close_dataset', {{path: {json.dumps(file)}}})")
        time.sleep(0.5)
        x, y = app.center("document.querySelector('.tab-body:not([hidden]) canvas')")
        for _ in range(30):
            app.cdp("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": x, "y": y, "deltaX": 0, "deltaY": 3000})
        calm = "document.querySelector('.tab-body:not([hidden]) .data-body > .message')"
        c("let go again soon after, it says calmly that it is not loaded",
          app.wait(f"{calm}?.innerText.startsWith('The dataset is not loaded.')", 15)
          and not app.js(f"{calm}.classList.contains('error') || /not open|\\\\|:/.test({calm}.innerText)"))
        if shots:
            app.screenshot(os.path.join(shots, "not-loaded.png"))
        app.js(f"[...{calm}.querySelectorAll('button')].find(b => b.innerText === 'Load').click()")
        c("and Load reads it again", app.wait(f"!{calm} && " + GRID, 20))

        # Query, from beside the dataset: a query over it is suggested, not run.
        app.js("document.querySelector('.activity-item[aria-label=Query]').click()")
        text = "document.querySelector('.tab-body:not([hidden]) .query-view textarea')"
        c("Query suggests a query over the dataset looked at", app.wait(f"{text}?.value.includes({json.dumps(file)})", 10))
        c("and runs nothing until asked", not app.js("!!document.querySelector('.tab-body:not([hidden]) .query-view .data-body')"))
        shown = "document.querySelector('.tab-body:not([hidden]) .query-shown')"
        c("the query is shown in SQL's colours", app.wait(f"{shown}?.querySelectorAll('.tok-keyword').length >= 2", 10))
        # Typing offers the columns of the file the query names, and Tab takes one.
        typed = "SELECT ret, pe\nFROM '" + file.replace("'", "''") + "'"
        app.type(".tab-body:not([hidden]) .query-view textarea", typed)
        time.sleep(1)
        app.js(f"{text}.focus(); {text}.setSelectionRange(14, 14)")
        app.cdp("Input.insertText", {"text": "r"})
        offer = "document.querySelector('.tab-body:not([hidden]) .query-offer')"
        c("typing a column's first letters offers it from the file's header", app.wait(f"{offer}?.innerText.includes('permno')", 10))
        if shots:
            app.screenshot(os.path.join(shots, "query.png"))
        app.press("Tab", "Tab", 9)
        c("and Tab puts it in the query", app.wait(f"{text}.value.startsWith('SELECT ret, permno') && !{offer}", 5))
        # The editor puts the caret after what was taken in the next frame, before it is moved here.
        app.js("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))")
        # Enter after a word typed in full (OR) starts a line rather than lengthen it (ORDER BY).
        app.js(f"{text}.focus(); {text}.setSelectionRange({text}.value.length, {text}.value.length)")
        app.cdp("Input.insertText", {"text": " WHERE ret > 0 OR"})
        c("a word typed in full is still offered longer ones", app.wait(f"{offer}?.innerText.includes('ORDER BY')", 5))
        app.press("Enter", "Enter", 13)
        c("but Enter does not take one", app.wait(f"!{offer} && {text}.value.endsWith('ret > 0 OR')", 5))
        # Moving the caret away from the word closes the offer, so nothing is put in the wrong place.
        app.cdp("Input.insertText", {"text": " su"})
        c("typing offers again", app.wait(f"{offer}?.innerText.includes('sum')", 5))
        app.press("Home", "Home", 36)
        c("and the caret moved home closes it", app.wait(f"!{offer}", 5))
        app.press("Tab", "Tab", 9)
        c("so Tab then takes nothing", app.js(f"{text}.value").endswith("OR su"))
    finally:
        app.close()

    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
