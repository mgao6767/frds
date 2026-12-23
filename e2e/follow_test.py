"""End-to-end checks of filtering by clicking, the statistics of the rows shown, and Follow, run against a built frds.exe.

    python -X utf8 e2e/follow_test.py <frds.exe, a debug build> <scratch-folder>

A small made-up project: monthly returns in a CSV, Stata files of links and accounts whose firm codes are text
with leading zeros, a Stata script that cleans the returns, and a Python script that merges them into a panel and
whose sample filter drops one firm. What frds counts is compared with what pandas counts in the same files.

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import json
import os
import random
import re
import shutil
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import active_tab, invoke, menu, tab_titles  # noqa: E402

BODY = ".tab-body:not([hidden])"
GRID = f"!!document.querySelector('{BODY} canvas')"
FOLLOW = f"document.querySelector('{BODY} .follow-view')"
BOX = f"document.querySelector('{BODY} .filter-bar input')"
# The firm the sample filter drops: the only bank.
DROPPED = 10107


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(text)
    return path


def project(root):
    """Writes the project; gives its datasets as pandas has them, by path."""
    r = random.Random(7)
    write(root, ".here", "")
    firms = list(range(10101, 10113))
    sics = [2834, 3571, 2834, 2834, 7372, 3571, 6020, 7372, 2834, 3571, 7372, 2834]
    codes = {p: f"{1004 + 7 * i:06d}" for i, p in enumerate(firms)}
    rows = []
    for m in range(60):
        for i, p in enumerate(firms):
            # The dropped firm is there from 2000 to 2002 only.
            if p == DROPPED and not 12 <= m < 48:
                continue
            sic = None if p == 10103 and m < 30 else sics[i]
            rows.append((p, pd.Timestamp(1999 + m // 12, m % 12 + 1, 28), sic, round(r.gauss(0.01, 0.1), 4), f"T{i + 1:02d}"))
    crsp = pd.DataFrame(rows, columns=["permno", "date", "sic", "ret", "ticker"])
    crsp["sic"] = crsp["sic"].astype("Int64")
    for d in ("raw", "clean", "out", "code"):
        os.makedirs(os.path.join(root, d))
    at = lambda rel: os.path.join(root, *rel.split("/"))
    data = {"raw/crsp.csv": crsp}
    crsp.to_csv(at("raw/crsp.csv"), index=False)
    link = pd.DataFrame({"gvkey": [codes[p] for p in firms], "lpermno": firms, "linkdt": pd.to_datetime(["1990-01-31"] * 12)})
    link.to_stata(at("raw/link.dta"), write_index=False, convert_dates={"linkdt": "td"})
    data["raw/link.dta"] = link
    funda = pd.DataFrame([(codes[p], y, round(r.uniform(10, 900), 1), 1 + i % 3) for y in range(1999, 2004) for i, p in enumerate(firms)],
                         columns=["gvkey", "fyear", "at", "exchg"])
    funda["note"] = ["", "checked"] * 30
    funda.to_stata(at("raw/funda.dta"), write_index=False, value_labels={"exchg": {1: "New York", 2: "American", 3: "Nasdaq"}})
    data["raw/funda.dta"] = funda
    # The same firms' codes as numbers.
    names = pd.DataFrame({"gvkey": [int(codes[p]) for p in firms], "name": [f"Firm {i + 1}" for i in range(12)]})
    names.to_csv(at("raw/names.csv"), index=False)
    data["raw/names.csv"] = names
    days = pd.date_range("1995-01-02", periods=4500, freq="B")
    daily = pd.DataFrame([(p, d.date(), round(r.gauss(0, 0.02), 6)) for d in days for p in firms], columns=["permno", "date", "ret"])
    daily.to_csv(at("raw/daily.csv"), index=False)
    data["raw/daily.csv"] = daily
    # A large file whose dates are not written as SQL writes them, and a dataset that cannot be read.
    settled = pd.DataFrame({"firm": [f"F{i % 40:03d}" for i in range(60000)], "settled": [f"{1 + i % 12:02d}/{13 + i % 15}/1999" for i in range(60000)], "amount": range(60000)})
    settled.to_csv(at("raw/settled.csv"), index=False)
    data["raw/settled.csv"] = settled
    write(root, "raw/broken.dta", "not a Stata file")
    returns = crsp[crsp.ret.notna()].copy()
    returns["sic"] = returns["sic"].astype("float64")
    returns.to_stata(at("clean/returns.dta"), write_index=False, convert_dates={"date": "td"})
    data["clean/returns.dta"] = returns
    panel = returns.merge(link[["gvkey", "lpermno"]], left_on="permno", right_on="lpermno").drop(columns="lpermno")
    panel["fyear"] = panel.date.dt.year
    panel = panel.merge(funda[["gvkey", "fyear", "at"]], on=["gvkey", "fyear"])
    panel = panel[panel.sic != 6020]
    panel.to_parquet(at("clean/panel.parquet"), index=False)
    data["clean/panel.parquet"] = panel
    sample = panel[panel.fyear >= 2001][["permno", "date", "ret"]]
    sample.to_csv(at("out/sample.csv"), index=False)
    data["out/sample.csv"] = sample

    write(root, "code/01_clean.do", "* monthly returns\nimport delimited \"raw/crsp.csv\", clear\ndrop if missing(ret)\ncompress\nsave \"clean/returns.dta\", replace\n")
    write(root, "code/02_panel.py", "import pandas as pd\n\nreturns = pd.read_stata(\"clean/returns.dta\")\nlink = pd.read_stata(\"raw/link.dta\")\n"
          "funda = pd.read_stata(\"raw/funda.dta\")\npanel = returns.merge(link, left_on=\"permno\", right_on=\"lpermno\")\n"
          "panel[\"fyear\"] = panel.date.dt.year\npanel = panel.merge(funda, on=[\"gvkey\", \"fyear\"])\n"
          "# banks are left out\npanel = panel[panel.sic != 6020]\npanel.to_parquet(\"clean/panel.parquet\")\n")
    write(root, "code/03_sample.py", "import pandas as pd\n\npanel = pd.read_parquet(\"clean/panel.parquet\")\n"
          "panel[panel.fyear >= 2001].to_csv(\"out/sample.csv\", index=False)\n")
    return data


def open_file(app, path):
    app.js(f"window.dispatchEvent(new CustomEvent('frds:open-file', {{detail: {{path: {json.dumps(path)}}}}}))")
    name = os.path.basename(path)
    return app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === {json.dumps(name)} && {GRID}", 30)


def items(app):
    """The words of the menu that is open."""
    return app.js("[...document.querySelectorAll('.context-menu .menu-row')].map(r => (r.querySelector('.menu-label') || r).innerText.trim().replace(/\\s+/g, ' '))")


def close_menu(app):
    app.press("Escape", "Escape", 27)
    if not app.wait("!document.querySelector('.context-menu')", 2):
        app.js("document.body.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true})); document.body.dispatchEvent(new MouseEvent('mousedown', {bubbles: true}))")
        app.wait("!document.querySelector('.context-menu')", 2)


def right_click(app, x, row):
    """The menu of the grid's cell in that row, `x` from the grid's edge."""
    # A row not read yet has no values to offer.
    app.wait(f"[...(document.querySelectorAll('{BODY} canvas table tbody tr')[{row}]?.querySelectorAll('td') || [])].some(d => d.textContent)", 10)
    left, top = app.js(f"(() => {{ const r = document.querySelector('{BODY} .grid-wrap').getBoundingClientRect(); return [r.left, r.top]; }})()")
    app.mouse(left + x, top + 28 + 24 * row + 12, button="right")
    app.wait("!!document.querySelector('.context-menu')", 3)
    return items(app)


def cell_menu(app, column, row, words=" where {} is "):
    """Opens the menu of a cell by its column's name, looking along the row for it."""
    wide = app.js(f"document.querySelector('{BODY} .grid-wrap').clientWidth")
    for x in range(70, int(wide), 30):
        said = right_click(app, x, row)
        if any(words.format(column) in s for s in said):
            return said
        close_menu(app)
    return []


def choose(app, words):
    return app.js(f"""(() => {{ const r = [...document.querySelectorAll('.context-menu .menu-row')].find(r => r.innerText.replace(/\\s+/g, ' ').includes({json.dumps(words)}));
        if (!r) return false; r.click(); return true; }})()""")


def box(app):
    return app.js(f"{BOX}.value")


def shown(app, n, of, timeout=20):
    """Whether the dataset says it shows `n` of its rows."""
    return app.wait(f"document.querySelector('{BODY} .data-title')?.innerText.includes('{n:,} of {of:,} rows')", timeout)


def press_when_there(app, sel, says):
    """Presses `sel` the moment it is drawn, however fast the work it stops, and keeps the words of `says` as they then were."""
    app.js(f"""(() => {{ window.__said = null; const o = new MutationObserver(() => {{
        const b = document.querySelector({json.dumps(sel)}); if (!b) return;
        o.disconnect(); window.__said = document.querySelector({json.dumps(says)}).innerText.replace(/\\s+/g, ' '); b.click(); }});
        o.observe(document.body, {{childList: true, subtree: true}}); }})()""")


def pressed(app):
    app.wait("window.__said !== null", 20)
    time.sleep(1)
    return app.js("window.__said") or ""


def waiting(app, root, frames, shot):
    """What is said before and while something reads much, and that it can be stopped."""
    c = app.check
    stop = f"{BODY} .sort-status button"
    open_file(app, os.path.join(root, "raw", "daily.csv"))
    n = len(frames["raw/daily.csv"])
    cell_menu(app, "permno", 0)
    notes = "[...document.querySelectorAll('.context-menu .menu-shortcut')].map(s => s.innerText)"
    said = app.js(notes)
    c("a large file's menu says how much a filter reads", sum(s.startswith("reads 1.") for s in said) == 2, said)
    shot(app, "cell-menu-large-light")
    press_when_there(app, stop, f"{BODY} .sort-status")
    choose(app, "Only rows where permno is")
    said = pressed(app)
    c("and so does the filter while it runs", "Filtering… This reads the whole file, 1." in said, said)
    c("stopped, the filter box is as it was, as the rows are", box(app) == "" and " of " not in app.text(f"{BODY} .data-title"), [box(app), app.text(f"{BODY} .data-title")])
    press_when_there(app, stop, f"{BODY} .sort-status")
    type_filter(app, "permno = 10101")
    pressed(app)
    buttons = f"[...document.querySelectorAll('{BODY} .filter-bar button')].map(b => b.innerText)"
    c("words typed are kept when it is stopped, and can be cleared", box(app) == "permno = 10101" and "Clear" in app.js(buttons), [box(app), app.js(buttons)])
    clear(app)
    c("which puts the box back", "Clear" not in app.js(buttons), app.js(buttons))
    open_file(app, os.path.join(root, "raw", "crsp.csv"))
    c("a small file's menu says nothing of it", cell_menu(app, "permno", 0) and not any("reads" in s for s in app.js(notes)))
    close_menu(app)

    press_when_there(app, f"{BODY} [data-follow-stop]", f"{BODY} .follow-bar")
    app.js("window.dispatchEvent(new CustomEvent('frds:follow', {detail: {column: 'permno', value: '10105', numeric: true}}))")
    said = pressed(app)
    c("Follow says how much of its reading is done", re.search(r"Looking… \d of 4 done, [\d.]+ KB in all Stop", said), said)
    bar = lambda: app.text(f"{BODY} .follow-bar")
    c("stopped, it says what is left, and offers it", re.search(r"[2-5] datasets not read, [\d.]+ [KM]B", bar()) and "Look in all" in bar(), bar())
    c("and so does each dataset not read", app.js(f"[...{FOLLOW}.querySelectorAll('[data-follow-look]')].length") >= 3)
    shot(app, "follow-stopped-light")
    app.js(f"{FOLLOW}.querySelector('[data-follow-look-all]').click()")
    # Another tab in front: reading goes on.
    open_file(app, os.path.join(root, "raw", "names.csv"))
    time.sleep(3)
    app.js("[...document.querySelectorAll('.tab')].find(t => t.innerText.includes('Follow')).click()")
    app.wait(f"!!{FOLLOW}", 5)
    c("looking in all goes on behind another tab", "of the 5 datasets read" in bar(), bar())
    shot(app, "follow-again-light")
    app.js("window.dispatchEvent(new CustomEvent('frds:follow', {detail: {column: 'permno', value: '10106', numeric: true}}))")
    looked(app)
    app.js("window.dispatchEvent(new CustomEvent('frds:follow', {detail: {column: 'permno', value: '10105', numeric: true}}))")
    app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Follow permno 10105'", 5)
    c("a value followed before is there again without reading", "of the 5 datasets read" in bar(), bar())
    c("no label is cut off while waiting", cut_off(app, f"{BODY} .follow-view") == [], cut_off(app, f"{BODY} .follow-view"))


def clear(app):
    app.click(f"{BODY} .filter-bar button", "Clear")
    app.wait(f"{BOX}.value === '' && !/ of [\\d,]+ rows/.test(document.querySelector('{BODY} .data-title').innerText)", 15)


def type_filter(app, text):
    app.type(f"{BODY} .filter-bar input", text)
    app.js(f"document.querySelector('{BODY} .filter-bar button[type=submit]').click()")


def grid_rows(app):
    """The rows the grid shows, as it tells a screen reader."""
    time.sleep(0.6)
    return app.js(f"[...document.querySelectorAll('{BODY} canvas table tbody tr')].map(r => [...r.querySelectorAll('td')].map(d => d.innerText || d.textContent))")


def stats_of(app):
    return app.js(f"document.querySelector('{BODY} .schema [data-stats-of]')?.dataset.statsOf")


def column_card(name):
    return f"[...document.querySelectorAll('{BODY} .schema .schema-item')].find(x => x.innerText.split(/\\s/)[0] === {json.dumps(name)})"


def follow_row(root, rel):
    path = os.path.join(root, *rel.split("/"))
    return f"[...document.querySelectorAll('{BODY} [data-follow-path]')].find(x => x.dataset.followPath.toLowerCase() === {json.dumps(path.lower())})"


def looked(app, timeout=30):
    """Until nothing on the Follow page is being read or waits its turn."""
    return app.wait(f"{FOLLOW}?.querySelectorAll('[data-follow-path]').length > 0 && ![...{FOLLOW}.querySelectorAll('[data-follow-path]')].some(x => x.dataset.state === 'looking'"
                    " || (x.dataset.state === 'waiting' && !x.querySelector('[data-follow-look], select')))", timeout)


def expected(frame, column, value, time_column=None):
    """What pandas finds: how many rows, and the first and last date among them."""
    hit = frame[frame[column] == value]
    if not time_column or hit.empty:
        return len(hit), None
    t = hit[time_column]
    say = (lambda x: str(x)[:10])
    return len(hit), f"{time_column} {say(t.min())} to {say(t.max())}" if t.min() != t.max() else f"{time_column} {say(t.min())}"


def cut_off(app, root):
    """Labels in `root` cut short or drawn past the window. Values, and lines quoted from scripts, may be shortened."""
    return app.js(f"""(() => {{
        const out = [];
        for (const e of document.querySelectorAll({json.dumps(root)} + ' *')) {{
          if (e.closest('canvas, svg, .count-value, .use-text, .schema-label, select') || !e.getClientRects().length) continue;
          if (![...e.childNodes].some(n => n.nodeType === 3 && n.data.trim())) continue;
          const s = getComputedStyle(e), r = e.getBoundingClientRect();
          if (s.visibility === 'hidden') continue;
          const short = s.overflowX !== 'visible' && e.clientWidth > 0 && e.scrollWidth > e.clientWidth + 1;
          const range = document.createRange(); range.selectNodeContents(e);
          const t = range.getBoundingClientRect();
          let past = t.right > innerWidth + 1;
          for (let p = e.parentElement; p && !past; p = p.parentElement) {{
            const o = getComputedStyle(p).overflowX;
            if (o === 'hidden' || o === 'clip') past = t.right > p.getBoundingClientRect().right + 1;
          }}
          if (short || past) out.push(e.innerText);
        }}
        return out; }})()""")


def main(exe, scratch):
    # A folder of its own: the one given also holds what other walkthroughs made.
    scratch = os.path.join(os.path.abspath(scratch), "follow")
    shutil.rmtree(scratch, ignore_errors=True)
    root, data = os.path.join(scratch, "firms"), os.path.join(scratch, "data")
    os.makedirs(root)
    os.makedirs(data)
    # Over 1 MB is large here, so that the daily file waits to be asked for.
    with open(os.path.join(data, "settings.json"), "w") as f:
        json.dump({"language": "en", "largeFileMb": 1}, f)
    frames = project(root)
    shots = os.environ.get("FRDS_E2E_SHOTS")
    if shots:
        os.makedirs(shots, exist_ok=True)

    def shot(app, name):
        if shots:
            time.sleep(0.6)
            app.screenshot(os.path.join(shots, name + ".png"))

    passes, failures = 0, []
    for part in (lambda a: filtering(a, root, frames, shot), lambda a: waiting(a, root, frames, shot), lambda a: following(a, root, frames, shot), lambda a: restored(a), lambda a: chinese(a, root, frames, shot)):
        app = App(exe, args=[root], data_dir=data)
        try:
            app.wait("!!document.querySelector('.toolbar')", 60)
            app.wait("/\\d+ files|\\d+ 个文件/.test(document.querySelector('.status-index')?.innerText || '')", 60)
            part(app)
        finally:
            app.close()
            passes += app.passes
            failures += app.failures
    print(f"{passes} passed, {len(failures)} failed")
    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


def filtering(app, root, frames, shot):
    c = app.check
    crsp = frames["raw/crsp.csv"]
    n = len(crsp)
    c("the returns open", open_file(app, os.path.join(root, "raw", "crsp.csv")))
    said = cell_menu(app, "sic", 0)
    c("a cell's menu offers its rows, the others, and to follow it",
      all(x in said for x in ("Only rows where sic is 2834", "Leave out rows where sic is 2834", "Follow sic 2834 through the project")), said)
    shot(app, "cell-menu-light")
    c("no label of the menu is cut off", cut_off(app, ".context-menu") == [], cut_off(app, ".context-menu"))
    choose(app, "Only rows where sic is 2834")
    want = int((crsp.sic == 2834).sum())
    c("only its rows are shown, as many as pandas counts", shown(app, want, n), app.text(f"{BODY} .data-title"))
    c("and the filter box says so", box(app) == "sic = 2834", box(app))
    rows = grid_rows(app)
    c("every row on screen has the value", len(rows) > 5 and all("2834" in r for r in rows), rows[:3])

    # Statistics of the rows shown, and the whole file's again.
    c("the Schema panel describes the rows shown", app.wait(f"document.querySelector('{BODY} [data-stats-of]')?.dataset.statsOf === 'view'"
      f" && document.querySelector('{BODY} .schema-describes')?.innerText.includes('Of the {want:,} rows shown')", 20))
    app.js(f"{column_card('permno')}.click()")
    top = f"[...document.querySelectorAll('{BODY} button[data-count-value]')]"
    counts = f"Object.fromEntries({top}.map(b => [b.dataset.countValue, b.querySelector('.count-n').innerText]))"
    firms = {str(k): str(v) for k, v in crsp[crsp.sic == 2834].permno.value_counts().items()}
    app.wait(f"{top}.length === {len(firms)}", 20)
    c("its common values are those rows'", app.js(counts) == firms, app.js(counts))
    low = f"{column_card('permno')}.querySelector('table.stats')?.innerText || ''"
    c("and so are its smallest and largest", app.wait(f"/10101/.test({low}) && /10112/.test({low})", 20), app.js(low))
    c("no label of the panel is cut off", cut_off(app, f"{BODY} .schema") == [], cut_off(app, f"{BODY} .schema"))
    shot(app, "stats-of-view-light")
    app.js(f"document.querySelector('{BODY} button[data-stats-toggle]').click()")
    every = {str(k): str(v) for k, v in crsp.permno.value_counts().items()}
    c("the whole file is described when asked", app.wait(f"document.querySelector('{BODY} [data-stats-of]').dataset.statsOf === 'file' && {top}.length >= 10", 20)
      and all(every.get(k) == v for k, v in app.js(counts).items()), app.js(counts))
    c("the rows still filtered", shown(app, want, n, 2))
    app.js(f"document.querySelector('{BODY} button[data-stats-toggle]').click()")
    c("and the rows shown again", app.wait(f"document.querySelector('{BODY} [data-stats-of]').dataset.statsOf === 'view' && {top}.length === {len(firms)}", 20))

    # A common value clicked is added to what is there.
    app.js(f"(() => {{ const b = document.querySelector('{BODY} button[data-count-value=\"10103\"]'); b.focus(); b.click(); }})()")
    both = int(((crsp.sic == 2834) & (crsp.permno == 10103)).sum())
    c("a common value clicked filters to it too", shown(app, both, n) and box(app) == "sic = 2834 AND permno = 10103", box(app))
    c("and the keyboard stays in the Schema panel", app.wait("document.activeElement?.matches('.schema button[data-stats-toggle]')", 5), app.js("document.activeElement?.outerHTML.slice(0, 200)"))
    type_filter(app, "permno = 10101 AND date = DATE '1999-01-28'")
    c("one row is spoken of as one", shown(app, 1, n) and app.wait(f"document.querySelector('{BODY} .schema-describes')?.innerText.includes('Of the 1 row shown')", 10), app.text(f"{BODY} .schema-describes"))
    clear(app)
    c("clearing the filter describes the file again", stats_of(app) == "file" and not app.js(f"!!document.querySelector('{BODY} button[data-stats-toggle]')"))

    # Opened near the window's edge, the menu is moved, not squeezed.
    app.js("window.dispatchEvent(new CustomEvent('frds:toggle-schema'))")
    app.wait(f"!document.querySelector('{BODY} .schema')", 5)
    app.js(f"document.querySelector('{BODY} .grid-wrap').style.width = 'auto'")
    cell_menu(app, "permno", 0)
    tall = "Math.max(...[...document.querySelectorAll('.context-menu .menu-row')].map(r => r.offsetHeight))"
    one = app.js(tall)
    close_menu(app)
    app.js(f"document.querySelector('{BODY} .grid-wrap').style.marginLeft = (innerWidth - document.querySelector('{BODY} .grid-wrap').getBoundingClientRect().left - 160) + 'px'")
    time.sleep(0.5)
    said = right_click(app, 100, 0)
    c("a menu near the window's edge keeps each item on one line", any("Leave out rows where permno" in s for s in said) and app.js(tall) == one, [said, one, app.js(tall)])
    shot(app, "cell-menu-edge-light")
    close_menu(app)
    app.js(f"document.querySelector('{BODY} .grid-wrap').removeAttribute('style')")
    app.js("window.dispatchEvent(new CustomEvent('frds:toggle-schema'))")
    app.wait(f"!!document.querySelector('{BODY} .schema')", 5)

    # Leaving a value out keeps the rows where it is missing.
    cell_menu(app, "sic", 0)
    choose(app, "Leave out rows where sic is 2834")
    others = int((crsp.sic.isna() | (crsp.sic != 2834).fillna(True)).sum())
    c("leaving a value out keeps the rows where it is missing", shown(app, others, n) and others == n - want, app.text(f"{BODY} .data-title"))
    clear(app)

    # A missing cell: the third row of the file is a firm with no industry then.
    said = cell_menu(app, "sic", 2)
    c("a missing cell offers its rows and is not followed", "Only rows where sic is missing" in said and not any(s.startswith("Follow") for s in said), said)
    choose(app, "Only rows where sic is missing")
    gone = int(crsp.sic.isna().sum())
    c("and filters to the missing", shown(app, gone, n) and box(app) == "sic IS NULL", box(app))
    clear(app)

    # Added to a filter with OR, which is put in parentheses, and to a sort, which stays.
    type_filter(app, "sic = 6020 OR sic = 3571")
    either = crsp[crsp.sic.isin([6020, 3571])]
    c("a filter typed by hand is applied", shown(app, len(either), n))
    cell_menu(app, "ticker", 0)
    choose(app, "Only rows where ticker is T02")
    c("a value is added to a filter that has OR", shown(app, int((either.ticker == "T02").sum()), n), app.text(f"{BODY} .data-title"))
    c("which is put in parentheses", box(app) == "(sic = 6020 OR sic = 3571) AND ticker = 'T02'", box(app))
    clear(app)

    # Sorted by its header, then filtered.
    left, topy = app.js(f"(() => {{ const r = document.querySelector('{BODY} .grid-wrap').getBoundingClientRect(); return [r.left, r.top]; }})()")
    said = right_click(app, 75, 0)
    close_menu(app)
    c("the first column is permno", any("where permno is" in s for s in said), said)
    for _ in range(2):
        app.mouse(left + 75, topy + 14)
        time.sleep(1)
    app.wait(f"!document.querySelector('{BODY} .sort-status')", 20)
    said = right_click(app, 75, 0)
    c("sorted by it, largest first", any("where permno is 10112" in s for s in said), said)
    close_menu(app)
    cell_menu(app, "sic", 0)
    choose(app, "Only rows where sic is 2834")
    c("a filter by a click", shown(app, want, n))
    rows = grid_rows(app)
    c("keeps the sort", len(rows) > 5 and "10112" in rows[0], rows[:2])
    shot(app, "filter-with-sort-light")
    clear(app)

    # A value with a label shows it, and is found by its code.
    funda = frames["raw/funda.dta"]
    open_file(app, os.path.join(root, "raw", "funda.dta"))
    said = cell_menu(app, "exchg", 0)
    c("a labelled value is offered by its label", "Only rows where exchg is New York" in said, said)
    choose(app, "Only rows where exchg is New York")
    c("and filtered by its code", shown(app, int((funda.exchg == 1).sum()), len(funda)) and box(app) == "exchg = 1", box(app))
    clear(app)
    said = cell_menu(app, "note", 0)
    c("empty text offers its rows and is not followed", "Only rows where note is (empty)" in said and not any(s.startswith("Follow") for s in said), said)
    close_menu(app)

    # A large CSV file is shown as it is written: a date written another way than SQL's is not offered, since no condition would find it.
    open_file(app, os.path.join(root, "raw", "settled.csv"))
    said = right_click(app, 75, 0)
    c("a large file's text offers its rows", "Only rows where firm is F000" in said, said)
    close_menu(app)
    wide = app.js(f"document.querySelector('{BODY} .grid-wrap').clientWidth")
    menus = []
    for x in range(70, min(int(wide), 420), 30):
        menus += [m for m in [right_click(app, x, 0)] if m]  # none past the last column
        close_menu(app)
    others = [m for m in menus if not any("where firm is" in s or "where amount is" in s for s in m)]
    c("and its dates, written 01/13/1999, only Copy", bool(others) and all("Copy" in " ".join(m) and not any("settled is" in s or s.startswith("Follow") for s in m) for m in others)
      and any("where amount is" in s for m in menus for s in m), menus)

    # Query results use the same grid, without a filter box.
    open_file(app, os.path.join(root, "raw", "crsp.csv"))
    app.js("document.querySelector('.activity-item[aria-label=Query]').click()")
    query = f"document.querySelector('{BODY} .query-view')"
    app.wait(f"/crsp\\.csv/.test({query}?.querySelector('textarea').value || '')", 15)
    app.js(f"{query}.querySelector('button.primary').click()")
    app.wait(f"!!{query}.querySelector('canvas')", 30)
    time.sleep(1)
    rows = grid_rows(app)
    c("the query's rows are read", bool(rows) and "2834" in rows[0], rows[:1])
    said = right_click(app, 80, 0)
    c("a query's results offer Copy, and neither filter nor Follow", "Copy" in " ".join(said) and not any(s.startswith(("Only rows", "Leave out", "Follow")) for s in said), said)
    close_menu(app)


def following(app, root, frames, shot):
    c = app.check
    open_file(app, os.path.join(root, "raw", "crsp.csv"))
    # The dropped firm's rows are brought up first.
    type_filter(app, f"permno = {DROPPED}")
    shown(app, 36, len(frames["raw/crsp.csv"]))
    cell_menu(app, "permno", 0)
    choose(app, f"Follow permno {DROPPED} through the project")
    c("Follow opens in a tab of its own", app.wait(f"!!{FOLLOW} && document.querySelector('.tab.active .tab-title')?.innerText === 'Follow permno {DROPPED}'", 15), active_tab(app))
    c("and looks in the project's datasets", looked(app))
    boxes = f"[{FOLLOW}.querySelector('[data-follow-column]').value, {FOLLOW}.querySelector('[data-follow-value]').value]"
    c("the column and the value are in its boxes", app.js(boxes) == ["permno", str(DROPPED)])
    state = lambda rel: app.js(f"(() => {{ const e = {follow_row(root, rel)}; return e ? [e.dataset.state, e.dataset.rows ?? null, e.querySelector('.follow-dates').innerText] : null; }})()")

    def as_pandas(rel, column, value, when):
        rows, dates = expected(frames[rel], column, value, when)
        got = state(rel)
        return c(f"{rel}: {rows} rows with {column} {value}, as pandas counts{', ' + dates if dates else ''}",
                 got == ["found" if rows else "none", str(rows), dates or ""], got)

    for rel in ("raw/crsp.csv", "clean/returns.dta", "clean/panel.parquet", "out/sample.csv"):
        as_pandas(rel, "permno", DROPPED, "date")
    order = app.js(f"[...{FOLLOW}.querySelectorAll('[data-follow-path]')].map(x => x.dataset.followPath.replace(/\\\\/g, '/').split('/').slice(-2).join('/'))")
    made = [x for x in order if x in ("raw/crsp.csv", "clean/returns.dta", "clean/panel.parquet", "out/sample.csv")]
    c("inputs come before what is made from them", made == ["raw/crsp.csv", "clean/returns.dta", "clean/panel.parquet", "out/sample.csv"], order)

    c("a large dataset waits to be asked for", state("raw/daily.csv")[0] == "waiting" and app.js(f"!!{follow_row(root, 'raw/daily.csv')}.querySelector('[data-follow-look]')"))
    c("and how much looking in all would read is said", app.wait(f"/1 large dataset not read, [\\d.]+ [KM]B/.test({FOLLOW}.querySelector('.follow-large')?.innerText || '')", 5))
    shot(app, "follow-light")
    app.js(f"{FOLLOW}.querySelector('[data-follow-look-all]').click()")
    looked(app)
    as_pandas("raw/daily.csv", "permno", DROPPED, "date")

    # A dataset that could not be read may have the column: it is not among those without it.
    c("a dataset whose columns are not known is said to be so", app.js(f"[...{FOLLOW}.querySelectorAll('[data-follow-unknown] [data-follow-path]')].map(x => x.dataset.followPath.split(/[\\\\/]/).pop())") == ["broken.dta"]
      and "the columns of 1 are not known" in app.text(f"{BODY} [data-follow-have]"), app.text(f"{BODY} [data-follow-have]"))
    c("and waits to be asked for", state("raw/broken.dta")[0] == "waiting" and app.js(f"!!{follow_row(root, 'raw/broken.dta')}.querySelector('[data-follow-look]')"))

    note = f"{follow_row(root, 'clean/panel.parquet')}.querySelector('[data-follow-missing]')"
    said = app.js(f"{note}?.innerText") or ""
    c("where it goes missing is said, and what made the dataset", "Not here, though" in said and "returns.dta has it" in said and "Made by 02_panel.py, line 11" in said, said)
    c("once, not again in what is made from that", app.js(f"{FOLLOW}.querySelectorAll('[data-follow-missing]').length") == 1)
    c("no label is cut off", cut_off(app, f"{BODY} .follow-view") == [], cut_off(app, f"{BODY} .follow-view"))

    # Another name for the column, chosen.
    app.js(f"{FOLLOW}.querySelector('[data-follow-without]').click()")
    pick = f"{follow_row(root, 'raw/link.dta')}?.querySelector('select[data-follow-choose]')"
    c("datasets without the column are listed when unfolded", app.wait(f"!!{pick}", 5))
    app.js(f"(() => {{ const s = {pick}; s.focus(); }})()")
    app.wait(f"[...{pick}.options].some(o => o.value === 'lpermno')", 5)
    app.js(f"(() => {{ const s = {pick}; s.value = 'lpermno'; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
    looked(app)
    as_pandas("raw/link.dta", "lpermno", DROPPED, "linkdt")
    shot(app, "follow-all-light")
    app.emulate_dark(True)
    shot(app, "follow-all-dark")
    app.emulate_dark(False)

    # The script, at the line that writes the dataset.
    app.js(f"{note}.querySelector('button').click()")
    c("the script opens", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === '02_panel.py'", 15))
    c("at the line that writes it", app.wait(f"[...document.querySelectorAll('{BODY} .focus, {BODY} .focused, {BODY} .focus-line, {BODY} .line-focus')].some(x => x.dataset.line === '11' && x.innerText.includes('to_parquet'))", 10),
      app.js(f"[...document.querySelectorAll('{BODY} *')].filter(x => x.innerText?.includes('to_parquet')).map(x => x.className).slice(-3)"))
    menu(app, "back")
    c("Back returns to Follow", app.wait(f"!!{FOLLOW}", 10))
    c("with what it found", looked(app) and state("clean/returns.dta")[0] == "found")

    # A dataset opened at the rows found.
    app.js(f"{follow_row(root, 'clean/returns.dta')}.querySelector('button').click()")
    c("a dataset opens", app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === 'returns.dta' && {GRID}", 20))
    c("filtered to the rows found", shown(app, 36, len(frames["clean/returns.dta"])) and box(app) == f"permno = {DROPPED}", box(app))
    app.js(f"[...document.querySelectorAll('.tab')].find(t => t.innerText.includes('Follow')).click()")
    app.wait(f"!!{FOLLOW}", 10)

    # Another value, in the same tab; Back and Forward go between them.
    ask = lambda column, value: (app.type(f"{BODY} [data-follow-column]", column), app.type(f"{BODY} [data-follow-value]", value),
                                 app.js(f"{FOLLOW}.querySelector('form button[type=submit]').click()"))
    ask("permno", "10103")
    c("another value is followed in the same tab", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Follow permno 10103'", 10)
      and sum(t.startswith("Follow") for t in tab_titles(app)) == 1, tab_titles(app))
    looked(app)
    for rel in ("raw/crsp.csv", "clean/panel.parquet", "out/sample.csv"):
        as_pandas(rel, "permno", 10103, "date")
    c("which goes missing nowhere", app.js(f"{FOLLOW}.querySelectorAll('[data-follow-missing]').length") == 0)
    menu(app, "back")
    c("Back returns to the value before", app.wait(f"document.querySelector('.tab.active .tab-title')?.innerText === 'Follow permno {DROPPED}'", 10) and looked(app)
      and state("clean/panel.parquet")[0] == "none" and app.js(boxes) == ["permno", str(DROPPED)], app.js(boxes))
    menu(app, "forward")
    c("and Forward to the one after", app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Follow permno 10103'", 10) and looked(app)
      and state("clean/panel.parquet")[0] == "found")

    # A code kept as text with leading zeros, and as a number.
    open_file(app, os.path.join(root, "raw", "funda.dta"))
    said = cell_menu(app, "gvkey", 0)
    c("a code's leading zeros are kept", "Follow gvkey 001004 through the project" in said, said)
    choose(app, "Follow gvkey 001004 through the project")
    app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Follow gvkey 001004'", 10)
    looked(app)
    as_pandas("raw/funda.dta", "gvkey", "001004", "fyear")
    as_pandas("raw/link.dta", "gvkey", "001004", "linkdt")
    as_pandas("clean/panel.parquet", "gvkey", "001004", "date")
    c("and it is found where the code is a number", state("raw/names.csv") == ["found", "1", ""], state("raw/names.csv"))
    # A day kept as a time in one file and as a day in others.
    day = "2001-06-28"
    app.js(f"window.dispatchEvent(new CustomEvent('frds:follow', {{detail: {{column: 'date', value: '{day} 00:00:00', numeric: false}}}}))")
    app.wait(f"{FOLLOW}?.querySelector('[data-follow-value]').value === '{day} 00:00:00'", 10)
    looked(app)
    for rel in ("raw/crsp.csv", "clean/returns.dta", "clean/panel.parquet", "out/sample.csv"):
        n = int((frames[rel].date == pd.Timestamp(day)).sum())
        c(f"{rel}: the day is found whether kept as a day or a time", n > 0 and (state(rel) or [])[:2] == ["found", str(n)], state(rel))
    c("and goes missing nowhere", app.js(f"{FOLLOW}.querySelectorAll('[data-follow-missing]').length") == 0)
    menu(app, "back")
    app.wait("document.querySelector('.tab.active .tab-title')?.innerText === 'Follow gvkey 001004'", 10)
    looked(app)
    time.sleep(1.5)  # the tabs are kept a moment after they change


def restored(app):
    c = app.check
    c("the Follow tab comes back with the project", app.wait("[...document.querySelectorAll('.tab .tab-title')].some(t => t.innerText === 'Follow gvkey 001004')", 20), tab_titles(app))
    app.js("[...document.querySelectorAll('.tab')].find(t => t.innerText.includes('Follow')).click()")
    app.wait(f"!!{FOLLOW}", 10)
    time.sleep(1.5)
    c("and reads nothing until asked", app.js(f"{FOLLOW}.querySelectorAll('[data-follow-path]').length") == 0 and "Nothing has been read yet" in app.js(f"{FOLLOW}.innerText"))
    app.js(f"{FOLLOW}.querySelector('form button[type=submit]').click()")
    c("then looks", looked(app) and app.js(f"{FOLLOW}.querySelectorAll('[data-state=found]').length") == 4, app.js(f"{FOLLOW}.innerText"))
    invoke(app, "set_settings", {"settings": {**invoke(app, "get_settings"), "language": "zh-CN"}})
    time.sleep(1)


def chinese(app, root, frames, shot):
    c = app.check
    crsp = frames["raw/crsp.csv"]
    c("in Chinese", app.wait("document.documentElement.lang === 'zh-CN'", 20))
    open_file(app, os.path.join(root, "raw", "crsp.csv"))
    said = cell_menu(app, "sic", 0, "仅保留 {} 为 ")
    c("the cell's menu is in Chinese", all(x in said for x in ("仅保留 sic 为 2834 的行", "排除 sic 为 2834 的行", "在项目中追踪 sic 2834")), said)
    c("and none of it is cut off", cut_off(app, ".context-menu") == [], cut_off(app, ".context-menu"))
    shot(app, "cell-menu-zh")
    choose(app, "仅保留 sic 为 2834 的行")
    want = int((crsp.sic == 2834).sum())
    app.wait(f"document.querySelector('{BODY} [data-stats-of]')?.dataset.statsOf === 'view' && document.querySelector('{BODY} .schema-describes').innerText.includes('{want}')", 20)
    app.js(f"{column_card('permno')}.click()")
    c("the Schema panel describes the rows shown", app.wait(f"document.querySelectorAll('{BODY} button[data-count-value]').length === 5", 20))
    c("and none of its labels is cut off", cut_off(app, f"{BODY} .schema") == [], cut_off(app, f"{BODY} .schema"))
    shot(app, "stats-zh")
    app.emulate_dark(True)
    shot(app, "stats-zh-dark")
    app.js(f"window.dispatchEvent(new CustomEvent('frds:follow', {{detail: {{column: 'permno', value: '{DROPPED}', numeric: true}}}}))")
    app.wait(f"!!{FOLLOW}", 10)
    c("Follow looks", looked(app) and app.js(f"{follow_row(root, 'clean/panel.parquet')}.dataset.state") == "none")
    app.js(f"{FOLLOW}.querySelector('[data-follow-without]').click()")
    time.sleep(0.5)
    said = app.js(f"{FOLLOW}.querySelector('[data-follow-missing]')?.innerText") or ""
    c("and says where it goes missing", "此处没有，但" in said and "02_panel.py 第 11 行" in said, said)
    c("none of the page's labels is cut off", cut_off(app, f"{BODY} .follow-view") == [], cut_off(app, f"{BODY} .follow-view"))
    shot(app, "follow-zh-dark")
    app.emulate_dark(False)
    menu(app, "split-right")
    time.sleep(1)
    c("nor in a narrow pane", cut_off(app, ".follow-view") == [], cut_off(app, ".follow-view"))
    shot(app, "follow-zh-narrow")


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
