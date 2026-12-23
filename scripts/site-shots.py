"""Take frds's screenshots for frds.io from the made-up demo project.

    python scripts/site-demo.py <demo-folder> [--papers-from <a frds library's papers.sqlite>]
    python -X utf8 scripts/site-shots.py <frds.exe, a debug build> <demo-folder> <scratch-folder> [lite|pro]

With `health`, only the project's health in the whole window. With `follow`, only a firm followed through the datasets. With `changes`, an agent's session as Changes shows it (and a short recording of it); the agent changes a copy of
the demo made beside it. With `tasks`, the task pages' (the Stata, SAS, SPSS, Parquet and large CSV
viewers, a Stata project's graph and SQL, and the project's lineage); the demo
folder is then the one holding scripts/site-task-demo.py's projects and
site-demo.py's, as momentum-leverage. With `lite`, only frds Lite's (Query, project health, the replication
manifest, Data in the margin, the Timeline and a Word document), which need no papers in the demo; with `pro`,
only frds Pro's; with neither, both.


The demo folder's path shows in some views, so give it a neutral one (on
Windows, C:/Users/Public/frds-demo/momentum-leverage).

The app is driven as the end-to-end checks drive it (e2e/driver.py), with a
licence key made for the run (a debug build takes a test key). Each view is
taken at 1280 by 800, twice the pixels, in the light and the dark theme, and
written to website/img/<name>-<theme>-<1280|2560>.webp. Those that show data
(`SIMULATED`) carry a watermark in their pixels saying it is simulated.

Needs Pillow and websocket-client.
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import time

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e2e"))
from driver import App  # noqa: E402
from shell_test import invoke, tree_click  # noqa: E402
from compare_test import choose, expand, right_click  # noqa: E402

IMG = os.path.join(HERE, "..", "website", "img")
BODY = "document.querySelector('.tab-body:not([hidden])')"
READY = "/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')"


def licence(scratch):
    keys = os.path.join(scratch, "shots-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "shots.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    return public, node("issue", pem, "--name", "Demo", "--id", "DEMO-1")


WATERMARK = "Simulated data"
# The screenshots that show data (rows, values, statistics), by name: each says in its pixels that the data is
# simulated. Those showing only files, code and how they connect do not.
SIMULATED = ("dataset", "follow", "query", "margin", "pro-check", "pro-databases", "pro-databases-browse",
             "task-csv", "task-parquet", "task-sas", "task-spss", "task-stata", "task-sql")


def stamp(im):
    """The picture with a watermark saying its data is simulated, in its pixels so it goes wherever the picture
    does: the words large and faint across its middle, and plainly in a corner. For the screenshots that show data (`SIMULATED`)."""
    from PIL import ImageDraw, ImageFont

    def font(size):
        for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
        return ImageFont.load_default(size)

    im = im.convert("RGB")
    w, h = im.size
    dark = sum(im.resize((8, 8)).convert("L").getdata()) / 64 < 110
    ink = (255, 255, 255) if dark else (16, 24, 40)
    # Across the middle, on a slant.
    f = font(max(18, w // 11))
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    words = Image.new("RGBA", (w, w // 5), (0, 0, 0, 0))
    d = ImageDraw.Draw(words)
    box = d.textbbox((0, 0), WATERMARK.upper(), font=f)
    d.text(((w - (box[2] - box[0])) / 2 - box[0], (words.height - (box[3] - box[1])) / 2 - box[1]), WATERMARK.upper(), font=f, fill=ink + (30 if dark else 24,))
    words = words.rotate(18, resample=Image.BICUBIC, expand=True)
    layer.alpha_composite(words, ((w - words.width) // 2, (h - words.height) // 2))
    # And plainly, in the corner.
    f = font(max(11, w // 85))
    d = ImageDraw.Draw(layer)
    box = d.textbbox((0, 0), WATERMARK, font=f)
    tw, th, pad, edge = box[2] - box[0], box[3] - box[1], max(5, w // 190), max(8, w // 110)
    x1, y1 = w - edge, h - edge - max(0, h // 26)
    x0, y0 = x1 - tw - 2 * pad, y1 - th - 2 * pad
    d.rounded_rectangle((x0, y0, x1, y1), radius=(y1 - y0) // 2, fill=ink + (215,))
    d.text((x0 + pad - box[0], y0 + pad - box[1]), WATERMARK, font=f, fill=((16, 24, 40) if dark else (255, 255, 255)) + (255,))
    return Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")


def shoot(app, name, theme):
    """The window as it is now, at twice the pixels and as is."""
    time.sleep(0.8)
    data = app.cdp("Page.captureScreenshot", {"format": "png"})["result"]["data"]
    import base64

    big = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    mark = stamp if name in SIMULATED else (lambda im: im)
    mark(big).save(os.path.join(IMG, f"{name}-{theme}-2560.webp"), quality=86, method=6)
    mark(big.resize((1280, 800), Image.LANCZOS)).save(os.path.join(IMG, f"{name}-{theme}-1280.webp"), quality=88, method=6)
    print(f"  {name}-{theme}")


def crop(app, selector, name, theme):
    """One element, as is, at twice the pixels: a close-up."""
    time.sleep(0.8)
    r = app.js(f"(() => {{ const r = document.querySelector({json.dumps(selector)}).getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; }})()")
    clip = {"x": r[0], "y": r[1], "width": r[2], "height": r[3], "scale": 1}
    data = app.cdp("Page.captureScreenshot", {"format": "png", "clip": clip, "captureBeyondViewport": True})["result"]["data"]
    import base64

    im = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    # The plain background below the last thing in it is left off.
    from PIL import ImageChops

    # (Borders along the left and the bottom are not content.)
    body = im.crop((6, 0, im.width, im.height - 6))
    bg = Image.new("RGB", body.size, im.getpixel((im.width // 2, im.height - 20)))
    box = ImageChops.difference(body, bg).point(lambda v: 255 if v > 12 else 0).getbbox()
    if box:
        im = im.crop((0, 0, im.width, min(im.height, box[3] + 16)))
    im.save(os.path.join(IMG, f"{name}-{theme}-2x.webp"), quality=88, method=6)
    print(f"  {name}-{theme} (close-up)")


def menu(app, item):
    app.js(f"window.__TAURI_INTERNALS__.invoke('plugin:event|emit', {{event: 'menu', payload: {json.dumps(item)}}})")


QUERY = """-- Is firm_id x fyear unique, before the merge?
SELECT firm_id, fyear, count(*) AS rows
FROM 'data/raw/firm_financials.dta'
GROUP BY ALL
HAVING count(*) > 1
ORDER BY firm_id, fyear;"""


def lite(app, theme):
    """Search, a script, a paper's LaTeX, Query on a Stata file, the project's health, the replication manifest,
    Data in the margin, the Timeline, a Word document."""
    # Search: a word across the project, then a variable's name with the results grouped by kind.
    for word, name in [("leverage", "search"), ("firm_id", "search-kind")]:
        app.type(".toolbar-search", word)
        app.key(".toolbar-search", "Enter")
        app.wait(f"{BODY}?.querySelectorAll('.hit').length >= 2", 30)
        if name == "search-kind":
            app.js(f"(s => {{ if (s) {{ s.value = 'kind'; s.dispatchEvent(new Event('change', {{bubbles: true}})); }} }})([...{BODY}.querySelectorAll('select')].find(s => [...s.options].some(o => o.value === 'kind')))")
        app.js(f"{BODY}.querySelector('.search.big')?.blur()")
        shoot(app, name, theme)
        close_tabs(app)

    # A script, with what it reads, writes, defines and sets; a paper's LaTeX, with what it includes.
    for folder, file, name in [("code", "02_build_panel.py", "script"), ("paper", "main.tex", "latex")]:
        expand(app, folder)
        app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('{file}'))", 10)
        tree_click(app, file, double=True)
        app.wait(f"!!{BODY}?.querySelector('.cm-content, .code-view, pre')", 30)
        time.sleep(1.5)
        shoot(app, name, theme)
        close_tabs(app)

    menu(app, "open-query")
    ta = f"{BODY}.querySelector('.query-editor textarea')"
    app.wait(f"!!{ta}", 20)
    app.js(f"""(() => {{ const ta = {ta};
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(ta, {json.dumps(QUERY)});
      ta.dispatchEvent(new Event('input', {{bubbles: true}})); }})()""")
    app.js(f"{BODY}.querySelector('.query-actions button.primary').click()")
    app.wait(f"/\\d+ rows/.test({BODY}.querySelector('.query-view')?.innerText || '') && !!{BODY}.querySelector('canvas')", 60)
    shoot(app, "query", theme)
    close_tabs(app)

    menu(app, "open-lineage")
    side = f"{BODY}.querySelector('.lineage-side')"
    app.wait(f"[...({side}?.querySelectorAll('.panel-title') || [])].some(t => t.textContent === 'May be out of date')", 60)
    # Tall enough for every section of the panel.
    app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 1200, "deviceScaleFactor": 2, "mobile": False})
    crop(app, ".tab-body:not([hidden]) .lineage-side", "health", theme)
    app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 2, "mobile": False})
    app.js(f"{side}.querySelector('.manifest-open').click()")
    app.wait(f"!!{BODY}.querySelector('.manifest-prose h2')", 30)
    shoot(app, "manifest", theme)
    close_tabs(app)

    # Data in the margin: the cleaning script, the new column's statistics opened.
    expand(app, "code")
    app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('01_clean_financials.do'))", 10)
    tree_click(app, "01_clean_financials.do", double=True)
    chip = f"[...({BODY}?.querySelectorAll('.margin-chip.column') || [])].find(c => /book_leverage/.test(c.innerText))"
    app.wait(f"!!{chip}?.querySelector('.margin-spread') && !!{BODY}.querySelector('.margin-chip.dataset')", 60)
    app.js(f"{chip}.click()")
    app.wait("!!document.querySelector('.margin-card .margin-spread-wide')", 10)
    shoot(app, "margin", theme)
    app.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
    close_tabs(app)

    # Timeline: Table 3 picked, with what it is made from and when each changed.
    menu(app, "open-timeline")
    app.wait(f"{BODY}?.querySelectorAll('.timeline-dot').length > 10", 30)
    app.js(f"[...{BODY}.querySelectorAll('.timeline-row')].find(r => /table3\\.tex/.test(r.innerText)).click()")
    app.wait(f"/Made by/.test({BODY}.querySelector('.timeline-detail')?.innerText || '')", 10)
    shoot(app, "timeline", theme)
    close_tabs(app)

    expand(app, "paper")
    app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('referee_response.docx'))", 10)
    tree_click(app, "referee_response.docx", double=True)
    app.wait(f"!!{BODY}.querySelector('.fx-docx-page > div')?.shadowRoot?.querySelector('section.docx table')", 30)
    shoot(app, "word", theme)
    close_tabs(app)


def close_tabs(app):
    app.js("[...document.querySelectorAll('.tab .tab-close')].forEach(b => b.click())")
    time.sleep(0.5)


def health(app, theme):
    """The project's health in the whole window: the Lineage view with its panel listing what needs a look."""
    menu(app, "open-lineage")
    side = f"{BODY}.querySelector('.lineage-side')"
    app.wait(f"[...({side}?.querySelectorAll('.panel-title') || [])].some(t => t.textContent === 'May be out of date')", 60)
    shoot(app, "health", theme)


def follow(app, theme):
    """A firm followed through the project's datasets, lost where the cleaning drops it (`follow_copy`)."""
    app.js(f"window.dispatchEvent(new CustomEvent('frds:follow', {{detail: {{column: 'firm_id', value: '{FOLLOWED}', numeric: true}}}}))")
    rows = f"[...({BODY}?.querySelectorAll('[data-follow-path]') || [])]"
    app.wait(f"{rows}.length > 3 && !{rows}.some(x => x.dataset.state === 'looking' || x.dataset.state === 'waiting')", 60)
    shoot(app, "follow", theme)


FOLLOWED = 12500


def follow_copy(demo):
    """The demo copied to a folder beside it, with one firm (`FOLLOWED`) whose assets are zero, which the demo's
    cleaning script drops: its files as that script would leave them, and as old as they were."""
    import pandas as pd

    root = os.path.join(os.path.dirname(os.path.abspath(demo)), "follow", os.path.basename(demo))
    shutil.rmtree(os.path.dirname(root), ignore_errors=True)
    shutil.copytree(demo, root)

    def change(rel, how):
        path = os.path.join(root, *rel.split("/"))
        was = os.stat(path)
        with pd.read_stata(path, iterator=True) as r:
            labels, df = r.variable_labels(), r.read()
        how(df).to_stata(path, write_index=False, variable_labels=labels, version=118)
        os.utime(path, ns=(was.st_atime_ns, was.st_mtime_ns))

    change("data/raw/firm_financials.dta", lambda d: d.assign(assets=d["assets"].where(d["firm_id"] != FOLLOWED, 0)))
    change("data/clean/financials.dta", lambda d: d[d["firm_id"] != FOLLOWED])
    return root


def run_one(exe, demo, data, theme, take):
    """Only one view of frds Lite's (with `health` or `follow`)."""
    settings = os.path.join(data, "settings.json")
    os.makedirs(data, exist_ok=True)
    s = json.load(open(settings, encoding="utf-8")) if os.path.exists(settings) else {}
    s.update({"language": "en", "theme": theme})
    json.dump(s, open(settings, "w", encoding="utf-8"))
    app = App(exe, args=[demo], data_dir=data)
    try:
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 2, "mobile": False})
        app.wait(READY, 120)
        close_tabs(app)
        take(app, theme)
    finally:
        app.close()


def run_lite(exe, demo, data, theme):
    """frds Lite's shots, with no licence key, so no frds Pro on the toolbar."""
    settings = os.path.join(data, "settings.json")
    os.makedirs(data, exist_ok=True)
    s = json.load(open(settings, encoding="utf-8")) if os.path.exists(settings) else {}
    s.update({"language": "en", "theme": theme})
    json.dump(s, open(settings, "w", encoding="utf-8"))
    app = App(exe, args=[demo], data_dir=data)
    try:
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 2, "mobile": False})
        app.wait(READY, 120)
        close_tabs(app)
        lite(app, theme)
    finally:
        app.close()


def run(exe, demo, data, public, key, theme):
    settings = os.path.join(data, "settings.json")
    os.makedirs(data, exist_ok=True)
    s = json.load(open(settings, encoding="utf-8")) if os.path.exists(settings) else {}
    s.update({"language": "en", "theme": theme})
    json.dump(s, open(settings, "w", encoding="utf-8"))
    app = App(exe, args=[demo], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    try:
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 2, "mobile": False})
        app.wait(READY, 120)
        if not (invoke(app, "licence_status") or {}).get("licence"):
            invoke(app, "set_licence", {"key": key})
            app.js("location.reload()")
            app.wait(READY, 120)
        close_tabs(app)

        # Literature: the folder of papers marked, read, and one paper shown with the PDF beside it;
        # left as it was when the demo has no papers (site-demo.py --papers-from adds them).
        if os.path.isdir(os.path.join(demo, "literature")):
            literature_shots(app, theme)

        # Data check: the annual financials, its page with an issue opened.
        data_check_and_compare(app, theme)
    finally:
        app.close()


def literature_shots(app, theme):
    """Literature: the folder of papers marked and read, each briefed by the model chosen (see
    borrow_model), the library with one paper's brief beside it, and that paper in a tab of its own with
    the data it uses."""
    roles = invoke(app, "pro_literature_papers") or {}
    if not roles.get("folders"):
        right_click(app, "literature")
        choose(app, "Use as literature folder")
    for _ in range(240):
        p = invoke(app, "pro_literature_papers") or {}
        if p.get("papers") and not any(x["pending"] for x in p["papers"]):
            break
        time.sleep(0.5)
    if BRIEFS_FROM:
        # Briefs written already in another frds library, copied in once every paper is in the library.
        for _ in range(240):
            lib = invoke(app, "pro_library") or {}
            if sum(1 for x in lib.get("papers", []) if x.get("copies")) >= len(p.get("papers", [])) > 0 and not lib.get("syncing"):
                break
            time.sleep(0.5)
        take_briefs(BRIEFS_FROM, SHOTS_DATA)
    else:
        # Every paper briefed (by the dark theme's turn they are already).
        invoke(app, "pro_library_briefs", {"on": True})
    for _ in range(3600):
        got = (invoke(app, "pro_library") or {}).get("briefs", {})
        if got.get("total") and got.get("done") == got.get("total") and not got.get("running"):
            break
        time.sleep(1)
    print(f"  briefs: {got.get('done')} of {got.get('total')}")
    app.js("document.querySelector('.activity-item[aria-label=Literature]').click()")
    page = f"{BODY}?.querySelector('.lit')"
    app.wait(f"{page}?.querySelectorAll('.lib-item').length >= 8", 60)
    app.js(f"[...{page}.querySelectorAll('.lib-item')].find(b => /{PAPER}/.test(b.innerText)).click()")
    app.wait(f"/{PAPER}/.test({page}.querySelector('.lib-detail')?.innerText || '') && {page}.querySelectorAll('.lib-detail .lib-sec').length > 2", 30)
    shoot(app, "pro-literature", theme)
    close_tabs(app)

    # The paper in a tab of its own: its PDF, and the line saying the data it uses.
    expand(app, "literature")
    app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('{PAPER_FILE}'))", 10)
    tree_click(app, PAPER_FILE)
    app.wait(f"!!{BODY}?.querySelector('.frds-pdf .textLayer') && !!{BODY}.querySelector('.lit-line')", 60)
    time.sleep(2)
    shoot(app, "pro-literature-paper", theme)
    close_tabs(app)


PAPER = "The maturity premium"
PAPER_FILE = "Chaderina_2022_JFE.pdf"
# A frds library (papers.sqlite) whose briefs of the site's papers are copied in, from
# FRDS_SHOTS_BRIEFS_FROM; none, and the shots' frds writes them with the model it borrows.
BRIEFS_FROM = os.environ.get("FRDS_SHOTS_BRIEFS_FROM")
SHOTS_DATA = None


def take_briefs(source, data):
    """The briefs of the site's papers in another frds library, copied into the shots' library by each PDF's
    file name: the model's words as written there, none written again. That library is only read, and only
    the briefs of the papers in site-papers.json are taken from it."""
    import sqlite3

    with open(os.path.join(HERE, "site-papers.json"), encoding="utf-8") as f:
        names = {p["file"] for p in json.load(f)}
    base = lambda p: p.replace("\\", "/").rsplit("/", 1)[-1]
    src = sqlite3.connect(f"file:{source.replace(os.sep, '/')}?mode=ro", uri=True)
    got = {}
    for path, version, model, at, body in src.execute("SELECT c.path, d.version, d.model, d.at, d.body FROM distilled d JOIN copies c ON c.paper = d.paper"):
        if base(path) in names:
            got[base(path)] = (version, model, at, body)
    src.close()
    file = next(os.path.join(dp, "papers.sqlite") for dp, _, fs in os.walk(data) if "papers.sqlite" in fs)
    mine = sqlite3.connect(file, timeout=30)
    n = 0
    for paper, path in mine.execute("SELECT paper, path FROM copies").fetchall():
        b = got.get(base(path))
        if b:
            mine.execute("INSERT OR REPLACE INTO distilled (paper, version, model, at, body) VALUES (?, ?, ?, ?, ?)", (paper, *b))
            n += 1
    mine.commit()
    mine.close()
    print(f"  briefs copied: {n} of {len(names)}")


def borrow_model(data):
    """The literature model this computer's frds uses, for the briefs: its choice copied into the shots' own
    folder. A subscription's key stays in the system's keychain, where frds put it and the shots' frds reads
    it; a model file on this computer is run by llama.cpp reached through a link to frds's folder of it.
    Nothing is downloaded, and frds's own folders are only read."""
    import sqlite3

    real = os.path.join(os.environ["LOCALAPPDATA"], "io.frds.desktop")
    have = sqlite3.connect(f"file:{real}/literature.sqlite?mode=ro".replace("\\", "/"), uri=True)
    row = have.execute("SELECT v FROM choice WHERE k = 'model'").fetchone()
    if not row:
        raise SystemExit("frds on this computer has no literature model chosen")
    print(f"  briefs by: {json.loads(row[0]).get('kind')} {json.loads(row[0]).get('model', '')}")
    local = os.path.join(data, "local")
    os.makedirs(local, exist_ok=True)
    mine = sqlite3.connect(os.path.join(local, "literature.sqlite"))
    mine.execute("CREATE TABLE IF NOT EXISTS choice (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
    mine.execute("INSERT OR REPLACE INTO choice (k, v) VALUES ('model', ?)", row)
    mine.commit()
    mine.close()
    link = os.path.join(local, "llama")
    if json.loads(row[0]).get("kind") == "local" and not os.path.exists(link):
        subprocess.run(["cmd", "/c", "mklink", "/J", link, os.path.join(real, "llama")], check=True, capture_output=True)



def data_check_and_compare(app, theme):
    """Data check on the annual financials, an issue opened; Compare on the paper and its first draft."""
    for d in ("data", "raw"):
        app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.querySelector('.tree-name')?.textContent === '{d}')", 10)
        expand(app, d)
        time.sleep(0.5)
    app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('firm_financials.dta'))", 10)
    tree_click(app, "firm_financials.dta", double=True)
    tab = f"[...({BODY}?.querySelectorAll('.side-tabs button') || [])].find(b => b.innerText === 'Data check')"
    app.wait(f"!!{tab}", 30)
    app.js(f"{tab}.click()")
    app.wait(f"!!{BODY}.querySelector('.uv-open')", 60)
    app.js(f"{BODY}.querySelector('.uv-open').click()")
    uv = f"{BODY}.querySelector('.uv-page')"
    app.wait(f"!!{uv}?.querySelector('.uv-issue') && !/…/.test({uv}.querySelector('.uv-status')?.innerText || '…')", 90)
    app.js(f"(() => {{ const i = [...{uv}.querySelectorAll('.uv-issue')].find(li => /-99/.test(li.innerText)) || {uv}.querySelector('.uv-issue'); i.querySelector('.uv-issue-head').click(); }})()")
    shoot(app, "pro-check", theme)
    close_tabs(app)

    # Compare: the paper against its first draft.
    expand(app, "paper")
    app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('main.tex'))", 10)
    right_click(app, "main.tex")
    choose(app, "Compare with…")
    app.wait(f"/main_v1\\.tex/.test({BODY}?.innerText || '')", 30)
    app.js(f"[...{BODY}.querySelectorAll('.cmp-item')].find(b => /main_v1/.test(b.innerText)).click()")
    app.wait(f"/changed/.test({BODY}?.querySelector('.cmp-count')?.innerText || '')", 30)
    shoot(app, "pro-compare", theme)


TASK_QUERY = """-- Firms and their median leverage by year, from a Stata file
SELECT fyear, count(*) AS firms, round(median(lev), 3) AS median_leverage
FROM 'data/raw/firm_financials.dta'
WHERE sic <> '6021'
GROUP BY fyear
ORDER BY fyear;"""

GRID = f"!!{BODY}?.querySelector('.grid-wrap canvas') && !!{BODY}?.querySelector('.schema-list')"


def settle(app, theme):
    """A new window at the shots' size and theme, ready."""
    app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 2, "mobile": False})
    app.wait(READY, 180)
    close_tabs(app)


def open_file(app, name):
    app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.querySelector('.tree-name')?.innerText === {json.dumps(name)})", 30)
    tree_click(app, name, double=True)
    app.wait(GRID, 60)
    # The schema panel's statistics, worked out in the background, before the shot.
    app.wait(f"!/…/.test({BODY}.querySelector('.schema-list')?.innerText || '…')", 60)


def file_graph(app, folders, file):
    """A file's lineage, two steps back and on (Steps: 2), alone in the window."""
    for folder in folders:
        app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.querySelector('.tree-name')?.textContent === {json.dumps(folder)})", 30)
        expand(app, folder)
        time.sleep(0.5)
    app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.querySelector('.tree-name')?.innerText === {json.dumps(file)})", 30)
    tree_click(app, file, double=True)
    time.sleep(1.5)
    menu(app, "open-lineage")
    app.wait(f"{BODY}?.querySelectorAll('.react-flow__node').length >= 4", 60)
    app.js(f"[...{BODY}.querySelectorAll('.lineage-steps button')].find(b => b.innerText === '2')?.click()")
    time.sleep(1)
    menu(app, "focus-mode")
    time.sleep(1.5)
    # All of it in view, the pane fitted to the graph.
    app.js(f"{BODY}.querySelector('.react-flow__controls-fitview')?.click()")
    time.sleep(1.5)


def task_files(app, theme):
    """One dataset of each kind, for the viewers' pages."""
    for file, name in [
        ("firm_financials.dta", "task-stata"),
        ("annual_fundamentals.sas7bdat", "task-sas"),
        ("household_survey_2024.sav", "task-spss"),
        ("stock_returns_monthly.parquet", "task-parquet"),
    ]:
        open_file(app, file)
        shoot(app, name, theme)
        close_tabs(app)
    # The large CSV, scrolled most of the way down once its rows are counted.
    tree_click(app, "trades_2024-03-15.csv", double=True)
    app.wait(f"!!{BODY}?.querySelector('.grid-wrap canvas')", 60)
    app.wait(f"/30,000,000 rows/.test({BODY}.querySelector('.data-title')?.innerText || '')", 180)
    app.js(f"(() => {{ const s = {BODY}.querySelector('.grid-wrap .dvn-scroller'); s.scrollTop = s.scrollHeight * 0.62; }})()")
    time.sleep(2)
    shoot(app, "task-csv", theme)
    close_tabs(app)


def task_stata(app, theme):
    """A Stata project: its do-files as a graph, and SQL over one of its datasets."""
    file_graph(app, ["code"], "03_merge.do")
    shoot(app, "task-stata-graph", theme)
    menu(app, "focus-mode")
    close_tabs(app)
    menu(app, "open-query")
    ta = f"{BODY}.querySelector('.query-editor textarea')"
    app.wait(f"!!{ta}", 20)
    app.js(f"""(() => {{ const ta = {ta};
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(ta, {json.dumps(TASK_QUERY)});
      ta.dispatchEvent(new Event('input', {{bubbles: true}})); }})()""")
    app.js(f"{BODY}.querySelector('.query-actions button.primary').click()")
    app.wait(f"/\\d+ rows/.test({BODY}.querySelector('.query-view')?.innerText || '') && !!{BODY}.querySelector('canvas')", 60)
    shoot(app, "task-sql", theme)
    close_tabs(app)


def task_lineage(app, theme):
    """The research project: a dataset with its schema, and a file's lineage."""
    for folder in ("data", "raw"):
        app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.querySelector('.tree-name')?.textContent === {json.dumps(folder)})", 30)
        expand(app, folder)
        time.sleep(0.5)
    open_file(app, "firm_financials.dta")
    shoot(app, "dataset", theme)
    close_tabs(app)
    file_graph(app, ["data", "clean"], "financials.dta")
    shoot(app, "lineage", theme)
    menu(app, "focus-mode")
    close_tabs(app)


def run_tasks(exe, root, data, theme):
    """The task pages' shots: a folder of datasets, a Stata project and the research project."""
    for project, take in [("files", task_files), ("stata-project", task_stata), ("momentum-leverage", task_lineage)]:
        settings = os.path.join(data, "settings.json")
        os.makedirs(data, exist_ok=True)
        s = json.load(open(settings, encoding="utf-8")) if os.path.exists(settings) else {}
        s.update({"language": "en", "theme": theme})
        json.dump(s, open(settings, "w", encoding="utf-8"))
        app = App(exe, args=[os.path.join(root, project)], data_dir=data)
        try:
            settle(app, theme)
            take(app, theme)
        finally:
            app.close()


DB_QUERY = """-- Median leverage by fiscal year, from made-up sample firms
SELECT fiscal_year, count(*) AS firms,
       round(percentile_cont(0.5) WITHIN GROUP
             (ORDER BY total_liabilities / total_assets)::numeric, 3)
         AS median_leverage
FROM firms.annual_financials
WHERE total_assets > 0
GROUP BY fiscal_year
ORDER BY fiscal_year;"""


def run_databases(exe, demo, data, public, key, theme, server):
    """Databases, on a PostgreSQL server of the screenshots' own holding made-up tables
    (scripts/site-database.sql): a query of sample firms' annual financials with the editor offering columns, and
    the tables searched with one previewed. Nothing real is shown, and nothing is named after or shaped like any
    data vendor's product: the connection, schemas, tables, columns and firms all say they are a demo."""
    host, port, database, user, password = server
    settings = os.path.join(data, "settings.json")
    os.makedirs(data, exist_ok=True)
    s = json.load(open(settings, encoding="utf-8")) if os.path.exists(settings) else {}
    s.update({"language": "en", "theme": theme})
    json.dump(s, open(settings, "w", encoding="utf-8"))
    env = {"FRDS_LICENCE_TEST_KEY": public, "FRDS_KEYRING_SERVICE": "frds-site-shots"}
    app = App(exe, args=[demo], data_dir=data, env=env)
    page = f"{BODY}?.querySelector('.dbs')"
    side = f"{page}?.querySelector('.dbs-sidebar')"
    field = lambda root, name, value: app.js(
        f"(e => {{ e.value = {json.dumps(value)}; e.dispatchEvent(new Event('input', {{bubbles: true}})); e.dispatchEvent(new Event('change', {{bubbles: true}})); }})({root}.querySelector('[name={name}]'))"
    )

    def row(name, double=False):
        find = f"[...{side}.querySelectorAll('.dbs-sb-tree .dbs-sb-row')].find(r => r.querySelector('.dbs-sb-name')?.innerText.trim() === {json.dumps(name)})"
        app.wait(f"!!{find}", 10)
        app.js(f"{find}.dispatchEvent(new MouseEvent('click', {{bubbles: true, detail: 1}}))")
        if double:
            time.sleep(0.3)
            app.js(f"{find}.dispatchEvent(new MouseEvent('click', {{bubbles: true, detail: 2}}))")
        time.sleep(0.4)

    def editor(text, caret=None):
        # Typed as React hears it, the caret left where a person typing would have it.
        at = len(text) if caret is None else caret
        app.js(
            f"(t => {{ t.focus(); Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(t, {json.dumps(text)}); t.setSelectionRange({at}, {at}); t.dispatchEvent(new Event('input', {{bubbles: true}})); }})({page}.querySelector('.dbs-q-editor textarea'))"
        )

    try:
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 2, "mobile": False})
        app.wait(READY, 120)
        if not (invoke(app, "licence_status") or {}).get("licence"):
            invoke(app, "set_licence", {"key": key})
            app.js("location.reload()")
            app.wait(READY, 120)
        close_tabs(app)
        app.wait("!!document.querySelector('.activity-item[aria-label=Databases]')", 20)
        app.js("document.querySelector('.activity-item[aria-label=Databases]').click()")
        app.wait(f"!!{page}?.querySelector('.dbs-sidebar, .dbs-empty-box .dbs-settings')", 20)
        if app.js(f"!!{page}.querySelector('.dbs-empty-box')"):
            form = f"{page}.querySelector('.dbs-empty-box .dbs-settings')"
            for name, value in [("name", "Demo database"), ("host", host), ("port", str(port)), ("database", database), ("user", user), ("password", password), ("tls", "unverified")]:
                field(form, name, value)
            app.js(f"{form}.querySelector('.dbs-save').click()")
        app.wait(f"!!{side}?.querySelector('.dbs-sb-connect')", 20)
        app.js(f"{side}.querySelector('.dbs-sb-connect').click()")
        app.wait(f"/Connected/.test({side}.querySelector('.dbs-sb-state')?.innerText || '') && {side}.querySelectorAll('.dbs-sb-tree .dbs-sb-row').length > 1", 30)

        # The query, run; then a condition being added, the editor offering the table's columns.
        row("firms")
        row("annual_financials")
        editor(DB_QUERY)
        app.js(f"{page}.querySelector('.dbs-q-run').click()")
        app.wait(f"/16 rows/.test({page}.querySelector('.dbs-q-status')?.innerText || '') && !!{page}.querySelector('.dbs-q-view .data-view')", 30)
        # The whole query in view, as if the editor were dragged taller.
        app.js(f"(t => {{ t.style.height = '172px'; }})({page}.querySelector('.dbs-q-editor textarea'))")
        at = DB_QUERY.index("WHERE total_assets > 0") + len("WHERE total_assets > 0")
        editor(DB_QUERY[:at] + " AND s" + DB_QUERY[at:], at + len(" AND s"))
        app.wait(f"{page}.querySelectorAll('.query-offer li').length > 1", 10)
        shoot(app, "pro-databases", theme)

        # The tables searched for a column, and one of them previewed.
        editor(DB_QUERY)  # the offer closed: the caret is past the last word
        app.js(f"(f => {{ f.value = 'firm_id'; f.dispatchEvent(new Event('input', {{bubbles: true}})); }})({side}.querySelector('.dbs-sb-filter input'))")
        app.wait(f"!!{side}.querySelector('.dbs-sb-group')", 10)
        row("companies", double=True)
        app.wait(f"/Preview of firms\\.companies/.test({page}.innerText) && !!{page}.querySelector('.dbs-q-view .data-view')", 30)
        shoot(app, "pro-databases-browse", theme)

        app.js(f"{side}.querySelector('.dbs-sb-disconnect')?.click()")
        time.sleep(1)
        # The connection and its password are not kept.
        for srv in invoke(app, "pro_db_servers", {}) or []:
            invoke(app, "pro_db_remove", {"id": (srv.get("server") or srv)["id"]})
    finally:
        app.close()


AGENT_PORT = 4795


def agent_says(method, params=None):
    """A request to frds's endpoint for agents, as an agent sends it."""
    import urllib.request

    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{AGENT_PORT}/mcp", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read() or b"null")


def frame(app):
    """The window as it is now, 1280 by 800, for the recording."""
    import base64

    time.sleep(0.8)
    data = app.cdp("Page.captureScreenshot", {"format": "png"})["result"]["data"]
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB").resize((1280, 800), Image.LANCZOS)


def agent_session(app, root, theme):
    """An agent's session as frds sees it: Claude Code connects and frds marks the project; the agent changes the
    cleaning script and the data it writes; Changes lists that, the outputs now out of date, and Compare shows the
    script's change. The shot `changes`, and the recording `agent-session-<theme>.webp`."""
    import pandas as pd

    frames = []
    app.click(".activity-item", "Changes")
    agent_says("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "claude-code", "version": "2"}})
    app.wait("document.querySelector('.changes-view .data-title')?.innerText.includes('Claude Code')", 120)
    app.wait("!!document.querySelector('.changes-view .changes-nothing')", 30)
    frames.append((frame(app), 2600))
    # The agent's change: stricter winsorising, and firms with negative liabilities dropped; then the script "run".
    do = os.path.join(root, "code", "01_clean_financials.do")
    text = open(do, encoding="utf-8").read()
    text = text.replace("drop if assets <= 0 | missing(assets)", "drop if assets <= 0 | missing(assets)\ndrop if liabilities < 0")
    text = text.replace("cuts(1 99)", "cuts(5 95)")
    open(do, "w", encoding="utf-8", newline="\n").write(text)
    fin = os.path.join(root, "data", "clean", "financials.dta")
    df = pd.read_stata(fin)
    df = df.iloc[: int(len(df) * 0.97)]
    df.to_stata(fin, write_index=False, version=118)
    app.wait("document.querySelectorAll('.changes-view .changes-group').length >= 2", 120)
    time.sleep(2)
    shoot(app, "changes", theme)
    frames.append((frame(app), 4200))
    app.js("""[...document.querySelectorAll('.changes-view .changes-group[data-group="scripts"] .changes-row')]
        .find(r => r.querySelector('.changes-base').innerText === '01_clean_financials.do')?.querySelector('.changes-actions button').click()""")
    app.wait("(document.querySelector('.tab.active .tab-title')?.innerText || '').includes('↔')", 30)
    time.sleep(1.5)
    frames.append((frame(app), 4200))
    first, rest = frames[0][0], [f for f, _ in frames[1:]]
    first.save(os.path.join(IMG, f"agent-session-{theme}.webp"), save_all=True, append_images=rest, duration=[d for _, d in frames], loop=0, quality=80, method=6)
    print(f"  agent-session-{theme} (recording)")
    close_tabs(app)


def run_changes(exe, demo, scratch, public, key, theme):
    """The Changes shots, on a copy of the demo (the agent changes it), with agents turned on."""
    root = os.path.join(os.path.dirname(os.path.abspath(demo)), "agent-session", os.path.basename(os.path.abspath(demo)))
    data = os.path.join(os.path.dirname(os.path.abspath(demo)), "agent-session", "frds-data")
    for d in (root, data):
        shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(demo, root, ignore=shutil.ignore_patterns("literature"))
    os.makedirs(data)
    json.dump({"language": "en", "theme": theme, "agents": True, "agentsPort": AGENT_PORT}, open(os.path.join(data, "settings.json"), "w", encoding="utf-8"))
    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    try:
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 2, "mobile": False})
        app.wait(READY, 120)
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait(READY, 120)
        close_tabs(app)
        agent_session(app, root, theme)
    finally:
        app.close()
    shutil.rmtree(os.path.join(os.path.dirname(os.path.abspath(demo)), "agent-session"), ignore_errors=True)


def main(exe, demo, scratch, which=None):
    if which == "databases":
        # A PostgreSQL server holding scripts/site-database.sql's made-up tables, as
        # FRDS_SHOTS_DATABASE="host port database user password".
        server = os.environ["FRDS_SHOTS_DATABASE"].split()
        data = os.path.join(scratch, "shots-data-databases")
        shutil.rmtree(data, ignore_errors=True)
        public, key = licence(scratch)
        for theme in ("light", "dark"):
            run_databases(exe, demo, data, public, key, theme, server)
        return
    if which in ("health", "follow"):
        data = os.path.join(scratch, f"shots-data-{which}")
        shutil.rmtree(data, ignore_errors=True)
        root = follow_copy(demo) if which == "follow" else demo
        try:
            for theme in ("light", "dark"):
                run_one(exe, root, data, theme, follow if which == "follow" else health)
        finally:
            if root != demo:
                shutil.rmtree(os.path.dirname(root), ignore_errors=True)
        return
    if which == "changes":
        # Made on a copy of the demo beside it (agent-session), removed after.
        public, key = licence(scratch)
        for theme in ("light", "dark"):
            run_changes(exe, demo, scratch, public, key, theme)
        return
    if which == "tasks":
        # Here the demo is the folder holding site-task-demo.py's projects and site-demo.py's (momentum-leverage).
        for theme in ("light", "dark"):
            data = os.path.join(scratch, f"shots-data-tasks-{theme}")
            shutil.rmtree(data, ignore_errors=True)
            run_tasks(exe, demo, data, theme)
        return
    if which in (None, "lite"):
        data = os.path.join(scratch, "shots-data-lite")
        shutil.rmtree(data, ignore_errors=True)
        for theme in ("light", "dark"):
            run_lite(exe, demo, data, theme)
    if which in (None, "pro"):
        data = os.path.join(scratch, "shots-data")
        # Kept from a run before, as briefs take long to write; FRDS_SHOTS_FRESH=1 starts afresh (a link
        # inside is removed, not what it leads to).
        if os.environ.get("FRDS_SHOTS_FRESH"):
            link = os.path.join(data, "local", "llama")
            if os.path.isdir(link):
                os.rmdir(link)
            shutil.rmtree(data, ignore_errors=True)
        global SHOTS_DATA
        SHOTS_DATA = data
        if os.path.isdir(os.path.join(demo, "literature")) and not BRIEFS_FROM:
            borrow_model(data)
        public, key = licence(scratch)
        for theme in ("light", "dark"):
            run(exe, demo, data, public, key, theme)


if __name__ == "__main__":
    main(*sys.argv[1:5])
