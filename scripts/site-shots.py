"""Take frds's screenshots for frds.io from the made-up demo project.

    python scripts/site-demo.py <demo-folder> [--no-papers]
    python -X utf8 scripts/site-shots.py <frds.exe, a debug build> <demo-folder> <scratch-folder> [lite|pro]

With `tasks`, the task pages' (the Stata, SAS, SPSS, Parquet and large CSV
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
written to website/img/<name>-<theme>-<1280|2560>.webp.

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


def shoot(app, name, theme):
    """The window as it is now, at twice the pixels and as is."""
    time.sleep(0.8)
    data = app.cdp("Page.captureScreenshot", {"format": "png"})["result"]["data"]
    import base64

    big = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    big.save(os.path.join(IMG, f"{name}-{theme}-2560.webp"), quality=86, method=6)
    big.resize((1280, 800), Image.LANCZOS).save(os.path.join(IMG, f"{name}-{theme}-1280.webp"), quality=88, method=6)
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
    """Query on a Stata file, the project's health, the replication manifest, Data in the margin, the Timeline, a Word document."""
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

        # Literature: the folder of papers marked, read, and one paper shown with the PDF beside it.
        roles = invoke(app, "pro_literature_papers") or {}
        if not roles.get("folders"):
            right_click(app, "literature")
            choose(app, "Use as literature folder")
        for _ in range(120):
            p = invoke(app, "pro_literature_papers") or {}
            if p.get("papers") and not any(x["pending"] for x in p["papers"]):
                break
            time.sleep(0.5)
        app.js("[...document.querySelectorAll('.toolbar-button')].find(b => /Literature/.test(b.innerText)).click()")
        page = f"{BODY}.querySelector('.lit')"
        app.wait(f"{page}?.querySelectorAll('.lit-card').length > 5", 30)
        app.js(f"[...{page}.querySelectorAll('.lit-card')].find(b => /Responding to Activist Short Sellers/.test(b.innerText)).click()")
        app.wait(f"!!{page}.querySelector('.lit-pdf .frds-pdf .textLayer') && !!{page}.querySelector('.lit-quote')", 30)
        # The paper as it opens, before a finding's page link is followed (that fills the viewer's find box).
        shoot(app, "pro-literature", theme)
        app.js(f"[...{page}.querySelectorAll('.lit-seg .lit-button')].find(b => b.innerText === 'Grid').click()")
        app.wait(f"!!{page}.querySelector('.lit-grid')", 10)
        shoot(app, "pro-literature-grid", theme)
        close_tabs(app)

        # Data check: the annual financials, its page with an issue opened.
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
    finally:
        app.close()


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
    """A file's lineage, every step back and on (Steps: All), alone in the window."""
    for folder in folders:
        app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.querySelector('.tree-name')?.textContent === {json.dumps(folder)})", 30)
        expand(app, folder)
        time.sleep(0.5)
    app.wait(f"[...document.querySelectorAll('.tree-row')].some(r => r.querySelector('.tree-name')?.innerText === {json.dumps(file)})", 30)
    tree_click(app, file, double=True)
    time.sleep(1.5)
    menu(app, "open-lineage")
    app.wait(f"{BODY}?.querySelectorAll('.react-flow__node').length >= 4", 60)
    app.js(f"[...{BODY}.querySelectorAll('.lineage-steps button')].find(b => b.innerText === 'All')?.click()")
    time.sleep(1)
    menu(app, "focus-mode")
    time.sleep(1.5)
    # As frds draws it, centred on the file at a size to read, two steps further out.
    for _ in range(2):
        app.js(f"{BODY}.querySelector('.react-flow__controls-zoomout')?.click()")
        time.sleep(0.8)
    time.sleep(1)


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


def main(exe, demo, scratch, which=None):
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
        shutil.rmtree(data, ignore_errors=True)
        public, key = licence(scratch)
        for theme in ("light", "dark"):
            run(exe, demo, data, public, key, theme)


if __name__ == "__main__":
    main(*sys.argv[1:5])
