"""The literature library at the size of a researcher's: PDFs made here and a
BibTeX file of thousands of entries, nothing of the user's. Times how long
the PDFs take to be read, the library to open, a search, and the page to
redraw, and checks each against a limit.

    python -X utf8 e2e/library_scale_test.py <frds.exe> <scratch folder> [pdfs] [entries]
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from driver import App  # noqa: E402
from shell_test import invoke  # noqa: E402
from literature_test import PAGE, body, pdf  # noqa: E402

WORDS = (
    "bank credit firm cash merger takeover analyst forecast disclosure bond equity return risk liquidity "
    "governance board audit earnings accrual covenant loan default rating insider ownership dividend payout "
    "leverage investment innovation patent venture fund hedge mutual pension price volatility momentum "
    "trade market maker spread inventory tax regulation policy shock instrument evidence growth household"
).split()


def title(r):
    return " ".join(r.choice(WORDS).capitalize() if i == 0 else r.choice(WORDS) for i in range(r.randint(4, 9)))


def make(root, bib, n_pdf, n_bib):
    r = random.Random(7)
    shutil.rmtree(root, ignore_errors=True)
    for i in range(n_pdf):
        t = title(r)
        sentences = [" ".join(r.choice(WORDS) for _ in range(14)) + "." for _ in range(6)]
        pdf(
            os.path.join(root, "papers", f"p{i // 100:02d}", f"paper_{i:05d}.pdf"),
            t,
            f"Author {i}",
            year=1990 + i % 35,
            lines=[(16, True, t), (10, False, f"Author {i}")] + body([f"Abstract. We study {t.lower()} with data from CRSP and Compustat."] + sentences),
        )
    with open(bib, "w", encoding="utf-8") as f:
        for i in range(n_bib):
            t = title(r)
            abstract = " ".join(r.choice(WORDS) for _ in range(120))
            f.write(f"@article{{key{i},\n  title = {{{t}}},\n  author = {{Writer, A{i} and Other, B}},\n  year = {{{1980 + i % 45}}},\n  journal = {{Journal of Made-Up Finance}},\n  doi = {{10.9999/scale.{i}}},\n  abstract = {{{abstract}}}\n}}\n\n")


def timed(app, cmd, args=None):
    """Milliseconds a command takes, called from the page, and its JSON's length."""
    out = app.js(
        f"(async () => {{ const t = performance.now(); const r = await window.__TAURI_INTERNALS__.invoke({json.dumps(cmd)}, {json.dumps(args or {})}); return [performance.now() - t, JSON.stringify(r).length]; }})()"
    )
    return out[0], out[1]


def main(exe, scratch, n_pdf=1000, n_bib=4000):
    root = os.path.join(scratch, "scale-project")
    data = os.path.join(scratch, "scale-data")
    bib = os.path.join(scratch, "scale.bib")
    shutil.rmtree(data, ignore_errors=True)
    t0 = time.time()
    make(root, bib, n_pdf, n_bib)
    print(f"made {n_pdf} PDFs and {n_bib} entries in {time.time() - t0:.0f} s")
    keys = os.path.join(scratch, "scale-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "test.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    key = node("issue", pem, "--name", "E2E Test", "--id", "T-1")
    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public, "FRDS_KEYRING_SERVICE": "frds-e2e-test", "FRDS_E2E_PICK_FILE": bib})
    c = app.check
    ready = "/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')"
    try:
        app.wait(ready, 300)
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait("false", 2)
        app.wait(ready, 120)
        folder = os.path.join(root, "papers")
        invoke(app, "set_folder_role", {"path": folder, "role": "literature"})
        t0 = time.time()
        done = lambda: (lambda p: bool(p.get("papers")) and len(p["papers"]) >= n_pdf and not p.get("reading"))(invoke(app, "pro_literature_papers") or {})
        while not done() and time.time() - t0 < 1800:
            app.wait("false", 5)
        read_s = time.time() - t0
        c(f"{n_pdf} PDFs read in {read_s:.0f} s ({1000 * read_s / n_pdf:.0f} ms each)", done())

        t0 = time.time()
        invoke(app, "pro_library_import")
        while (len((invoke(app, "pro_library") or {}).get("papers", [])) < n_pdf + n_bib) and time.time() - t0 < 600:
            app.wait("false", 2)
        while (invoke(app, "pro_library") or {}).get("syncing") and time.time() - t0 < 600:
            app.wait("false", 1)
        c(f"{n_bib} entries imported and searchable in {time.time() - t0:.0f} s", len(invoke(app, "pro_library")["papers"]) == n_pdf + n_bib)

        ms, size = min(timed(app, "pro_library") for _ in range(3))
        c(f"the library ({n_pdf + n_bib} papers) opens in {ms:.0f} ms, {size / 1e6:.1f} MB", ms < 1500)
        for q in ["merger", "bank credit", "author:Writer year:2000-2010", "design:did"]:
            ms, size = min(timed(app, "pro_library_search", {"query": q}) for _ in range(3))
            c(f"a search ({q}) takes {ms:.0f} ms", ms < 500)

        # The page: drawn, and redrawn after a search, timed in the page.
        app.js("[...document.querySelectorAll('.toolbar-button')].find(b => /Literature/.test(b.innerText)).click()")
        t0 = time.time()
        c("the page shows the library", app.wait(f"({PAGE}?.querySelectorAll('.lib-item').length || 0) > 0", 60))
        print(f"  first drawn {1000 * (time.time() - t0):.0f} ms after asked; {app.js(f'{PAGE}.querySelectorAll(\".lib-item\").length')} items in the page")
        for q in ["merger", ""]:
            ms = app.js(
                f"""(async () => {{
                    const s = {PAGE}.querySelector('.lib-search'); const t = performance.now();
                    const before = {PAGE}.querySelector('.lib-list')?.innerHTML;
                    s.value = {json.dumps(q)}; s.dispatchEvent(new Event('input'));
                    for (let i = 0; i < 400; i++) {{ await new Promise(r => setTimeout(r, 10)); if ({PAGE}.querySelector('.lib-list')?.innerHTML !== before) break; }}
                    await new Promise(r => requestAnimationFrame(() => setTimeout(r)));
                    return performance.now() - t;
                }})()"""
            )
            c(f"typed '{q}', the list is redrawn in {ms:.0f} ms", ms < 800)
        ms = app.js(
            f"""(async () => {{ const t = performance.now(); {PAGE}.querySelectorAll('.lib-item')[3].click();
                await new Promise(r => requestAnimationFrame(() => setTimeout(r))); return performance.now() - t; }})()"""
        )
        c(f"a paper opens in {ms:.0f} ms", ms < 500)
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], *[int(a) for a in sys.argv[3:5]]))
