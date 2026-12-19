"""End-to-end checks of the PDF viewer: it opens at actual size, shows the
document's contents beside its pages and goes where they say, keeps the
page last read, and its settings (⚙ beside the tab, and Settings ▸ PDF)
change the zoom it opens at, how pages are laid out and whether the
contents show. On a made-up PDF in a folder of its own.

    python -X utf8 e2e/pdf_test.py <frds.exe> <scratch-folder>

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import tree_click  # noqa: E402

BODY = "document.querySelector('.tab-body:not([hidden]) .frds-pdf')"
SET = "document.querySelector('.view-settings')"


def esc(s):
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf_with_contents(path, pages, outline):
    """A PDF of `pages` letter pages, each saying its number, and an outline: (title, page, [children])."""
    objs = {}
    n_page0 = 4
    font = 3
    objs[1] = None  # the catalog, written last when the outline's number is known
    objs[2] = ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{n_page0 + 2 * i} 0 R" for i in range(pages)), pages))
    objs[font] = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    for i in range(pages):
        content = f"BT /F1 36 Tf 72 700 Td (Page {i + 1}) Tj ET".encode("latin-1")
        objs[n_page0 + 2 * i] = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font} 0 R >> >> /Contents {n_page0 + 2 * i + 1} 0 R >>"
        objs[n_page0 + 2 * i + 1] = b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream"
    nxt = [n_page0 + 2 * pages]

    def alloc():
        nxt[0] += 1
        return nxt[0] - 1

    root_outline = alloc()

    def items(parent, entries):
        nums = [alloc() for _ in entries]
        for k, ((title, page, kids), num) in enumerate(zip(entries, nums)):
            d = [f"/Title ({esc(title)})", f"/Parent {parent} 0 R", f"/Dest [{n_page0 + 2 * (page - 1)} 0 R /XYZ 0 792 null]"]
            if k:
                d.append(f"/Prev {nums[k - 1]} 0 R")
            if k + 1 < len(nums):
                d.append(f"/Next {nums[k + 1]} 0 R")
            if kids:
                first, last = items(num, kids)
                d += [f"/First {first} 0 R", f"/Last {last} 0 R", f"/Count {len(kids)}"]
            objs[num] = "<< " + " ".join(d) + " >>"
        return nums[0], nums[-1]

    if outline:
        first, last = items(root_outline, outline)
        objs[root_outline] = f"<< /Type /Outlines /First {first} 0 R /Last {last} 0 R /Count {len(outline)} >>"
        objs[1] = f"<< /Type /Catalog /Pages 2 0 R /Outlines {root_outline} 0 R >>"
    else:
        objs[root_outline] = "<< >>"
        objs[1] = "<< /Type /Catalog /Pages 2 0 R >>"
    out, offsets = bytearray(b"%PDF-1.4\n"), {}
    for i in sorted(objs):
        offsets[i] = len(out)
        o = objs[i]
        out += b"%d 0 obj\n" % i + (o if isinstance(o, bytes) else o.encode("latin-1")) + b"\nendobj\n"
    size = max(objs) + 1
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    out += b"".join(b"%010d 00000 n \n" % offsets[i] for i in range(1, size))
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, xref)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)


def main(exe, scratch):
    root = os.path.join(scratch, "pdf-project")
    data = os.path.join(scratch, "pdf-data")
    shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(data, ignore_errors=True)
    pdf_with_contents(os.path.join(root, "paper.pdf"), 8, [
        ("Introduction", 1, []),
        ("Data", 3, [("Sample", 3, []), ("Variables", 4, [])]),
        ("Results", 6, [("Main results", 6, []), ("Robustness", 7, [])]),
        ("Conclusion", 8, []),
    ])
    pdf_with_contents(os.path.join(root, "plain.pdf"), 2, [])
    shots = os.environ.get("FRDS_E2E_SHOTS")
    page_no = f"Number({BODY}?.querySelector('.page')?.value || 0)"
    zoom = f"{BODY}?.querySelector('.zoom')?.innerText || ''"
    toc = f"{BODY}?.querySelector('.frds-pdf-toc')"

    app = App(exe, args=[root], data_dir=data)
    c = app.check
    try:
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        app.wait("[...document.querySelectorAll('.tree-name')].some(n => n.innerText === 'paper.pdf')", 20)
        tree_click(app, "paper.pdf", double=True)
        c("a PDF opens", app.wait(f"!!{BODY}?.querySelector('.page canvas')", 30))
        c("at actual size, 100%", app.wait(f"({zoom}) === '100%'", 10))
        c("Actual size marked as the zoom in use", app.js(f"{BODY}.querySelector('[data-fit=actual]').classList.contains('on')"))
        c("its contents beside the pages", app.wait(f"!{toc}.hidden && {toc}.querySelectorAll('a').length >= 6", 10))
        c("with each heading's page", app.wait(f"[...{toc}.querySelectorAll('.item')].some(r => /Results/.test(r.innerText) && /6/.test(r.querySelector('.pg').innerText))", 10))
        c("the section being read marked", app.wait(f"{toc}.querySelector('a.current')?.innerText === 'Introduction'", 10))
        if shots:
            app.screenshot(os.path.join(shots, "pdf-contents.png"))
        app.js(f"[...{toc}.querySelectorAll('a')].find(a => a.innerText === 'Robustness').click()")
        c("a heading in the contents goes to its page", app.wait(f"{page_no} === 7", 10))
        c("and is marked as being read", app.wait(f"{toc}.querySelector('a.current')?.innerText === 'Robustness'", 10))
        app.js(f"{BODY}.querySelector('.toc-button').click()")
        c("the contents can be hidden", app.wait(f"{toc}.hidden", 5))
        app.js(f"{BODY}.querySelector('.toc-button').click()")
        c("and shown again", app.wait(f"!{toc}.hidden", 5))
        app.js(f"{BODY}.querySelector('[data-a=width]').click()")
        c("Fit width zooms to the pane", app.wait(f"({zoom}) !== '100%' && {BODY}.querySelector('[data-fit=width]').classList.contains('on')", 10))
        app.js(f"{BODY}.querySelector('[data-a=actual]').click()")
        c("Actual size is 100% again", app.wait(f"({zoom}) === '100%'", 10))

        # Settings beside the tab.
        app.js("document.querySelector('.tab-gear').click()")
        c("⚙ beside the tab shows the PDF viewer's settings", app.wait(f"!!{SET}?.querySelector('.frds-pdf-settings select[data-k=openAt]')", 10))
        if shots:
            app.screenshot(os.path.join(shots, "pdf-settings.png"))
        sel = lambda k, v: app.js(f"(() => {{ const s = {SET}.querySelector('[data-k={k}]'); s.value = {json.dumps(v)}; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
        sel("spread", "odd")
        c("two pages together, at once", app.wait(f"!!{BODY}.querySelector('.pdfViewer.spread, .spread')", 10))
        sel("spread", "none")
        app.js(f"(() => {{ const s = {SET}.querySelector('[data-k=contents]'); s.checked = false; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
        c("contents turned off hide at once", app.wait(f"{toc}.hidden", 5))
        sel("openAt", "width")
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        app.wait("!document.querySelector('.view-settings')", 5)

        # Opened again: the page last read, at the zoom the settings say, without contents.
        app.js(f"{BODY}.querySelector('.page').value = '5'; {BODY}.querySelector('.page').dispatchEvent(new Event('change'))")
        app.wait(f"{page_no} === 5", 5)
        app.js("document.querySelector('.tab.active .tab-close').click()")
        app.wait("![...document.querySelectorAll('.tab .tab-title')].some(t => t.innerText === 'paper.pdf')", 5)
        tree_click(app, "paper.pdf", double=True)
        c("opened again, at the page last read", app.wait(f"!!{BODY}?.querySelector('.page canvas') && {page_no} === 5", 30))
        c("at the zoom the settings say, the pane's width", app.wait(f"{BODY}.querySelector('[data-fit=width]').classList.contains('on') && ({zoom}) !== '100%'", 10))
        c("and without contents, as set", app.js(f"{toc}.hidden"))
        app.js(f"{BODY}.querySelector('[data-a=actual]').click()")
        app.wait(f"({zoom}) === '100%'", 5)
        app.press("0", "Digit0", 48, 2)
        c("Ctrl+0 goes back to the zoom it opens at", app.wait(f"{BODY}.querySelector('[data-fit=width]').classList.contains('on')", 5))

        # A PDF without contents.
        tree_click(app, "plain.pdf", double=True)
        c("a PDF without contents says so on its button", app.wait(f"!!{BODY}?.querySelector('.page canvas') && {BODY}.querySelector('.toc-button').disabled && /no contents/.test({BODY}.querySelector('.toc-button').title)", 30))

        # The same settings as a page of Settings.
        app.press(",", "Comma", 188, 2)
        opened = app.wait("[...document.querySelectorAll('.settings-pages button')].some(b => b.innerText.trim() === 'PDF')", 10)
        c("Settings has a page for the PDF viewer", opened)
        if opened:
            app.js("[...document.querySelectorAll('.settings-pages button')].find(b => b.innerText.trim() === 'PDF').click()")
            c("showing what was set", app.wait("document.querySelector('.tab-body:not([hidden]) .settings-page [data-k=openAt]')?.value === 'width' && document.querySelector('.tab-body:not([hidden]) .settings-page [data-k=contents]')?.checked === false", 10))
            if shots:
                app.screenshot(os.path.join(shots, "pdf-settings-page.png"))

        # A PDF closed leaves nothing behind in the window: opened and closed again and again, the page
        # holds no more elements or listeners than before (pdf.js let go of its pages).
        def held():
            for _ in range(2):
                app.cdp("HeapProfiler.collectGarbage")
            d = app.cdp("Memory.getDOMCounters")["result"]
            return d["nodes"], d["jsEventListeners"]

        def open_and_close(times):
            for _ in range(times):
                tree_click(app, "paper.pdf", double=True)
                app.wait(f"!!{BODY}?.querySelector('.page canvas')", 30)
                app.js("document.querySelector('.tab.active .tab-close').click()")
                app.wait("![...document.querySelectorAll('.tab .tab-title')].some(t => t.innerText === 'paper.pdf')", 5)
            time.sleep(1)
            return held()

        while app.js("!!document.querySelector('.tab.active .tab-close')"):
            app.js("document.querySelector('.tab.active .tab-close').click()")
        before = open_and_close(2)
        after = open_and_close(5)
        c("a PDF opened and closed five times leaves no elements or listeners behind", after[0] <= before[0] + 10 and after[1] <= before[1] + 5, f"{before} -> {after}")
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
