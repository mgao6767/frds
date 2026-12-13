"""The Pro library in a release build, with a real licence: the licence file is
copied into a scratch data folder for the run and deleted after, never read
here. Papers made by literature_test.py; nothing is looked up or sent. llama.cpp
and the search-by-meaning model are copied from frds's local folder if there.

    python -X utf8 e2e/release_pro_check.py <release frds.exe> <scratch folder> <licence.txt> [frds local folder]
"""

import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from driver import App  # noqa: E402
from shell_test import invoke  # noqa: E402
from literature_test import PAGE, make_project  # noqa: E402

MODEL = "nomic-embed-text-v1.5.Q8_0.gguf"


def main(exe, scratch, licence, real_local=None):
    data = os.path.join(scratch, "release-pro-data")
    root = os.path.join(scratch, "release-pro-project")
    shutil.rmtree(data, ignore_errors=True)
    make_project(root)
    os.makedirs(data)
    shutil.copy(licence, os.path.join(data, "licence.txt"))
    meaning = bool(real_local) and os.path.exists(os.path.join(real_local, "models", MODEL))
    if meaning:
        shutil.copytree(os.path.join(real_local, "llama"), os.path.join(data, "local", "llama"))
        os.makedirs(os.path.join(data, "local", "models"))
        shutil.copy(os.path.join(real_local, "models", MODEL), os.path.join(data, "local", "models", MODEL))
    app = App(exe, args=[root], data_dir=data)
    c = app.check
    try:
        for _ in range(30):
            try:
                app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 120)
                break
            except KeyError:
                app.wait("false", 1)
        c("with the licence, the release build loads Literature", "frds.pro.literature" in [p.get("id") for p in invoke(app, "list_plugins") if p.get("enabled", True)])
        invoke(app, "set_folder_role", {"path": os.path.join(root, "papers"), "role": "literature"})
        t0 = time.time()
        lib = {}
        while time.time() - t0 < 120:
            lib = invoke(app, "pro_library") or {}
            if len(lib.get("papers", [])) >= 3 and not lib.get("syncing") and any(p.get("designs") or p.get("databases") for p in lib["papers"]):
                break
            app.wait("false", 1)
        c(f"its PDFs become the library's papers, read for their cards ({len(lib.get('papers', []))} papers)", len(lib.get("papers", [])) >= 3)
        app.js("[...document.querySelectorAll('.toolbar-button')].find(b => /Literature/.test(b.innerText)).click()")
        c("the library page shows them", app.wait(f"({PAGE}?.querySelectorAll('.lib-item').length || 0) >= 3", 30))
        # A PDF's text comes to the search once it is read, after its paper.
        for _ in range(30):
            hits = invoke(app, "pro_library_search", {"query": "utilities"})
            if hits:
                break
            app.wait("false", 1)
        c("a search finds a paper by its PDF's text", len(hits) == 1)
        cash = next(p for p in lib["papers"] if (p.get("title") or "").startswith("Cash Holdings"))
        invoke(app, "pro_library_tags", {"id": cash["id"], "tags": ["release"]})
        invoke(app, "pro_library_note", {"id": cash["id"], "body": "Checked in a release build."})
        c("tags and notes are kept and searched", len(invoke(app, "pro_library_search", {"query": "tag:release"})) == 1)
        cite = invoke(app, "pro_library_cite", {"id": cash["id"]})
        c("a paper is cited", cite["key"] in cite["bibtex"] and "Cash Holdings" in cite["reference"])
        detail = invoke(app, "pro_library_paper", {"id": cash["id"]})
        c("its card is read from the PDF", bool(detail.get("card")))
        c("the library was backed up", os.path.isdir(os.path.join(data, "library-backups")))
        if meaning:
            invoke(app, "pro_library_meaning", {"on": True})
            m = {}
            for _ in range(120):
                m = invoke(app, "pro_library").get("meaning", {})
                if m.get("error") or (m.get("ready") and not m.get("starting") and not m.get("embedding")):
                    break
                app.wait("false", 1)
            c(f"search by meaning runs in the release build ({m.get('error') or 'ready'})", bool(m.get("ready")) and not m.get("error"))
            hits = invoke(app, "pro_library_search", {"query": "how firms keep money when loans are scarce"})
            c("and finds a paper by meaning", any(h.get("meaning") for h in hits))
    finally:
        app.close()
        # The licence's copy goes with the scratch data (files a closing app holds, a moment later).
        for _ in range(10):
            shutil.rmtree(data, ignore_errors=True)
            if not os.path.exists(data):
                break
            time.sleep(1)
    c("the licence's copy is deleted", not os.path.exists(os.path.join(data, "licence.txt")))
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
