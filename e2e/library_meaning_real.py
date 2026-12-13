"""Search by meaning with the real model, in the library library_scale_test.py
made: llama.cpp and nomic-embed-text copied from frds's own local folder (never
downloaded here). Turned on in the page; the papers given vectors; a search;
turned off, its server stops; frds ended abruptly, no server is left (a quit
stops them too, in code, but is not checked here). Not part of the suite: it needs the model on this computer.

    python -X utf8 e2e/library_meaning_real.py <frds.exe> <scratch folder> <frds local folder>
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from driver import App  # noqa: E402
from shell_test import invoke  # noqa: E402
from literature_test import PAGE  # noqa: E402

MODEL = "nomic-embed-text-v1.5.Q8_0.gguf"


def servers():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    return [int(m) for m in re.findall(r'"llama-server\.exe","(\d+)"', out)]


def main(exe, scratch, real_local):
    data = os.path.join(scratch, "scale-data")
    root = os.path.join(scratch, "scale-project")
    local = os.path.join(data, "local")
    if not os.path.exists(os.path.join(local, "llama")):
        shutil.copytree(os.path.join(real_local, "llama"), os.path.join(local, "llama"))
    os.makedirs(os.path.join(local, "models"), exist_ok=True)
    if not os.path.exists(os.path.join(local, "models", MODEL)):
        shutil.copy(os.path.join(real_local, "models", MODEL), os.path.join(local, "models", MODEL))
    # The vectors made anew, so the papers are read for meaning while the page is used.
    for end in ["", "-wal", "-shm"]:
        f = os.path.join(local, "literature-vectors.sqlite" + end)
        if os.path.exists(f):
            os.remove(f)
    before = set(servers())
    env = {"FRDS_KEYRING_SERVICE": "frds-e2e-test"}
    keys = os.path.join(scratch, "scale-keys", "test.pem")
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    env["FRDS_LICENCE_TEST_KEY"] = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", subprocess.run(["node", tool, "public", keys], capture_output=True, text=True, check=True).stdout))
    app = App(exe, args=[root], data_dir=data, env=env)
    c = app.check
    ready = "/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')"
    try:
        for _ in range(30):
            try:
                app.wait(ready, 120)
                break
            except KeyError:
                app.wait("false", 1)
        app.wait(f"!!{PAGE} || [...document.querySelectorAll('.toolbar-button')].some(b => /Literature/.test(b.innerText))", 30)
        app.js(f"{PAGE} || [...document.querySelectorAll('.toolbar-button')].find(b => /Literature/.test(b.innerText)).click()")
        app.wait(f"({PAGE}?.querySelectorAll('.lib-item').length || 0) > 0", 60)
        n = len(invoke(app, "pro_library")["papers"])
        t0 = time.time()
        invoke(app, "pro_library_meaning", {"on": True})
        m = {}
        typed = []
        while time.time() - t0 < 900:
            m = invoke(app, "pro_library").get("meaning", {})
            # While the papers are read for meaning, typing in the search still answers.
            if m.get("embedding") and len(typed) < 4:
                q = ["bank", "merger", "credit", ""][len(typed)]
                typed.append(app.js(
                    f"""(async () => {{
                        const s = {PAGE}.querySelector('.lib-search'); const t = performance.now();
                        const before = {PAGE}.querySelector('.lib-list')?.innerHTML;
                        s.value = {json.dumps(q)}; s.dispatchEvent(new Event('input'));
                        for (let i = 0; i < 400; i++) {{ await new Promise(r => setTimeout(r, 10)); if ({PAGE}.querySelector('.lib-list')?.innerHTML !== before) break; }}
                        await new Promise(r => requestAnimationFrame(() => setTimeout(r)));
                        return performance.now() - t;
                    }})()"""))
                continue
            if m.get("error") or (m.get("ready") and not m.get("embedding") and not m.get("starting")):
                break
            app.wait("false", 3)
        c(f"with the real model, {n} papers given vectors in {time.time() - t0:.0f} s ({m.get('error') or 'no error'})", bool(m.get("ready")) and not m.get("error"))
        c(f"typing while they are read redraws the list in at most {max(typed or [0]):.0f} ms ({len(typed)} tries)", bool(typed) and max(typed) < 1000)
        t0 = time.time()
        hits = invoke(app, "pro_library_search", {"query": "acquisitions of companies"})
        by_meaning = [h for h in hits if h.get("meaning")]
        c(f"a search by meaning answers in {1000 * (time.time() - t0):.0f} ms, {len(by_meaning)} papers by meaning", len(by_meaning) > 0)
        c("its server runs", bool(set(servers()) - before))
        hits = invoke(app, "pro_library_search", {"query": "takeover"})
        c("a word search still leads with its words", bool(hits) and not hits[0].get("meaning"))
        # The model failing (its server gone, its file missing): searches go on by words, quickly.
        for pid in set(servers()) - before:
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        model = os.path.join(local, "models", MODEL)
        os.rename(model, model + ".away")
        try:
            took = []
            for _ in range(2):
                t0 = time.time()
                hits = invoke(app, "pro_library_search", {"query": "bank credit"})
                took.append(1000 * (time.time() - t0))
                c("with the model failing, a search still finds by words", bool(hits) and not any(h.get("meaning") for h in hits))
            c(f"and says why in the settings, the next search not trying again ({took[0]:.0f} ms, then {took[1]:.0f} ms)", bool(invoke(app, "pro_library").get("meaning", {}).get("error")) and took[1] < 1000)
        finally:
            os.rename(model + ".away", model)
        invoke(app, "pro_library_meaning", {"on": False})
        gone = False
        for _ in range(20):
            if not (set(servers()) - before):
                gone = True
                break
            app.wait("false", 0.5)
        c("turned off, its server stops", gone)
        invoke(app, "pro_library_meaning", {"on": True})
        app.wait("false", 2)
        c("turned on again with nothing to read, its server waits for a search", not (set(servers()) - before))
        hits = invoke(app, "pro_library_search", {"query": "acquisitions of companies"})
        c("and a search starts it", any(h.get("meaning") for h in hits) and bool(set(servers()) - before))
    finally:
        # frds ended as a crash would end it: only its own process, not its children.
        subprocess.run(["taskkill", "/F", "/PID", str(app.proc.pid)], capture_output=True)
        app.proc.wait()
    left = set(servers()) - before
    for _ in range(20):
        if not left:
            break
        time.sleep(0.5)
        left = set(servers()) - before
    c("frds ended abruptly, no server of its is left", not left)
    for pid in left:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
