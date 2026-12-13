"""Search by meaning's model downloaded in the app: served from this computer
(the model file frds already has, never fetched here), the first try failing.
The failure is said, turning on again downloads it, checked, and the library
is ready. llama.cpp is copied from frds's local folder. Not part of the suite:
it needs the model on this computer.

    python -X utf8 e2e/library_download_real.py <frds.exe> <scratch folder> <frds local folder>
"""

import http.server
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from driver import App  # noqa: E402
from shell_test import invoke  # noqa: E402
from literature_test import PAGE  # noqa: E402

MODEL = "nomic-embed-text-v1.5.Q8_0.gguf"


def main(exe, scratch, real_local):
    data = os.path.join(scratch, "download-data")
    shutil.rmtree(data, ignore_errors=True)
    shutil.copytree(os.path.join(real_local, "llama"), os.path.join(data, "local", "llama"))
    source = os.path.join(real_local, "models", MODEL)
    asked = []

    class Serve(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            if len(asked) == 1:
                self.send_response(500)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(os.path.getsize(source)))
            self.end_headers()
            with open(source, "rb") as f:
                shutil.copyfileobj(f, self.wfile, 1 << 20)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Serve)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    keys = os.path.join(scratch, "scale-keys", "test.pem")
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", keys)))
    key = node("issue", keys, "--name", "E2E Test", "--id", "T-1")
    env = {"FRDS_KEYRING_SERVICE": "frds-e2e-test", "FRDS_LICENCE_TEST_KEY": public, "FRDS_E2E_MODEL_LINK": f"http://127.0.0.1:{server.server_address[1]}/{MODEL}"}
    app = App(exe, args=[os.path.join(scratch, "literature-project")], data_dir=data, env=env)
    c = app.check
    try:
        for _ in range(30):
            try:
                app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 120)
                break
            except KeyError:
                app.wait("false", 1)
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait("false", 3)
        app.wait("document.querySelectorAll('.toolbar-button').length > 3", 60)
        app.js(f"{PAGE} || [...document.querySelectorAll('.toolbar-button')].find(b => /Literature/.test(b.innerText)).click()")
        app.wait(f"!!{PAGE}?.querySelector('.lib-bar') || !!{PAGE}?.querySelector('.lit-empty')", 30)
        on = lambda: invoke(app, "pro_library_meaning", {"on": True})
        m = {}
        on()
        for _ in range(60):
            m = invoke(app, "pro_library").get("meaning", {})
            if m.get("error"):
                break
            app.wait("false", 0.5)
        c(f"a failed download is said: {m.get('error')}", "could not be downloaded" in (m.get("error") or ""))
        c("and can be tried again", not m.get("on") and not m.get("starting"))
        on()
        t0 = time.time()
        for _ in range(240):
            m = invoke(app, "pro_library").get("meaning", {})
            if m.get("error") or (m.get("on") and not m.get("starting")):
                break
            app.wait("false", 0.5)
        c(f"tried again, the model is downloaded and checked in {time.time() - t0:.0f} s ({m.get('error') or 'no error'})", m.get("on") and not m.get("error"))
        models = os.listdir(os.path.join(data, "local", "models"))
        c("it is kept, and nothing half-downloaded is left", MODEL in models and not any(f.endswith(".part") for f in models))
        c("and turning on now downloads nothing", invoke(app, "pro_library").get("meaning", {}).get("here"))
    finally:
        app.close()
        server.shutdown()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
