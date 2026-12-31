"""A release build (no installer), smoke-tested: it starts and indexes, the
library answers without Pro and Pro's refuses, Literature is packaged, and the
library's backup is made at start. The Pro library itself needs a real
licence key, which a release build alone accepts.

    python -X utf8 e2e/release_smoke.py <release frds.exe> <scratch folder>
"""
import os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driver import App
from shell_test import invoke, invoke_error
exe, scratch = sys.argv[1], sys.argv[2]
data = os.path.join(scratch, "release-data")
shutil.rmtree(data, ignore_errors=True)
root = scratch
app = App(exe, args=[root], data_dir=data, env={"FRDS_KEYRING_SERVICE": "frds-e2e-test"})
c = app.check
try:
    for _ in range(30):
        try:
            c("the release build starts and indexes", app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 120)); break
        except (KeyError, RuntimeError):
            app.wait("false", 1)
    c("the library answers without Pro", invoke(app, "library_count") == 0)
    c("and Pro's library refuses without a licence", invoke_error(app, "pro_library") is not None)
    ids = [p.get("id") for p in invoke(app, "list_plugins")]
    c("the Literature plugin is packaged in the release build", "frds.pro.literature" in ids)
    c("its backup was made at start", os.path.isdir(os.path.join(data, "library-backups")))
finally:
    app.close()
print(f"{app.passes} passed, {len(app.failures)} failed")
