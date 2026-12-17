"""frds Pro bought as a subscription: its key is activated with Polar, checked
again now and then, and freed when removed. Polar is played by a server on
this computer (development builds can be pointed at it), so nothing goes over
the network and no real key is used.

Usage: python e2e/subscription_test.py <frds.exe> <scratch-dir>
"""

import json
import os
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, invoke_error, menu  # noqa: E402

GOOD = "FRDS-11111111-2222-4333-8444-555555555555"
FULL = "FRDS-99999999-2222-4333-8444-555555555555"
ENDED = "FRDS-88888888-2222-4333-8444-555555555555"
OTHER = "FRDS-77777777-2222-4333-8444-555555555555"
ACTIVATED = {
    "id": "act-1", "license_key_id": "key-1", "label": "x", "meta": {}, "created_at": "2026-12-14T01:00:00Z",
    "license_key": {"id": "key-1", "created_at": "2026-12-10T09:00:00Z", "status": "granted", "limit_activations": 3,
                    "customer": {"name": "Sub Scriber", "email": "s@example.com"}},
}


class Polar:
    """What Polar is asked, and whether the subscription still holds."""

    def __init__(self):
        self.seen = []
        self.headers = {}
        self.revoked = False
        polar = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                what = self.path.rsplit("/", 1)[-1]
                polar.seen.append((what, body))
                polar.headers = self.headers  # looked up without regard to case, as HTTP has it
                if what == "activate":
                    status, out = (200, ACTIVATED) if body.get("key") == GOOD else (200, {**ACTIVATED, "id": "act-2"}) if body.get("key") == OTHER else (403, {"error": "NotPermitted", "detail": "limit"}) if body.get("key") in (FULL, ENDED) else (404, {"error": "ResourceNotFound", "detail": "no"})
                elif what == "validate":
                    status, out = (404, {"error": "ResourceNotFound", "detail": "revoked"}) if polar.revoked or body.get("key") == ENDED else (200, ACTIVATED["license_key"])
                else:
                    status, out = 204, None
                data = b"" if out is None else json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def asked(self, what):
        return [b for w, b in self.seen if w == what]


def enter(app, key):
    app.js(f"""(() => {{ const a = document.querySelector('#pro textarea');
        Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(a, {json.dumps(key)});
        a.dispatchEvent(new Event('input', {{bubbles: true}})); a.form.requestSubmit(); }})()""")


def main(exe, scratch):
    polar = Polar()
    data = os.path.join(scratch, "subscription-data")
    shutil.rmtree(data, ignore_errors=True)
    env = {"FRDS_POLAR_API": polar.address}
    passes, failures = 0, []

    app = App(exe, data_dir=data, env=env)
    try:
        c = app.check
        app.wait("!!document.querySelector('.welcome')", 60)
        menu(app, "licence")
        app.wait("!!document.querySelector('#pro textarea')", 20)
        c("the frds Pro page offers a free trial", "Start a free trial" in app.js("document.querySelector('#pro').innerText"))

        c("a key that is not frds's is refused without asking Polar", "not an frds Pro licence key" in (invoke_error(app, "set_licence", {"key": "hello"}) or "") and not polar.seen)
        enter(app, "FRDS-00000000-2222-4333-8444-555555555555")
        c("a key Polar does not know says so", app.wait("/does not know this key/.test(document.querySelector('#pro').innerText)", 20))
        enter(app, FULL)
        c("a key on as many computers as it allows says what to do", app.wait("/Remove it from a computer you no longer use/.test(document.querySelector('#pro').innerText)", 20))
        enter(app, ENDED)
        c("a key whose subscription has ended says so, not that it is on too many computers", app.wait("/subscription has ended. Renew it/.test(document.querySelector('#pro').innerText)", 20)
          and "Remove it from a computer" not in app.js("document.querySelector('#pro').innerText"))

        enter(app, GOOD + "\n")
        c("a subscription's key is activated and names who bought it", app.wait("/Licensed to Sub Scriber/.test(document.querySelector('#pro').innerText)", 20))
        c("as a subscription", "Subscription since 2026-12-10" in app.js("document.querySelector('#pro').innerText"))
        sent = polar.asked("activate")[-1]
        c("Polar is told the key, frds's organisation and this computer's name, and nothing else",
          sent.get("key") == GOOD and sent.get("organization_id") == "21081b5b-7f77-4e78-82ed-8507bfe9f694" and sent.get("label", "").startswith("frds") and set(sent) == {"key", "organization_id", "label"})
        c("it turns frds Pro on", invoke(app, "licence_status")["licence"]["subscription"] is True)
        c("and is not checked again within the week", invoke(app, "check_licence") is False and not [b for b in polar.asked("validate") if "activation_id" in b])
        c("Polar is told it is frds asking, and which version of its API frds expects", polar.headers.get("Polar-Version") == "2026-10" and polar.headers.get("User-Agent", "").startswith("frds/"))

        # Another key in its place.
        c("a key that fails to replace it leaves it on, and its place at Polar taken",
          "subscription has ended" in (invoke_error(app, "set_licence", {"key": ENDED}) or "") and invoke(app, "licence_status")["licence"] is not None and not polar.asked("deactivate"))
        invoke(app, "set_licence", {"key": OTHER})
        c("a key that replaces it frees the old key's place at Polar",
          polar.asked("deactivate") == [{"key": GOOD, "organization_id": "21081b5b-7f77-4e78-82ed-8507bfe9f694", "activation_id": "act-1"}])
        invoke(app, "set_licence", {"key": GOOD})
        c("and back again, the other's", polar.asked("deactivate")[-1] == {"key": OTHER, "organization_id": "21081b5b-7f77-4e78-82ed-8507bfe9f694", "activation_id": "act-2"}
          and invoke(app, "licence_status")["licence"] is not None)
    finally:
        passes += app.passes
        failures += app.failures
        app.close()

    # A week and more later, the subscription has ended: the check finds it so.
    file = os.path.join(data, "licence-activation.json")
    with open(file, encoding="utf-8") as f:
        a = json.load(f)
    a["checked"] = int(time.time()) - 8 * 86400
    with open(file, "w", encoding="utf-8") as f:
        json.dump(a, f)
    polar.revoked = True
    validated = len(polar.asked("validate"))

    app = App(exe, data_dir=data, env=env)
    try:
        c = app.check
        app.wait("!!document.querySelector('.welcome')", 60)
        c("a week on, frds asks Polar again by itself, a while after it starts", app.wait("document.title.length > 0", 5) and (time.sleep(12) or len(polar.asked("validate")) > validated))
        c("about this computer's activation", polar.asked("validate") and polar.asked("validate")[-1].get("activation_id") == "act-1")
        status = invoke(app, "licence_status")
        c("an ended subscription turns frds Pro off, saying why", status["licence"] is None and "no longer works on this computer" in (status["problem"] or ""))
        c("and the edition shown goes back to Lite", app.wait("!/Pro/.test(document.title)", 10))
        menu(app, "licence")
        app.wait("!!document.querySelector('#pro textarea')", 20)
        c("the frds Pro page says so, with a way to manage the subscription", app.wait("document.querySelector('#pro')?.innerText.includes('Manage subscription')", 10))
        c("and a way to remove the key", app.wait("document.querySelector('#pro')?.innerText.includes('Remove')", 5))

        polar.revoked = False
        asked = len(polar.asked("validate"))
        c("once renewed, the next check (made at once for an ended key) turns frds Pro back on", invoke(app, "check_licence") is True and invoke(app, "licence_status")["licence"] is not None and len(polar.asked("validate")) == asked + 1)

        invoke(app, "remove_licence")
        freed = polar.asked("deactivate")
        c("removing the key frees this computer's place at Polar", bool(freed) and freed[-1] == {"key": GOOD, "organization_id": "21081b5b-7f77-4e78-82ed-8507bfe9f694", "activation_id": "act-1"})
        c("and forgets it here", invoke(app, "licence_status") == {"licence": None, "problem": None} and not os.path.exists(file))
    finally:
        passes += app.passes
        failures += app.failures
        app.close()
        polar.server.shutdown()

    print(f"\n{passes} passed, {len(failures)} failed")
    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
