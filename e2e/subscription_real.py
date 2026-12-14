"""frds Pro's subscription key against Polar's sandbox, the real service with
test money. Not part of the usual run: it needs the network, a sandbox
organisation, a licence-key benefit granted to a test customer, and the Polar
CLI signed in to the sandbox (it ends and restores the grant).

Usage: python e2e/subscription_real.py <frds.exe> <scratch-dir> <key-file> <organisation-id> <grant-id> [polar-cli]
"""

import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, invoke_error  # noqa: E402

SANDBOX = "https://sandbox-api.polar.sh"


def main(exe, scratch, key_file, org, grant, cli="polar"):
    with open(key_file, encoding="utf-8") as f:
        key = f.read().strip()
    polar = lambda *a: subprocess.run([cli, *a, "--json"], capture_output=True, text=True)
    data = os.path.join(scratch, "subscription-real-data")
    shutil.rmtree(data, ignore_errors=True)
    env = {"FRDS_POLAR_API": SANDBOX, "FRDS_POLAR_ORG": org}
    activation = os.path.join(data, "licence-activation.json")

    def week_on():
        with open(activation, encoding="utf-8") as f:
            a = json.load(f)
        a["checked"] = int(time.time()) - 8 * 86400
        with open(activation, "w", encoding="utf-8") as f:
            json.dump(a, f)

    app = App(exe, data_dir=data, env=env)
    passes, failures = 0, []
    try:
        c = app.check
        app.wait("!!document.querySelector('.welcome')", 60)
        c("an unknown key is refused by Polar", "does not know this key" in (invoke_error(app, "set_licence", {"key": "FRDS-00000000-0000-4000-8000-000000000000"}) or ""))
        l = invoke(app, "set_licence", {"key": key})
        c("the sandbox key activates on this computer", l and l["subscription"] is True)
        c("and frds Pro is on", invoke(app, "licence_status")["licence"] is not None)

        week_on()
        c("a week on, the check finds it still holds", invoke(app, "check_licence") is False and invoke(app, "licence_status")["licence"] is not None)

        r = polar("benefit_grants", "revoke", grant, "--confirm")
        c("(the grant is ended at Polar)", r.returncode == 0)
        time.sleep(5)
        week_on()
        c("when the subscription has ended, the check turns frds Pro off", invoke(app, "check_licence") is True)
        status = invoke(app, "licence_status")
        c("saying why", status["licence"] is None and "no longer works on this computer" in (status["problem"] or ""))
    finally:
        polar("benefit_grants", "update", grant, "--manually-revoked-at", "null")
        time.sleep(5)
        passes += app.passes
        failures += app.failures

    try:
        # Renewed: the next check (an ended key is asked about at every start) brings Pro back, on the same place.
        before = json.load(open(activation, encoding="utf-8"))["activationId"]
        app.check("once renewed, the next check turns frds Pro back on by itself", invoke(app, "check_licence") is True and invoke(app, "licence_status")["licence"] is not None)
        app.check("on the same place, without taking another", json.load(open(activation, encoding="utf-8"))["activationId"] == before)
        l = invoke(app, "set_licence", {"key": key})
        app.check("entering the same key again keeps that place too", l and l["subscription"] is True and json.load(open(activation, encoding="utf-8"))["activationId"] == before)
        invoke(app, "remove_licence")
        app.check("removing it frees the place", invoke(app, "licence_status") == {"licence": None, "problem": None})
    finally:
        passes, failures = app.passes, app.failures
        app.close()

    print(f"\n{passes} passed, {len(failures)} failed")
    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:7]))
