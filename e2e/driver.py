"""Drive a running frds window through the WebView2 DevTools protocol.

The app is started with its own data folder (FRDS_DATA_DIR) so checks never
touch a user's projects, tags or notes, and with a remote debugging port so
the page can be inspected and clicked without moving the real mouse.
"""

import base64
import json
import os
import subprocess
import time
import urllib.request

import websocket  # pip install websocket-client

PORT = 9333


class App:
    def __init__(self, exe, args=(), data_dir=None, env=None):
        e = dict(os.environ)
        e["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = f"--remote-debugging-port={PORT}"
        if data_dir:
            e["FRDS_DATA_DIR"] = data_dir
            # A browser profile of its own, so page storage never mixes with a real one.
            e["WEBVIEW2_USER_DATA_FOLDER"] = os.path.join(data_dir, "webview")
        e.update(env or {})
        self.proc = subprocess.Popen([exe, *args], env=e)
        self.ws = websocket.create_connection(self._target(), suppress_origin=True)
        self._id = 0
        self.failures = []
        self.passes = 0

    def _target(self):
        for _ in range(60):
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                for p in pages:
                    if p.get("type") == "page":
                        return p["webSocketDebuggerUrl"]
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError("no DevTools target")

    def close(self):
        try:
            self.ws.close()
        finally:
            self.proc.kill()
            self.proc.wait()

    def cdp(self, method, params=None):
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
        while True:
            r = json.loads(self.ws.recv())
            if r.get("id") == self._id:
                return r

    def js(self, expr):
        r = self.cdp("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})["result"]
        if "exceptionDetails" in r:
            raise RuntimeError(json.dumps(r["exceptionDetails"])[:400])
        return r["result"].get("value")

    def wait(self, cond, timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if self.js(cond):
                    return True
            except RuntimeError:
                pass
            time.sleep(0.25)
        return False

    def check(self, name, ok):
        if ok:
            self.passes += 1
            print(f"PASS {name}")
        else:
            self.failures.append(name)
            print(f"FAIL {name}")
        return ok

    def text(self, sel):
        return self.js(f"(document.querySelector({json.dumps(sel)}) || {{}}).innerText || ''")

    def click(self, sel, contains=None):
        return self.js(
            f"""(() => {{ const el = [...document.querySelectorAll({json.dumps(sel)})]
                 .find(e => {json.dumps(contains)} === null || e.innerText.includes({json.dumps(contains)}));
               if (!el) return false; el.click(); return true; }})()"""
        )

    def dblclick(self, sel, contains=None):
        return self.js(
            f"""(() => {{ const el = [...document.querySelectorAll({json.dumps(sel)})]
                 .find(e => {json.dumps(contains)} === null || e.innerText.includes({json.dumps(contains)}));
               if (!el) return false; el.dispatchEvent(new MouseEvent('dblclick', {{bubbles: true}})); return true; }})()"""
        )

    def type(self, sel, value):
        return self.js(
            f"""(() => {{ const el = document.querySelector({json.dumps(sel)});
               const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
               Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, {json.dumps(value)});
               el.dispatchEvent(new Event('input', {{bubbles: true}})); return true; }})()"""
        )

    def key(self, sel, key):
        return self.js(
            f"""(() => {{ const el = {('document.querySelector(' + json.dumps(sel) + ')') if sel else 'document.activeElement || document.body'};
               el.dispatchEvent(new KeyboardEvent('keydown', {{key: {json.dumps(key)}, bubbles: true}})); return true; }})()"""
        )

    def press(self, key, code, vk, modifiers=0):
        """A real key press, through the browser's input pipeline."""
        for kind in ("rawKeyDown", "keyUp"):
            self.cdp("Input.dispatchKeyEvent", {"type": kind, "key": key, "code": code,
                                                 "windowsVirtualKeyCode": vk, "modifiers": modifiers})

    def mouse(self, x, y, clicks=1, button="left"):
        for n in range(1, clicks + 1):
            for kind in ("mousePressed", "mouseReleased"):
                self.cdp("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": button, "clickCount": n})

    def screenshot(self, path):
        data = self.cdp("Page.captureScreenshot", {"format": "png"})["result"]["data"]
        with open(path, "wb") as f:
            f.write(base64.b64decode(data))

    def emulate_dark(self, dark):
        self.cdp("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "dark" if dark else "light"}]})
