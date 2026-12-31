"""Drive a running frds window through the WebView2 DevTools protocol.

The app is started with its own data folder (FRDS_DATA_DIR) so checks never
touch a user's projects, tags or notes, and with a remote debugging port so
the page can be inspected and clicked without moving the real mouse.
"""

import base64
import json
import os
import socket
import subprocess
import time
import urllib.request

import websocket  # pip install websocket-client

def free_port():
    """A port nothing listens on now. Each app gets its own, so one still
    closing (its browser outlives it by a second or so) never answers for the next."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def kill_tree(proc):
    """Stop the app and the browser processes it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    proc.kill()
    proc.wait()


class App:
    def __init__(self, exe, args=(), data_dir=None, env=None):
        e = dict(os.environ)
        self.port = free_port()
        # Off-screen windows still draw and run timers as if seen.
        e["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = (f"--remote-debugging-port={self.port} --disable-features=CalculateNativeWinOcclusion"
                                                       " --disable-backgrounding-occluded-windows --disable-renderer-backgrounding --disable-background-timer-throttling")
        # In the background: off-screen, never focused, no taskbar entry, tray icon or notification,
        # and nothing handed to another program (it is noted in handoffs.jsonl instead).
        e["FRDS_E2E_BACKGROUND"] = "1"
        if data_dir:
            e["FRDS_DATA_DIR"] = data_dir
            # A browser profile of its own, so page storage never mixes with a real one.
            e["WEBVIEW2_USER_DATA_FOLDER"] = os.path.join(data_dir, "webview")
            # The checks read English text, whatever the computer's language.
            settings = os.path.join(data_dir, "settings.json")
            if not os.path.exists(settings):
                os.makedirs(data_dir, exist_ok=True)
                with open(settings, "w", encoding="utf-8") as f:
                    json.dump({"language": "en"}, f)
        e.update(env or {})
        self.proc = subprocess.Popen([exe, *args], env=e)
        try:
            self.ws = websocket.create_connection(self._target(), suppress_origin=True)
        except Exception:
            kill_tree(self.proc)
            raise
        self._id = 0
        # DevTools events received while waiting for replies, oldest first.
        self.events = []
        self.failures = []
        self.passes = 0

    def _target(self):
        # A new browser profile (a fresh data folder) can take a while to set up.
        for _ in range(120):
            if self.proc.poll() is not None:
                raise RuntimeError(f"frds exited with code {self.proc.returncode} before showing a page")
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=5))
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
            kill_tree(self.proc)

    def cdp(self, method, params=None):
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
        while True:
            r = json.loads(self.ws.recv())
            if r.get("id") == self._id:
                return r
            if "method" in r:
                self.events.append(r)

    def js(self, expr):
        r = self.cdp("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        # Asked while the page loads, DevTools may answer with an error and no result: `wait` asks again.
        if "result" not in r:
            raise RuntimeError(json.dumps(r.get("error", r))[:400])
        r = r["result"]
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

    def reload(self, ready="true", timeout=60):
        """Load the page again and wait for `ready` on the new page: the old one, which may already meet it, is told apart by a mark."""
        try:
            self.js("window.__old_page = true; location.reload()")
        except RuntimeError:
            pass
        return self.wait(f"!window.__old_page && document.readyState === 'complete' && ({ready})", timeout)

    def check(self, name, ok, detail=None):
        """`detail`: what to print when it fails."""
        if ok:
            self.passes += 1
            print(f"PASS {name}")
        else:
            self.failures.append(name)
            print(f"FAIL {name}" + (f": {detail}" if detail is not None else ""))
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

    def drag(self, x0, y0, x1, y1):
        """Drag with the mouse, through the browser's own input and drag
        handling: press, move until a drag starts, then drop at (x1, y1).
        The real cursor is not moved."""
        self.cdp("Input.setInterceptDrags", {"enabled": True})
        self.events.clear()
        self.cdp("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x0, "y": y0, "button": "left", "buttons": 1, "clickCount": 1})
        data = None
        for i in range(1, 16):
            x, y = x0 + (x1 - x0) * i / 15, y0 + (y1 - y0) * i / 15
            self.cdp("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y, "button": "left", "buttons": 1})
            hit = [e for e in self.events if e["method"] == "Input.dragIntercepted"]
            if hit:
                data = hit[-1]["params"]["data"]
                break
        if data:
            for kind in ("dragEnter", "dragOver", "drop"):
                self.cdp("Input.dispatchDragEvent", {"type": kind, "x": x1, "y": y1, "data": data})
        self.cdp("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x1, "y": y1, "button": "left", "buttons": 0, "clickCount": 1})
        self.cdp("Input.setInterceptDrags", {"enabled": False})
        return data is not None

    def center(self, js_element, at="center"):
        """Where an element is on the page, for the mouse."""
        return self.js(f"""(() => {{ const r = ({js_element}).getBoundingClientRect();
            return [{'r.right - 12' if at == 'right' else 'r.left + r.width / 2'}, r.top + r.height / 2]; }})()""")

    def screenshot(self, path):
        data = self.cdp("Page.captureScreenshot", {"format": "png"})["result"]["data"]
        with open(path, "wb") as f:
            f.write(base64.b64decode(data))

    def emulate_dark(self, dark):
        self.cdp("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "dark" if dark else "light"}]})
