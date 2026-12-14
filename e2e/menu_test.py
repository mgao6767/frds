"""Check the native menu bar of a built frds.exe (Windows).

    python -X utf8 e2e/menu_test.py <frds.exe> <scratch-folder>

Run shell_test.py first: it builds the demo project this opens. Menu items
are chosen by posting WM_COMMAND to the window, which is what Windows sends
when an item is clicked, so the mouse is never moved.
"""

import ctypes
import json
import time
import os
import shutil
import sys
from ctypes import wintypes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driver import App  # noqa: E402

u = ctypes.WinDLL("user32", use_last_error=True)
u.GetMenu.restype = wintypes.HMENU
u.GetSubMenu.restype = wintypes.HMENU
u.GetSubMenu.argtypes = [wintypes.HMENU, ctypes.c_int]
u.GetMenuItemCount.argtypes = [wintypes.HMENU]
u.GetMenuItemID.argtypes = [wintypes.HMENU, ctypes.c_int]
u.GetMenuItemID.restype = wintypes.UINT
u.GetMenuStringW.argtypes = [wintypes.HMENU, wintypes.UINT, wintypes.LPWSTR, ctypes.c_int, wintypes.UINT]
u.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
WM_COMMAND, MF_BYPOSITION = 0x0111, 0x400


def label(menu, i):
    buf = ctypes.create_unicode_buffer(256)
    u.GetMenuStringW(menu, i, buf, 256, MF_BYPOSITION)
    return buf.value.replace("&", "").split("\t")[0]


def main_window(pid):
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        p = wintypes.DWORD()
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == pid and u.GetMenu(hwnd):
            found.append(hwnd)
        return True

    u.EnumWindows(each, 0)
    return found[0] if found else None


WM_SYSCOMMAND, SC_KEYMENU, WM_KEYDOWN, WM_CANCELMODE = 0x0112, 0xF100, 0x0100, 0x001F
VK_DOWN, VK_ESCAPE = 0x28, 0x1B
u.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
gdi = ctypes.WinDLL("gdi32")


class MENUBARINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcBar", wintypes.RECT), ("hMenu", wintypes.HMENU),
                ("hwndMenu", wintypes.HWND), ("flags", wintypes.DWORD)]


def menu_bar_rect(hwnd):
    info = MENUBARINFO(cbSize=ctypes.sizeof(MENUBARINFO))
    u.GetMenuBarInfo(hwnd, -3, 0, ctypes.byref(info))  # OBJID_MENU
    return info.rcBar


def window_rect(hwnd):
    r = wintypes.RECT()
    u.GetWindowRect(hwnd, ctypes.byref(r))
    return r


def menu_popup(pid):
    """The drop-down menu window (class #32768) this process has open."""
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        p = wintypes.DWORD()
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        cls = ctypes.create_unicode_buffer(32)
        u.GetClassNameW(hwnd, cls, 32)
        if p.value == pid and cls.value == "#32768" and u.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    u.EnumWindows(each, 0)
    return found[0] if found else None


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


def brightness(hwnd, rect=None):
    """Median brightness (0-255) of a window as it draws itself, or of part of
    it. PrintWindow renders the window's own pixels, so other windows on top
    of it (the test window is rarely in front) do not matter."""
    r = window_rect(hwnd)
    w, h = r.right - r.left, r.bottom - r.top
    wdc = u.GetWindowDC(hwnd)
    mdc = gdi.CreateCompatibleDC(wdc)
    bmp = gdi.CreateCompatibleBitmap(wdc, w, h)
    gdi.SelectObject(mdc, bmp)
    u.PrintWindow(hwnd, mdc, 2)  # PW_RENDERFULLCONTENT
    bi = BITMAPINFOHEADER(biSize=ctypes.sizeof(BITMAPINFOHEADER), biWidth=w, biHeight=-h, biPlanes=1, biBitCount=32)
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0)
    gdi.DeleteObject(bmp)
    gdi.DeleteDC(mdc)
    u.ReleaseDC(hwnd, wdc)
    x0, y0, x1, y1 = (0, 0, w, h) if rect is None else (rect.left - r.left, rect.top - r.top, rect.right - r.left, rect.bottom - r.top)
    vals = []
    for y in range(max(y0, 0), min(y1, h), 2):
        for x in range(max(x0, 0), min(x1, w), 4):
            i = (y * w + x) * 4
            vals.append((buf.raw[i] + buf.raw[i + 1] + buf.raw[i + 2]) / 3)
    return sorted(vals)[len(vals) // 2] if vals else -1


def dropdown(name, ok):
    """Windows opens a drop-down only for the window that has focus, and tests never take it from
    the person's own programs: unopened, its colour is left unchecked."""
    if drop_light is None and u.GetForegroundWindow() != hwnd:
        print(f"SKIPPED {name}: a drop-down opens only in the focused window, and the test window never takes focus")
    else:
        app.check(name, ok)


exe, S = sys.argv[1], sys.argv[2]
data = os.path.join(S, "menu-data")
shutil.rmtree(data, ignore_errors=True)
app = App(exe, args=[os.path.join(S, "shell-demo")], data_dir=data)
try:
    app.wait("/\\d+ files/.test(document.querySelector('.status-index')?.innerText || '')", 60)
    hwnd = main_window(app.proc.pid)
    bar = u.GetMenu(hwnd)
    tops = {label(bar, i): u.GetSubMenu(bar, i) for i in range(u.GetMenuItemCount(bar))}
    print("menu bar:", list(tops))
    app.check("the window has a native menu bar", list(tops)[:6] == ["File", "Edit", "View", "Go", "Index", "Help"])
    for top, item, check in [
        ("View", "Lineage", "document.querySelector('.tab.active .tab-title')?.innerText === 'Lineage'"),
        ("Help", "Keyboard Shortcuts", "document.querySelector('.tab.active .tab-title')?.innerText === 'Keyboard shortcuts'"),
        ("File", "Settings…", "document.querySelector('.tab.active .tab-title')?.innerText === 'Settings'"),
        ("View", "Focus Mode", "!!document.querySelector('.app.focus') && !!document.querySelector('.focus-bar .focus-exit')"),
    ]:
        sub = tops[top]
        items = {label(sub, i): u.GetMenuItemID(sub, i) for i in range(u.GetMenuItemCount(sub))}
        u.PostMessageW(hwnd, WM_COMMAND, items[item], 0)
        app.check(f"native menu {top} > {item}", app.wait(check, 10))

    # Colours: open the File menu as Alt would, and measure the menu bar and
    # the drop-down as they draw themselves.
    settings = json.loads(json.dumps(app.js("window.__TAURI_INTERNALS__.invoke('get_settings')")))
    for theme in ("dark", "light"):
        app.js(f"window.__TAURI_INTERNALS__.invoke('set_settings', {{settings: {json.dumps({**settings, 'theme': theme})}}})")
        time.sleep(1.0)
        bar_light = brightness(hwnd, menu_bar_rect(hwnd))
        u.PostMessageW(hwnd, WM_SYSCOMMAND, SC_KEYMENU, 0)
        time.sleep(0.3)
        u.PostMessageW(hwnd, WM_KEYDOWN, VK_DOWN, 0)
        popup = None
        for _ in range(20):
            time.sleep(0.15)
            popup = menu_popup(app.proc.pid)
            if popup:
                break
        drop_light = brightness(popup) if popup else None
        # Close the menu again.
        for _ in range(2):
            u.PostMessageW(hwnd, WM_KEYDOWN, VK_ESCAPE, 0)
            time.sleep(0.15)
        u.SendMessageW(hwnd, WM_CANCELMODE, 0, 0)
        print(f"{theme}: menu bar brightness {bar_light:.0f}, drop-down brightness {drop_light if drop_light is None else round(drop_light)}")
        if theme == "dark":
            app.check("in dark mode the menu bar is dark", bar_light < 90)
            dropdown("and so is its drop-down", drop_light is not None and drop_light < 90)
        else:
            app.check("in light mode the menu bar is light", bar_light > 160)
            dropdown("and so is its drop-down", drop_light is not None and drop_light > 160)
    app.js(f"window.__TAURI_INTERNALS__.invoke('set_settings', {{settings: {json.dumps(settings)}}})")
finally:
    app.close()
print(f"\n{app.passes} passed, {len(app.failures)} failed")
sys.exit(1 if app.failures else 0)
