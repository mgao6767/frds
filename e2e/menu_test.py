"""Check the native menu bar of a built frds.exe (Windows).

    python -X utf8 e2e/menu_test.py <frds.exe> <scratch-folder>

Run shell_test.py first: it builds the demo project this opens. Menu items
are chosen by posting WM_COMMAND to the window, which is what Windows sends
when an item is clicked, so the mouse is never moved.
"""

import ctypes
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
    ]:
        sub = tops[top]
        items = {label(sub, i): u.GetMenuItemID(sub, i) for i in range(u.GetMenuItemCount(sub))}
        u.PostMessageW(hwnd, WM_COMMAND, items[item], 0)
        app.check(f"native menu {top} > {item}", app.wait(check, 10))
finally:
    app.close()
print(f"\n{app.passes} passed, {len(app.failures)} failed")
sys.exit(1 if app.failures else 0)
