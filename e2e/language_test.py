"""End-to-end check of the interface in Simplified Chinese, run against a
built frds.exe after shell_test.py (it opens the demo project that builds).

    python -X utf8 e2e/language_test.py <frds.exe> <scratch-folder>

Switches the language in Settings, checks the window, the menu bar and a
message from the Rust side, checks that the search choices still filter,
saves screenshots of the main screens to <scratch>/language-shots for a
person to look over, then switches back to English.
"""

import ctypes
import json
import os
import shutil
import sys
from ctypes import wintypes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, invoke_error, menu  # noqa: E402

u = ctypes.WinDLL("user32")
u.GetMenu.restype = wintypes.HMENU
u.GetMenuStringW.argtypes = [wintypes.HMENU, wintypes.UINT, wintypes.LPWSTR, ctypes.c_int, wintypes.UINT]
MF_BYPOSITION = 0x400

BODY = ".tab-body:not([hidden])"


def main_window(pid):
    """The process's window that has the menu bar."""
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


def menu_titles(app):
    """The titles of the window's menu bar, as Windows draws them."""
    hwnd = main_window(app.proc.pid)
    if not hwnd:
        return []
    bar = u.GetMenu(hwnd)
    out = []
    for i in range(u.GetMenuItemCount(bar)):
        buf = ctypes.create_unicode_buffer(64)
        u.GetMenuStringW(bar, i, buf, 64, MF_BYPOSITION)
        out.append(buf.value)
    return out


def open_result(app, query, name):
    """Open a file by searching for it and double-clicking its result."""
    app.type(".toolbar-search", query)
    app.key(".toolbar-search", "Enter")
    hit = f"[...document.querySelectorAll('{BODY} .hit')].find(h => h.querySelector('strong')?.innerText === {json.dumps(name)})"
    app.wait(f"!!{hit}", 20)
    app.js(f"{hit}.dispatchEvent(new MouseEvent('dblclick', {{bubbles: true}}))")


def set_language(app, lang):
    s = invoke(app, "get_settings")
    invoke(app, "set_settings", {"settings": {**s, "language": lang}})


def main(exe, scratch):
    demo = os.path.join(scratch, "shell-demo")
    if not os.path.isdir(demo):
        # Not a pass: nothing was checked.
        print("NOT RUN: run shell_test.py first, with the same scratch folder; it builds the demo project")
        return 2
    data = os.path.join(scratch, "language-data")
    shots = os.path.join(scratch, "language-shots")
    shutil.rmtree(data, ignore_errors=True)
    shutil.rmtree(shots, ignore_errors=True)
    os.makedirs(shots)
    app = App(exe, args=[demo], data_dir=data)
    c = app.check
    try:
        c("the window opens in English, as pinned", app.wait("document.documentElement.lang === 'en'", 30))
        app.wait("[...document.querySelectorAll('.activity-item')].some(b => b.innerText.includes('Search'))", 30)
        c("the menu bar is in English", app.wait("true") and menu_titles(app)[:2] == ["File", "Edit"])

        set_language(app, "zh-CN")
        c("choosing 简体中文 switches the window", app.wait("document.documentElement.lang === 'zh-CN'", 10))
        c("the toolbar is in Chinese", app.wait("[...document.querySelectorAll('.activity-item')].some(b => b.innerText.includes('搜索'))", 10))
        c("and the menu bar", app.wait("true") and menu_titles(app)[:2] == ["文件", "编辑"])
        err = invoke_error(app, "open_with_default", {"path": os.path.join(demo, "code", "01_clean.do")})
        c("messages from the Rust side are in Chinese", "frds 只在其他程序中打开数据" in (err or ""))
        c("frds's own check on a query is in Chinese", "这里只能运行读取数据的查询" in (invoke_error(app, "run_query", {"sql": "SELEC 1"}) or ""))
        duck = invoke_error(app, "run_query", {"sql": "SELECT 1 +"}) or ""
        c("errors from DuckDB are left as DuckDB words them", "syntax error" in duck.lower())
        app.screenshot(os.path.join(shots, "1-home.png"))

        # Search: the choices are translated, but still send the same filters.
        app.type(".toolbar-search", "leverage")
        app.key(".toolbar-search", "Enter")
        chip = lambda label: f"[...document.querySelectorAll('{BODY} .chip-choice')].find(b => b.innerText.startsWith({json.dumps(label)}))"
        c("search choices are in Chinese", app.wait(f"!!{chip('脚本')}", 20))
        app.js(f"{chip('脚本')}.click()")
        c("and still narrow the results", app.wait(
            f"document.querySelectorAll('{BODY} .hit').length > 0 && [...document.querySelectorAll('{BODY} .hit strong')].every(s => /\\.(do|py|R|sql|ipynb)$/.test(s.innerText))", 20))
        c("the result count is in Chinese", app.wait(f"/个结果/.test(document.querySelector('{BODY} .hits-head')?.innerText || '')", 10))
        app.screenshot(os.path.join(shots, "2-search.png"))
        app.js(f"[...document.querySelectorAll('{BODY} .refine .link')].pop()?.click()")

        # A dataset, a script, lineage and Settings, for a person to look over.
        open_result(app, "crsp_msf", "crsp_msf.csv")
        app.wait(f"!!document.querySelector('{BODY} canvas')", 30)
        app.screenshot(os.path.join(shots, "3-dataset.png"))
        open_result(app, "leverage", "01_clean.do")
        c("a script's side panel is in Chinese", app.wait(f"/设置的列/.test(document.querySelector('{BODY} .schema.io')?.innerText || '')", 20))
        app.screenshot(os.path.join(shots, "4-script.png"))
        open_result(app, "name:main.pdf", "main.pdf")
        c("viewers get the language too", app.wait(
            f"document.querySelector('{BODY} .frds-pdf input.find')?.placeholder === '在文档中查找'", 30))
        menu(app, "open-lineage")
        c("lineage is in Chinese", app.wait(f"/整个项目|失效链接/.test(document.querySelector('{BODY} .lineage')?.innerText || '')", 20))
        app.screenshot(os.path.join(shots, "5-lineage.png"))
        menu(app, "settings")
        c("Settings is in Chinese", app.wait(f"/语言/.test(document.querySelector('{BODY} .settings-view')?.innerText || '')", 20))
        app.screenshot(os.path.join(shots, "6-settings.png"))

        set_language(app, "en")
        c("switching back to English works", app.wait("document.documentElement.lang === 'en'", 10)
          and app.wait("[...document.querySelectorAll('.activity-item')].some(b => b.innerText.includes('Search'))", 10))
        c("the menu bar too", app.wait("true") and menu_titles(app)[:2] == ["File", "Edit"])
    finally:
        app.close()
    passes, failures = app.passes, list(app.failures)

    # With no language chosen, frds follows the computer.
    fresh = os.path.join(scratch, "language-system")
    shutil.rmtree(fresh, ignore_errors=True)
    os.makedirs(fresh)
    with open(os.path.join(fresh, "settings.json"), "w") as f:
        f.write("{}")
    app = App(exe, args=[demo], data_dir=fresh)
    try:
        system = app.wait("!!window.__TAURI_INTERNALS__ && !!document.querySelector('.toolbar')", 30) and invoke(app, "system_language")
        app.check(f"with no language chosen, the window follows the computer ({system})",
                  app.wait(f"document.documentElement.lang === {json.dumps(system)}", 30))
        passes, failures = passes + app.passes, failures + app.failures
    finally:
        app.close()
    print(f"\nscreenshots in {shots}")
    print(f"\n{passes} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
