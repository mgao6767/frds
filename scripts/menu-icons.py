"""Draw the menu bar's icons from frds's own icons (src/shell/icons.css) as small PNG files.

Native menus take pictures, not the SVG the app's own menus draw, so the icons the menu bar uses are drawn
here in the app's webview, off screen, in an ink for light menus and one for dark, at 16 px (Windows, Linux)
and 32 px (macOS, which shows them at 16 points). The files go to src-tauri/icons/menu/, which
src-tauri/src/app_menu.rs includes. Run again after changing an icon or the list below:

    python -X utf8 scripts/menu-icons.py src-tauri/target/debug/frds.exe
"""

import base64
import os
import re
import shutil
import sys
import tempfile
import urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "e2e"))
from driver import App  # noqa: E402

# The icons the menu bar uses (see app_menu.rs).
NAMES = [
    "plus", "folder", "folder-plus", "close", "reopen", "gear", "copy", "search", "file", "palette", "monitor", "sun",
    "moon", "sidebar", "columns", "focus", "split", "lineage", "query", "timeline", "list", "zoom-in", "zoom-out",
    "zoom-reset", "arrow-left", "arrow-right", "tab-next", "tab-prev", "refresh", "pause", "play", "variable", "key",
    "puzzle", "keyboard", "info",
]
# Near the menus' own text: a little softer than it, as the app's menus draw their icons.
INKS = {"light": "#3a3a3a", "dark": "#d6d6d6"}
# Thin lines fade at 16 px: a little heavier there.
SIZES = {16: "1.9", 32: "1.7"}

root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
css = open(os.path.join(root, "src", "shell", "icons.css"), encoding="utf-8").read()
svgs = {m.group(1): urllib.parse.unquote(m.group(2)) for m in re.finditer(r'\.ico-([a-z-]+) \{ --ico: url\("data:image/svg\+xml,(.*?)"\)', css)}
missing = [n for n in NAMES if n not in svgs]
if missing:
    sys.exit(f"no such icons: {missing}")

out = os.path.join(root, "src-tauri", "icons", "menu")
os.makedirs(out, exist_ok=True)
data = tempfile.mkdtemp(prefix="frds-menu-icons-")
app = App(os.path.abspath(sys.argv[1]), data_dir=data)
try:
    app.wait("!!document.body", 120)
    draw = """async (svg, px) => {
      const img = new Image();
      img.src = 'data:image/svg+xml,' + encodeURIComponent(svg);
      await img.decode();
      const c = document.createElement('canvas');
      c.width = c.height = px;
      c.getContext('2d').drawImage(img, 0, 0, px, px);
      return c.toDataURL('image/png').split(',')[1];
    }"""
    for name in NAMES:
        for theme, ink in INKS.items():
            for px, width in SIZES.items():
                svg = svgs[name].replace("stroke='black'", f"stroke='{ink}'").replace("stroke-width='1.7'", f"stroke-width='{width}'")
                png = app.js(f"({draw})({svg!r}, {px})")
                suffix = "" if px == 16 else "@2x"
                with open(os.path.join(out, f"{name}-{theme}{suffix}.png"), "wb") as f:
                    f.write(base64.b64decode(png))
    print(f"{len(NAMES) * len(INKS) * len(SIZES)} icons written to {out}")
finally:
    app.close()
    shutil.rmtree(data, ignore_errors=True)
