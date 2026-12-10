"""The Windows installers' artwork, drawn from the app's icon.

    python scripts/installer-art.py

Writes src-tauri/installer/*.bmp. Windows enlarges or shrinks a bitmap crudely, so the
setup's sidebar and header are drawn at their size (what NSIS checks) and at three times
it, which the setup shrinks smoothly to the size the display shows them at
(installer/hooks.nsh). The MSI's two images are drawn once, at twice their size.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ICON = Image.open(ROOT / "src-tauri/icons/icon.png").convert("RGBA")
OUT = ROOT / "src-tauri/installer"
A, B = (88, 28, 255), (91, 200, 240)  # the icon's two ends
INK, SOFT = (24, 22, 48), (70, 70, 95)
K = 4  # drawn this many times larger, then shrunk smoothly to each size


def font(px, bold=True):
    return ImageFont.truetype("C:/Windows/Fonts/" + ("seguisb.ttf" if bold else "segoeui.ttf"), int(px))


def put(img, size, xy):
    i = ICON.resize((size, size), Image.LANCZOS)
    img.paste(i, xy, i)


def panel(w, h):
    """A pale wash of the icon's colours, top left to bottom right."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            t = (x / w + y / h) / 2
            c = [a + (b - a) * t for a, b in zip(A, B)]
            px[x, y] = tuple(int(255 - (255 - v) * 0.14) for v in c)
    return img


def word(d, xy, text, px, anchor="mm", fill=INK, bold=True):
    d.text(xy, text, font=font(px, bold), fill=fill, anchor=anchor)


def sidebar(tagline=True):
    """The welcome and finish pages' 164x314 sidebar, at K times."""
    s = panel(164 * K, 314 * K)
    d = ImageDraw.Draw(s)
    put(s, 104 * K, (30 * K, 70 * K))
    word(d, (82 * K, 205 * K), "frds", 30 * K)
    if tagline:
        word(d, (82 * K, 238 * K), "Financial Research", 12 * K, bold=False, fill=SOFT)
        word(d, (82 * K, 254 * K), "Data Services", 12 * K, bold=False, fill=SOFT)
    return s


def header():
    """The other pages' 150x57 header, at K times, on white."""
    h = Image.new("RGB", (150 * K, 57 * K), "white")
    d = ImageDraw.Draw(h)
    put(h, 40 * K, (10 * K, 8 * K))
    word(d, (60 * K, 28 * K), "frds", 22 * K, anchor="lm")
    return h


def sized(img, w, h, scale):
    return img.resize((round(w * scale / 100), round(h * scale / 100)), Image.LANCZOS)


big_side, big_head = sidebar(), header()
for suffix, s in (("", 100), ("-300", 300)):
    sized(big_side, 164, 314, s).save(OUT / f"nsis-sidebar{suffix}.bmp")
    sized(big_head, 150, 57, s).save(OUT / f"nsis-header{suffix}.bmp")

# The MSI's banner (493x58; its text sits on the left, so the icon goes right) and its
# welcome page (493x312; the left 164 px show, its text covers the rest), at twice the size.
banner = Image.new("RGB", (493 * 2, 58 * 2), "white")
put(banner, 42 * 2, ((493 - 42 - 10) * 2, 8 * 2))
banner.save(OUT / "msi-banner.bmp")
dialog = Image.new("RGB", (493 * 2, 312 * 2), "white")
dialog.paste(sized(sidebar(tagline=False).crop((0, 0, 164 * K, 312 * K)), 164, 312, 200), (0, 0))
dialog.save(OUT / "msi-dialog.bmp")
