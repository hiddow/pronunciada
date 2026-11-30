"""Write the Pronunciada logo as SVG outlines (no font needed to display it).

    python scripts/graphics/make_logo.py

The mark is /p/: the way a linguist writes the sound p, and the first sound of the name. In the
logo the slashes hold the first letter of the name itself, /p/ronunciada. The lettering is Geist
at weight 560 with tightened spacing. Outputs, in docs/assets/: logo-light.svg and logo-dark.svg (mark and name, for light
and dark backgrounds), logo-mark.svg (the mark alone) and avatar.png (the mark on a dark tile,
for a profile picture). In site/assets/: logo-light.svg, logo-dark.svg, favicon.svg and
apple-touch-icon.png.
"""
from __future__ import annotations

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen

from common import ROOT, fonts

WEIGHT = 560
TRACKING = -0.022      # em


def outline(text: str, weight: float = WEIGHT, tracking: float = TRACKING):
    """Return (svg path data, advance width, ascent, descent) in font units, y down."""
    blob = hb.Blob.from_file_path(str(fonts() / "Geist.ttf"))
    face = hb.Face(blob)
    font = hb.Font(face)
    font.set_variations({"wght": weight})
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"kern": True, "liga": False})
    upem = face.upem
    x = 0.0
    parts = []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        pen = SVGPathPen(None)
        font.draw_glyph_with_pen(info.codepoint, pen)
        d = pen.getCommands()
        if d:
            parts.append(f'<path transform="translate({x + pos.x_offset:.1f} 0) scale(1 -1)" d="{d}"/>')
        x += pos.x_advance + tracking * upem
    x -= tracking * upem
    ext = font.get_font_extents("ltr")
    return "".join(parts), x, ext.ascender, -ext.descender, upem


SHAPE = (0.5, None, 1.0, 0.72, 0.4)        # the earlier mark (a waveform with one bar shrunk to a dot); the film still draws it
ON_LIGHT, ON_DARK = ("#1d4ed8", "#0ea5a0"), ("#7db8ff", "#5eead4")      # the slashes' gradient, top to bottom

# The slash, in em: from above the ascender to the foot of the descender, leaning right, as heavy as a stem.
TOP, BOTTOM, LEAN, STROKE = -0.79, 0.215, 0.25, 0.098
TUCK = 0.105                               # how far a letter sits under the lean of the slash beside it


def slashes(upem: float, grad, uid: str = "pron-slash") -> str:
    return (f'<linearGradient id="{uid}" gradientUnits="userSpaceOnUse" x1="0" y1="{TOP * upem:.0f}" x2="0" y2="{BOTTOM * upem:.0f}">'
            f'<stop offset="0" stop-color="{grad[0]}"/><stop offset="1" stop-color="{grad[1]}"/></linearGradient>')


def slash(x: float, upem: float, uid: str = "pron-slash") -> tuple[str, float]:
    """One slash with its foot at x. Returns (svg, advance)."""
    w = STROKE * upem
    return (f'<path d="M{x + w / 2 + LEAN * upem:.0f} {TOP * upem + w / 2:.0f} L{x + w / 2:.0f} {BOTTOM * upem - w / 2:.0f}" '
            f'stroke="url(#{uid})" stroke-width="{w:.0f}" stroke-linecap="round" fill="none"/>', (LEAN + STROKE) * upem)


def phoneme(color: str, grad, uid: str = "pron-slash") -> tuple[str, float, float]:
    """/p/, the way a linguist writes the sound p, with its left edge at x = 0 and the baseline at y = 0.
    Returns (svg, width, upem)."""
    paths, adv, _, _, upem = outline("p")
    out, x = [slashes(upem, grad, uid)], 0.0
    piece, a = slash(x, upem, uid)
    out.append(piece)
    x += a - TUCK * upem
    out.append(f'<g fill="{color}" transform="translate({x:.0f} 0)">{paths}</g>')
    x += adv - TUCK * upem
    piece, a = slash(x, upem, uid)
    out.append(piece)
    return "".join(out), x + a, upem


def wordmark(color: str, with_mark: bool = True) -> str:
    """The logo: the name with its first sound between slashes, /p/ronunciada. `color` is the lettering; the
    slashes' gradient follows it. with_mark=False gives the plain name."""
    light = color.lower() in ("#fff", "#ffffff")
    if not with_mark:
        paths, width, _, _, upem = outline("Pronunciada")
        body = f'<g fill="{color}">{paths}</g>'
    else:
        mark, x, upem = phoneme(color, ON_DARK if light else ON_LIGHT)
        rest, adv, _, _, _ = outline("ronunciada")
        x -= 0.085 * upem
        body = f'{mark}<g fill="{color}" transform="translate({x:.0f} 0)">{rest}</g>'
        width = x + adv
    top, bottom = (-TOP + 0.02) * upem, (BOTTOM + 0.02) * upem
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {-top:.0f} {width:.0f} {top + bottom:.0f}" '
            f'role="img" aria-label="Pronunciada">{body}</svg>\n')


def tile(background: str | None = "#0b0b0c", size: int = 100, big: bool = False) -> str:
    """The mark alone, /p/: on a rounded dark tile (favicon, profile picture) or, with background=None, in black.
    big: the larger mark used for site icons, which search results show at about 18 px inside a circle; it
    still fits inside the circle inscribed in the tile."""
    color, grad = ("#fff", ON_DARK) if background else ("#000", ON_LIGHT)
    mark, width, upem = phoneme(color, grad)
    k = (0.60 if big else 0.54) * size / ((BOTTOM - TOP) * upem)
    x = (size - width * k) / 2
    y = size / 2 - (TOP + BOTTOM) / 2 * upem * k
    back = f'<rect width="{size}" height="{size}" rx="{0.24 * size:.0f}" fill="{background}"/>' if background else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" role="img" aria-label="Pronunciada">{back}'
            f'<g transform="translate({x:.2f} {y:.2f}) scale({k:.5f})">{mark}</g></svg>\n')


if __name__ == "__main__":
    from common import render
    docs, site = ROOT / "docs/assets", ROOT / "site/assets"
    for folder in (docs, site):
        (folder / "logo-light.svg").write_text(wordmark("#000000"), encoding="utf-8")
        (folder / "logo-dark.svg").write_text(wordmark("#ffffff"), encoding="utf-8")
    (docs / "logo-mark.svg").write_text(tile(None), encoding="utf-8")
    (site / "favicon.svg").write_text(tile(big=True), encoding="utf-8")
    square = "<!doctype html><html><body style='margin:0;background:#0b0b0c'>" + tile().replace("<svg ", "<svg width='256' height='256' ") + "</body></html>"
    render(square, docs / "avatar.png", 256, 256, scale=2)

    def icon(px: int, out):
        """The site icon as an opaque square PNG of px x px: iOS and search engines round or crop it themselves."""
        page = ("<!doctype html><html><body style='margin:0;background:#0b0b0c'>"
                + tile(big=True).replace("<svg ", f"<svg width='{px}' height='{px}' ") + "</body></html>")
        render(page, out, px, px, scale=1)

    icon(180, site / "apple-touch-icon.png")
    icon(192, site / "icon-192.png")
    icon(48, site / "favicon-48.png")
    # /favicon.ico at the site root, which crawlers request without reading the page
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(site / "favicon-48.png"), str(site.parent / "favicon.ico")], check=True)
    (site / "favicon-48.png").unlink()
    print("wrote logo-light.svg, logo-dark.svg, logo-mark.svg, favicon.svg, icon-192.png, "
          "apple-touch-icon.png, ../favicon.ico and avatar.png")
