"""Draws the page's own typeface: the block letters painted on aircraft, with one paint style for each generation.

Every letter is a pen path on a box. `*` cuts a corner at 45 degrees, as sign painters do so that tape can mask it.
Run with fonttools, shapely and brotli installed:  python lettering/draw.py src/page/fonts
"""

from __future__ import annotations

import sys
from pathlib import Path

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import substring, unary_union

HEIGHT, WIDTH, CUT, SIDE = 700, 446, 104, 42

# name: (width, paths). Paths run between the centres of the outer strokes: 0,0 is bottom left, 1,1 top right.
GLYPHS: dict[str, tuple[float, str]] = {
    "A": (1, "0,-1 0,1* 1,1* 1,-1 | 0,.42 1,.42"),
    "B": (1, "0,.52 0,1 1,1* 1,.52* 0,.52 0,0 1,0* 1,.52* 0,.52"),
    "C": (1, "1,.68 1,1* 0,1* 0,0* 1,0* 1,.32"),
    "D": (1, "0,.5 0,1 1,1* 1,0* 0,0 0,.5"),
    "E": (0.92, "2,1 0,1 0,0 2,0 | 0,.52 .82,.52"),
    "F": (0.9, "2,1 0,1 0,-1 | 0,.5 .8,.5"),
    "G": (1, "1,.7 1,1* 0,1* 0,0* 1,0* 1,.46 .5,.46"),
    "H": (1, "0,-1 0,2 | 1,-1 1,2 | 0,.52 1,.52"),
    "I": (0, "0,-1 0,2"),
    "J": (0.94, "1,2 1,0* 0,0* 0,.34"),
    "K": (1.02, "0,-1 0,2 | -.1,.32 1.2,1.26 | .3,.62 1.33,-.36"),
    "L": (0.86, "0,2 0,0 2,0"),
    "M": (1.3, "0,-1 0,1 .5,.34 1,1 1,-1"),
    "N": (1.06, "0,-1 0,1 1,0 1,2"),
    "O": (1, "0,.5 0,1* 1,1* 1,0* 0,0* 0,.5"),
    "P": (1, "0,-1 0,1 1,1* 1,.44* 0,.44"),
    "Q": (1, "0,.5 0,1* 1,1* 1,0* 0,0* 0,.5 | .5,.36 1.4,-.315"),
    "R": (1, "0,-1 0,1 1,1* 1,.47* 0,.47 | .42,.52 1.19,-.37"),
    "S": (1, "1,.72 1,1* 0,1* 0,.52* 1,.52* 1,0* 0,0* 0,.28"),
    "T": (0.98, "-1,1 2,1 | .5,-1 .5,1"),
    "U": (1, "0,2 0,0* 1,0* 1,2"),
    "V": (1.06, "-.06,1.2 .5,-.06 1.06,1.2"),
    "W": (1.5, "-.04,1.2 .26,-.06 .5,.8 .74,-.06 1.04,1.2"),
    "X": (1.06, "-.14,-.16 1.14,1.16 | -.14,1.16 1.14,-.16"),
    "Y": (1.06, "-.14,1.2 .5,.42 1.14,1.2 | .5,-1 .5,.5"),
    "Z": (0.98, "-1,1 1,1 0,0 2,0"),
    "0": (0.96, "0,.5 0,1* 1,1* 1,0* 0,0* 0,.5"),
    "1": (0.36, "1,-1 1,1 -.5,.7"),
    "2": (0.96, "0,.72 0,1* 1,1* 1,.56* 0,.16 0,0 2,0"),
    "3": (0.96, "0,.72 0,1* 1,1* 1,.52* .3,.52 1,.52* 1,0* 0,0* 0,.28"),
    "4": (1.02, ".76,-1 .76,1 0,.3 2,.3"),
    "5": (0.96, "2,1 0,1 0,.58 1,.58* 1,0* 0,0* 0,.26"),
    "6": (0.96, "1,.74 1,1* 0,1* 0,0* 1,0* 1,.56* 0,.56"),
    "7": (0.94, "-1,1 1,1 1,.72 .4,.26 .4,-1"),
    "8": (0.96, "0,.76 0,1* 1,1* 1,.52* 0,.52* 0,.76 | 0,.26 0,.52* 1,.52* 1,0* 0,0* 0,.26"),
    "9": (0.96, "0,.26 0,0* 1,0* 1,1* 0,1* 0,.44* 1,.44"),
    ".": (0, "0,-1 0,.1"),
    ",": (0, "0,-.2 0,.1"),
    ":": (0, "0,-1 0,.1 | 0,.56 0,.8"),
    "!": (0, "0,-1 0,.06 | 0,.3 0,2"),
    "?": (0.9, "0,.7 0,1* 1,1* 1,.54* .5,.42 .5,.3 | .5,-1 .5,.06"),
    "-": (0.5, "-1,.5 2,.5"),
    "–": (0.8, "-1,.5 2,.5"),
    "%": (1.5, "0,.72 0,1* .4,1* .4,.56* 0,.56* 0,.72 | .6,.28 .6,.44* 1,.44* 1,0* .6,0* .6,.28 | .14,-.2 .86,1.2"),
    "×": (0.86, "-.1,.06 1.1,.94 | -.1,.94 1.1,.06"),
    "+": (0.8, "-1,.5 2,.5 | .5,.12 .5,.88"),
    "/": (0.7, "-.12,-.2 1.12,1.2"),
    "(": (0.24, "2,1 0,1* 0,0* 2,0"),
    ")": (0.24, "-1,1 1,1* 1,0* -1,0"),
    "’": (0, "0,.76 0,2"),
    "&": (1.06, "1,.5 1,0* 0,0* 0,.5* .8,.66 .8,1* .12,1* .12,.6 1.1,-.12"),
}
SPLIT = set("ABCDGOPQRSU0235689")  # letters that a stencil has to cut in two
OPEN_RIGHT, OPEN_LEFT = set("LFTVWY7K/"), set("TVWYJ/")


def pen(path: str, wide: float, stroke: float) -> object:
    """One pen path as a shape, with 45 degree corners where marked, trimmed to the letter's box."""
    half, points = stroke / 2, []
    for word in path.split():
        x, y = map(float, word.rstrip("*").split(","))
        points.append((half + x * (wide - stroke), half + y * (HEIGHT - stroke), word.endswith("*")))
    line: list[tuple[float, float]] = []
    for i, (x, y, cut) in enumerate(points):
        if not cut:
            line.append((x, y))
            continue
        for ox, oy, _ in (points[i - 1], points[i + 1]):
            far = ((ox - x) ** 2 + (oy - y) ** 2) ** 0.5
            t = min(CUT - stroke * 0.21, far * 0.4) / far
            line.append((x + (ox - x) * t, y + (oy - y) * t))
    return LineString(line).buffer(half, cap_style="flat", join_style="mitre", mitre_limit=6)


def letter(char: str, stroke: float) -> tuple[object, float]:
    share, paths = GLYPHS[char]
    wide = stroke if share == 0 else max(share * WIDTH, stroke * 1.9 if share > 0.3 else stroke * 1.5)
    thin = stroke * 0.72 if char == "%" else stroke
    shape = unary_union([pen(p, wide, thin) for p in paths.split("|")])
    return shape.intersection(box(0, -60 if char == "," else 0, wide, HEIGHT)), wide


def solid(char: str) -> tuple[object, float]:
    return letter(char, 132)


def outline(char: str) -> tuple[object, float]:
    shape, wide = letter(char, 138)
    return shape.difference(shape.buffer(-25, join_style="mitre")), wide


def stencil(char: str) -> tuple[object, float]:
    shape, wide = letter(char, 132)
    if char in SPLIT:
        low = 260 if char == "Q" else -80  # the tail of the Q already breaks its lower half
        shape = shape.difference(box(wide / 2 - 17, low, wide / 2 + 17, HEIGHT + 80))
    if char == "4":
        shape = shape.difference(box(wide * 0.3, 0, wide * 0.3 + 34, 330))
    return shape, wide


def grey(char: str) -> tuple[object, float]:
    return letter(char, 66)


def chalk(char: str) -> tuple[object, float]:
    """Only the dashed layout lines, before any paint."""
    shape, wide = letter(char, 132)
    marks = []
    for part in getattr(shape, "geoms", [shape]):
        for ring in (part.exterior, *part.interiors):
            count = max(4, round(ring.length / 58))
            step = ring.length / count
            dashes = [substring(ring, i * step, i * step + step * 0.62) for i in range(count)]
            marks += [d.buffer(9, cap_style="flat", join_style="mitre") for d in dashes]
    return unary_union(marks), wide


def shade(char: str) -> tuple[object, float]:
    """The dropped shadow on its own. It is drawn behind the solid letter in a second colour."""
    shape, wide = letter(char, 120)
    fall = unary_union([affinity.translate(shape, d, -d) for d in range(16, 47, 5)])
    return fall.difference(shape.buffer(13, join_style="mitre")), wide


def outlines(shape: object) -> object:
    draw = TTGlyphPen(None)
    parts = shape.geoms if isinstance(shape, MultiPolygon) else [shape] if isinstance(shape, Polygon) else []
    for part in parts:
        part = orient(part.simplify(0.4), -1)
        for ring in (part.exterior, *part.interiors):
            points = [(round(x), round(y)) for x, y in ring.coords[:-1]]
            draw.moveTo(points[0])
            for p in points[1:]:
                draw.lineTo(p)
            draw.closePath()
    return draw.glyph()


def build(style: str, make: object, folder: Path, back: object = None) -> None:
    names = {c: f"g{ord(c):04X}" for c in GLYPHS}
    order = [".notdef", "space", *names.values()] + ([f"{n}.back" for n in names.values()] if back else [])
    table, widths = {".notdef": outlines(box(0, 0, 1, 1)), "space": outlines(None)}, {".notdef": (500, 0), "space": (236, 0)}
    layers: dict[str, list[tuple[str, int]]] = {}
    for char, name in names.items():
        kinds = [(name, make), (f"{name}.back", back)] if back else [(name, make)]
        for n, f in kinds:
            shape, wide = f(char)
            shape = affinity.translate(shape, SIDE, 0)
            table[n] = outlines(shape)
            widths[n] = (round(wide + 2 * SIDE), round(shape.bounds[0]))
        if back:
            layers[name] = [(f"{name}.back", 0), (name, 0xFFFF)]
    cmap = {ord(c): n for c, n in names.items()} | {ord(c.lower()): names[c] for c in names if c.isalpha()}
    cmap |= {32: "space", 0xA0: "space", ord("'"): names["’"], ord("—"): names["–"], ord("−"): names["–"]}
    font = FontBuilder(1000, isTTF=True)
    font.setupGlyphOrder(order)
    font.setupCharacterMap(cmap)
    font.setupGlyf(table)
    font.setupHorizontalMetrics(widths)
    font.setupHorizontalHeader(ascent=820, descent=-180)
    font.setupOS2(sTypoAscender=820, sTypoDescender=-180, sTypoLineGap=0, usWinAscent=820, usWinDescent=180, sCapHeight=HEIGHT)
    font.setupNameTable({"familyName": f"TrueGain Tail {style}", "styleName": "Regular"})
    font.setupPost()
    pairs = [("L", "TVWY", -96), ("TVWY", "A", -14), ("P", "A", -10), ("L", "OCGQ0", -8), ("KRX", "OCGQ", -12), ("VWY", ".,", -70), ("T", ".,", -96), ("F", ".,", -90), ("P", ".,", -60), ("7", ".,", -40), ("LT", "–-", -50)]
    rules = "".join(f"  pos {names[a]} {names[b]} {v};\n" for left, right, v in pairs for a in left for b in right)
    addOpenTypeFeaturesFromString(font.font, f"feature kern {{\n{rules}}} kern;")
    if back:
        font.setupCOLR(layers)
        font.setupCPAL([[(1.0, 0.42, 0.17, 1.0)]])
    font.font.flavor = "woff2"
    path = folder / f"tail-{style.lower()}.woff2"
    font.save(path)
    print(path.name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    for name, make in (("Solid", solid), ("Outline", outline), ("Stencil", stencil), ("Grey", grey), ("Chalk", chalk)):
        build(name, make, target)
    build("Shade", lambda c: letter(c, 120), target, shade)
