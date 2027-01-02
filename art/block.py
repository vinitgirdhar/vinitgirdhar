"""Block lettering: every glyph is a skeleton on a 4x6 grid, thickened into straight-edged polygons.

Few points per letter is the whole point: the letters get projected through a 3D camera once per
keyframe, so an ordinary font's curves would make the files enormous.
"""
from functools import lru_cache

from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

STROKE = 1.2
GAP = 1.0

_O = [(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)]
_P = [(0, 6), (0, 0), (3, 0), (4, 1), (4, 2.6), (3, 3.6), (0, 3.6)]

# glyph: (width, [polyline, ...]); y grows downwards
GLYPHS = {
    "A": (4, [[(0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 6)], [(0, 3.7), (4, 3.7)]]),
    "B": (4, [[(0, 0), (3, 0), (4, 1), (4, 2.2), (3.2, 3), (4, 3.8), (4, 5), (3, 6), (0, 6), (0, 0)], [(0, 3), (3, 3)]]),
    "C": (4, [[(4, 1.2), (4, 1), (3, 0), (1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4.8)]]),
    "D": (4, [[(0, 0), (3, 0), (4, 1), (4, 5), (3, 6), (0, 6), (0, 0)]]),
    "E": (3.6, [[(3.6, 0), (0, 0), (0, 6), (3.6, 6)], [(0, 3), (2.6, 3)]]),
    "F": (3.6, [[(3.6, 0), (0, 0), (0, 6)], [(0, 3.1), (2.6, 3.1)]]),
    "G": (4, [[(4, 1.0), (3, 0), (1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 3.4), (2.9, 3.4)]]),
    "H": (4, [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]]),
    "I": (0, [[(0, 0), (0, 6)]]),
    "J": (3.6, [[(3.6, 0), (3.6, 5), (2.6, 6), (1, 6), (0, 5), (0, 4.6)]]),
    "K": (4, [[(0, 0), (0, 6)], [(4, 0), (4, 1), (2, 3), (4, 5), (4, 6)], [(0, 3), (2, 3)]]),
    "L": (3.4, [[(0, 0), (0, 6), (3.4, 6)]]),
    "M": (5.4, [[(0, 6), (0, 0)], [(5.4, 6), (5.4, 0)], [(0, 0), (2.7, 3), (5.4, 0)]]),
    "N": (4.2, [[(0, 6), (0, 0)], [(4.2, 6), (4.2, 0)], [(0, 0.6), (4.2, 5.4)]]),
    "O": (4, [_O]),
    "P": (4, [_P]),
    "Q": (4, [_O, [(2.6, 4.4), (4.2, 6)]]),
    "R": (4, [_P, [(1.8, 3.6), (4, 5.4), (4, 6)]]),
    "S": (4, [[(4, 1.0), (3, 0), (1, 0), (0, 1), (0, 2), (1, 3), (3, 3), (4, 4), (4, 5), (3, 6), (1, 6), (0, 5)]]),
    "T": (4.2, [[(0, 0), (4.2, 0)], [(2.1, 0), (2.1, 6)]]),
    "U": (4, [[(0, 0), (0, 5), (1, 6), (3, 6), (4, 5), (4, 0)]]),
    "V": (4.4, [[(0, 0), (0, 3.4), (2.2, 6), (4.4, 3.4), (4.4, 0)]]),
    "W": (5.8, [[(0, 0), (0, 5), (1, 6), (1.9, 6), (2.9, 5), (3.9, 6), (4.8, 6), (5.8, 5), (5.8, 0)], [(2.9, 5), (2.9, 2)]]),
    "X": (4, [[(0, 0), (0, 1), (4, 5), (4, 6)], [(4, 0), (4, 1), (0, 5), (0, 6)]]),
    "Y": (4.2, [[(0, 0), (0, 2), (1.2, 3.2), (3, 3.2), (4.2, 2), (4.2, 0)], [(2.1, 3.2), (2.1, 6)]]),
    "Z": (4, [[(0, 0), (4, 0), (4, 1), (0, 5), (0, 6), (4, 6)]]),
    "0": (4, [_O]),
    "1": (1.5, [[(0, 1.2), (1.5, 0), (1.5, 6)]]),
    "2": (4, [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 2.2), (0, 5), (0, 6), (4, 6)]]),
    "3": (4, [[(0, 0), (3, 0), (4, 1), (4, 2.2), (3.2, 3), (4, 3.8), (4, 5), (3, 6), (0, 6)], [(1.2, 3), (3, 3)]]),
    "4": (4, [[(3.2, 6), (3.2, 0)], [(3.2, 0), (0, 3.4), (0, 4.2), (4, 4.2)]]),
    "5": (4, [[(4, 0), (0, 0), (0, 2.6), (3, 2.6), (4, 3.6), (4, 5), (3, 6), (0, 6)]]),
    "6": (4, [[(3.6, 0), (1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 3.8), (3, 2.8), (0, 2.8)]]),
    "7": (4, [[(0, 0), (4, 0), (4, 1), (1.6, 6)]]),
    "8": (4, [_O, [(0, 3), (4, 3)]]),
    "9": (4, [[(0.4, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0), (0, 1), (0, 2.2), (1, 3.2), (4, 3.2)]]),
    "+": (3, [[(0, 3), (3, 3)], [(1.5, 1.5), (1.5, 4.5)]]),
    "-": (2.4, [[(0, 3.2), (2.4, 3.2)]]),
    ".": (0, [[(0, 5.95), (0, 6)]]),
    ",": (0, [[(0, 5.7), (0, 6.6)]]),
    "/": (3, [[(3, 0), (0, 6)]]),
    "?": (4, [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 2.2), (2, 3.4), (2, 3.6)], [(2, 5.95), (2, 6)]]),
    "%": (4.6, [[(4.2, 0), (0.4, 6)], [(0.2, 0.2), (0.2, 1)], [(4.4, 5), (4.4, 5.8)]]),
    "@": (5.6, [[(5.6, 6), (1, 6), (0, 5), (0, 1), (1, 0), (4.6, 0), (5.6, 1), (5.6, 4.1), (2.1, 4.1), (2.1, 2), (3.7, 2), (3.7, 4.1)]]),
    "&": (4.4, [[(4.4, 6), (0.8, 2.2), (0.8, 1), (1.8, 0), (2.6, 0), (3.4, 1), (3.4, 1.6), (0, 4), (0, 5), (1, 6), (2.4, 6), (4.4, 3.8)]]),
}


@lru_cache(None)
def glyph(ch, stroke=STROKE):
    """Polygons of one glyph with its left edge at x=0 and its baseline at y=0, y up."""
    width, lines = GLYPHS[ch]
    half = stroke / 2
    shape = unary_union([LineString(p).buffer(half, cap_style="square", join_style="mitre", mitre_limit=2.2) for p in lines])
    low = 7.6 if ch == "," else 6 + half
    shape = shape.intersection(box(-half, -half, width + half, low)).simplify(0.06)
    parts = getattr(shape, "geoms", [shape])

    def flip(ring):
        return [(x + half, 6 + half - y) for x, y in list(ring.coords)[:-1]]

    return width + stroke, [Polygon(flip(p.exterior), [flip(r) for r in p.interiors]) for p in parts if p.area > 0.01]


def layout(text, height=1.0, gap=GAP, space=3.0, stroke=STROKE):
    """[(x offset, scale, polygons)] for each visible letter, plus the total width."""
    k, x, out = height / (6 + stroke), 0.0, []
    for ch in text:
        if ch == " ":
            x += space
            continue
        width, polys = glyph(ch, stroke)
        out.append((x * k, width * k, [_scaled(p, k) for p in polys]))
        x += width + gap
    return out, (x - gap) * k


def _scaled(poly, k):
    return Polygon([(x * k, y * k) for x, y in poly.exterior.coords], [[(x * k, y * k) for x, y in r.coords] for r in poly.interiors])


def flat_path(text, x, y, height, anchor="start", gap=GAP, stroke=STROKE):
    """An SVG path for lettering that never leaves the picture plane; y is the baseline."""
    letters, width = layout(text, height, gap, stroke=stroke)
    x -= {"start": 0, "middle": width / 2, "end": width}[anchor]
    d = []
    for off, _, polys in letters:
        for p in polys:
            for ring in (p.exterior, *p.interiors):
                pts = [f"{x + off + px:.0f} {y - py:.0f}" for px, py in list(ring.coords)[:-1]]
                d.append("M" + "L".join(pts) + "z")
    return "".join(d)
