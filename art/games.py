"""Three games, three posters. In each one something refuses to stay inside its frame."""
import numpy as np
from shapely.geometry import box as rect

from engine import *

W, H = 400, 296
SLOT = {"left": 0, "middle": 8, "right": 16}  # so that three cards in a row share the page's outer edges
frame = lambda slot: (SLOT[slot], 36, 384, 250)


def mafia(theme):
    """Cards are dealt out of the dark, straight over the edge of the frame. Everyone looks the same from behind."""
    s = Scene(theme, W, H, frames=128, seconds=9, title="MAFIA", still_at=18)
    t, deals = s.t, 4
    s.poster("dim", frame("left"))
    s.shut()
    s.camera([0, 0, 6.2], [0, 0, 0], fov=46, centre=(192, 161))
    card = rect(-0.84, -1.22, 0.84, 1.22).buffer(0.14, quad_segs=2)

    def deal(i, show):
        q = ((t - i / deals) % 1) * deals / 2
        side = (-1) ** i
        x = keys(q, (0, 3.2 * side), (0.42, 0), (0.6, 0), (1, -2.4 * side), (2, -2.4 * side))
        y = keys(q, (0, 1.2), (0.42, -0.05), (0.6, 0.05), (1, 4.2), (2, 4.2))
        z = keys(q, (0, -24), (0.42, 0), (0.6, 0.3), (1, 2.2), (2, 2.2))
        flip = 360 * smooth(q / 0.42) * side + (180 * smooth((q - 0.40) / 0.14) if i == 0 else 0) + 14 * np.sin(8 * q)
        m = move(x, y, z) @ turn("z", 30 * side * (1 - smooth(q / 0.4)) + 40 * smooth((q - 0.6) / 0.4) * side) @ turn("y", flip)
        show = show & (q < 1)
        s.prism([card], 0.08, m, s.tone(0.96), s.tone(0.6), back=s.accent if i == 0 else s.tone(0.96), show=show, lit=False)
        s.decal("?", 1.15, m @ move(z=0.006), s.page, show=show)
        s.decal("M" if i == 0 else "?", 1.15, m @ move(z=-0.086) @ turn("y", 180), NIGHT if i == 0 else s.page, show=show)

    always = np.ones(s.n, bool)
    for i in range(deals - 1, -1, -1):  # a later card is further away
        deal(i, always if i < deals - 1 else t >= 0.5)
    deal(deals - 1, t < 0.5)
    return s


def imposter(theme):
    """Sixteen players turn together. Fifteen of them."""
    s = Scene(theme, W, H, frames=84, seconds=7, title="Imposter", still_at=0)
    t = s.t
    s.poster("ink", frame("middle"))
    s.shut()
    s.camera(np.c_[0.9 * np.sin(2 * np.pi * t), 0.3 * np.cos(2 * np.pi * t), np.full(s.n, 7.6)], [0, 0, 0], fov=44, centre=(200, 161))
    players = [(r, c) for r in range(4) for c in range(4) if (r, c) != (1, 2)] + [(1, 2)]
    for r, c in players:
        odd = (r, c) == (1, 2)
        wave = (r + c) * 0.02
        go = smooth((t - 0.10 - wave) / 0.3) + smooth((t - 0.56 - wave) / 0.3)
        jump = np.exp(-(((t - 0.34) / 0.09) ** 2)) + np.exp(-(((t - 0.80) / 0.09) ** 2)) if odd else 0
        m = move((c - 1.5) * 0.92 + 0.5 * jump, (1.5 - r) * 0.92 + 0.8 * jump, 2.4 * jump) @ (turn("x", -360 * go) if odd else turn("y", 180 * go))
        face = s.accent if odd else s.tone(0.95)
        s.prism([rect(-0.35, -0.35, 0.35, 0.35)], 0.16, m @ move(z=0.08), face, mix(face, s.page, 0.4), back=face, lit=False)
    return s


def brain_glitch(theme):
    """Squares that refuse to agree on which way they turn."""
    s = Scene(theme, W, H, frames=72, seconds=9, title="Brain Glitch", still_at=12)
    t, layers = s.t, 24
    x, y, half = 208, 161, 112
    s.shape("q", polygon([(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)]))
    vanish = orbit(t, (x, y), (54, 40))
    twist = [90 * smooth((t - 0.1 - k * 0.012) / 0.45) + 26 * np.sin(2 * np.pi * (t - k / layers)) * (k / layers) for k in range(layers)]
    depths = [(k / layers) ** 1.2 * 6 for k in range(layers)]
    squares = lambda count, tones: s.echo("q", depths[:count], vanish, tones, twist, about=(x, y), width=2.4, fill="none")
    squares(6, [s.accent] * 6)  # yellow on the page, then the yellow poster over it, then ink: the lines swap colour at the frame
    s.poster("accent", frame("right"))
    s.shut()
    squares(layers, [s.tone(1 - 0.35 * k / layers) for k in range(layers)])
    return s
